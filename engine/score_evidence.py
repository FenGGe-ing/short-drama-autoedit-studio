"""Project evidence from an existing Resolve edit onto the sound planner clock."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import uuid
import wave

from embedded_music import _inspect
from local_evidence import clean, file_state, fingerprint, probe_source, speech
from native.state import CancelledError, check_cancel


FPS = 25
SOURCE_RATE_LABELS = {'23.976': '24000/1001', '29.97': '30000/1001', '47.952': '48000/1001',
                      '59.94': '60000/1001', '119.88': '120000/1001'}
VIDEO_DEFAULTS = dict(ZoomX=1, ZoomY=1, PositionX=0, PositionY=0, AnchorPointX=0, AnchorPointY=0,
                      RotationAngle=0, Pitch=0, Yaw=0, FlipX=0, FlipY=0, Opacity=100,
                      CropLeft=0, CropRight=0, CropTop=0, CropBottom=0, CropSoftness=0,
                      DynamicZoom=0, DynamicZoomEnabled=0, VideoFadeIn=0, VideoFadeOut=0)
AUDIO_DEFAULTS = dict(AudioPan=0, AudioPitch=0, AudioPitchCents=0, AudioPitchSemitones=0,
                      AudioMute=0, AudioDuckerEnabled=0, AudioEffectsEnabled=0,
                      AudioDialogueLevelerEnabled=0, AudioNoiseReductionEnabled=0)


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        return Fraction(str(value).strip().rstrip('%'))
    except (ValueError, ZeroDivisionError):
        return None


def _rate(value):
    label = str(value).split(maxsplit=1)
    result = _number(SOURCE_RATE_LABELS.get(label[0], label[0])) if label else None
    return result.limit_denominator(100_000) if result is not None and result > 0 else None


@dataclass(frozen=True)
class RecordClock:
    first: int
    end: int
    rate: Fraction

    @property
    def frames(self):
        return max(1, self.plan(self.end))

    def seconds(self, native):
        return Fraction(native - self.first) / self.rate

    def plan(self, native):
        return round(self.seconds(native) * FPS)

    def native(self, seconds):
        return max(self.first, min(self.end - 1, self.first + math.floor(seconds * self.rate)))


def _clock(state, selection):
    rate = _rate(state['fps'])
    if rate is None:
        raise ValueError('时间线帧率不可用，无法对齐配乐和音效')
    return RecordClock(selection['first'], selection['end'], rate)


def _source_window(item, duration):
    facts = item.get('source') or {}
    first, end = (_number(facts.get(key)) for key in ('start', 'out'))
    low, high = (_number(item.get(key)) for key in ('source_in', 'source_out'))
    rate = _rate(facts.get('fps'))
    kind = facts.get('media_kind')
    if rate is None or kind not in ('audio', 'video') or None in (first, end, low, high):
        return None
    if not first <= low < end:
        return None
    # Legacy APIs use inclusive video endpoints. Mixed-rate readback can expose
    # the exclusive conform endpoint instead. The measured record duration
    # distinguishes the interpretations at 100% speed, including a media end.
    endpoints = (high + 1, high) if kind == 'video' else (high,)
    valid = [stop for stop in endpoints if low < stop <= end]
    if not valid:
        return None
    best = min(valid, key=lambda stop: abs((stop - low) / rate - duration))
    return (low - first) / rate, (best - first) / rate, rate


def _flag(value):
    if isinstance(value, str):
        numeric = _number(value)
        if numeric is not None:
            return bool(numeric)
        return value.strip().casefold() not in ('', 'false', 'no', 'off', 'none')
    return bool(value)


def _identity_speed(item):
    speed = item.get('speed')
    details = speed if isinstance(speed, dict) else (item.get('speed_details') or item.get('speed_state') or {})
    value = details.get('Percentage') if isinstance(speed, dict) else speed
    return _number(value) == 100 and not any(_flag(detail) for key, detail in details.items()
                                           if any(word in key.casefold() for word in ('reverse', 'ramp', 'freeze')))


def _changed(properties, defaults):
    for name, default in defaults.items():
        value = properties.get(name)
        if value is not None and (int(value) if type(value) is bool else _number(value)) != default:
            return True
    return False


def _short_tail(item, clock):
    """A fully visible, frame-aligned source ending reproducible by the PCM preview."""
    fades = item.get('fades') or {}
    length = fades.get('fade_out')
    return (clock.rate == FPS and type(length) is int and 1 <= length <= 3
            and fades == dict(fade_in=0, fade_out=length)
            and clock.first <= item['start'] < item['end'] <= clock.end
            and item['end'] - item['start'] >= 2 * length and not _flag(item.get('transitions')))


def _direct(item, clock, *, picture):
    path = item.get('path')
    if not path or not Path(path).is_file() or not _identity_speed(item):
        return None
    duration = clock.seconds(item['end']) - clock.seconds(item['start'])
    window = _source_window(item, duration)
    if window is None:
        return None
    low, high, rate = window
    if abs(high - low - duration) > max(1 / clock.rate, 1 / rate):
        return None
    for field in ('start', 'end'):
        precise = _number(item.get(field + '_subframe'))
        if precise is not None and abs(precise - item[field]) > Fraction(1, 1_000_000):
            return None
    properties = item.get('properties') or {}
    if picture:
        processor = str(properties.get('RetimeProcess', '')).casefold()
        if (item.get('fusion_count') or 'blend' in processor or 'optical' in processor
                or _changed(properties, VIDEO_DEFAULTS) or _flag(item.get('transitions'))
                or any(map(_flag, (item.get('video_fades') or {}).values()))):
            return None
    else:
        fades = item.get('fades')
        if ((item.get('isolation') or {}).get('enabled') or fades is None
                or any(fades.values()) and not _short_tail(item, clock)):
            return None
        if _gain(item) is None or _changed(properties, AUDIO_DEFAULTS) or not _standard_route(item):
            return None
    return window


def _audio_channels(item):
    raw = item.get('audio_mapping')
    try:
        mapping = json.loads(raw) if isinstance(raw, str) else raw
        channels = mapping.get('embedded_audio_channels')
        routes = list(mapping.get('track_mapping', {}).values())
        if (channels in (1, 2) and not mapping.get('linked_audio') and len(routes) == 1
                and routes[0].get('channel_idx') == list(range(1, channels + 1)) and routes[0].get('mute') is False
                and routes[0].get('type') == ('mono' if channels == 1 else 'stereo')):
            return channels
    except (TypeError, ValueError, AttributeError):
        pass
    return None


def _standard_route(item):
    return 'audio_mapping' not in item or _audio_channels(item) is not None


def _gain(item):
    if (item.get('properties') or {}).get('AudioVolumeEnabled') is False:
        return Fraction(0)
    return _number(item.get('gain'))


def _enabled_audio(state, selection):
    enabled = {track['index']: track['enabled'] for track in state['tracks'] if track['kind'] == 'audio'}
    audio = []
    for item in (*selection['source'], *selection['tail']):
        gain = _gain(item)
        if (item.get('enabled', True) and enabled.get(item['track'], True)
                and item['start'] < selection['end'] and item['end'] > selection['first']
                and (gain is None or gain > -100)):
            audio.append(item)
    return audio


def _picture_intervals(clock, items):
    changes = defaultdict(list)
    for item in items:
        changes[item['start']].append((item['uid'], item))
        changes[item['end']].append((item['uid'], None))
    bounds = sorted(changes)
    active = {}
    direct = {item['uid']: _direct(item, clock, picture=True) for item in items}
    for first, end in zip(bounds, bounds[1:]):
        for uid, item in changes[first]:
            if item is None:
                del active[uid]
            else:
                active[uid] = item
        if not active:
            continue
        top = max(active.values(), key=lambda item: (item['track'], item['start'], item['uid']))
        yield first, end, top, (direct[top['uid']] if len(active) == 1 else None)


def _merge(windows):
    merged = []
    for first, end in sorted(windows):
        if merged and first <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((first, end))
    return merged


def protected_effect_context(state, selection):
    """Audible tails and confirmed retained effects on the picture-relative 25 fps clock."""
    clock = _clock(state, selection)
    # The retained reference may include an entire music bed. Only the physical
    # intervals of known accents compete with new effects, never the reference WAV.
    reserved = dict(selection, source=selection.get('retained_effects', ()))
    spans = []
    retained = []
    known = {row['uid'] for row in reserved['source']}
    for item in _enabled_audio(state, reserved):
        first = max(0, math.floor(clock.seconds(item['start']) * FPS))
        end = min(clock.frames, math.ceil(clock.seconds(item['end']) * FPS))
        if first < end:
            spans.append((first, end))
            if item['uid'] in known and item.get('path'):
                retained.append(dict(record_start_s=first / FPS, record_length_frames=end - first,
                                     path=item['path'], display_name=item.get('text', '')))
    return dict(_sfx_protected_ranges=[list(pair) for pair in _merge(spans)], _sfx_existing_effects=retained)


def reference_needs(state, selection):
    """Request Resolve output only where source-time evidence cannot be reproduced."""
    clock = _clock(state, selection)
    video = _merge((first, end) for first, end, _, direct in _picture_intervals(clock, selection['picture'])
                   if direct is None)
    audio = _enabled_audio(state, selection)
    use_native_audio = any(_direct(item, clock, picture=False) is None for item in audio)
    return dict(video=video, audio=use_native_audio)


def _spec(path, clock, first, end, offset, source_end):
    at, stop = clock.plan(first), (clock.frames if end == clock.end else clock.plan(end))
    return dict(path=str(path), source_in_s=float(offset), source_out_s=float(source_end),
                record_start_s=at / FPS, record_length_frames=stop - at)


def _reference_cuts(job, clock, references, receipt):
    from shot_continuity import scan_source

    cuts = {}
    for first, end, path in references.get('video', ()):
        if not Path(path).is_file():
            continue
        try:
            evidence = scan_source(job['ffmpeg'], dict(path=path, fps=clock.rate, n=end - first))
            if evidence.get('clock_drift'):
                raise ValueError('画面参考的时间戳与帧序不符，未使用该段的逐帧切点')
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            receipt['missing'].append(dict(kind='picture_cuts', native_frames=[first, end], path=str(path),
                                           reason=str(error)[:220]))
        else:
            cuts[str(path)] = [first + cut['frame'] for cut in evidence['cuts'] if cut['confidence'] >= .75]
    return cuts


def _picture(job, clock, selection, references, receipt):
    rendered_cuts = _reference_cuts(job, clock, references, receipt)
    pictures, cuts = [], {}
    for first, end, item, direct in _picture_intervals(clock, selection['picture']):
        if direct:
            offset, source_end, rate = direct
            path, zero, method = item['path'], item['start'], 'source'
        else:
            reference = next(((a, path) for a, b, path in references.get('video', ()) if a <= first < end <= b), None)
            if reference is None or not Path(reference[1]).is_file():
                receipt['missing'].append(dict(kind='picture', native_frames=[first, end], item=item['text'],
                                               reason='无法匹配这一段的当前画面参考'))
                continue
            zero, path = reference
            offset, rate, method = Fraction(0), clock.rate, 'resolve_reference'
            source_end = Fraction(end - zero) / clock.rate
        bounds = [first, *(at for at in rendered_cuts.get(str(path), ()) if first < at < end), end]
        for left, right in zip(bounds, bounds[1:]):
            left_offset = offset + Fraction(left - zero) / clock.rate
            right_offset = min(source_end, offset + Fraction(right - zero) / clock.rate)
            spec = _spec(path, clock, left, right, left_offset, right_offset)
            info = dict(native_frames=[left, right], item=item['text'], method=method, path=str(path),
                        boundary='timeline' if left == first else 'reference_cut')
            if spec['record_length_frames'] <= 0:
                receipt['missing'].append(dict(info, kind='picture', reason='该原生画格小于一帧 25 fps 规划精度'))
                continue
            pictures.append(dict(spec, source_fps=float(rate), why='', score_observations={},
                                 score_picture=dict(first=left, end=right, clock_first=clock.first, fps=str(clock.rate),
                                     source_offset=str(left_offset), source_rate=str(rate), source_end=str(source_end),
                                     source_first=str(offset), method=method)))
            cuts[clock.plan(left)] = left
            receipt['picture'].append(info)
    return pictures, cuts


def picture_time(clip, frame):
    """Return the exact native record frame and source timestamp for a picture candidate."""
    info = clip['score_picture']
    fps = Fraction(info['fps'])
    if frame == round(clip['record_start_s'] * FPS):
        native = info['first']
    else:
        native = info['clock_first'] + round(Fraction(frame, FPS) * fps)
        native = max(info['first'], min(info['end'] - 1, native))
    local = Fraction(info['source_offset']) + Fraction(native - info['first']) / fps
    rate = Fraction(info['source_rate'])
    # FFmpeg seeks to a timestamp, while Resolve's default CFR conform takes
    # a source frame. Snap first so decoding cannot pick the following frame.
    first = math.ceil(Fraction(info['source_first']) * rate)
    last = math.ceil(Fraction(info['source_end']) * rate) - 1
    source = max(first, min(last, math.floor(local * rate + Fraction(1, 2))))
    return native, Fraction(source) / rate


def _audio_row(job, cache_root, path, kind):
    path, digest, before = fingerprint(Path(path).resolve(strict=True))
    if kind == 'video':
        return probe_source(job, (path, digest, before), cache_root)
    cache = cache_root / digest
    cache.mkdir(parents=True, exist_ok=True)
    mono = cache / 'source.wav'
    if not mono.is_file():
        temporary = cache / f'source.{uuid.uuid4().hex}.writing.wav'
        try:
            subprocess.run([job['ffmpeg'], '-v', 'error', '-nostdin', '-y', '-i', str(path), '-map', '0:a:0',
                            '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(temporary)], check=True)
            if file_state(path) != before:
                raise ValueError('提取期间源声发生变化')
            temporary.replace(mono)
        finally:
            temporary.unlink(missing_ok=True)
    with wave.open(str(mono), 'rb') as stream:
        duration = stream.getnframes() / stream.getframerate()
    if file_state(path) != before:
        raise ValueError('读取期间源声发生变化')
    return dict(path=str(path), hash=digest, source_state=before, duration=duration, wav=mono, cache=cache)


def _load_audio(job, work, entries, speech_paths, receipt):
    check_cancel(job, work)
    cache = Path(job['evidence_cache']) if job.get('evidence_cache') else Path(work) / 'source_evidence'
    sources = dict(entries)
    rows = {}

    def extract(path, kind):
        check_cancel(job, work)
        return _audio_row(job, cache, path, kind)

    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = {path: workers.submit(extract, path, kind) for path, kind in sources.items()}
        for path, future in pending.items():
            try:
                rows[path] = future.result()
            except (OSError, EOFError, ValueError, wave.Error, subprocess.SubprocessError) as error:
                receipt['missing'].append(dict(kind='audio', path=path, reason=str(error)[:220]))
    check_cancel(job, work)
    recognized = [row for path, row in rows.items() if path in speech_paths]
    if recognized:
        try:
            from model_policy import local_scoring
            options={}
            if local_scoring(job) and not job.get('_planning_cpu'):
                from score_speech import isolated
                options['transcriber']=isolated(job,work)
            speech(recognized, Path(job['model_root']), force_cpu=job.get('_planning_cpu', False),**options)
        except CancelledError:
            raise
        except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as error:
            for row in recognized:
                if 'units' not in row:
                    receipt['missing'].append(dict(kind='speech', path=row['path'], reason=str(error)[:220]))
        check_cancel(job, work)
    return rows


def _audio_spec(item, clock, window):
    low, _, _ = window
    first, end = max(clock.first, item['start']), min(clock.end, item['end'])
    offset = low + clock.seconds(first) - clock.seconds(item['start'])
    stop = offset + clock.seconds(end) - clock.seconds(first)
    spec = dict(_spec(item['path'], clock, first, end, offset, stop), has_audio=True,
                gain_db=float(_gain(item)), score_item=item['uid'])
    if _short_tail(item, clock):
        spec['native_fades'] = dict(item['fades'])
    channels = _audio_channels(item)
    if channels:
        spec['dialogue_normalization'] = dict(source_measurement=dict(channels=channels))
    return spec


def _path(item):
    return str(Path(item['path']).resolve())


def _visible_window(item, clock, window):
    begin, end = max(clock.first, item['start']), min(clock.end, item['end'])
    low, high, _ = window
    return low + clock.seconds(begin) - clock.seconds(item['start']), min(
        high, low + clock.seconds(end) - clock.seconds(item['start']))


def _embed(clock, audio, speech_items, direct, rows, report, reference, receipt, locked, *, allow_new_isolation=True):
    changed, detected = {}, []
    for item in speech_items:
        uid = item['uid']
        window = direct[uid]
        row = rows.get(_path(item)) if window else None
        begin, end = max(clock.first, item['start']), min(clock.end, item['end'])
        already = item.get('isolation')
        if (already or {}).get('enabled'):
            result = dict(status='preserved', reason='沿用时间线中已启用的人声分离')
        elif item.get('preserve_only'):
            result = dict(status='unchanged', reason='保留原片段及声音设置，仅用于分析')
        elif not allow_new_isolation:
            result = dict(status='unchanged', reason='仅音效任务沿用当前同期声设置')
        elif item['track'] in locked or not isinstance(already, dict):
            result = dict(status='unavailable', reason='音轨锁定或无法核实此片段的人声分离状态')
        else:
            if row:
                low, high = _visible_window(item, clock, window)
            elif reference is not None and all(other['uid'] == uid or other['end'] <= begin or other['start'] >= end
                                               for other in audio):
                row, low, high = reference, clock.seconds(begin), clock.seconds(end)
            if row is None:
                result = dict(status='unavailable', reason='缺少可归因到单个片段的同期声')
            elif row.get('wav') is None:
                result = dict(status='no_evidence', reason='素材没有可读的声音流')
            else:
                low, high = float(low), float(high)
                try:
                    result = _inspect(row, row['path'], low, high, None)
                except (OSError, EOFError, ValueError, wave.Error) as error:
                    result = dict(status='unavailable', reason=str(error))
                result.update(path=row['path'], source_seconds=[low, high])
                if result['status'] == 'detected':
                    changed[uid] = dict(enabled=True, amount=100)
        detected.append(dict(result, uid=uid, item=item['text'], native_frames=[begin, end]))
    counts = Counter(entry['status'] for entry in detected)
    report['embedded_music'] = dict(schema_version=1, selected_audio_count=len(detected),
                                    isolation_requested=counts['detected'], preserved=counts['preserved'],
                                    detected_no_speech=counts['detected_no_speech'], uncertain=counts['uncertain'],
                                    no_evidence=counts['no_evidence'], unavailable=counts['unavailable'], segments=[])
    receipt['embedded_music'] = detected
    return changed


def _audio_dialogue(clock, audio, direct, rows, reference, isolation):
    if reference is not None:
        edited = [(max(clock.first, item['start']), min(clock.end, item['end']))
                  for item in audio if item['uid'] in isolation]
        bounds = sorted({clock.first, clock.end, *(frame for pair in edited for frame in pair)})
        specs = []
        for first, end in zip(bounds, bounds[1:]):
            spec = dict(_spec(reference['path'], clock, first, end, clock.seconds(first), clock.seconds(end)),
                        gain_db=0., has_audio=True)
            if any(a <= first < b for a, b in edited):
                spec['voice_isolation'] = dict(enabled=True, amount=100)
            if spec['record_length_frames']:
                specs.append(spec)
        return specs

    specs = []
    for item in audio:
        uid = item['uid']
        if direct[uid] is None:
            continue
        row = rows.get(_path(item))
        if row is not None and row.get('wav') is None:
            continue
        spec = _audio_spec(item, clock, direct[uid])
        spec['path'] = _path(item)
        if uid in isolation:
            spec['voice_isolation'] = isolation[uid]
        if spec['record_length_frames']:
            specs.append(spec)
    return specs


@dataclass(frozen=True)
class Word:
    text: str
    path: str
    first: Fraction
    end: Fraction
    source_start: Fraction
    source_end: Fraction


def _words(row, source_window, record):
    low, high = source_window
    for unit in row.get('units', ()):
        if len(unit) != 3:
            continue
        text, a, b = unit
        first, end = _number(a), _number(b)
        if first is None or end is None or not low <= first < end <= high:
            continue
        for char in clean(text):
            yield Word(char, row['path'], record + first - low, record + end - low, first, end)


def _speech_streams(clock, items, direct, rows, reference):
    if reference is not None:
        windows = _merge((max(clock.first, item['start']), min(clock.end, item['end'])) for item in items)
        return [list(_words(reference, (clock.seconds(a), clock.seconds(b)), clock.seconds(a))) for a, b in windows]
    streams = []
    for item in items:
        window = direct[item['uid']]
        row = rows.get(_path(item)) if window else None
        if row is not None:
            streams.append(list(_words(row, _visible_window(item, clock, window),
                                       clock.seconds(max(clock.first, item['start'])))))
    return streams


def _subtitles(state, clock):
    return sorted((item for track in state['tracks'] if track['kind'] == 'subtitle' and track['enabled']
                   for item in track['items'] if item['enabled'] and item['start'] < clock.end
                   and item['end'] > clock.first and clean(item['text'])), key=lambda item: (item['start'], item['end']))


def _subtitle_match(words, text, first, end, used):
    found = []
    for stream, units in enumerate(words):
        heard = ''.join(word.text for word in units)
        index = heard.find(text)
        while index >= 0:
            last = index + len(text)
            left, right = units[index], units[last - 1]
            # Display times can lead or lag. Require actual overlap and keep
            # the bind short enough to avoid borrowing the same line elsewhere.
            if (left.first < end and first < right.end and first - 1 <= left.first and right.end <= end + 1
                    and all((stream, i) not in used for i in range(index, last))
                    and all(b.first - a.end <= Fraction(7, 10) for a, b in zip(units[index:last - 1], units[index + 1:last]))):
                found.append((abs(left.first - first) + abs(right.end - end), stream, index, last))
            index = heard.find(text, index + 1)
    found.sort()
    return found[0][1:] if found and (len(found) == 1 or found[0][0] < found[1][0]) else None


def _utterances(units, stream, used):
    group = []
    for index, word in enumerate(units):
        taken = (stream, index) in used
        if group and (taken or word.first - group[-1].end > Fraction(9, 20)
                      or word.first != group[-1].first and (len(group) >= 26 or word.first - group[0].first > 5)):
            yield group
            group = []
        if not taken:
            group.append(word)
    if group:
        yield group


def _spoken(state, clock, streams, receipt):
    used, parts, unmatched = set(), [], []
    captions = _subtitles(state, clock)
    for item in captions:
        text = item['text'].strip()
        a, b = (clock.seconds(item[field]) for field in ('start', 'end'))
        match = _subtitle_match(streams, clean(text), a, b, used)
        if match is None:
            unmatched.append((item, a, b))
            continue
        stream, first, end = match
        parts.append((streams[stream][first:end], text, item))
        used.update((stream, index) for index in range(first, end))
    matched = len(parts)
    for stream, units in enumerate(streams):
        parts.extend((group, ''.join(word.text for word in group), None) for group in _utterances(units, stream, used))

    emissions, seen = [], defaultdict(list)
    for units, text, item in sorted(parts, key=lambda part: (part[0][0].first, part[2] is None)):
        onset = units[0].first
        if any(abs(onset - at) <= Fraction(2, FPS) for at in seen[clean(text)]):
            continue
        seen[clean(text)].append(onset)
        start = max(0, min(clock.frames - 1, math.floor(onset * FPS)))
        stop = max(start + 1, min(clock.frames, math.ceil(max(word.end for word in units) * FPS)))
        characters = [[word.text, min(stop - 1, math.floor(word.first * FPS)), clock.native(word.first)] for word in units]
        cue = dict(text=text, source=units[0].path, source_seconds=[float(units[0].source_start),
                   float(max(word.source_end for word in units))], start_s=start / FPS, end_s=stop / FPS,
                   speech_start_frame=start, speech_end_frame=stop, timed_characters=characters,
                   evidence='caption_and_asr' if item is not None else 'asr')
        emissions.append((start, cue))
    for item, a, b in unmatched:
        if any(cue['text'] == item['text'] and cue['start_s'] < b and a < cue['end_s'] for _, cue in emissions):
            continue
        start, stop = max(0, clock.plan(item['start'])), min(clock.frames, clock.plan(item['end']))
        if start < stop:
            emissions.append((start, dict(text=item['text'], start_s=start / FPS, end_s=stop / FPS,
                                          evidence='caption_only')))
    lines, cues = [], []
    for index, (_, cue) in enumerate(sorted(emissions, key=lambda entry: entry[0]), 1):
        lines.append(dict(text=cue['text'], speaker='', scene=''))
        cues.append(dict(cue, line=index))
    receipt['speech'] = dict(captions=len(captions), captions_matched=matched,
                             verified_cues=sum('timed_characters' in cue for cue in cues),
                             caption_only=sum(cue['evidence'] == 'caption_only' for cue in cues),
                             verified_characters=sum(len(cue.get('timed_characters', ())) for cue in cues))
    return lines, cues


def prepare(job, work, state, selection, references, report, *, allow_new_isolation=True):
    """Collect evidence without modifying Resolve or reading the old independent mix."""
    check_cancel(job, work)
    clock = _clock(state, selection)
    receipt = dict(native_fps=str(clock.rate), native_picture_frames=[clock.first, clock.end],
                   planner_fps=FPS, planner_frames=clock.frames, picture=[], missing=[])
    report['score_evidence'] = receipt
    picture, cuts = _picture(job, clock, selection, references, receipt)
    audio = _enabled_audio(state, selection)
    tails = {item['uid'] for item in selection['tail']}
    speech_items = [item for item in audio if item['uid'] not in tails and not item.get('ambient_only')]
    native_audio = references.get('audio')
    reference_path = str(Path(native_audio).resolve()) if native_audio else None
    # In SFX-only mode both dialogue and ASR use the native mix. Source
    # analysis is only needed for new isolation decisions or as a fallback.
    reference_only = bool(reference_path and not allow_new_isolation)
    reference = None
    if reference_only:
        rows = _load_audio(job, work, [(reference_path, 'audio')], {reference_path} if speech_items else set(), receipt)
        reference = rows.get(reference_path)
    if reference is not None:
        direct = {item['uid']: None for item in audio}
    else:
        direct = {item['uid']: _direct(item, clock, picture=False) for item in audio}
        entries = [(_path(item), item['source']['media_kind']) for item in speech_items if direct[item['uid']] is not None]
        speech_paths = {path for path, _ in entries}
        if reference_path and not reference_only:
            entries.append((reference_path, 'audio'))
            if speech_items:
                speech_paths.add(reference_path)
        rows = _load_audio(job, work, entries, speech_paths, receipt)
        reference = rows.get(reference_path)
    if reference is None:
        receipt['missing'].extend(dict(kind='audio', item=item['text'], path=item.get('path'),
                                       native_frames=[item['start'], item['end']],
                                       reason='此片段需读取 Resolve 参考音频才可核实声音')
                                  for item in audio if direct[item['uid']] is None)
    locked = {track['index'] for track in state['tracks'] if track['kind'] == 'audio' and track.get('locked')}
    isolation = _embed(clock, audio, speech_items, direct, rows, report, reference, receipt, locked,
                       allow_new_isolation=allow_new_isolation)
    dialogue = _audio_dialogue(clock, audio, direct, rows, reference, isolation)
    lines, cues = _spoken(state, clock, _speech_streams(clock, speech_items, direct, rows, reference), receipt)
    receipt['audio_method'] = 'resolve_reference' if reference else 'source' if dialogue else 'none'
    receipt['audio_items'] = [dict(uid=item['uid'], item=item['text'], native_frames=[item['start'], item['end']],
                                  ambient_only=bool(item.get('ambient_only')), tail=item['uid'] in tails) for item in audio]
    if receipt['missing']:
        report.setdefault('warnings', []).append(f'有 {len(receipt["missing"])} 处时间线证据无法核实，详见本次分析记录。')
    return dict(picture=picture, dialogue=dialogue, rows=list(rows.values()), lines=lines, cues=cues,
                frames=clock.frames, isolation=isolation, native_cut_frames=cuts)
