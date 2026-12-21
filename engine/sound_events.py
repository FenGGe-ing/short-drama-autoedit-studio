"""Protect real source transients and place only verified dramatic accents."""

from dataclasses import dataclass
import math
from pathlib import Path
import re
import subprocess
import wave


FPS = 25
SAMPLE_RATE = 48000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
_PROP = r'垃圾桶|水桶|纸箱|箱子|行李箱|椅子|凳子|托盘|铁盆|铁架|花盆|金属桶'
_OBJECT_IMPACT = (rf'(?:(?:一脚|抬脚).{{0,4}})?(?:踢翻|踹翻|踢倒|踹倒|撞倒|碰倒|推倒|掀翻|摔下|砸倒)'
                  rf'[^，。！？；]{{0,12}}(?P<moved>{_PROP})|(?P<landed>{_PROP}).{{0,5}}(?:倒地|落地|砸在|撞上)')
_DIRECTOR_NOTE = re.compile(r'[（(]([^（）()]+)[）)]')
FOLEY = {
    'door_knock': (r'(?:敲|叩)(?:了几下|了两下|响|击)?(?:房|大)?门|敲门声', r'敲门|叩门|door.?knock'),
    'door_slam': (r'(?:(?:一脚|抬脚).{0,4})?(?:踢|踹|砸)(?:开|向|了)?(?:房|大)?门|摔门|门被(?:踢|踹)开|重重关上.{0,2}门|门.{0,4}重重关上',
                  r'踢门|踹门|砸门|摔门|门撞|door.?(?:slam|kick|impact)'),
    'door_open': (r'(?:推|拉|打开)(?:开)?(?:房|大)?门|门(?:被)?(?:推|拉)开', r'开门|门.{0,2}(?:打开|开启)|door.?open'),
    'door_close': (r'关(?:上|好)?(?:房|大)?门|(?:房|大)?门(?:轻轻|缓缓)?关上', r'关门|门.{0,2}关上|door.?(?:close|shut)'),
    'table_hit': (r'(?:拍|砸)(?:了|响|向)?(?:一下|一声)?(?:桌|案|茶几)|拍案', r'拍桌|砸桌|拍案|table.?(?:hit|slam)'),
    'object_impact': (_OBJECT_IMPACT, r'垃圾桶|金属桶|桶.{0,3}(?:倒地|翻倒|落地)|金属.{0,4}(?:撞击|冲压|落地)|metal.?(?:bin|hit|impact)|trash.?can'),
    'body_hit': (r'(?:一脚|抬脚|飞起一脚).{0,6}(?:踢|踹)|(?:踢|踹)(?:中|倒|翻)|(?:一拳|挥拳).{0,6}(?:打中|击中|砸中)',
                 r'踢撞|踢打|踢中|拳击|拳打|肉击|body.?hit|punch|kick.?(?:hit|impact)'),
    'slap': (r'(?:扇|挨|甩)(?:了|去|他|她|一记|一个|一巴掌){0,4}(?:巴掌|耳光)|扇了.{0,4}一巴掌',
             r'耳光|巴掌|slap'),
    'ceramic_break': (r'(?:瓷器|瓷杯|杯子|茶杯|饭碗|花瓶|盘子).{0,8}(?:碎裂|摔碎|砸碎|摔得粉碎)|(?:摔碎|砸碎).{0,4}(?:瓷|杯|碗|盘)',
                      r'瓷器碎裂|瓷.{0,2}(?:碎|破)|(?:杯|碗|盘).{0,2}(?:碎|破)|ceramic.?break|pottery.?break'),
    'phone_notification': (r'(?:手机|短信|消息|微信).{0,8}(?:提示音|通知声|叮(?:咚|一声)?)',
                           r'接收短信|短信(?:通知|提示)|手机通知|消息提示|微信提示|notification'),
    'signing': (r'(?:拿笔|提笔|落笔|低头|接过笔).{0,10}签(?:了|下)?(?:字|名)|签(?:好|完|下|了)(?:了)?(?:字|名)',
                r'签字|签名|写字|钢笔书写|pen.?sign'),
}
ACCENTS = {
    'internal_reaction': (r'心(?:里|头)(?:猛地|突然|顿时)?(?:咯噔|一沉|一紧)|如坠冰窟', r'水滴|单滴|water.?drop'),
    'reveal': (r'如遭雷击|瞳孔(?:骤|一|猛然)?缩|(?:顿时|当场)?(?:惊呆|惊愕|震惊|怔住|愣住)|面色骤变',
               r'揭晓|惊讶|悬念重音|定音|dreamy.?hit|trailer.?hit|essential.?hit'),
}
_PHYSICAL_ASSET = re.compile(
    r'拟音|环境|氛围底|雨声|雨滴|下雨|雷声|打雷|水流|流水|龙头|滴水声|水管|屋檐|鸟[叫鸣]|脚步|走路|掌声|'
    r'翻[书纸页]|纸张|敲门|[开关撞摔]门|拍桌|撞击门|巴掌|耳光|碎玻璃|电话铃|短信|消息提示|'
    r'foley|ambien[ct]|footsteps?|door|thunder|rain(?:fall|storm)?\b|waterfall|faucet|page.?turn|paper|notification',
    re.I)
EVENT_NAMES = {'door_knock':'敲门', 'door_slam':'摔门', 'door_open':'开门', 'door_close':'关门',
               'table_hit':'拍桌', 'object_impact':'物件撞击', 'body_hit':'身体撞击', 'slap':'耳光',
               'ceramic_break':'瓷器碎裂', 'phone_notification':'消息提示', 'signing':'签字',
               'internal_reaction':'内心反应', 'reveal':'揭晓重音'}
_REVEAL_WORDS = re.compile(r'原来|真相|真正的|其实[我你他她]|是我(?:做的|干的)|幕后|亲生|凶手|冒牌|真实身份|早就知道')


@dataclass(frozen=True)
class Event:
    line: int
    position: str
    type: str
    text: str
    ordinal: int
    prop: str = ''

    @property
    def is_accent(self):
        return self.type in ACCENTS


def _script_events(lines):
    previous_props = set()
    for number, line in enumerate(lines, 1):
        directions = ' '.join(_DIRECTOR_NOTE.findall(line.get('speaker', '') + ' ' + line.get('text', '')))
        following = lines[number] if number < len(lines) else {}
        props = set()
        for position, action in (('before', line.get('action_before')), ('during', directions),
                                 ('after', line.get('action_after'))):
            counts = {}
            for clause in re.split(r'[。！？；\n]+', action or ''):
                hits = [(match.start(), kind, match) for kind, (pattern, _) in FOLEY.items()
                        for match in re.finditer(pattern, clause)]
                previous_end = 0
                for _, kind, match in sorted(hits, key=lambda hit: (hit[0], -hit[2].end())):
                    if match.start() < previous_end:
                        continue
                    previous_end = match.end()
                    evidence = clause.strip()
                    prop = ''
                    if kind == 'object_impact':
                        prop = match['moved'] or match['landed']
                        if position == 'before' and match['landed'] and (line.get('scene'), prop) in previous_props:
                            continue
                        if position == 'during' and match['moved']:
                            props.add((line.get('scene'), prop))
                            if line.get('scene') == following.get('scene') and not following.get('transition_before'):
                                result = next((piece for piece in re.split(r'[。！？；\n]+', following.get('action_before') or '')
                                               if re.search(rf'{re.escape(prop)}.{{0,5}}(?:倒地|落地|砸在|撞上)', piece)), '')
                                if result:
                                    evidence += '。' + result.strip()
                    counts[kind] = counts.get(kind, 0) + 1
                    yield Event(number, position, kind, evidence, counts[kind], prop)
                for kind, (pattern, _) in ACCENTS.items():
                    if position != 'during' and kind not in counts and re.search(pattern, clause):
                        counts[kind] = 1
                        yield Event(number, position, kind, clause.strip(), 1)
                        break
        previous_props = props


def _clip_frames(clip):
    start = round(clip['record_start_s'] * FPS)
    return start, start + clip['record_length_frames']


def _source_point(clip, frame, fps):
    seconds = frame / fps
    if clip['source_in_s'] - 1e-8 <= seconds < clip['source_out_s'] - 1e-8:
        start, end = _clip_frames(clip)
        record = start + math.floor((seconds - clip['source_in_s']) * FPS + 1e-7)
        if start <= record < end:
            return record
    return None


def _speech_receipts(cues, frames):
    exact = {}
    for cue in cues:
        start, end = cue.get('speech_start_frame'), cue.get('speech_end_frame')
        if type(start) is int and type(end) is int and 0 <= start < end <= frames:
            exact.setdefault(cue['line'], []).append(cue)
    return exact


def _action_window(event, speech, frames):
    if event.line not in speech:
        return None
    start, end = speech[event.line]
    if event.position == 'before':
        previous = max((b for number, (_, b) in speech.items() if number < event.line), default=0)
        return previous, start
    following = min((a for number, (a, _) in speech.items() if number > event.line), default=frames)
    return (start if event.position == 'during' else end), following


def _exact_anchors(event, rows, picture, window):
    anchors = {}
    for row in rows:
        for item in row.get('sound_events', ()):
            if (item.get('line'), item.get('position'), item.get('type'), item.get('ordinal', 1)) != (
                    event.line, event.position, event.type, event.ordinal):
                continue
            source_frame, observation = item.get('source_frame'), item.get('observation')
            if type(source_frame) is not int or source_frame < 0 or not isinstance(observation, str) or not observation.strip():
                continue
            fps = float(row['fps'])
            for clip in picture.get(row['path'], ()):
                at = _source_point(clip, source_frame, fps)
                if at is not None and window[0] <= at < window[1]:
                    evidence = dict(basis='selected_source_frame', source=row['path'], source_frame=source_frame,
                                    source_seconds=source_frame / fps, observation=observation.strip())
                    anchors[(at, row['path'], source_frame)] = (at, evidence, item.get('original_sound'))
    return list(anchors.values())


def _speech_anchor(event, lines, exact, dialogue, window):
    number = event.line - (event.position == 'before')
    if number < 1 or number not in exact:
        return None
    action_line = lines[event.line - 1]
    if (lines[number - 1].get('scene') != action_line.get('scene') or
            event.position == 'before' and action_line.get('transition_before')):
        return None
    cue = max(exact[number], key=lambda cue: cue['speech_end_frame'])
    if event.type == 'reveal' and not _REVEAL_WORDS.search(cue.get('text', '')):
        return None
    at, source = cue['speech_end_frame'], cue.get('source')
    if not source or not window[0] <= at < window[1]:
        return None
    if not any(clip['path'] == source and _clip_frames(clip)[0] < at <= _clip_frames(clip)[1] for clip in dialogue):
        return None
    return at, dict(basis='selected_spoken_reaction', source=source, cue_line=number,
                    words=cue['text'], speech_end_frame=at), None


def _impact_attack(rms):
    """Measure the onset of a short impact with a possible rattle or second contact."""
    import numpy as np

    hits = []
    for index in range(8, len(rms) - 5):
        floor = float(np.median(rms[max(0, index - 14):index - 2]))
        if rms[index] >= max(.035, 2.8 * floor, 1.65 * max(rms[index - 2:index])) and max(rms[index:index + 5]) >= .075:
            hits.append((index, floor))
    if not hits or hits[-1][0] - hits[0][0] > 55:
        return None
    first, floor = hits[0]
    tail = min(len(rms), first + 130)
    sustained = np.flatnonzero(rms[first:tail] >= max(.035, 1.8 * floor))
    return first, first + int(sustained[-1]) + 1


def _wave_window(row, clip, start, end, *, impact=False):
    """Describe an off-speech window in the source WAV already extracted for alignment."""
    import numpy as np

    if not row or not row.get('wav'):
        return dict(state='unmeasured')
    clip_start = _clip_frames(clip)[0]
    source_start = clip['source_in_s'] + (start - clip_start) / FPS
    try:
        with wave.open(str(row['wav']), 'rb') as stream:
            rate = stream.getframerate()
            first = round(source_start * rate)
            length = round((end - start) * rate / FPS)
            if stream.getsampwidth() != 2 or first + length > stream.getnframes() or first < 0:
                return dict(state='unmeasured')
            channels = stream.getnchannels()
            stream.setpos(first)
            samples = np.frombuffer(stream.readframes(length), dtype='<i2').reshape(-1, channels)
    except (OSError, EOFError, ValueError, wave.Error):
        return dict(state='unmeasured')
    amplitude = np.abs(samples.astype('float32')) * (10 ** (float(clip.get('gain_db', 0)) / 20) / 32768)
    if not len(amplitude):
        return dict(state='unmeasured')
    peak = float(amplitude.max())
    result = dict(source=clip['path'], source_start_s=round(source_start, 6),
                  record_frames=[start, end], peak_dbfs=round(20 * math.log10(max(peak, 1e-9)), 1))
    if peak < .003:
        return dict(result, state='quiet')
    width = max(1, rate // 100)
    blocks = amplitude[:len(amplitude) // width * width].reshape(-1, width * channels)
    if not len(blocks):
        return dict(result, state='ambiguous')
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    above = np.flatnonzero(rms >= max(.009, float(np.median(rms)) * 5))
    attack = None
    if len(above) and 1 <= above[0] and above[-1] < len(rms) - 1 and above[-1] - above[0] < 25:
        if np.max(np.diff(above), initial=0) <= 3 and rms[above[0]] > 2 * rms[above[0] - 1]:
            attack = int(above[0]), int(above[-1]) + 1
    if attack is None and impact:
        attack = _impact_attack(rms)
    if attack:
        at = start + math.floor(attack[0] * width * FPS / rate)
        stop = start + math.ceil(attack[1] * width * FPS / rate)
        return dict(result, state='transient', record_frame=at, record_end_frame=stop)
    return dict(result, state='ambiguous')


def _sound_status(at, explicit, evidence, dialogue, rows, frames, *, accent=False):
    start, end = max(0, at - (0 if accent else 2)), min(frames, at + 4)
    measurements = []
    for clip in dialogue:
        lo, hi = _clip_frames(clip)
        left, right = max(lo, start), min(hi, end)
        if left >= right:
            continue
        same_source_moment = (lo <= at < hi and evidence['source'] == clip['path'] and
                              abs(clip['source_in_s'] + (at - lo) / FPS - evidence.get('source_seconds', -1)) < 1 / FPS + 1e-7)
        if same_source_moment and evidence.get('source_transient'):
            measurements.append(evidence['source_transient'])
        elif same_source_moment and explicit in {'present', 'absent'}:
            measurements.append(dict(state='confirmed_' + explicit, source=clip['path']))
        else:
            measurements.append(_wave_window(rows.get(clip['path']), clip, left, right))
    states = {entry['state'] for entry in measurements}
    if states & {'confirmed_present', 'transient'}:
        return 'source_retained', measurements
    if states <= {'quiet', 'confirmed_absent'}:
        return 'clear', measurements
    return 'source_unverified', measurements


def _action_shot_anchor(event, picture, rows, window):
    rule = FOLEY[event.type][0]
    anchors = []
    for row in rows.values():
        placement = row.get('action_placement') or {}
        if (event.ordinal != 1 or event.position != 'before' or placement.get('line') != event.line
                or not re.search(rule, str(placement.get('observation', '')))):
            continue
        native_start, native_end = placement['source_frames']
        fps = float(row['fps'])
        for image in picture.get(row['path'], ()):
            image_start, image_end = _clip_frames(image)
            first = image_start + (native_start / fps - image['source_in_s']) * FPS
            last = image_start + (native_end / fps - image['source_in_s']) * FPS
            lo = max(image_start, math.ceil(first - 1e-7), window[0])
            hi = min(image_end, math.floor(last + 1e-7), window[1])
            if hi - lo < 4:
                continue
            measured = _wave_window(row, image, lo, hi)
            if measured['state'] == 'transient':
                at = measured['record_frame']
                source_seconds = image['source_in_s'] + (at - image_start) / FPS
                evidence = dict(basis='selected_action_shot_transient', source=row['path'],
                                source_frames=[native_start, native_end], source_seconds=source_seconds,
                                observation=placement['observation'], source_transient=measured)
                anchors.append((at, evidence, None))
    return anchors


def _spoken_source_spans(dialogue, rows):
    spans = []
    for clip in dialogue:
        start, end = _clip_frames(clip)
        for _, first, last in rows.get(clip['path'], {}).get('units', ()):
            lo = max(start, start + math.floor((first - clip['source_in_s']) * FPS + 1e-7))
            hi = min(end, start + math.ceil((last - clip['source_in_s']) * FPS - 1e-7))
            if lo < hi:
                spans.append((lo, hi))
    return spans


def _cut_edges(image, report, rows):
    start, end = _clip_frames(image)
    projected = image.get('source_shot_frames')
    if projected is None:
        path = image['path']
        row = rows.get(path, {})
        observation = row.get('picture_evidence') or report.get('picture_source_evidence', {}).get(path, {})
        if 'cuts' not in observation:
            return []
        fps = float(image.get('source_fps') or row['fps'])
        projected = [_source_point(image, cut['frame'], fps) for cut in observation['cuts']
                     if cut['confidence'] >= .75]
    return sorted({start, end, *(frame for frame in projected if type(frame) is int and start < frame < end)})


def _retained_object_impact(event, picture, dialogue, rows, exact, window, report, spoken):
    """A named prop, actual speech and a selected source shot constrain the A1 scan."""
    number = event.line - (event.position == 'before')
    if not event.prop or event.ordinal != 1 or number not in exact:
        return None
    cue = max(exact[number], key=lambda item: item['speech_end_frame'])
    path, speech_end = cue.get('source'), cue['speech_end_frame']
    if not path:
        return None
    loose = []
    for image in picture.get(path, ()):
        descriptions = Path(path).stem + ' ' + image.get('why', '')
        if event.prop not in descriptions:
            continue
        edges = _cut_edges(image, report, rows)
        image_start = _clip_frames(image)[0]
        for shot_start, shot_end in zip(edges, edges[1:]):
            if not shot_start <= speech_end < shot_end:
                continue
            for sound in dialogue:
                if sound['path'] != path:
                    continue
                sound_start, sound_end = _clip_frames(sound)
                delta = image_start / FPS - image['source_in_s'] - sound_start / FPS + sound['source_in_s']
                if abs(delta) > .5 / FPS:
                    continue
                start = max(speech_end, sound_start, window[0])
                stop = min(shot_end, sound_end, window[1], speech_end + 2 * FPS)
                next_speech = min((max(start, lo) for lo, hi in spoken if hi > start), default=stop)
                stop = min(stop, next_speech)
                if stop - start < 6:
                    continue
                measured = _wave_window(rows.get(path), sound, start, stop, impact=True)
                if measured['state'] == 'transient':
                    loose.append(dict(basis='selected_prop_shot_and_sync_transient', source=path,
                                      prop=event.prop, cue_line=number, shot_record_frames=[shot_start, shot_end],
                                      original_sound=[measured]))
    return loose[0] if len(loose) == 1 else None


def _matching_assets(job, kind):
    # Physical actions are evidence for protecting existing audio only.
    # In particular, voice isolation does not authorize a replacement Foley.
    if kind not in ACCENTS:
        return []
    if job.get('_favorite_sfx'):
        from sfx_favorites import assets
        intents = ('sink','suspense') if kind=='internal_reaction' else ('turn','short')
        return [r['path'] for r in assets(job) if r['intent'] in intents]
    from sound_library import catalog_family

    pattern = ACCENTS[kind][1]
    if job.get('sfx_file'):
        candidates = [{'path': job['sfx_file']}]
    else:
        candidates = job.get('sfx_candidates') or ()
        if job.get('_sfx_index'):
            candidates = [*candidates, *catalog_family(job['_sfx_index'], pattern)]
    matches = []
    seen = set()
    for candidate in candidates:
        if not isinstance(candidate, dict) or not candidate.get('path'):
            continue
        path = Path(candidate['path'])
        if _PHYSICAL_ASSET.search(path.stem+' '+str(candidate.get('category',''))):
            continue
        explicit_type = candidate.get('event_type')
        if explicit_type and explicit_type != kind:
            continue
        named = re.search(pattern, path.stem, re.I)
        category = re.search(pattern, str(candidate.get('category', '')), re.I)
        if path not in seen and (explicit_type or named or category) and path.is_file():
            seen.add(path)
            matches.append((0 if explicit_type else 1 if named else 2, path))
    return [path for _, path in sorted(matches, key=lambda match: (match[0], str(match[1]).casefold()))]


def _action_effect(job, path, at, nominal, *, available, event_type, occupied):
    import numpy as np
    from audio_mix_preview import original_effect_pcm
    from local_evidence import file_state
    from original_effect import reference, release_span, select
    from sfx_rhythm import family_of
    from sfx_spacing import clash, recording_id, track_span

    state = file_state(path)
    offset = 0
    if job.get('_favorite_sfx'):
        from sfx_favorites import assets, frames
        approved = next((r for r in assets(job) if r['path']==path),None)
        if not approved:
            raise ValueError('该剧情音效未经试听确认')
        lo, hi = frames(approved)
        offset = lo*SAMPLES_PER_FRAME
        data = original_effect_pcm(job, path, max(6.,hi/FPS))[:hi*SAMPLES_PER_FRAME]
    else:
        data = original_effect_pcm(job, path)
    if len(data) <= offset:
        raise ValueError('音效片段超出原件')
    peak = np.max(np.abs(data[offset:]), axis=1)
    active = np.flatnonzero(peak > max(.001, float(peak.max()) * .04))
    if not len(active):
        raise ValueError('音效没有可用电平')
    # Start on the source frame containing the actual onset, never one
    # frame after it. Keep the action anchored to its chosen record frame.
    first = offset + int(active[0]) // SAMPLES_PER_FRAME * SAMPLES_PER_FRAME
    attack = peak[first-offset:first-offset+round(.18*SAMPLE_RATE)]
    anchor = first + int(np.flatnonzero(attack >= .75*attack.max())[0])
    length, source_limit = release_span(data, begin=first, anchor=anchor, nominal=nominal)
    if min(length,available) < 3:
        raise ValueError('音效有效长度不足三帧')
    choice = select(data, state=state, identity=recording_id(data), begin=first, anchor=anchor,
                    first=at, requested=length, available=min(available,source_limit),
                    family=family_of(dict(event_type=event_type)))
    if not choice:
        raise ValueError('动作声空间不足以保留主击和自然尾音')
    spec = dict(reference(path, choice), event_type=event_type, sfx_editorial=event_type in ACCENTS,
                attack_frame=at)
    if job.get('_favorite_sfx'):
        spec['asset_id'] = approved['id']
    if issue := clash(track_span(spec), occupied):
        raise ValueError(issue)
    return spec, choice


def _source_order_conflicts(receipts):
    previous = {}
    conflicts = set()
    for receipt in receipts:
        if receipt['kind'] != 'foley' or 'record_frame' not in receipt:
            continue
        stage = receipt['line'], receipt['position']
        at = receipt['record_frame']
        if at < previous.get(stage, 0):
            conflicts.add(stage)
        previous[stage] = at
    return conflicts


def _isolated_at(dialogue,at):
    return any(_clip_frames(clip)[0]<=at<_clip_frames(clip)[1] and clip.get('voice_isolation',{}).get('enabled')
               for clip in dialogue)


def render_events(job, work, lines, cues, beats, frames, report, *, picture=(), dialogue=(), rows=(), mix_tracks=None):
    """Return existing ``audio`` items. Record ranges use half-open frames at 25 fps.

    Source rows can carry independently confirmed ``sound_events`` with ``line``,
    ``position`` (before, during or after), ``type``, native ``source_frame`` and ``observation`` fields.
    ``original_sound`` may confirm ``present`` or ``absent`` in that same source.
    """
    work = Path(work)
    from audio_mix_preview import metered_effect_window
    from original_effect import provisional_level
    from sfx_rhythm import family_of
    from sfx_spacing import Span, existing_spans, protected_ranges, protected_window, track_span
    exact = _speech_receipts(cues, frames)
    speech = {beat['line']: (round(beat['record_start_s'] * FPS), round(beat['record_end_s'] * FPS))
              for beat in beats}
    for line, receipts in exact.items():
        speech[line] = (min(cue['speech_start_frame'] for cue in receipts),
                        max(cue['speech_end_frame'] for cue in receipts))
    by_path = {row['path']: row for row in rows}
    by_picture = {}
    for entry in picture:
        clip = entry.get('clip', entry)
        if 'source_shot_frames' in entry and clip is not entry:
            clip = dict(clip, source_shot_frames=entry['source_shot_frames'])
        by_picture.setdefault(clip['path'], []).append(clip)
    selected_audio = [clip for clip in dialogue if clip.get('has_audio', True)]
    music_starts = [(round(cue['start_s'] * FPS), cue.get('trigger_line'))
                    for cue in report.get('music_plan', {}).get('cues', ()) if 'start_s' in cue]
    finished = []
    queue = []
    spoken = _spoken_source_spans(selected_audio, by_path)
    protected = spoken.copy()
    for event in _script_events(lines):
        # When the model has reviewed the edited footage it owns all editorial accents.
        # Physical anchors still protect an existing transient from a second hit.
        if event.is_accent and report.get('editorial_sound_spots', {}).get('model_used'):
            continue
        receipt = dict(line=event.line, position=event.position, type=event.type, ordinal=event.ordinal,
                       kind='accent' if event.is_accent else 'foley', script_evidence=event.text, status='skipped')
        finished.append(receipt)
        window = _action_window(event, speech, frames)
        if not window or window[0] >= window[1]:
            receipt['reason'] = '未找到符合剧本次序的已选对白间隙'
            continue
        anchors = _exact_anchors(event, by_path.values(), by_picture, window)
        if not anchors and event.is_accent:
            speech_anchor = _speech_anchor(event, lines, exact, selected_audio, window)
            if speech_anchor:
                anchors = [speech_anchor]
        if not anchors and not event.is_accent:
            anchors = _action_shot_anchor(event, by_picture, by_path, window)
        if not anchors and event.type == 'object_impact':
            retained = _retained_object_impact(event, by_picture, selected_audio, by_path, exact, window, report, spoken)
            if retained:
                measured = retained['original_sound'][0]
                at = measured['record_frame']
                protected.append((at - 1, measured['record_end_frame'] + 1))
                receipt.update(status='source_retained', record_frame=at, evidence=retained,
                               reason='已选物件镜头的同期测得撞击瞬态，保留原声')
                if _isolated_at(selected_audio,at):
                    receipt.update(pre_isolation=True,reason='人声隔离前已测得物件瞬态，不另补拟音')
                continue
        if len(anchors) != 1:
            receipt['reason'] = '未能唯一核实已选镜头的动作帧或实际发声尾音'
            continue
        at, evidence, explicit = anchors[0]
        status, measured = _sound_status(at, explicit, evidence, selected_audio, by_path, frames, accent=event.is_accent)
        receipt.update(record_frame=at, evidence=dict(evidence, original_sound=measured))
        if event.is_accent and _isolated_at(selected_audio,at) and status in ('source_retained','clear'):
            assets=_matching_assets(job,event.type)
            receipt['needs_isolated_check']=True
            existing=next((item for item in measured if item['state']=='transient'),None)
            if existing:
                receipt['isolation_original_effect']=existing
            elif any(item['state']=='confirmed_present' for item in measured):
                receipt['isolation_original_effect']=dict(record_frame=at,record_end_frame=min(window[1],at+10))
            if assets:
                queue.append((at,window[1],assets,receipt))
            else:
                receipt['reason']='隔离后的落点需要对应的本地音效素材'
            continue
        if status == 'source_retained':
            receipt.update(status=status, reason='同期已有瞬态或已核实的对应声音，保留原声')
            if not event.is_accent and _isolated_at(selected_audio,at):
                receipt.update(pre_isolation=True,reason='人声隔离前已有对应动作声，不另补拟音')
            protected.extend((item['record_frame'] - 1, item['record_end_frame'] + 1)
                             if item['state'] == 'transient' else (at - 1, at + 4)
                             for item in measured if item['state'] in {'transient', 'confirmed_present'})
        elif status == 'source_unverified':
            receipt['reason'] = '同期有声且尚未排除重叠，保留原声'
            protected.append((at - 1, at + 4))
        elif not event.is_accent:
            receipt.update(reason='现场动作仅核对原声，不另加拟音',reason_code='design_only')
        elif any(at - 3 <= start <= at + 4 and line in {event.line, evidence.get('cue_line')}
                 for start, line in music_starts):
            receipt['reason'] = '同一落点已由配乐起音承担'
        else:
            assets = _matching_assets(job, event.type)
            if assets:
                queue.append((at, window[1], assets, receipt))
            else:
                receipt['reason'] = '缺少与该事件匹配的已选音效素材'

    tracks = []
    occupied_until = 0
    conflicts = _source_order_conflicts(finished)
    for receipt in finished:
        if receipt.get('reason_code')=='design_only' and (receipt['line'], receipt['position']) in conflicts:
            receipt['reason'] = '已选镜头的事件先后与剧本动作顺序不符'
    queue.sort(key=lambda item: item[0])
    heard=existing_spans(job)+[track_span(row) for row in (mix_tracks or ()) if row.get('role')=='sfx']
    for original in finished:
        if original.get('status')=='source_retained':
            start=original['record_frame']
            heard.append(Span(start,start,original.get('end_frame',start+6),family_of(original),
                              editorial=original['kind']=='accent'))
    reserved=protected_ranges(job,frames)
    for at, stop, assets, receipt in queue:
        next_original = min((max(at, lo) for lo, hi in protected if hi > at), default=stop)
        _,upper=protected_window(reserved,at,frames,family_of(receipt))
        available=min(stop,next_original,upper)-at
        if at < occupied_until or available < 5:
            receipt['reason'] = '同轨音效、同期声或下一句对白占用该落点'
            continue
        for path in assets:
            try:
                track, choice = _action_effect(job, path, at, 16, available=available,
                                               event_type=receipt['type'], occupied=heard)
                on_speech=any(lo<=at<hi for lo,hi in spoken)
                if mix_tracks is not None and not receipt.get('needs_isolated_check'):
                    track.update(metered_effect_window(job,[*dialogue,*mix_tracks,*tracks],at,choice['data'],
                                                       perception=choice['sfx_perception'],on_speech=on_speech,
                                                       total_frames=frames))
                else:
                    track.update(provisional_level(choice))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                receipt['reason'] = '匹配音效无法使用：' + str(exc)
                continue
            if receipt.get('needs_isolated_check'):
                track.update(requires_isolated_a1_check=True,event_type=receipt['type'],attack_frame=at,
                             accent_on_speech=on_speech)
                if 'isolation_original_effect' in receipt:
                    track['isolation_original_effect']=receipt['isolation_original_effect']
            title = ' '.join(path.stem.split())
            track.update(display_name=f"{EVENT_NAMES[receipt['type']]} · {title}",
                         event_type=receipt['type'],attack_frame=at,sfx_editorial=True)
            tracks.append(track)
            heard.append(track_span(track))
            occupied_until = at + track['record_length_frames']
            receipt.update(status='pending_isolated_a1' if receipt.get('needs_isolated_check') else 'added',
                           end_frame=occupied_until, library_source=track['library_source'], display_name=track['display_name'],
                            gain_db=track['gain_db'],sfx_peak_dbfs=track['sfx_peak_dbfs'],
                           asset_timing=track['asset_timing'],sfx_target_dbfs=track['sfx_target_dbfs'],
                           sfx_perception=track['sfx_perception'],
                           library_seconds=[track['library_source_in_s'], track['library_source_out_s']],
                           reason='在已核实落点加入可独立编辑的音效')
            break
    report['sound_events'] = dict(events=finished, added=sum(row['status']=='added' for row in finished),
                                  source_retained=sum(row['status'] == 'source_retained' for row in finished))
    return tracks
