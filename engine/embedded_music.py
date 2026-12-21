"""Flag selected source audio for Resolve Voice Isolation from local PCM evidence."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import wave

import numpy as np

from local_evidence import file_state


SAMPLE_RATE = 16_000
FRAME = 3072
HOP = 1024
FFT = 4096
WINDOW = np.hanning(FRAME).astype(np.float32)
WINDOW_FRAMES = 6
WINDOW_STEP = 3
WINDOW_SAMPLES = FRAME + (WINDOW_FRAMES - 1) * HOP
BIN_HZ = SAMPLE_RATE / FFT
MIN_BIN = math.ceil(65 / BIN_HZ)
MAX_BIN = math.floor(1600 / BIN_HZ)
BAND_END = math.floor(3500 / BIN_HZ)
SPEECH_MARGIN_S = .075
MIN_SEPARATION_S = .12
MAX_UNSUPPORTED_S = .95
MAX_MASKED_S = 4.


@dataclass(frozen=True)
class PitchWindow:
    start: float
    end: float
    pitches: frozenset
    outside_speech: bool

    def receipt(self):
        return dict(source_seconds=[round(self.start, 4), round(self.end, 4)],
                    pitch_classes=sorted(self.pitches), outside_timed_speech=self.outside_speech)


def _seconds(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _speech_spans(units, start, stop):
    timed = []
    for unit in units:
        if not isinstance(unit, (tuple, list)) or len(unit) != 3:
            continue
        left, right = map(_seconds, unit[1:])
        if left is not None and right is not None and left < stop and right > start and left < right:
            timed.append((max(start, left), min(stop, right)))
    spans = []
    for left, right in sorted(timed):
        if spans and left <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], right))
        else:
            spans.append((left, right))
    return spans


def _listening_observation(row, start, stop):
    # The observation must identify the bytes and cover the conformed interval.
    # A filename, guessed music label, or an untimed flag cannot bind that clip.
    observed = row.get('embedded_music')
    if (not isinstance(observed, dict) or observed.get('status') != 'present'
            or observed.get('method') != 'local_listening' or not row.get('hash')
            or observed.get('source_sha256') != row['hash']):
        return None
    reason, seconds = observed.get('reason'), observed.get('source_seconds')
    if not isinstance(reason, str) or not reason.strip() or not isinstance(seconds, (tuple, list)) or len(seconds) != 2:
        return None
    left, right = map(_seconds, seconds)
    if left is None or right is None or not 0 <= left <= start < stop <= right:
        return None
    return dict(method='local_listening', reason=reason.strip(), source_sha256=row['hash'],
                observed_source_seconds=[left, right])


def _frame_pitches(frames):
    power = np.abs(np.fft.rfft(frames * WINDOW, n=FFT, axis=1)) ** 2
    band_power = power[:, MIN_BIN:BAND_END].sum(axis=1)
    levels = np.mean(frames ** 2, axis=1)
    for spectrum, band, level in zip(power, band_power, levels):
        pitches = {}
        if level < .001 ** 2 or band <= 0:
            yield pitches
            continue
        mid = spectrum[MIN_BIN:MAX_BIN + 1]
        bins = np.flatnonzero((mid > spectrum[MIN_BIN - 1:MAX_BIN])
                              & (mid >= spectrum[MIN_BIN + 1:MAX_BIN + 2])
                              & (mid >= band * .013)) + MIN_BIN
        for index in bins:
            shoulder = np.concatenate((spectrum[index - 12:index - 3], spectrum[index + 4:index + 13]))
            if spectrum[index] < 13 * np.median(shoulder):
                continue
            left, center, right = np.log(np.maximum(spectrum[index - 1:index + 2], 1e-30))
            shift = .5 * (left - right) / (left - 2 * center + right)
            hz = (index + shift) * BIN_HZ
            pitch = 69 + 12 * math.log2(hz / 440)
            note = round(pitch)
            if abs(note - pitch) > .36:
                continue
            strength = spectrum[index]
            if note not in pitches or strength > pitches[note][1]:
                pitches[note] = (hz, strength)
        yield pitches


def _harmonic(hz, root):
    order = round(hz / root)
    return order if 1 <= order <= 16 and abs(hz - order * root) <= max(1.4, .0055 * hz) else 0


def _independent_pitches(frames):
    supports = defaultdict(list)
    for frame in frames:
        for note, (hz, _) in frame.items():
            supports[note].append(hz)
    stable = sorted((float(np.median(values)), note) for note, values in supports.items()
                    if len(values) >= WINDOW_FRAMES - 1)
    # Reject a common missing fundamental (such as a high-passed vowel). A
    # fourth or higher lowest harmonic can also be a real chord, so verify
    # multiple partials close to the proposed lowest harmonic before rejecting.
    if len(stable) >= 3:
        lowest = stable[0][0]
        for order in (2, 3):
            root = lowest / order
            harmonics = [_harmonic(hz, root) for hz, _ in stable]
            if all(harmonics) and len(set(harmonics) & {2, 3, 4}) >= 2:
                return frozenset({stable[0][1] % 12})
    independent = []
    for hz, note in stable:
        if not any(_harmonic(hz, root) for root, _ in independent):
            independent.append((hz, note))
    return frozenset(note % 12 for _, note in independent)


def _pitch_windows(wav, start, stop, speech):
    first, last = math.ceil(start * SAMPLE_RATE), math.floor(stop * SAMPLE_RATE)
    found = []
    quiet_windows = 0
    speech_index = 0
    with wave.open(str(wav), 'rb') as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError('源声缓存需要 16 kHz 单声道 PCM')
        # Allow one 25 fps frame of trailing packet rounding, while analyzing
        # only samples that are both decoded and within the selected source cut.
        if first >= stream.getnframes() or last > stream.getnframes() + SAMPLE_RATE // 25:
            raise ValueError('选用区间超出已解码的源声')
        last = min(last, stream.getnframes())
        count = 1 + (last - first - WINDOW_SAMPLES) // (WINDOW_STEP * HOP)
        for block in range(0, count, 48):
            window_count = min(48, count - block)
            left = first + block * WINDOW_STEP * HOP
            length = (window_count - 1) * WINDOW_STEP * HOP + WINDOW_SAMPLES
            stream.setpos(left)
            samples = np.frombuffer(stream.readframes(length), dtype='<i2').astype(np.float32) / 32768
            if len(samples) != length:
                raise ValueError('源声缓存缺少所需样本')
            frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP]
            pitches = list(_frame_pitches(frames))
            for offset in range(0, window_count * WINDOW_STEP, WINDOW_STEP):
                a = (left + offset * HOP) / SAMPLE_RATE
                b = a + WINDOW_SAMPLES / SAMPLE_RATE
                while speech_index < len(speech) and speech[speech_index][1] + SPEECH_MARGIN_S <= a:
                    speech_index += 1
                quiet = speech_index == len(speech) or speech[speech_index][0] - SPEECH_MARGIN_S >= b
                quiet_windows += quiet
                notes = _independent_pitches(pitches[offset:offset + WINDOW_FRAMES])
                if len(notes) >= 2:
                    found.append(PitchWindow(a, b, notes, quiet))
    return found, max(0, count), quiet_windows


def _unmasked_gap(start, stop, speech):
    seconds = 0.
    cursor = start
    for left, right in speech:
        left -= SPEECH_MARGIN_S
        right += SPEECH_MARGIN_S
        if right <= cursor:
            continue
        if left >= stop:
            break
        seconds += max(0., left - cursor)
        cursor = min(stop, right)
    return seconds + stop - cursor


def _changed_pair(windows, speech):
    # A ringing impact can sustain several peaks. Two separated impacts can
    # change pitch, so also require support through the intervening non-speech.
    by_pitches = {}
    previous_end = None
    for window in windows:
        if previous_end is not None:
            gap = window.start - previous_end
            if (gap > MAX_MASKED_S or gap > MAX_UNSUPPORTED_S
                    and _unmasked_gap(previous_end, window.start, speech) > MAX_UNSUPPORTED_S):
                by_pitches.clear()
        previous_end = window.end
        if not window.outside_speech:
            continue
        for other in by_pitches.values():
            if (window.start - other.end >= MIN_SEPARATION_S and window.pitches - other.pitches
                    and other.pitches - window.pitches):
                return other, window
        by_pitches.setdefault(window.pitches, window)
    return ()


def _inspect(row, path, start, stop, planned_speech):
    speech = _speech_spans(row.get('units') or (), start, stop)
    # ASR alone may transcribe a sung lyric or distant voice on an action shot.
    # New plans also bind a foreground dialogue cue to this record interval.
    has_speech = planned_speech is not False and sum(right - left for left, right in speech) >= .09
    source_state = row.get('source_state')
    if source_state and file_state(path) != tuple(source_state):
        raise ValueError('源素材在缓存解码后发生变化')
    verified = _listening_observation(row, start, stop)
    if verified:
        return dict(status='detected' if has_speech else 'detected_no_speech',
                    contains_timed_speech=has_speech, **verified)
    if not row.get('wav'):
        raise ValueError('缺少源声缓存')
    windows, window_count, quiet_count = _pitch_windows(row['wav'], start, stop, speech)
    if source_state and file_state(path) != tuple(source_state):
        raise ValueError('源素材在配乐分析时发生变化')
    pair = _changed_pair(windows, speech)
    if pair:
        status = 'detected' if has_speech else 'detected_no_speech'
        reason = '相邻非对白区间的独立音高持续存在，并出现音高更替'
    elif windows or window_count < 2 or quiet_count < 2:
        status = 'uncertain'
        reason = '未找到足够的非对白配乐证据'
    else:
        status = 'no_evidence'
        reason = '非对白区间未见持续的多音高配乐信号'
    return dict(status=status, method='acoustic', reason=reason, contains_timed_speech=has_speech,
                windows_checked=window_count, windows_outside_timed_speech=quiet_count,
                pitched_windows=len(windows), support=[item.receipt() for item in (pair or windows[:4])])


def annotate(job, work, dialogue, rows, report):
    """Return new plan rows. Only detected music with timed speech requests isolation."""
    by_source = {Path(row['path']).resolve(): row for row in rows if row.get('path')}
    result, receipts = [], []
    for index, clip in enumerate(dialogue):
        spec = dict(clip)
        spec.pop('voice_isolation', None)
        result.append(spec)
        if not spec.get('has_audio', True):
            continue
        start, stop = (_seconds(spec.get(name)) for name in ('source_in_s', 'source_out_s'))
        location = dict(index=index, path=spec['path'], source_seconds=[start, stop],
                        record_start_s=spec['record_start_s'], record_length_frames=spec['record_length_frames'])
        try:
            path = Path(spec['path']).resolve()
            if start is None or stop is None or not 0 <= start < stop:
                raise ValueError('选用原声区间无效')
            if path not in by_source:
                raise ValueError('未找到同路径的源声记录')
            planned_speech = spec.get('dialogue_normalization', {}).get('contains_timed_speech')
            receipt = _inspect(by_source[path], path, start, stop, planned_speech)
        except (OSError, EOFError, ValueError, wave.Error) as error:
            receipt = dict(status='unavailable', reason=str(error))
        if receipt['status'] == 'detected':
            spec['voice_isolation'] = dict(enabled=True, amount=100)
        receipts.append(dict(**location, **receipt))
    counts = Counter(entry['status'] for entry in receipts)
    report['embedded_music'] = dict(
        schema_version=1, selected_audio_count=len(receipts), isolation_requested=counts['detected'],
        detected_no_speech=counts['detected_no_speech'], uncertain=counts['uncertain'],
        no_evidence=counts['no_evidence'], unavailable=counts['unavailable'], segments=receipts)
    return result


def retained_coverage(dialogue, receipts, fps=25):
    """Count a retained source only when the evidence covers its full edit."""
    coverage = []
    for receipt in receipts:
        if receipt.get('status') != 'detected_no_speech':
            continue
        clip = dialogue[receipt['index']]
        if clip.get('voice_isolation', {}).get('enabled') or not clip.get('has_audio', True):
            continue
        if receipt.get('method') != 'local_listening':
            # Sparse pitch witnesses establish presence, not continuous coverage.
            continue
        start = round(clip['record_start_s'] * fps)
        coverage.append(dict(start_frame=start, end_frame=start + clip['record_length_frames'],
                             evidence=dict(method=receipt['method'], path=clip['path'],
                                           source_sha256=receipt['source_sha256'],
                                           source_seconds=receipt['source_seconds'])))
    return coverage
