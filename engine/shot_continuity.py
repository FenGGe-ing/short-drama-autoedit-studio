"""Frame-addressed visual evidence from the source video, before editorial effects."""

import base64
from fractions import Fraction
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zlib

import numpy as np

if __package__:
    from .local_evidence import asset_identity, cached_json, file_state, save
else:
    from local_evidence import asset_identity, cached_json, file_state, save


SCHEMA_VERSION = 3
_WIDTH, _HEIGHT = 48, 72
_LUMA_SIZE = 24 * 36
_SIGNATURE_SIZE = _LUMA_SIZE + 2 * 12 * 18
_METRICS = ('composition', 'action', 'luma', 'chroma', 'brightness', 'spread')


def _clock_drift(stream, fps):
    """Compare decoded presentation times to the source frame grid, ignoring a fixed start offset."""
    rate = float(fps)
    largest = max(1 / rate, .04) + .002
    result = None
    origin = None
    for line in stream:
        if not line.startswith(b'frameclock '):
            continue
        try:
            _, index, pts, base = line.split()
            index = int(index)
            numerator, denominator = base.split(b'/')
            seconds = int(pts) * int(numerator) / int(denominator)
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if index == 0:
            origin = seconds
        if origin is None:
            continue
        error = abs(seconds - origin - index / rate)
        if error > largest:
            largest = error
            result = dict(index=index, offset_ms=round(error * 1000))
    return result


def _decode_signatures(ffmpeg, source, frame_count, fps, *, clock=True):
    raw_frame_size = 3 * _WIDTH * _HEIGHT
    signatures = np.empty((frame_count, _SIGNATURE_SIZE), dtype=np.uint8)
    command = [str(ffmpeg), '-hide_banner', '-v', 'error', '-nostdin', '-xerror',
               '-threads', '2', '-i', str(source), '-map', '0:V:0', '-an', '-sn', '-dn',
               '-filter_threads', '1', '-vf', f'scale={_WIDTH}:{_HEIGHT}:flags=area',
               '-fps_mode', 'passthrough', '-pix_fmt', 'yuv444p', '-c:v', 'rawvideo',
               '-threads:v', '1', '-f', 'rawvideo']
    if clock:
        # Capture the input PTS in the decode already needed for shot evidence.
        # The rawvideo output timestamp would have been rounded to a nominal rate.
        command.extend(['-stats_enc_pre', 'pipe:2', '-stats_enc_pre_fmt', 'frameclock {n} {ptsi} {tbi}'])
    command.append('pipe:1')
    decoded = 0
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with tempfile.TemporaryFile() as error_output:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=error_output,
                              creationflags=flags) as process:
            try:
                while raw := process.stdout.read(raw_frame_size * 64):
                    count, trailing = divmod(len(raw), raw_frame_size)
                    if trailing or decoded + count > frame_count:
                        raise ValueError(f'画面解码帧数与原片不一致：{source.name}')
                    planes = np.frombuffer(raw, dtype=np.uint8).reshape(count, 3, _HEIGHT, _WIDTH)
                    block = signatures[decoded:decoded + count]
                    # A small luma grid retains local movement. The coarser chroma grid retains
                    # color changes at cuts even when both shots have similar brightness.
                    luma = planes[:, 0].reshape(count, 36, 2, 24, 2).mean(axis=(2, 4))
                    chroma = planes[:, 1:].reshape(count, 2, 18, 4, 12, 4).mean(axis=(3, 5))
                    block[:, :_LUMA_SIZE] = np.rint(luma).reshape(count, _LUMA_SIZE)
                    block[:, _LUMA_SIZE:] = np.rint(chroma).reshape(count, _SIGNATURE_SIZE - _LUMA_SIZE)
                    decoded += count
                status = process.wait()
                error_output.seek(0)
                if status:
                    detail = next((line for line in error_output if not line.startswith(b'frameclock ')), b'')
                    detail = detail[:4000].decode('utf-8', errors='replace').strip()
                    if clock and 'stats_enc_pre' in detail:
                        return _decode_signatures(ffmpeg, source, frame_count, fps, clock=False)
                    raise ValueError(f'无法逐帧读取画面 {source.name}：{detail}')
                drift = _clock_drift(error_output, fps)
            finally:
                if process.poll() is None:
                    process.kill()
    if decoded != frame_count:
        raise ValueError(f'画面解码帧数与原片不一致：{source.name}（{decoded}/{frame_count}）')
    return signatures, drift


def _distances(left, right):
    """Compare paired frame grids, separating overall framing from local motion."""
    count = len(left)
    delta = right.astype(np.float32) - left
    y = delta[:, :_LUMA_SIZE].reshape(count, 36, 24)
    brightness = y.mean(axis=(1, 2))
    centered = y - .7 * brightness[:, None, None]
    coarse = centered.reshape(count, 9, 4, 6, 4).mean(axis=(2, 4))
    patches = np.abs(centered).reshape(count, 6, 6, 4, 6).mean(axis=(2, 4)).reshape(count, 24)
    strongest = np.partition(patches, -4, axis=1)[:, -4:].mean(axis=1)
    chroma = np.abs(delta[:, _LUMA_SIZE:]).mean(axis=1)
    composition = .9 * np.abs(coarse).mean(axis=(1, 2)) + .65 * chroma + .23 * np.abs(brightness)
    return dict(composition=composition / 255, action=strongest / 255,
                luma=np.abs(y).mean(axis=(1, 2)) / 255, chroma=chroma / 255,
                brightness=np.abs(brightness) / 255, spread=(patches >= 16.5).mean(axis=1))


def _pair(left, right):
    return {name: float(values[0]) for name, values in _distances(left[None], right[None]).items()}


def _transitions(signatures):
    result = {name: np.zeros(len(signatures), dtype=np.float32) for name in _METRICS}
    for start in range(1, len(signatures), 192):
        end = min(start + 192, len(signatures))
        measured = _distances(signatures[start - 1:end - 1], signatures[start:end])
        for name, values in measured.items():
            result[name][start:end] = values
    return result


def _upper_motion(values):
    return float(np.quantile(values, .75)) if len(values) else 0.0


def _runs(frames):
    if len(frames):
        ends = np.flatnonzero(np.diff(frames) != 1) + 1
        for group in np.split(frames, ends):
            yield int(group[0]), int(group[-1]) + 1


def _anomaly(kind, start, end, confidence, **measurements):
    return dict(kind=kind, in_frame=int(start), out_frame=int(end), confidence=round(float(confidence), 3),
                **{key: round(float(value), 5) for key, value in measurements.items()})


def _flash_frames(signatures, composition, action, brightness, spread, fps):
    # A short excursion must have both a sharp entrance/exit and a matching return.
    # Brightness-only pulses are retained as weaker evidence because lighting can be intentional.
    strong = (composition >= .06) & ((action >= .10) | (spread >= .25))
    light = brightness >= .14
    mostly_light = light & (action <= .39 * brightness + .035)
    candidates = strong | light
    limit = max(1, min(8, round(fps * .16)))
    flash = []
    last_return = -1
    for start in np.flatnonzero(candidates):
        if start <= last_return:
            continue
        for end in range(start + 1, min(len(signatures), start + limit + 1)):
            if not candidates[end]:
                continue
            returning = _pair(signatures[start - 1], signatures[end])
            smaller = min(action[start], action[end])
            if returning['composition'] > .038 or returning['action'] > max(.031, .4 * smaller):
                continue
            if mostly_light[start] and mostly_light[end] and returning['brightness'] < .033:
                kind, confidence = 'illumination_flash', .65
            elif strong[start] and strong[end] and min(spread[start], spread[end]) >= .2:
                kind, confidence = 'flash_frame', .92
            else:
                continue
            flash.append(_anomaly(kind, start, end, confidence, return_distance=returning['action']))
            last_return = end
            break
    return flash


def _repeated_frames(changes, action, fps, scene_breaks):
    duplicate = (changes['luma'] <= .0025) & (changes['chroma'] <= .004) & (action <= .007)
    duplicate[0] = False
    intervals = list(_runs(np.flatnonzero(duplicate)))
    periodic = set()
    # Regular single-frame cadence is common in sources converted to a higher frame rate.
    for index in range(len(intervals) - 3):
        sample = intervals[index:index + 4]
        step = sample[1][0] - sample[0][0]
        if 2 <= step <= max(6, round(fps / 4)) and all(
                end - start == 1 and start == sample[0][0] + offset * step
                for offset, (start, end) in enumerate(sample)):
            periodic.update(start for start, _ in sample)

    repeated = []
    max_hold = max(2, round(fps * .18))
    for start, end in intervals:
        if start in periodic or start < 3 or end + 2 > len(action) or end - start > max_hold:
            continue
        before = _upper_motion(action[max(1, start - 5):start])
        after = _upper_motion(action[end + 1:end + 5])
        if min(before, after) < .013 or action[end] < .019:
            continue
        expected = max(before, after, .018)
        catchup = action[end] / expected
        near_scene_break = any(frame in scene_breaks for frame in range(start - 1, end + 2))
        # A new shot cannot establish that an action advanced unusually far after a hold.
        confidence = .58 if near_scene_break else (.88 if catchup >= 1.45 else .70)
        item = _anomaly('repeated_frames', start, end, confidence,
                        catchup_action=action[end], typical_action=expected)
        item['near_scene_break'] = near_scene_break
        repeated.append(item)
    return repeated, len(periodic)


def _matched_rewind(left, right, minimum_lag=3):
    """Find several advancing frames that match an earlier phase of the left clip."""
    window = min(3, len(right))
    if window < 2 or len(left) < minimum_lag + window:
        return None
    right = right[:window]
    previous = None
    for lag in range(minimum_lag, len(left) - window + 1):
        prior = left[-lag - window:-lag]
        changes = _distances(prior, right)
        action = float(changes['action'].mean())
        if action <= .021 and changes['composition'].max() <= .019:
            motion = _distances(prior[:-1], prior[1:])['action'].mean()
            if motion >= .009 and (previous is None or action < previous[1]):
                previous = (lag + window - 1, action)
    return previous


def _source_breaks(signatures, changes, fps, flash):
    composition, action, brightness, spread, chroma = (
        changes[key] for key in ('composition', 'action', 'brightness', 'spread', 'chroma'))
    radius = max(4, min(16, round(fps * .26)))
    muted = {frame for item in flash for frame in range(item['in_frame'], item['out_frame'] + 1)}
    cut_frames = []
    anomalies = []
    for frame in np.flatnonzero((composition >= .058) | (action >= .082)):
        if frame in muted:
            continue
        before = action[max(1, frame - radius):max(1, frame - 1)]
        after = action[frame + 2:frame + radius + 1]
        typical = max(.014, _upper_motion(before), _upper_motion(after))
        strong_composition = composition[frame] >= .10 and (spread[frame] >= .33 or chroma[frame] >= .085)
        sudden_composition = (composition[frame] >= .066 and spread[frame] >= .42
                              and action[frame] >= max(.11, 3 * typical))
        if (strong_composition or sudden_composition) and action[frame] >= 1.55 * typical:
            confidence = .96 if strong_composition else .82
            cut_frames.append(dict(frame=int(frame), confidence=confidence,
                                   composition_distance=round(float(composition[frame]), 5)))
        elif (len(before) >= 2 and len(after) >= 2 and brightness[frame] < .075
              and action[frame] >= max(.085, 2.7 * typical) and spread[frame] >= .12):
            match = _matched_rewind(signatures[max(0, frame - radius - 3):frame], signatures[frame:frame + 3])
            kind = 'picture_backtrack' if match else 'motion_jump'
            ratio = float(action[frame]) / typical
            confidence = .88 if match else .60 + min(.14, max(0, ratio - 2.7) * .035)
            anomalies.append(_anomaly(kind, frame, frame + 1, confidence,
                                      action_distance=action[frame], typical_action=typical))
    hard_cuts = {item['frame'] for item in cut_frames}
    return cut_frames, [item for item in anomalies
                        if item['in_frame'] - 1 not in hard_cuts and item['out_frame'] not in hard_cuts]


def _stable_spans(frame_count, fps, cuts, anomalies):
    limits = {0, frame_count, *(cut['frame'] for cut in cuts)}
    excluded = set()
    for item in anomalies:
        if item['confidence'] < .82:
            continue
        start, end = item['in_frame'], item['out_frame']
        limits.add(start)
        if item['kind'] in {'flash_frame', 'repeated_frames'}:
            limits.add(end)
            excluded.update(range(start, end))
    boundaries = sorted(limits)
    spans = []
    for start, end in zip(boundaries, boundaries[1:]):
        if start in excluded:
            # Adjacent excluded intervals can overlap and contain another split point.
            continue
        guard = min(max(1, round(fps * .07)), (end - start - 1) // 3)
        spans.append(dict(in_frame=start, out_frame=end,
                          stable_in_frame=start + (guard if start else 0),
                          stable_out_frame=end - (guard if end < frame_count else 0)))
    return spans


@lru_cache(maxsize=12)
def _unpack(encoded, frame_count):
    data = zlib.decompress(base64.b64decode(encoded, validate=True))
    return np.frombuffer(data, dtype=np.uint8).reshape(frame_count, _SIGNATURE_SIZE)


def _valid_clock(evidence, count):
    if 'clock_drift' not in evidence:
        return True
    drift = evidence['clock_drift']
    return (isinstance(drift, dict) and type(drift.get('index')) is int
            and 0 <= drift['index'] < count and type(drift.get('offset_ms')) is int
            and drift['offset_ms'] > 0)


def _valid_ranges(evidence, count, fps):
    """Reject broken cache rows before later editing stages index them."""
    cuts, anomalies, spans = (evidence.get(key) for key in ('cuts', 'anomalies', 'spans'))
    if not all(isinstance(items, list) for items in (cuts, anomalies, spans)):
        return False

    def measured(item):
        return (isinstance(item, dict) and type(item.get('confidence')) in (int, float)
                and 0 <= item['confidence'] <= 1)

    previous = 0
    for cut in cuts:
        if (not measured(cut) or type(cut.get('frame')) is not int
                or not previous < cut['frame'] < count):
            return False
        previous = cut['frame']
    for item in anomalies:
        if (not measured(item) or item.get('kind') not in (
                'flash_frame', 'illumination_flash', 'repeated_frames', 'motion_jump', 'picture_backtrack')
                or type(item.get('in_frame')) is not int or type(item.get('out_frame')) is not int
                or not 0 <= item['in_frame'] < item['out_frame'] <= count):
            return False
    if any(not isinstance(span, dict) or any(type(v) is not int for v in span.values()) for span in spans):
        return False
    return spans == _stable_spans(count, fps, cuts, anomalies)


def scan_source(ffmpeg, row):
    """Scan a probed CFR source. All intervals are half-open in decoded source frames."""
    path = Path(row['path'])
    fps = Fraction(row['fps'])
    frame_count = int(row['n'])
    if fps <= 0 or frame_count <= 0:
        raise ValueError(f'缺少有效的原片帧率或帧数：{path.name}')
    source_state = file_state(path)
    if row.get('source_state') is not None and tuple(row['source_state']) != source_state:
        raise ValueError(f'逐帧读取前素材发生更改：{path.name}')
    cache_path = Path(row['cache']) / f'shot_continuity_v{SCHEMA_VERSION}.json' if row.get('cache') else None
    ffmpeg_path = shutil.which(str(ffmpeg)) or ffmpeg
    identity = [*source_state, str(fps), frame_count, asset_identity(ffmpeg_path)] if cache_path else None
    source_key = row.get('hash') or repr((str(path.resolve()), source_state))
    evidence = cached_json(cache_path)
    if (isinstance(evidence, dict) and evidence.get('schema_version') == SCHEMA_VERSION
            and type(evidence.get('frame_count')) is int and evidence['frame_count'] == frame_count
            and evidence.get('source_fps') == str(fps)
            and evidence.get('_source_key') == source_key and evidence.get('_cache_identity') == identity
            and _valid_clock(evidence, frame_count) and _valid_ranges(evidence, frame_count, fps)):
        try:
            _unpack(evidence['_signature'], frame_count)
        except (KeyError, TypeError, ValueError, zlib.error):
            pass
        else:
            if file_state(path) != source_state:
                raise ValueError(f'读取逐帧证据时素材发生更改：{path.name}')
            return evidence

    signatures, drift = _decode_signatures(ffmpeg_path, path, frame_count, fps)
    changes = _transitions(signatures)
    action = np.maximum(changes['action'], .9 * changes['composition'])
    flash = _flash_frames(signatures, changes['composition'], action, changes['brightness'], changes['spread'], fps)
    cuts, jumps = _source_breaks(signatures, changes, fps, flash)
    scene_breaks = {cut['frame'] for cut in cuts}
    scene_breaks.update(frame for item in flash for frame in (item['in_frame'], item['out_frame']))
    repeats, regular = _repeated_frames(changes, action, fps, scene_breaks)
    anomalies = sorted(flash + jumps + repeats, key=lambda item: (item['in_frame'], item['kind']))
    evidence = dict(schema_version=SCHEMA_VERSION, frame_count=frame_count, source_fps=str(fps),
                    cuts=cuts, anomalies=anomalies, spans=_stable_spans(frame_count, fps, cuts, anomalies),
                    regular_cadence_frames=regular, _source_key=source_key, _cache_identity=identity,
                    _signature=base64.b64encode(zlib.compress(signatures, level=3)).decode('ascii'))
    if drift:
        evidence['clock_drift'] = drift
    if file_state(path) != source_state:
        raise ValueError(f'逐帧读取期间素材发生更改：{path.name}')
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save(cache_path, evidence)
    return evidence


def _motion_context(signatures, fps):
    if len(signatures) < 2:
        return 0.0
    measured = _distances(signatures[:-1], signatures[1:])
    return _upper_motion(np.maximum(measured['action'], .9 * measured['composition'])) * (fps / 30)


def join_evidence(left_scan, left_out_frame, right_scan, right_in_frame):
    """Compare the last included frame on the left with the first frame on the right."""
    if not left_scan or not right_scan:
        return None
    if (not 0 < left_out_frame <= left_scan['frame_count']
            or not 0 <= right_in_frame < right_scan['frame_count']):
        return None
    left = _unpack(left_scan['_signature'], left_scan['frame_count'])
    right = _unpack(right_scan['_signature'], right_scan['frame_count'])
    fps_left = float(Fraction(left_scan['source_fps']))
    fps_right = float(Fraction(right_scan['source_fps']))
    left_window = left[max(0, left_out_frame - max(4, round(fps_left * .27))):left_out_frame]
    right_window = right[right_in_frame:right_in_frame + max(4, round(fps_right * .27))]
    source_gap = right_in_frame - left_out_frame if left_scan['_source_key'] == right_scan['_source_key'] else None
    # Repeated edge checks use only these two small windows. Key on their
    # actual bytes, never a mutable row or a path, and avoid pinning full scans.
    if max(len(left_window), len(right_window)) <= 32:
        return _cached_join(left_window.tobytes(), right_window.tobytes(), fps_left, fps_right, source_gap).copy()
    return _compare_windows(left_window, right_window, fps_left, fps_right, source_gap)


@lru_cache(maxsize=128)
def _cached_join(left, right, fps_left, fps_right, source_gap):
    return _compare_windows(np.frombuffer(left, dtype=np.uint8).reshape(-1, _SIGNATURE_SIZE),
                            np.frombuffer(right, dtype=np.uint8).reshape(-1, _SIGNATURE_SIZE),
                            fps_left, fps_right, source_gap)


def _compare_windows(left_window, right_window, fps_left, fps_right, source_gap):
    distance = _pair(left_window[-1], right_window[0])
    before = _motion_context(left_window, fps_left)
    after = _motion_context(right_window, fps_right)
    action = max(distance['action'], .9 * distance['composition'])
    typical = max(before, after, .01)
    composition = distance['composition']
    # A gesture can move much of the foreground while leaving the camera and the
    # background in place. Keep this separate from a broad change of angle.
    same_framing = (composition <= .072 and distance['spread'] <= .54) or (
        composition <= .09 and distance['spread'] <= .40
        and distance['chroma'] <= .035 and distance['brightness'] <= .065)
    rewind = None
    if source_gap == 0:
        kind, confidence = 'source_contiguous', 1.0
    elif source_gap is not None and source_gap < -1:
        kind, confidence = 'picture_backtrack', .97 if max(before, after, action) >= .025 else .63
    elif source_gap == -1 or (action <= .008 and min(before, after) >= .025):
        kind, confidence = 'repeat_at_join', .79 if min(before, after) >= .025 else .62
    elif composition >= .101 or (composition >= .074 and distance['spread'] >= .65):
        kind, confidence = 'natural_cut', .90
    elif same_framing and action >= max(.048, 2 * typical):
        if abs(fps_left - fps_right) <= .1 and len(left_window) >= 6:
            rewind = _matched_rewind(left_window, right_window)
        kind = 'picture_backtrack' if rewind else 'same_composition_jump'
        confidence = .88 if rewind else min(.92, .70 + .035 * (action / typical - 2))
        if min(len(left_window), len(right_window)) < 3:
            confidence = min(confidence, .68)
    elif same_framing and action <= max(.045, 1.5 * typical):
        kind, confidence = 'compatible', .80
    else:
        kind, confidence = 'uncertain', .50
    return dict(kind=kind, confidence=round(confidence, 3), same_framing=same_framing,
                composition_distance=round(composition, 5), action_distance=round(action, 5),
                motion_before=round(before, 5), motion_after=round(after, 5),
                action_ratio=round(action / typical, 3), source_gap_frames=source_gap,
                rewind_match_lag_frames=rewind[0] if rewind else None)
