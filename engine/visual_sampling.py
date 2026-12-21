"""Choose the first contact sheet on the source frame grid. No extra video scan."""
from fractions import Fraction
import zlib

import numpy as np

if __package__:
    from .picture_join import hard_cuts
    from .shot_continuity import _distances, _unpack
else:
    from picture_join import hard_cuts
    from shot_continuity import _distances, _unpack


LIMITS = {'balanced': (8, 12), 'thorough': (12, 16), 'ultra': (16, 24)}


def _motion(row, allowed, shot, fps):
    """Local change over ~1/8 s catches brief gestures. Never compare across a cut."""
    scan = row.get('picture_evidence') or {}
    n = row['n']
    values = np.zeros(n, dtype=np.float32)
    if not scan.get('_signature'):
        return values
    if (scan.get('frame_count', n) != n or Fraction(scan.get('source_fps', row['fps'])) != row['fps']
            or row.get('hash') and scan.get('_source_key', row['hash']) != row['hash']):
        raise ValueError('逐帧参考与原片不一致')
    try:
        grid = _unpack(scan['_signature'], n)
    except (TypeError, ValueError, zlib.error) as error:
        raise ValueError('逐帧参考已损坏') from error
    lag = max(1, round(.125 * fps))
    for start in range(lag, n, 192):
        stop = min(n, start + 192)
        changes = _distances(grid[start-lag:stop-lag], grid[start:stop])
        values[start:stop] = changes['action']
    values[lag:][(shot[lag:] != shot[:-lag]) | ~allowed[:-lag]] = 0
    values[~allowed] = 0
    # A blink or a small prop can return to exactly the old pose. Rank the
    # transient itself above its equally strong transition back to rest.
    values[:-lag] += np.minimum(values[:-lag], values[lag:])
    return values


def _dialogue_windows(groups, n, fps):
    if not groups:
        return 0, n - 1, [], []
    onset = min(n - 1, max(0, round(groups[0]['a'] * fps)))
    release = min(n - 1, max(onset, round(groups[-1]['b'] * fps)))
    first = max(0, onset - round(1.55 * fps))
    last = min(n - 1, release + round(1.65 * fps))
    return (first, last,
            [first, onset, min(last, onset + round(.16 * fps))],
            [max(first, release - round(.16 * fps)), release, last])


def samples(row, groups, mode, *, external=False):
    """Cover speech handles, different angles, silent reveals and in-shot changes."""
    if mode == 'ultra' and not external:
        mode = 'thorough'
    base, limit = LIMITS[mode]
    n, fps = row['n'], float(row['fps'])
    if n <= 0 or fps <= 0:
        return []
    scan = row.get('picture_evidence') or {}
    if row.get('frame_clock_drift') or scan.get('clock_drift'):
        return []
    groups = sorted(groups or (), key=lambda g: g['a'])
    first, last, head, tail = _dialogue_windows(groups, n, fps)
    # No duplicated padding on short sources. Don't pull in unrelated takes to
    # meet a quota if the selected excerpt is shorter than the normal minimum.
    indices = np.arange(n)
    allowed = (indices >= first) & (indices <= last)
    for item in scan.get('anomalies', ()):
        if item['confidence'] >= .8:
            allowed[item['in_frame']:item['out_frame']] = False
    valid = np.flatnonzero(allowed)
    if not len(valid):
        return []
    cuts = [f for f in hard_cuts(row) if first < f <= last]
    shot = np.searchsorted(cuts, indices, side='right')
    motion = _motion(row, allowed, shot, fps)
    # A burst occupies a single slot in the budget, even with many moving pixels.
    peaks = np.flatnonzero(motion >= .045)
    bursts = int(bool(len(peaks))) + int(np.count_nonzero(np.diff(peaks) > .4 * fps))
    turns = {g.get('line') for g in groups if g.get('line')}
    complexity = len(cuts) + bursts
    if mode == 'ultra':
        complexity += min(4, max(0, len(turns) - 1))
    target = min(len(valid), limit, base + complexity)

    # Keep both sides of the onset and release. If they overlap, the same
    # source frame is shown once and its slot goes back to the common pool.
    selected = {f for f in [first, last, *head, *tail] if allowed[f]}
    landmarks = np.zeros(n, dtype=np.float32)
    boundaries = [first, *cuts, last + 1]
    for a, b in zip(boundaries, boundaries[1:]):
        inset = min(round(.20 * fps), (b - a - 1) // 3)
        # Give the action a few frames to settle on either side of a cut.
        if a > first:
            landmarks[a + inset] = .8
        if b <= last:
            silent_insert = groups and not any(g['a'] * fps < b and g['b'] * fps > a for g in groups)
            landmarks[b - 1 - inset] = 2.2 if silent_insert else .8
    for left, right in zip(groups, groups[1:]):
        if right['a'] - left['b'] >= .4:
            middle = round((right['a'] + left['b']) * .5 * fps)
            if first <= middle <= last:
                landmarks[middle] = max(.6, landmarks[middle])
    # Prefer one clear view of each angle, then movement, reaction gaps and
    # the least-covered time spans. Suppress near-neighbours within an angle.
    distance = np.full(n, n)
    seen = np.zeros(len(boundaries) - 1, dtype=bool)
    focus = landmarks + 2 * motion / (.08 + motion)

    def cover(f):
        seen[shot[f]] = True
        np.minimum(distance, np.abs(indices - f), out=distance)

    for f in selected:
        cover(f)
    while len(selected) < target:
        spacing = np.minimum(1., distance / max(1, .45 * fps))
        spread = distance / max(1, distance[valid].max())
        score = (~seen[shot]) * 5. + spacing * (focus + spread)
        score[~allowed | (distance == 0)] = -1
        frame = int(np.argmax(score))
        selected.add(frame)
        cover(frame)

    def label(f):
        if not groups:
            return 'W'
        if f <= head[-1] and (f < tail[0] or abs(f - head[1]) <= abs(f - tail[1])):
            return 'H'
        return 'T' if f >= tail[0] else 'M'

    return [(f, label(f)) for f in sorted(selected)]
