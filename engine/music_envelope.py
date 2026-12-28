"""Describe automatic same-recording level changes without editing the source.

Plan rows use a 25 fps clock. Envelope points are clip-local frame boundaries
and absolute dB levels, excluding the two native fades. The original crossfade
receipts in "joins" keep their absolute planning frames for comparison.
"""
from copy import deepcopy
from fractions import Fraction
import math

if __package__:
    from .audio_track_contract import ALIASES, MUSIC_TRACKS, _window, checked_transitions
else:
    from audio_track_contract import ALIASES, MUSIC_TRACKS, _window, checked_transitions


_FPS = 25
# Limits of the linear-key writer. Keep this module independent of native code.
_MAX_STEP_DB = 1.25
_MAX_KEYS = 256
_MAX_POINTS = 64
_IDENTITY = {
    'role', 'path', 'library_source', 'music_reference', 'score_cue', 'source_fps',
    'library_sha256', 'library_canonical_sha256', 'music_identity',
    'emotion', 'score_kind', 'scene_intensity', 'trigger_line', 'section_indexes', 'arc',
}
_TAIL = ('transition_out', 'fade_out_s', 'closing_fade', 'closing_fade_reason', 'ending_music')
# Accept the original_score.clip_rows schema plus the split/placement fields.
# Never absorb an imported item, manual override or unknown processing stage.
_GENERATED = _IDENTITY | set(_TAIL) | {
    'source_in_s', 'source_out_s', 'library_source_in_s', 'library_source_out_s',
    'record_start_s', 'record_length_frames', 'gain_db', 'native_fades', 'track',
    'transition_in', 'fade_in_s',
}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _source_clock(row):
    """Return the exact source offset, including legal half-frame origins."""
    if (not _GENERATED.issuperset(row) or row.get('role') != 'music'
            or row.get('music_reference') != 'original' or row.get('source_fps', _FPS) != _FPS
            or type(row.get('score_cue')) is not int or row['score_cue'] < 0
            or not isinstance(row.get('path'), str) or not row['path'].strip()
            or row['path'] != row.get('library_source')
            # A -40 dB reference can be lowered by at most 24 dB. The -84 dB
            # hard peak dip is a separate guard and must remain a distinct clip.
            or not _number(row.get('gain_db')) or not -64 <= row['gain_db'] <= 30
            or type(row.get('record_length_frames')) is not int or not row.get('native_fades')
            or sum(row['native_fades'].values()) >= row['record_length_frames']):
        return None
    times = ('record_start_s', 'source_in_s', 'source_out_s',
             'library_source_in_s', 'library_source_out_s')
    if not all(_number(row.get(k)) and row[k] >= 0 for k in times):
        return None
    at, first, stop, original_in, original_out = (Fraction(str(row[k])) for k in times)
    if ((at * _FPS).denominator != 1 or (first, stop) != (original_in, original_out)
            or (stop - first) * _FPS != row['record_length_frames']
            or math.floor(stop * _FPS + Fraction(1, 2)) > 0x7fffffff):
        return None
    return first - at


def _level_join(left, right):
    edge = left.get('transition_out')
    if (not edge or edge['kind'] != 'crossfade' or edge['anchor_frame'] != edge['end_frame']
            or edge['id'] not in (f"{prefix}-{left.get('score_cue')}-{edge['start_frame']}"
                                  for prefix in ('body', 'reserve'))
            or set(edge) != {'id', 'kind', 'start_frame', 'end_frame', 'anchor_frame'}
            or any(k in left for k in _TAIL[1:]) or 'fade_in_s' in right
            or left.get('gain_db') == right.get('gain_db')):
        return False
    clock = _source_clock(left)
    if (clock is None or clock != _source_clock(right)
            or {k: left[k] for k in _IDENTITY if k in left} !=
               {k: right[k] for k in _IDENTITY if k in right}):
        return False
    # Equal amplitude increments have their largest dB step at the quiet end.
    # Even a key on every integer frame cannot fit a steeper ramp safely.
    width = edge['end_frame'] - edge['start_frame']
    ratio = 10**(abs(left['gain_db']-right['gain_db'])/20)
    return 20 * math.log10(1 + (ratio-1)/width) <= _MAX_STEP_DB


def _merge(chain):
    first, last = chain[0], chain[-1]
    start = _window(first)['start_frame']
    length = _window(last)['end_frame'] - start
    points = [dict(frame=0, gain_db=first['gain_db'])]
    joins = []
    for left, right in zip(chain, chain[1:]):
        edge = dict(left['transition_out'])
        if 'track' in left:
            edge.update(outgoing_track_index=left['track'], incoming_track_index=right['track'])
        joins.append(edge)
        points.extend((dict(frame=edge['start_frame']-start, gain_db=left['gain_db']),
                       dict(frame=edge['end_frame']-start, gain_db=right['gain_db'])))
    points.append(dict(frame=length, gain_db=last['gain_db']))
    row = dict(first, record_length_frames=length, source_out_s=last['source_out_s'],
               library_source_out_s=last['library_source_out_s'],
               native_fades=dict(fade_in=first['native_fades']['fade_in'],
                                 fade_out=last['native_fades']['fade_out']),
               gain_envelope=dict(version=1, interpolation='linear_amplitude', points=points, joins=joins))
    for key in _TAIL:
        row.pop(key, None)
        if key in last:
            row[key] = last[key]
    return row


def _compact_group(group):
    """Within one connected overlap group the two possible layouts are mirrors."""
    chains = []
    for index, row in group:
        if not chains or not _level_join(chains[-1][-1][1], row):
            chains.append([])
        chains[-1].append((index, row))
    if len(chains) == len(group):
        return group
    result = []
    assigned = 'track' in group[0][1]
    anchor = None
    for i, chain in enumerate(chains):
        index, row = chain[0]
        if len(chain) > 1:
            # At most one key per frame including both edges of every ramp.
            if (2*len(chain) > _MAX_POINTS or
                    sum(item['native_fades']['fade_out']+1 for _, item in chain[:-1]) > _MAX_KEYS):
                return group
            row = _merge([item for _, item in chain])
        elif assigned:
            # An untouched clip is a fixed constraint, including manual work.
            required = MUSIC_TRACKS.index(row['track']) ^ (i % 2)
            if anchor is not None and anchor != required:
                return group
            anchor = required
        result.append((index, row))
    if assigned:
        if anchor is None:
            anchor = MUSIC_TRACKS.index(group[0][1]['track'])
        for i, (_, row) in enumerate(result):
            row['track'] = MUSIC_TRACKS[anchor ^ (i % 2)]
    return result


def compact_music(rows):
    """Copy a new plan and fold only proven level ramps. Do not touch accepted plans.

    Unassigned specs stay unassigned so the destination can check locks and
    retained media. For an already assigned plan, keep every untouched lane
    fixed. Incomplete transition or routing evidence leaves the input intact.
    """
    source = deepcopy(list(rows))
    try:
        music = []
        for i, row in enumerate(source):
            role = row.get('role')
            if ALIASES.get(role, role) == '配乐':
                music.append((i, row))
            elif row.get('track') in MUSIC_TRACKS or row.get('track_index') in MUSIC_TRACKS:
                return source
        if len(music) < 2:
            return source
        music.sort(key=lambda item: item[1]['record_start_s'])
        windows = [_window(row) for _, row in music]
        checked_transitions(windows, '配乐')
        assigned = 'track' in music[0][1]
        groups = []
        for i, (index, row) in enumerate(music):
            if ('track' in row) != assigned or 'track_index' in row or (assigned and (
                    type(row['track']) is not int or row['track'] not in MUSIC_TRACKS)):
                return source
            if not i or windows[i-1]['end_frame'] <= windows[i]['start_frame']:
                groups.append([])
            elif assigned and music[i-1][1]['track'] == row['track']:
                return source
            groups[-1].append((index, row))
        kept = dict(item for group in groups for item in _compact_group(group))
        checked_transitions([_window(row) for row in kept.values()], '配乐')
    except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
        # Do not repair an ambiguous layout here. The normal plan validator
        # must still see the original conflicting rows and both annotations.
        return source
    music_indexes = {index for index, _ in music}
    return [kept.get(i, row) for i, row in enumerate(source) if i not in music_indexes or i in kept]


def gain_db_at(row, frame):
    """Absolute level at a relative frame (fractional allowed), before native fades."""
    if not _number(frame) or not _number(row.get('gain_db')):
        raise ValueError('配乐曲线的帧位置或基础增益无效')
    if 'gain_envelope' not in row:
        return row['gain_db']
    curve = row['gain_envelope']
    if (not isinstance(curve, dict) or type(curve.get('version')) is not int or curve['version'] != 1
            or curve.get('interpolation') != 'linear_amplitude'):
        raise ValueError('配乐曲线版本或插值方式无效')
    points = curve.get('points')
    if (not isinstance(points, list) or len(points) < 2
            or any(not isinstance(p, dict) or type(p.get('frame')) is not int
                   or not _number(p.get('gain_db')) or not -100 <= p['gain_db'] <= 30 for p in points)
            or points[0]['frame'] != 0 or points[0]['gain_db'] != row['gain_db']
            or points[-1]['frame'] != row.get('record_length_frames')
            or any(a['frame'] >= b['frame'] for a, b in zip(points, points[1:]))):
        raise ValueError('配乐曲线的增益或覆盖范围无效')
    if not 0 <= frame <= points[-1]['frame']:
        raise ValueError('配乐曲线查询超出片段范围')
    for left, right in zip(points, points[1:]):
        if frame <= right['frame']:
            g, h = left['gain_db'], right['gain_db']
            if g == h or frame == left['frame']:
                return g
            if frame == right['frame']:
                return h
            weight = (frame-left['frame']) / (right['frame']-left['frame'])
            return 20 * math.log10((1-weight) * 10**(g/20) + weight * 10**(h/20))
