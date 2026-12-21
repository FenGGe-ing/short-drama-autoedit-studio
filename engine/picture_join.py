"""Use decoded shot boundaries to plan video edits on the native frame grid."""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import math
from pathlib import Path
import subprocess


RECORD_FPS = 25
MINIMUM_SHOT_FRAMES = 9


def observe_sources(job, rows, report):
    if not job.get('ffmpeg'):
        return
    from shot_continuity import scan_source

    def scan(row):
        row.pop('frame_clock_drift', None)
        try:
            evidence = scan_source(job['ffmpeg'], row)
            drift = evidence.get('clock_drift')
            if drift:
                row.pop('picture_evidence', None)
                row['frame_clock_drift'] = drift
                row.pop('action_placement', None)
                return (f'{Path(row["path"]).name} 第 {drift["index"]+1} 帧的实际时间与标称帧率相差 '
                        f'{drift["offset_ms"]} 毫秒，已跳过依赖逐帧时间的精剪。请复核声画同步，建议先转换至恒定帧率。')
            row['picture_evidence'] = evidence
            return None
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return f'{Path(row["path"]).name} 无法取得逐帧画面证据：{error}'

    with ThreadPoolExecutor(max_workers=3) as workers:
        report['warnings'].extend(error for error in workers.map(scan, rows) if error)
    report['picture_source_evidence'] = {
        row['path']: {key: row['picture_evidence'][key] for key in ('frame_count', 'source_fps', 'cuts', 'spans', 'anomalies')}
        for row in rows if 'picture_evidence' in row
    }


def native_range(clip, row):
    return tuple(round(clip[key] * row['fps']) for key in ('source_in_s', 'source_out_s'))


def frame_count(row, frames):
    return math.floor(frames * RECORD_FPS / row['fps'])


def hard_cuts(row):
    evidence = row.get('picture_evidence') or {}
    return [cut['frame'] for cut in evidence.get('cuts', ()) if cut['confidence'] >= .75]


def native_guard(row):
    # Resolve can conform mixed-rate clips by one source frame. Avoid selecting
    # a shot change as the endpoint when that adjustment would expose a flash.
    return 2 if row['fps'] != RECORD_FPS else 0


def short_fragment(row, lo, hi, edge, minimum=MINIMUM_SHOT_FRAMES):
    internal = [n for n in hard_cuts(row) if lo < n < hi]
    if not internal:
        return None
    cut = internal[0] if edge == 'in' else internal[-1]
    frames = cut - lo if edge == 'in' else hi - cut
    if frame_count(row, frames) < minimum:
        return cut
    return None


def spoken(row, lo, hi):
    a, b = lo / row['fps'], hi / row['fps']
    return any(start < b and stop > a for _, start, stop in row.get('units', ()))


def repair_voice_limits(row, first_s, last_s):
    """Bound a repaired passage by the surrounding voices and the next source shot."""
    fps = row['fps']
    before = max((stop for _,start,stop in row['units'] if start < stop <= first_s+1e-6),default=0)
    after = min((start for _,start,stop in row['units'] if stop > start >= last_s-1e-6),default=row['duration'])
    lo = math.ceil(before*fps-1e-6)
    hi = math.floor(after*fps+1e-6)
    wanted = math.ceil(last_s*fps-1e-6)
    stop = next((cut-native_guard(row) for cut in hard_cuts(row)
                 if wanted+math.ceil(.08*fps) <= cut-native_guard(row)
                 and cut <= wanted+math.ceil(.45*fps)),hi)
    return lo,min(hi,stop)


def restore_repair_leads(runs, rows, report):
    """Keep the original silent approach if a supported new reading starts mid-action."""
    from shot_continuity import join_evidence

    by_path = {row['path']:row for row in rows}
    occupied = {}
    for run in runs:
        occupied.setdefault(run['row']['path'],[]).append((run['lo'],run['hi']))
    result, retained = [], []
    for run in runs:
        row, subs = run['row'], run['sub']
        first = subs[0] if subs else None
        if first and first.get('entry_action') and first['a']-run['lo']/row['fps'] < .32:
            guides = [r for r in row.get('local_dialogue_repairs',()) if r['line']==first['line']
                      and abs(r['utterance_seconds'][0]-first['a']) <= .14]
            for guide in guides:
                original = by_path.get(guide['other_source'])
                if not original or not original.get('picture_evidence') or not result:
                    continue
                evidence = original['picture_evidence']
                first_frame = guide['other_utterance_seconds'][0]*original['fps']
                earliest = first_frame-.55*original['fps']
                nearby = [cut for cut in hard_cuts(original) if earliest <= cut <= first_frame]
                if not nearby:
                    continue
                edge = nearby[-1]
                span = next((s for s in evidence['spans'] if s['out_frame']==edge),None)
                if not span:
                    continue
                lo = max(span['stable_in_frame'],edge-math.ceil(.8*original['fps']))
                hi = span['stable_out_frame']
                if (frame_count(original,hi-lo)<14 or spoken(original,lo,hi)
                        or any(a<hi and b>lo for a,b in occupied.get(original['path'],()))):
                    continue
                previous = result[-1]
                joins = [join_evidence(previous['row'].get('picture_evidence'),previous['hi'],evidence,lo),
                         join_evidence(evidence,hi,row.get('picture_evidence'),run['lo'])]
                if not all(join and join['kind']=='natural_cut' and not join['same_framing'] for join in joins):
                    continue
                result.append(dict(row=original,sub=[],lo=lo,hi=hi,why='保留原片中接在修复对白前的无声动作'))
                occupied.setdefault(original['path'],[]).append((lo,hi))
                retained.append(dict(line=first['line'],source=original['path'],source_frames=[lo,hi],
                                     action=first['entry_action'],joins=joins))
                break
        result.append(run)
    report['retained_repair_actions'] = retained
    return result


def trim_silent_fragments(runs, report):
    """Move base A/V edges through silence; dialogue and protected actions constrain every choice."""
    from shot_continuity import join_evidence

    risky = {'same_composition_jump', 'picture_backtrack', 'repeat_at_join'}
    edges = []
    for left, right in zip(runs, runs[1:]):
        entry = join_evidence(left['row'].get('picture_evidence'),left['hi'],
                              right['row'].get('picture_evidence'),right['lo'])
        edges.append(entry)
    changes = []
    for index, run in enumerate(runs):
        row, subs = run['row'], run['sub']
        if not subs or not hard_cuts(row):
            continue
        old = lo, hi = run['lo'], run['hi']
        entry = edges[index-1] if index else None
        exit = edges[index] if index<len(edges) else None
        # Similar framings make a brief fragment more conspicuous. In that case
        # favor the next embedded camera angle while moving only in silence.
        min_head = 17 if entry and entry['kind'] in risky else MINIMUM_SHOT_FRAMES
        min_tail = 17 if exit and exit['kind'] in risky else MINIMUM_SHOT_FRAMES
        head = short_fragment(row, lo, hi, 'in', min_head)
        tail = short_fragment(row, lo, hi, 'out', min_tail)
        guard = native_guard(row)
        action_kept = False
        if head is not None and 'protected_head' not in subs[0]:
            # Keep an approach that starts the next beat when a longer quiet
            # portion of that same shot is available. A near-identical incoming
            # view instead favors moving forward to the next camera angle.
            previous_cut = max((f for f in hard_cuts(row) if f<head),default=0)
            used_end = max((earlier['hi'] for earlier in runs[:index] if earlier['row'] is row),default=0)
            longer = head-math.ceil(.8*row['fps'])
            if (subs[0].get('entry_action') and min_head==MINIMUM_SHOT_FRAMES
                    and max(previous_cut+guard,used_end,run.get('silent_start_floor',0))<=longer<lo
                    and not spoken(row,longer,lo)):
                lo=longer
                action_kept=True
            else:
                candidate = head + guard
                if candidate / row['fps'] <= subs[0]['a'] - .08 and not spoken(row, lo, candidate):
                    lo = candidate
        if tail is not None and 'protected_tail' not in subs[-1]:
            candidate = tail - guard
            if candidate / row['fps'] >= subs[-1]['b'] + .08 and not spoken(row, candidate, hi):
                hi = candidate
        if (lo, hi) != old and frame_count(row, hi - lo) >= MINIMUM_SHOT_FRAMES:
            run.update(lo=lo, hi=hi)
            changes.append(dict(source=row['path'], before=list(old), after=[lo, hi],
                                near_cuts=[n for n in (head, tail) if n is not None],
                                retained_action=subs[0].get('entry_action') if action_kept else None,
                                entry=entry,exit=exit))
    report['picture_edge_choices'] = changes


def silent_windows(row, first, last):
    """Return stable source windows with room for a real silent reaction."""
    evidence = row.get('picture_evidence') or {}
    unit_buffer = math.ceil(row['fps'] * .08)
    occupied = [(math.floor(start * row['fps']) - unit_buffer, math.ceil(stop * row['fps']) + unit_buffer)
                for _, start, stop in row.get('units', ())]
    for anomaly in evidence.get('anomalies', ()):
        if anomaly['confidence'] >= .8:
            occupied.append((anomaly['in_frame'] - 1, anomaly['out_frame'] + 1))
    occupied.sort()
    for span in evidence.get('spans', ()):
        lo = max(first, span['stable_in_frame'])
        hi = min(last, span['stable_out_frame'])
        if lo >= hi:
            continue
        for a, b in occupied:
            if b <= lo:
                continue
            if a >= hi:
                break
            if frame_count(row, a - lo) >= 21:
                yield lo, a
            lo = max(lo, b)
        if frame_count(row, hi - lo) >= 21:
            yield lo, hi


def part(clip, row, lo, hi, start, why=None):
    return dict(clip, path=row['path'], source_fps=float(row['fps']), source_in_s=float(lo / row['fps']),
                source_out_s=float(hi / row['fps']), record_start_s=start / RECORD_FPS,
                record_length_frames=frame_count(row, hi - lo), has_audio=bool(row.get('wav')),
                why=why or clip['why'])


def _split_frame(row, anchor, record_frames, *, suffix=False):
    ideal = Fraction(record_frames) * row['fps'] / RECORD_FPS
    if record_frames == 0:
        return anchor
    # Only use boundaries within a source frame of the original sync mapping.
    for offset in sorted({math.floor(ideal), math.ceil(ideal)}, key=lambda i: (abs(i - ideal), i)):
        if frame_count(row, offset) == record_frames:
            return anchor - offset if suffix else anchor + offset
    return None


def _stable_piece(row, lo, hi, original):
    if hi == lo:
        return True
    if frame_count(row, hi - lo) < 14:
        return False
    for edge, index in (('in', 0), ('out', 1)):
        if (lo, hi)[index] != original[index] and short_fragment(row, lo, hi, edge, 14) is not None:
            return False
    # An endpoint exactly at a detected source cut can be conformed a source
    # frame into the wrong shot. Endpoints outside that uncertainty are usable.
    guard = native_guard(row)
    return all((lo, hi)[index] == original[index] or all(abs((lo, hi)[index] - n) >= guard for n in hard_cuts(row))
               for index in (0, 1))


def seam(left, right, rows):
    from shot_continuity import join_evidence

    if left is None or right is None:
        return None
    a, b = rows[left['path']], rows[right['path']]
    if not a.get('picture_evidence') or not b.get('picture_evidence'):
        return None
    return join_evidence(a['picture_evidence'], native_range(left, a)[1],
                         b['picture_evidence'], native_range(right, b)[0])


def replacement(clip, own, other, anchor_s, window, *, record_window=None):
    """Generate an exact V1-only replacement with phase-aligned return to the speaking take."""
    original = lo, hi = native_range(clip, own)
    at = round(clip['record_start_s'] * RECORD_FPS)
    total = clip['record_length_frames']
    earliest, horizon = 0, total - 14
    if record_window is not None:
        # Never move a reaction ahead of its cause to fit the preferred
        # length. The return must precede the next turn or embedded cut.
        earliest = max(14, record_window[0] - at)
        horizon = min(horizon, record_window[1] - at)
    anchor = min(horizon - 21, max(earliest, round(anchor_s * RECORD_FPS) - at))
    begin, end = window
    available = frame_count(other, end - begin)
    if available < 21 or horizon - earliest < 21:
        return None
    for start in sorted(range(max(earliest, anchor - 7), min(horizon - 21, anchor + 7) + 1),
                        key=lambda value: (abs(value - anchor), value)):
        depart = _split_frame(own, lo, start)
        if depart is None or not _stable_piece(own, lo, depart, original):
            continue
        for length in sorted(range(21, min(39, available, horizon - start) + 1), key=lambda value: (abs(value - 32), value)):
            back = _split_frame(own, hi, total - start - length, suffix=True)
            stop = _split_frame(other, begin, length)
            if (back is None or stop is None or stop > end or depart >= back
                    or not _stable_piece(own, back, hi, original)):
                continue
            if abs(Fraction(back - lo) * RECORD_FPS / own['fps'] - (start + length)) > 1:
                continue
            reaction = part(clip, other, begin, stop, at + start, '同一场的无对白反应镜头')
            return ([part(clip, own, lo, depart, at)] if lo < depart else [], reaction,
                    [part(clip, own, back, hi, at + start + length)] if back < hi else [])
    return None
