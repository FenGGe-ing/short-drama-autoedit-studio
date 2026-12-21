"""Recover only an independently timed, unassigned first clause in a retained gap."""
from copy import deepcopy
import math
import re
import struct

from local_evidence import clean
from .script_display import _script, _typeset


def _unique(texts, prefix):
    found = False
    for text in texts:
        at = text.find(prefix)
        if at >= 0:
            if found or at != text.rfind(prefix):
                return False
            found = True
    return found


def _locate(prefix, material, records, cached, sections):
    # A duplicate in a different retained source is also ambiguous.
    if not _unique((clean(r['script_text']) for r in records), prefix):
        return
    sources = {path: ''.join(w[0] for w in row['units']) for path, (row, _, _) in cached.items()}
    if not _unique(sources.values(), prefix):
        return
    candidates = [g for g in material if g['text'].startswith(prefix)]
    if len(candidates) != 1:
        return
    gap = candidates[0]
    path = gap['source']
    if prefix not in sources.get(path, ''):
        return
    row, (marks, letters), _ = cached[path]
    start = sources[path].index(prefix)
    stop = start + len(prefix)
    if (not letters or marks.get(start) != 2 or stop not in marks
            or any(start < k < stop for k in marks)):
        return
    words = row['units'][start:stop]
    a, b = words[0][1], words[-1][2]
    if (a != gap['source_seconds'][0] or b > gap['source_seconds'][1]
            or (start and row['units'][start-1][2] > a)
            or (stop < len(row['units']) and row['units'][stop][1] < b)
            or words[0][1] >= words[0][2] or words[-1][1] >= words[-1][2]
            or any(not 0 <= w[2]-w[1] <= .5 for w in words)
            or sum(w[1] < w[2] for w in words) < .85*len(words)
            or any(not -1e-6 <= y[1]-x[2] <= .24 or
                   (y[1] == y[2] and (y[1] != x[2] or x[1] == x[2]))
                   for x,y in zip(words,words[1:]))):
        return
    if any(s['source'] == path and any(start <= w[0] < stop or (w[2] < b and a < w[3]) for w in s['words'])
           for r in records for s in r['spans']):
        return
    cuts = [cut for _,cut in sections if cut['path'] == path and cut.get('has_audio')
            and cut['source_in_s'] <= a < b <= cut['source_out_s']]
    if len(cuts) == 1:
        return cuts[0], start, words


def stage_clauses(cues, report, cached, sections, terms, fps, measurements):
    from subtitle_timeline import (Character, Utterance, MIN_FRAMES, _frame_ceil, _frame_floor,
                                   _segment, _widths_for, MAX_VISUAL_CHARS)
    material = report.get('dialogue_retained_unaligned')
    layout = report.get('subtitle_layout', {})
    if not material or layout.get('status') != 'measured' or 'binding' not in measurements:
        return
    style, font, _, safe, widths = measurements['binding']
    evidence = report['subtitle_evidence']
    records = report['speech_evidence']['lines']
    pending = evidence.get('display_corrections', dict(status='pending', original_count=len(cues), changes=[]))
    for record in records:
        if record.get('confidence') != 'unplaced' or record['spans']:
            continue
        parts = re.split(r'[，,；;。！？!?]', record['script_text'], maxsplit=1)
        if len(parts) != 2 or not clean(parts[1]):
            continue
        prefix = clean(parts[0])
        if len(prefix) < 8 or len(set(prefix)) < 5:
            continue
        found = _locate(prefix, material, records, cached, sections)
        if not found:
            continue
        cut, start, words = found
        lo = _frame_ceil(words[0][1]-cut['source_in_s'], fps)
        hi = _frame_floor(words[-1][2]-cut['source_in_s'], fps)
        if not 0 <= lo < hi <= cut['record_length_frames']:
            continue
        base = round(cut['record_start_s']*fps)
        a, b = (base+lo)/fps, (base+hi)/fps
        i = next((j for j,(left,right) in enumerate(zip(cues,cues[1:]))
                  if left['source'] == right['source'] == cut['path']
                  and left['end_s'] <= a and b <= right['start_s']), None)
        if i is None or any(edit['index'] <= i < edit['index']+len(edit['before']) or
                            any(c['start_s'] < b and a < c['end_s'] for c in edit['after'])
                            for edit in pending['changes']):
            continue
        number = record['line']
        chars = tuple(Character(w[0],w[1],w[2],start+j,j) for j,w in enumerate(words))
        u = Utterance(number, chars, {}, (), tuple(prefix))
        bound = [(j,j if c.end > c.start else j-1) for j,c in enumerate(chars)]
        u = _typeset(u,bound,*_script(parts[0]),0)
        try:
            group = _segment(u,(lo,hi),cut,(),fps,terms,MAX_VISUAL_CHARS)
            if (not group or group[0]['start_s'] < a or group[-1]['end_s'] > b or
                    clean(''.join(c['text'] for c in group)) != prefix):
                continue
            missing = {c['text'] for c in group} - widths.keys()
            if missing:
                widths.update(_widths_for(missing,style,font))
            peak = max(widths[c['text']]['bound_pixels'] for c in group)
            if not math.isfinite(peak) or peak > safe or any(
                    round((c['end_s']-c['start_s'])*fps) < MIN_FRAMES for c in group):
                continue
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, struct.error):
            continue
        # Include the unchanged left cue as a transactional guard. Both sides
        # move with the existing bridge translator. Keep model input unchanged.
        pending['changes'].append(dict(index=i, kind='retained_clause', before=[deepcopy(cues[i])],
            after=[deepcopy(cues[i]), *group], remainder=dict(line=number, source=cut['path'],
                source_seconds=[words[-1][2]]*2, text=parts[1], reason='unplaced_remainder')))
        pending['changes'].sort(key=lambda edit: edit['index'])
        pending['max_bound_pixels'] = max(peak,pending.get('max_bound_pixels',layout['max_bound_pixels']))
        evidence['display_corrections'] = pending
