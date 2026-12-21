"""Advisory J/L cuts from spare handles. No changes to V1, dialogue or captions."""
import math

import numpy as np

from picture_join import (_split_frame, _stable_piece, hard_cuts, native_guard,
                          native_range, part, seam, silent_windows, spoken)
from shot_continuity import _unpack
from shot_review import (DETAIL, end, heard, listener, local_change, original_safe,
                         start)


def _handle(row, anchor, length, trailing, occupied, rejected):
    """Reserve both sides of every used range. The skipped guard must be
    visually steady and contain no speech, anomaly or already rejected frame."""
    guard = max(native_guard(row),math.ceil(.12*float(row['fps'])))
    if trailing:
        lo = anchor+guard
        hi = _split_frame(row,lo,length)
        if hi is None or hi>row['n']:
            return
        first,last = anchor,hi
        gap = anchor-1,lo+1
    else:
        hi = anchor-guard
        lo = _split_frame(row,hi,length,suffix=True)
        if lo is None or lo<0:
            return
        first,last = lo,anchor
        gap = hi-1,anchor+1
    if (any(a-guard<hi and b+guard>lo for a,b in occupied)
            or any(a<last and b>first for a,b in rejected)
            or spoken(row,first,last) or any(first<=c<=last for c in hard_cuts(row))
            or not any(a<=lo and b>=hi for a,b in silent_windows(row,0,row['n']))):
        return
    pic = row['picture_evidence']
    if any(e['in_frame']<last and e['out_frame']>first and e.get('confidence',0)>=.8
           for e in pic.get('anomalies',())):
        return
    frames = _unpack(pic['_signature'],row['n'])[slice(*gap),:864]
    if len(frames)<3 or np.max(np.ptp(frames,axis=0))>16:
        return
    bounds = [0,*hard_cuts(row),row['n']]
    return lo,hi,(max(c for c in bounds if c<=lo),min(c for c in bounds if c>=hi))


def _candidate(index, cuts, by_path, current, neighbor, context, kind, occupied, removed):
    """J: leave previous listener onscreen as the next voice enters.
    L: see the next listener before the current voice has finished."""
    first = kind=='J'
    original = cuts[index]
    adjacent = cuts[index-1 if first else index+1]
    own, donor = by_path[original['path']],by_path[adjacent['path']]
    ref = listener(current,[neighbor],context[1],preferred=donor['path'])
    if not ref:
        return
    prev = neighbor if first else current
    after = current if first else neighbor
    boundary = start(original) if first else end(original)
    if not (boundary-25<=round(prev['record_end_s']*25)<=boundary
            <=round(after['record_start_s']*25)<=boundary+20):
        return
    limits = lo,hi = native_range(original,own)
    anchor = native_range(adjacent,donor)[1 if first else 0]
    words = context[0]
    for length in (24,21):
        if original['record_length_frames']-length<14:
            continue
        at = boundary if first else boundary-length
        if not any(at<=a<b<=at+length for _,a,b in words.get(current['line'],())):
            continue
        if first:
            back = _split_frame(own,hi,original['record_length_frames']-length,suffix=True)
            if (back is None or not _stable_piece(own,back,hi,limits)
                    or abs((back-lo)*25/own['fps']-length)>1 or not original_safe(own,lo,back)):
                continue
            incoming,outgoing = adjacent,part(original,own,back,hi,at+length)
        else:
            depart = _split_frame(own,lo,original['record_length_frames']-length)
            if depart is None or not _stable_piece(own,lo,depart,limits) or not original_safe(own,depart,hi):
                continue
            incoming,outgoing = part(original,own,lo,depart,start(original)),adjacent
        handle = _handle(donor,anchor,length,first,occupied[donor['path']],removed[donor['path']])
        if not handle:
            continue
        a,b,shot = handle
        movement = local_change(donor,a,b)
        if movement is None:
            continue
        # No anticipatory acting. For J, a neutral look may precede the
        # completed words, but the measured reaction must follow them.
        until = at
        if first and movement['response']:
            until += math.floor((movement['onset_frame']-a)*25/donor['fps'])
        trigger = heard(words,current['line'],until)
        if len(trigger)<2 or (not movement['response'] and not DETAIL.search(trigger)):
            continue
        clip = part(original,donor,a,b,at)
        joins = (seam(incoming,clip,by_path),seam(clip,outgoing,by_path))
        contiguous,other = joins if first else joins[::-1]
        if (not contiguous or contiguous['kind']!='compatible' or not contiguous['same_framing']
                or not other or other['kind']!='natural_cut' or other['same_framing']):
            continue
        mode = 'J-cut 下句原声先入，暂留上句人物' if first else 'L-cut 上句原声延续，先见下句人物'
        timing = ('第3行起点是下句声音所在片段的起点，在反应前保持中性，'
                  '切入依据取首次变化前已说完的字。' if first else '第3行仍在听上句，结尾接第4行本人的发言。')
        beat = dict(current,split_kind=kind,donor_shot=shot,source_relation=mode,
                    listener=ref,movement=movement,timing_instruction=timing,
                    previous_speaker=neighbor['speaker'] if first else '',
                    next_speaker='' if first else neighbor['speaker'],
                    prior='',heard=trigger,following='' if first else neighbor['text'][:90],
                    trigger_limit_frame=until)
        return index,([incoming],clip,[outgoing]),beat,mode,incoming,outgoing,joins


def suggestions(cuts,rows,beats,report,context):
    from story_edit import _reservations, _same_scene, superseded_picture_sources
    by_path = {r['path']:r for r in rows}
    blocked = superseded_picture_sources(report)
    blocked.update(event[k] for event in report.get('performance_bridges',()) for k in ('source','previous'))
    occupied,removed = _reservations(cuts,rows,report,blocked)
    for i,(left,right) in enumerate(zip(cuts,cuts[1:])):
        if (left['path']==right['path'] or end(left)!=start(right)
                or not left.get('has_audio') or not right.get('has_audio')):
            continue
        pair = [by_path[cut['path']] for cut in (left,right)]
        if any(not r.get('picture_evidence') or r['path'] in blocked or r.get('frame_clock_drift')
               or r.get('unused_reason') or r.get('action_placement') or r.get('local_dialogue_repairs')
               or r.get('untimed') or r.get('visual',{}).get('silent_use')=='drop' for r in pair):
            continue
        prior = next((b for b in reversed(beats) if start(left)<round(b['record_end_s']*25)<=end(left)),None)
        following = next((b for b in beats if start(right)<=round(b['record_start_s']*25)<end(right)),None)
        if not _same_scene(prior,following) or following.get('action_before'):
            continue
        for index,current,neighbor,kind in ((i+1,following,prior,'J'),(i,prior,following,'L')):
            proposal = _candidate(index,cuts,by_path,current,neighbor,context,kind,occupied,removed)
            if proposal:
                yield proposal
