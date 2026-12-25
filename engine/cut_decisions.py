"""Conform independent speech timestamps and bounded visual decisions to an editable rough cut."""
from pathlib import Path
import ctypes
from difflib import SequenceMatcher
from functools import lru_cache
import math
import re
import subprocess

from dialogue_selection import SHORT_LINE_MAX_CHARS, match_card, observed_boundary, select_dialogue
from local_evidence import clean


@lru_cache(maxsize=1)
def word_segmenter():
    """Use the Windows offline Chinese word dictionary for readable subtitle breaks."""
    try:
        icu=ctypes.CDLL("icu.dll")
        icu.ubrk_open.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_void_p,ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
        icu.ubrk_open.restype=ctypes.c_void_p
        icu.ubrk_next.argtypes=[ctypes.c_void_p]
        icu.ubrk_next.restype=ctypes.c_int
        icu.ubrk_close.argtypes=[ctypes.c_void_p]
        icu.ubrk_close.restype=None
        return icu
    except (AttributeError,OSError): return None


def word_stops(part):
    stops={len(part)}
    icu=word_segmenter()
    if icu:
        error=ctypes.c_int(0)
        raw=ctypes.create_string_buffer(part.encode("utf-16-le"))
        iterator=icu.ubrk_open(1,b"zh",raw,len(part),ctypes.byref(error))
        if iterator:
            try:
                if error.value<=0:
                    n=icu.ubrk_next(iterator)
                    while n>0:
                        stops.add(n)
                        n=icu.ubrk_next(iterator)
            finally: icu.ubrk_close(iterator)
    return stops


def word_splits(part):
    stops=word_stops(part)
    start=0
    while len(part)-start>13:
        left=len(part)-start
        ideal=left/math.ceil(left/13)
        candidates=[s for s in stops if start+max(3,left-13*math.floor((left-1)/13))<=s<=start+13]
        end=min(candidates,key=lambda n:abs(n-start-ideal)) if candidates else start+min(13,round(ideal))
        yield part[start:end]
        start=end
    yield part[start:]


def chunk_text(text):
    pieces=[]
    for part in re.split(r"[，,。.!！?？、;；：:…]+",text):
        part=clean(part)
        if part:
            pieces.extend(word_splits(part))
    combined=[]
    for piece in pieces:
        if combined and len(combined[-1])+len(piece)<=13 and (len(piece)<=4 or len(combined[-1])<=4):
            combined[-1]+=piece
        else: combined.append(piece)
    return combined


def caption_anchor(row, positions):
    for position in positions:
        unit = row["map"].get(position)
        if unit is not None:
            return unit
        if position not in row["untimed"]:
            break
    return None


def decisions(rows,lines,report,*,job=None,work=None):
    from speech_evidence import prepare_dialogue, script_rows
    from subtitle_quantities import quantities

    originals = script_rows(lines, report)
    selected, script = select_dialogue(rows, originals, word_stops, report,job=job,work=work)
    caption_stops = {}
    position = 0
    for line_id, line in enumerate(originals, 1):
        stops = []
        protected = {i for q in quantities(line["text"], position) for i in range(q.start+1, q.end)}
        for text in chunk_text(line["text"]):
            position += len(text)
            if position not in protected:
                stops.append(position)
        caption_stops[line_id] = stops

    continuous = []
    for c in selected:
        if (continuous and c.source == continuous[-1][0] and c.line == continuous[-1][1]
                and c.start == continuous[-1][3]):
            continuous[-1][3] = c.end
        else:
            continuous.append([c.source, c.line, c.start, c.end])

    groups = []
    for source, line, start, end in continuous:
        row = rows[source]
        mapping, units = row["map"], row["units"]
        stops = [start]
        for boundary in caption_stops[line]:
            if not start < boundary < end:
                continue
            left = caption_anchor(row, range(boundary - 1, stops[-1] - 1, -1))
            right = caption_anchor(row, range(boundary, end))
            if left is not None and right is not None and units[left][2] <= units[right][1] + 1e-6:
                stops.append(boundary)
        stops.append(end)
        for a, b in zip(stops, stops[1:]):
            times = [units[mapping[k]] for k in range(a, b) if k in mapping]
            first = observed_boundary(a, 1, mapping, row["untimed"], units)
            last = observed_boundary(b - 1, -1, mapping, row["untimed"], units)
            first = times[0][1] if first is None else first
            last = times[-1][2] if last is None else min(last, row["duration"])
            groups.append(dict(row=row, text=script[a:b], a=first, b=last, line=line,
                               script_start=a, script_end=b))
    prepare_dialogue(lines, originals, groups, report, job)
    return groups


def speech_between(row, start, end):
    return [u for u in row["units"] if u[1]>=start-1e-6 and u[2]<=end+1e-6 and u[2]>u[1]]


def repeats_neighbour(extra, neighbours, source, before):
    """Accept a repeated performance only near the adjacent chosen line on another card."""
    actual="".join(unit[0] for unit in extra)
    if len(actual)<3: return False
    adjacent=""
    for group in neighbours:
        if group["row"] is source: break
        adjacent=group["text"]+adjacent if before else adjacent+group["text"]
        if len(adjacent)>=len(actual)*1.5+2: break
    if before:
        actual,adjacent=actual[::-1],adjacent[::-1]
    if adjacent.startswith(actual): return True
    if len(actual)<6: return False
    # Alternate takes can paraphrase the opening and agree verbatim on the payoff.
    # Match the far end of one complete neighbouring line; a common short word is insufficient.
    for n in range(6,min(len(adjacent),len(actual)*2)+1):
        candidate=adjacent[:n]
        same=0
        for x,y in zip(reversed(actual),reversed(candidate)):
            if x!=y: break
            same+=1
        if same>=max(5,math.ceil(len(actual)*.4)) and SequenceMatcher(None,actual,candidate,autojunk=False).ratio()>=.55:
            return True
    for n in range(max(4,math.ceil(len(actual)*.68)), min(len(adjacent),int(len(actual)*1.45))+1):
        if SequenceMatcher(None,actual,adjacent[:n],autojunk=False).ratio()>=.72: return True
    return False


def repeat_at_edge(row, extra, neighbours, before):
    """Find a competing performance even when it is surrounded by other source speech."""
    if len(extra) < 3:
        return []
    # Prefer the exact outer utterance(s) over a fuzzy match of the entire
    # margin. An ad-lib between a selected sentence and a repeated take is
    # unique audio, even if the repeated part dominates the similarity score.
    heard=[u[0] for u in extra]
    adjacent=[]
    matched=0
    for neighbour in neighbours:
        other=neighbour['row']
        if other is row or 'a' not in neighbour or 'b' not in neighbour:
            break
        words=[u[0] for u in speech_between(other,neighbour['a'],neighbour['b'])]
        if not words:
            break
        adjacent=words+adjacent if before else adjacent+words
        n=len(adjacent)
        if n>len(extra):
            break
        if n>=3 and (heard[:n] if before else heard[-n:])==adjacent:
            matched=n
    if matched:
        inner=extra[matched:] if before else extra[:-matched]
        duplicate=extra[:matched] if before else extra[-matched:]
        from performance_edit import redundant_line
        if not inner or redundant_line(inner,''.join(u[0] for u in duplicate),''):
            return extra
        return duplicate
    if repeats_neighbour(extra, iter(neighbours), row, before):
        return extra
    available={id(u) for u in extra}
    candidates = []
    for neighbour in neighbours:
        if neighbour["row"] is row:
            break
        exact = []
        for position, char in enumerate(neighbour["text"], neighbour["script_start"]):
            idx = row.get("map", {}).get(position)
            if idx is None:
                continue
            unit = row["units"][idx]
            if unit[0] == char and id(unit) in available:
                exact.append(idx)
        if (len(exact) >= max(3, math.ceil(len(neighbour["text"]) * .65))
                and all(a<b for a,b in zip(exact,exact[1:])) and exact[-1]-exact[0]<=len(exact)+2):
            candidates.append(row["units"][exact[0]:exact[-1] + 1])
    if not candidates:
        return []
    return max(candidates, key=lambda units: units[-1][2]) if before else min(candidates, key=lambda units: units[0][1])


def floor_source(seconds, fps):
    return math.floor(seconds * float(fps) + 1e-7)


def ceil_source(seconds, fps):
    return math.ceil(seconds * float(fps) - 1e-7)


def inside_word(row, frame):
    seconds = frame / float(row["fps"])
    return any(unit[1] + 1e-6 < seconds < unit[2] - 1e-6 for unit in row["units"])


def group_reference(group):
    return {"line": group["line"], "text": group["text"], "source_seconds": [group["a"], group["b"]],
            "script_start": group["script_start"], "script_end": group["script_end"]}


def is_short_alternate(runs, index):
    if index == 0 or index + 1 == len(runs):
        return False
    run = runs[index]
    before, after = runs[index - 1], runs[index + 1]
    surrounding = before["row"]
    if (surrounding is not after["row"] or not before["sub"] or not after["sub"]
            or surrounding["path"] not in run["row"].get("related_takes", ())):
        return False
    first, last = run["sub"][0], run["sub"][-1]
    return (before["sub"][-1]["line"] < first["line"] == last["line"] < after["sub"][0]["line"]
            and last["script_end"] - first["script_start"] <= SHORT_LINE_MAX_CHARS
            and last["b"] - first["a"] <= 1.6 and "protected_head" not in first and "protected_tail" not in last)


def describe_retained_speech(runs, report):
    """Audit the ASR units covered by the final physical source ranges."""
    retained = 0
    additions = []
    for run in runs:
        row = run["row"]
        start, stop = (frame / float(row["fps"]) for frame in (run["lo"], run["hi"]))
        covered = {idx for group in run["sub"] for p in range(group["script_start"], group["script_end"])
                   for idx in (row.get("map", {}).get(p), row.get("untimed", {}).get(p)) if idx is not None}
        extra = None
        for idx, unit in enumerate(row["units"]):
            text, a, b = unit[:3]
            if not (start - 1e-6 <= a < stop and a <= b <= stop + 1e-6):
                extra = None
                continue
            retained += len(text)
            if idx in covered:
                extra = None
                continue
            if extra is None or a - extra["source_seconds"][1] > .5:
                extra = dict(source=row["path"], text=text, source_seconds=[a,b],
                             selected_source_frames=[run["lo"], run["hi"]],
                             nearby_script_lines=sorted({group["line"] for group in run["sub"]}))
                additions.append(extra)
            else:
                extra["text"] += text
                extra["source_seconds"][1] = max(b, extra["source_seconds"][1])
    report.update(dialogue_retained_recognized_characters=retained,
                  dialogue_retained_unaligned=additions)


def build_ranges(rows,groups,report,*,lines=None,job=None,work=None):
    from shot_handles import HANDLE_TIERS
    from picture_join import repair_voice_limits, restore_repair_leads, trim_silent_fragments
    from performance_edit import redundant_line, refine_ranges, reject_unused, remove_covered_actions

    runs=[]
    trims=[]
    edge_reviews=[]
    repeated_sources=[]
    report["dialogue_edge_reviews"] = edge_reviews
    for idx,g in enumerate(groups):
        r=g["row"]
        if runs and runs[-1]["row"] is r and g["a"]>=runs[-1]["sub"][-1]["a"]-.05:
            prev=runs[-1]["sub"][-1]
            gap=speech_between(r,prev["b"],g["a"])
            if (prev["script_end"]==g["script_start"] and g["a"]-prev["b"]>=2 and len(gap)>=5
                    and gap[-1][2]-gap[0][1]>=.70
                    and redundant_line(gap,prev['text'],g['text'])
                    and ceil_source(prev["b"], r["fps"]) <= floor_source(gap[0][1], r["fps"])
                    and ceil_source(gap[-1][2], r["fps"]) <= floor_source(g["a"], r["fps"])):
                # A distinct spontaneous reply is not necessarily a bad take.
                runs[-1]["max_end"]=(prev["b"]+gap[0][1])/2
                runs.append(dict(row=r,sub=[g],first_group=idx,last_group=idx,min_start=(gap[-1][2]+g["a"])/2))
                trims.append(dict(source=Path(r["path"]).name,reason="原声重复表演或有明确废拍指令",
                                  seconds=[gap[0][1],gap[-1][2]],speech="".join(u[0] for u in gap)))
                continue
            runs[-1]["sub"].append(g)
            runs[-1]["last_group"]=idx
            continue
        runs.append(dict(row=r,sub=[g],first_group=idx,last_group=idx))
    # Preserve relevant action cards without speech near their original neighbours.
    for i,r in enumerate(rows):
        if any(x["row"] is r for x in runs): continue
        note=Path(r["path"]).name
        if r["score"]>=.5 and r["units"]:
            repeated_sources.append(r['path'])
            continue
        if r["visual"].get("silent_use")=="drop" and not r["units"] and not r.get('action_placement'):
            report["warnings"].append(note+" 未检出对白且视觉判断为重复或空镜，已排除"); continue
        # An unplaced insert can still split a main take later in this loop.
        # Only production slates and unambiguous rejected cards go first.
        if (r['units'] or r.get('unused_reason')) and reject_unused(r,runs,report):
            continue
        anchor=r.get('action_placement')
        if anchor:
            pos=next((j for j,x in enumerate(runs) if any(s['line']==anchor['line'] for s in x['sub'])),len(runs))
            # A line inside a longer continuous take needs its own insertion point.
            if pos<len(runs):
                block=runs[pos]
                first=next(i for i,s in enumerate(block['sub']) if s['line']==anchor['line'])
                if first and ceil_source(block['sub'][first - 1]['b'], block['row']['fps']) <= floor_source(block['sub'][first]['a'], block['row']['fps']):
                    before=dict(block,sub=block['sub'][:first],last_group=block['first_group']+first-1)
                    after=dict(block,sub=block['sub'][first:],first_group=block['first_group']+first)
                    before.pop('max_end',None)
                    after.pop('min_start',None)
                    runs[pos:pos+1]=[before,after]
                    pos+=1
                elif first:
                    report["warnings"].append(f'{note} 第{anchor["line"]}句附近没有完整词之间的可用源帧，动作镜头保留在该段对白前')
        else:
            later={x["path"] for x in rows[i+1:]}
            pos=next((j for j,x in enumerate(runs) if x["row"]["path"] in later),len(runs))
        runs.insert(pos,dict(row=r,sub=[],unplaced=not anchor))
    for index,run in enumerate(runs):
        r=run["row"]; subs=run["sub"]; vis=r["visual"]
        duration=r["duration"]
        fps=r["fps"]
        if subs:
            head=HANDLE_TIERS.get(vis.get("start"),(.72,.80))[0]
            tail=HANDLE_TIERS.get(vis.get("end"),(.72,.80))[1]
            a=max(0,subs[0]["a"]-head)
            b=min(duration,subs[-1]["b"]+tail)
            a=min(a, max(0, subs[0].get("protected_head", a)))
            b=max(b, min(duration, subs[-1].get("protected_tail", b)))
            start_limit = ceil_source(run.get("min_start", 0), fps)
            end_limit = floor_source(run.get("max_end", duration), fps)
            first_required = floor_source(subs[0]["a"], fps)
            last_required = ceil_source(subs[-1]["b"], fps)
            repair_lines = {item['line'] for item in r.get('local_dialogue_repairs',())}
            repaired = any(group['line'] in repair_lines for group in subs)
            if repaired:
                start,stop = repair_voice_limits(r,subs[0]['a'],subs[-1]['b'])
                start_limit = max(start_limit,min(start,first_required))
                end_limit = min(end_limit,max(stop,last_required))
                run['repair_lines'] = sorted({group['line'] for group in subs} & repair_lines)
            # A card selected once can contain an unrecognised interjection before/after the matched dialogue.
            if not repaired and sum(other["row"] is r for other in runs)==1:
                us=r["units"]
                if us:
                    a=min(a,max(0,us[0][1]-.10)); b=max(b,min(duration,us[-1][2]+.12))
            for before in (True,False):
                if before:
                    extra=speech_between(r,a,subs[0]["a"])
                    neighbours=list(reversed(groups[:run["first_group"]]))
                else:
                    extra=speech_between(r,subs[-1]["b"],b)
                    neighbours=groups[run["last_group"]+1:]
                repeated=repeat_at_edge(r, extra, neighbours, before)
                if not repeated:
                    continue
                # Consecutive characters can share an acoustic timestamp.
                # Locate the actual units in source order, not by comparing
                # seconds, so a neighbouring unique syllable is never lost.
                if before:
                    boundary=next(i for i,u in enumerate(extra) if u is repeated[-1])
                    kept=min((u[1] for u in extra[boundary+1:]),default=subs[0]["a"])
                    if kept<subs[0]["a"] and floor_source(kept,fps)>=start_limit:
                        run['retained_head_s']=kept
                        first_required=min(first_required,floor_source(kept,fps))
                    start_limit=max(start_limit,ceil_source(repeated[-1][2],fps))
                    legal=start_limit<=first_required
                    a=max(a,(repeated[-1][2]+kept)/2)
                else:
                    boundary=next(i for i,u in enumerate(extra) if u is repeated[0])
                    kept=max((u[2] for u in extra[:boundary]),default=subs[-1]["b"])
                    if kept>subs[-1]["b"] and ceil_source(kept,fps)<=end_limit:
                        run['retained_tail_s']=kept
                        last_required=max(last_required,ceil_source(kept,fps))
                    end_limit=min(end_limit,floor_source(repeated[0][1],fps))
                    legal=end_limit>=last_required
                    b=min(b,(kept+repeated[0][1])/2)
                details=dict(source=Path(r["path"]).name,seconds=[repeated[0][1],repeated[-1][2]],
                             speech="".join(u[0] for u in repeated),
                             adjacent_group=group_reference(subs[0] if before else subs[-1]))
                if legal:
                    trims.append(dict(details,reason="相邻另一素材已采用这段对白"))
                else:
                    edge_reviews.append(dict(details,reason="重复发声和已选词之间没有整帧切点"))
                    report["warnings"].append(f'{details["source"]} 第{details["adjacent_group"]["line"]}句边缘有重复发声，'
                                              '与已选词共用一帧，需要回听')
            if is_short_alternate(runs,index):
                a=max(a,subs[0]["a"]-.16)
                b=min(b,subs[-1]["b"]+.22)
                run["short_alternate"]=True
            lo=min(first_required,max(start_limit,floor_source(a,fps)))
            hi=max(last_required,min(end_limit,ceil_source(b,fps)))
            run['silent_start_floor']=start_limit
            run['silent_end_ceiling']=end_limit
            while lo>start_limit and inside_word(r,lo):
                lo-=1
            while hi<end_limit and inside_word(r,hi):
                hi+=1
        elif r.get('action_placement'):
            a,b=(x/r['fps'] for x in r['action_placement']['source_frames'])
            lo,hi=floor_source(a,fps),ceil_source(b,fps)
        else:
            lo,hi=0,r["n"]
        run["lo"]=max(0,lo)
        run["hi"]=min(r["n"],hi)
    for r in rows:
        source_uses=[run for run in runs if run["row"] is r]
        for prev,nxt in zip(source_uses,source_uses[1:]):
            if prev["hi"]<=nxt["lo"]: continue
            first=ceil_source(prev["sub"][-1]["b"],r["fps"])
            last=floor_source(nxt["sub"][0]["a"],r["fps"])
            if first>last:
                report.setdefault("dialogue_interval_conflicts",[]).append(dict(
                    source=r["path"],fps=float(r["fps"]),earliest_split_frame=first,latest_split_frame=last,
                    previous=group_reference(prev["sub"][-1]),next=group_reference(nxt["sub"][0])))
                raise ValueError(f"{Path(r['path']).name} 的第{prev['sub'][-1]['line']}句与第{nxt['sub'][0]['line']}句"
                                 f"共用源发声区间，切点至少在 {first} 帧却最晚只能在 {last} 帧，无法可靠输出")
            split=min((f for f in range(first,last+1) if not inside_word(r,f)),
                      key=lambda f:abs(2*f-first-last),default=None)
            if split is None:
                edge_reviews.append(dict(source=r["path"],reason="两个已选区间之间没有完整词之间的可用源帧",
                                         previous=group_reference(prev["sub"][-1]),next=group_reference(nxt["sub"][0]),
                                         between_frames=[first,last]))
            prev["hi"]=min(prev["hi"],first if split is None else split)
            nxt["lo"]=max(nxt["lo"],last if split is None else split)
    trim_silent_fragments(runs, report)
    runs=restore_repair_leads(runs,rows,report)
    if lines:
        runs=refine_ranges(runs,lines,report,job=job,work=work)
    runs=remove_covered_actions(runs,report)
    for run in runs:
        if run.pop('unplaced',False):
            report['warnings'].append(Path(run['row']['path']).name+
                ' 没有已匹配剧本对白，保留原声画并按素材次序插入，位置待看')
    retained_sources={item['source'] for item in report['retained_repair_actions']}
    report['warnings'].extend(Path(path).name+(
        ' 保留了修复对白前的原片动作' if path in retained_sources else ' 与已选对白重复，已排除备选')
        for path in repeated_sources)
    report['local_repair_source_ranges'] = [
        dict(source=run['row']['path'],lines=run['repair_lines'],source_frames=[run['lo'],run['hi']])
        for run in runs if 'repair_lines' in run]
    report["trimmed_speech"]=trims
    report["dialogue_short_alternates"] = [
        dict(line=run["sub"][0]["line"], source=run["row"]["path"], source_frames=[run["lo"],run["hi"]],
             speech_seconds=[run["sub"][0]["a"],run["sub"][-1]["b"]])
        for run in runs if run.get("short_alternate")]
    describe_retained_speech(runs, report)
    return runs


def timeline(runs,report,*,lines,job=None,alternate_rows=(),editorial_cues=None):
    from subtitle_timeline import plan_cues
    from performance_bridges import bridge_introductions

    cuts=[]; sections=[]; clock=0
    for run in runs:
        r=run["row"]; lo,hi=run["lo"],run["hi"]
        n=math.floor((hi-lo)*25/r["fps"])
        if n<=0: continue
        a=float(lo/r["fps"]); b=float(hi/r["fps"])
        cuts.append(dict(path=r["path"],source_in_s=a,source_out_s=b,record_start_s=clock/25,record_length_frames=n,
                         source_fps=float(r["fps"]),has_audio=bool(r["wav"]),
                         why=run.get('why') or r["visual"].get("note") or "依据原声边界保留对白及动作反应"))
        sections.append((run,cuts[-1]))
        clock+=n
    cues=plan_cues(job or {},lines,sections,report,alternate_rows=alternate_rows,editorial_cues=editorial_cues)
    if not cues: raise ValueError("未生成可靠字幕")
    bridge=bridge_introductions(sections,lines,cues,editorial_cues,report,job)
    if bridge:
        cuts,retained,clock=bridge
        describe_retained_speech(retained,report)
    return cuts,cues,clock


def _editorial_input(display, anchors, report):
    """Use stable speech groups only for a different layout of exactly the same performance."""
    from itertools import groupby

    def spans(cues):
        for key, group in groupby(cues, key=lambda c:(c['line'],c['source'])):
            items=list(group)
            yield (key, ''.join(c['text'] for c in items),
                   min(c['speech_start_frame'] for c in items),max(c['speech_end_frame'] for c in items),
                   min(c['source_seconds'][0] for c in items),max(c['source_seconds'][1] for c in items))

    try:
        matched=bool(anchors) and list(spans(display))==list(spans(anchors))
    except (KeyError,TypeError,IndexError,ValueError):
        matched=False
    report['editorial_cue_layout']=dict(mode='speech' if matched else 'display',
                                         display_count=len(display),anchor_count=len(anchors),
                                         separate=matched and display!=anchors)
    return anchors if matched else display


def sound(job,work,lines,cues,clock,report,dialogue_segments=None,original_gain_db=-1.5,*,picture=(),rows=(),
          tail_frames=None,include_music=True,include_sfx=True,existing_mix=()):
    from library_selection import bind_originals
    from pipeline_metrics import stage
    from native.state import check_cancel

    if not (include_music or include_sfx):
        raise ValueError('请至少选择配乐或音效')
    for role,notice in job.get('_library_warnings',{}).items():
        if (include_music if role=='music' else include_sfx) and notice not in report.setdefault('warnings',[]):
            report['warnings'].append(notice)
    check_cancel(job,work)
    if include_sfx:
        from music_arrangement import observed_picture
        from sfx_favorites import for_planning, verify_output
        from sound_spotting import plan_editorial

        job=for_planning(job,report)
        image=observed_picture(picture,report)
        with stage(report,'核对剧情转折、人物反应和设计音效的落点'):
            spots=plan_editorial(job,work,lines,cues,image,clock,report,rows=rows,dialogue=dialogue_segments or ())
        # Optional model stages can return a fallback on RuntimeError. A
        # cancellation must never turn this fallback into a resumable plan.
        check_cancel(job,work)
    output=[]
    if include_music:
        from embedded_music import retained_coverage
        from music_score import render_music

        retained=retained_coverage(dialogue_segments or (),report.get('embedded_music',{}).get('segments',()))
        output=render_music(job,work,lines,cues,clock,report,picture=picture,source_rows=rows,
                            retained_music=retained,tail_frames=tail_frames)
        bind_originals(job,output)
        from audio_mix_preview import with_score_clock
        job=with_score_clock(job,report)
        from score_headroom import protect_score
        from music_balance import balance_score
        dialogue = dialogue_segments or ()
        protected = [*dialogue, *existing_mix]
        protect_score(job,work,protected,output,clock,report)
        balance_score(job,work,protected,output,clock,report,cues=cues,dialogue=dialogue)
        check_cancel(job,work)
    if not include_sfx:
        return output
    from editorial_audio import render_editorial
    from sfx_guide import placement_density
    from sound_events import render_events

    with stage(report,'按选中镜头和同期声定位音效'):
        output.extend(render_events(job,work,lines,cues,report.get('story_beats',[]),clock,report,
                                    picture=image,dialogue=dialogue_segments or (),rows=rows,
                                    mix_tracks=[*existing_mix,*output]))
        effects=report['sound_events']
        editorial,receipts=render_editorial(job,work,spots,dialogue_segments or (),[*existing_mix,*output],
                                           effects['events'],clock,report,cues=cues)
        output.extend(editorial)
        effects['events'].extend(receipts)
        # Both entry points share the same scope. Keep production sound intact.
        effects['scope']='narrative_design'
        effects['added']=sum(row['status']=='added' for row in effects['events'])
        effects['source_retained']=sum(row['status']=='source_retained' for row in effects['events'])
    verify_output(job,output)
    bind_originals(job,(row for row in output if row.get('role')=='sfx'))
    placed=[dict(second=round(row['attack_frame']/25,3),kind=row['event_type'],asset_id=row.get('asset_id'),
                 filename=Path(row['library_source']).name) for row in output
            if row.get('sfx_editorial') and not row.get('requires_isolated_a1_check')]
    effects['accent_density']=placement_density(clock/25,placed,model=spots,decisions=receipts)
    return output


def _plan_picture(job,work,rows,groups,lines,report):
    from edit_handles import protect_scene_handles
    protect_scene_handles(rows,groups,lines,report)
    from story_edit import anchor_actions, compose_picture, story_beats
    anchor_actions(job,work,rows,groups,lines,report)
    ranges=build_ranges(rows,groups,report,lines=lines,job=job,work=work)
    anchors=[]
    cuts,cues,clock=timeline(ranges,report,job=job,lines=lines,alternate_rows=rows,editorial_cues=anchors)
    speech=_editorial_input(cues,anchors,report)
    beats=story_beats(lines,speech)
    report['story_beats']=beats
    picture=compose_picture(job,work,rows,groups,cuts,speech,beats,report)
    return cuts,cues,clock,speech,picture


def assemble(job,work,rows,lines,report,*,groups=None):
    unique=[]
    seen=set()
    for r in rows:
        if r["hash"] in seen:
            report["warnings"].append(Path(r["path"]).name+" 与另一份已读取素材内容完全相同，已排除副本")
        else:
            unique.append(r)
            seen.add(r["hash"])
    rows=unique
    if groups is None:
        groups=decisions(rows,lines,report,job=job,work=work)
    if job.get('_api_episode') is not None:
        import api_episode
    if job.get('_api_episode') is not None and api_episode.active(job):
        cuts,cues,clock,speech,picture=api_episode.plan_picture(_plan_picture,job,work,rows,groups,lines,report)
    else:
        cuts,cues,clock,speech,picture=_plan_picture(job,work,rows,groups,lines,report)
    fixes=job.get('_picture_fixes',[])
    if fixes:
        from picture_fixes import revise
        from pipeline_metrics import stage
        with stage(report,'核对已指定的画面修正'):
            picture=revise(picture,job.get('_picture_fix_sources',rows),fixes,Path(job['media']).resolve(),report)
    from dialogue_loudness import normalize_segments
    from embedded_music import annotate
    dialogue=normalize_segments(job,work,[s for s in cuts if s.get('has_audio')],report,cues=speech)
    from pipeline_metrics import stage
    with stage(report,'检查所选同期声是否已有内嵌音乐'):
        dialogue=annotate(job,work,dialogue,rows,report)
    from source_cut_fades import soften_cuts
    soften_cuts(dialogue,rows,report)
    from interior_edit import trace_selections
    trace_selections(rows,picture,dialogue,speech,report)
    tracks=sound(job,work,lines,speech,clock,report,dialogue_segments=dialogue,picture=picture,rows=rows)
    from music_arrangement import tag_picture
    picture=list(tag_picture(picture,report['music_plan']['sections']))
    from subtitle_timeline import finalize_display_cues
    cues=finalize_display_cues(cues,report)
    report.update(actual_subtitle_characters=sum(len(c["text"]) for c in cues),used_segments=len(picture),
                  sources=[dict(path=r["path"],sha256=r["hash"],speech="".join(t[0] for t in r["units"]),
                                script_match=round(r["score"],3),visual=r["visual"]) for r in rows],
                  missing_lines=[i for i in range(1,len(lines)+1) if not any(c["line"]==i for c in cues)])
    return dict(fps=25,segments=picture,dialogue_segments=dialogue,story_beats=report['story_beats'],
                subtitles=cues,audio=tracks,timeline_frames=clock,original_gain_db=0,
                dialogue_loudness=report['dialogue_loudness'],
                warnings=report["warnings"],music_plan=report["music_plan"])
