"""Plan picture-only edits around anchored story turns, in native source frame units."""
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess

from local_evidence import clean, is_api, model_can_use_gpu, save, task_model
from picture_join import hard_cuts, native_range, replacement, seam, silent_windows
import shot_review as review
import shot_cache
import reaction_cache


def story_beats(lines,cues):
    result=[]
    for number,line in enumerate(lines,1):
        matched=[c for c in cues if c['line']==number]
        if matched:
            start=min(c.get('speech_start_frame',round(c['start_s']*25)) for c in matched)
            end=max(c.get('speech_end_frame',round(c['end_s']*25)) for c in matched)
            result.append(dict(line=number,speaker=line['speaker'],text=line['text'],
                               action_before=line.get('action_before',''),scene=line.get('scene',''),
                               record_start_s=start/25,record_end_s=end/25))
            if line.get('transition_before'):
                result[-1]['transition_before']=True
    return sorted(result,key=lambda beat:beat['record_start_s'])


def shot_bounds(row,ffmpeg):
    if row.get('frame_clock_drift'):
        # Converting a presentation timestamp back to a nominal frame index
        # would reintroduce the timing error detected by the source scan.
        return [0,row['n']]
    if row.get('picture_evidence'):
        return sorted({0,row['n'],*(cut['frame'] for cut in row['picture_evidence']['cuts'])})
    cache=row['cache']/'story_cuts_v1.json'
    if cache.is_file():
        return json.loads(cache.read_text(encoding='utf8'))
    # showinfo timestamps are normalized to the start of this source.
    proc=subprocess.run([ffmpeg,'-nostdin','-hide_banner','-i',row['path'],'-map','0:v:0','-an','-vf',
                         "setpts=PTS-STARTPTS,scale=128:144,select='gt(scene,0.22)',showinfo",'-f','null','-'],
                        stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True)
    times=re.findall(rb'pts_time:([0-9.]+)',proc.stderr)
    bounds=sorted({0,row['n'],*(round(float(v)*row['fps']) for v in times)})
    save(cache,bounds)
    return bounds


def superseded_picture_sources(report):
    return {entry['original'] for entry in report.get('dialogue_selection',{}).get('revision_candidates',[])
            if entry['selected_lines'] and any(term in entry['label'] for term in ('脸','面部','年龄'))}


def _reservations(cuts,rows,report,blocked):
    from collections import defaultdict
    by_path={r['path']:r for r in rows}
    occupied=defaultdict(list)
    removed=defaultdict(list)
    for cut in cuts:
        occupied[cut['path']].append(native_range(cut,by_path[cut['path']]))
    for event in report.get('interior_decisions',()):
        if event.get('removed_frames'):
            removed[event['source']].append(tuple(event['removed_frames']))
    for event in (*report.get('performance_choices',()),*report.get('picture_edge_choices',())):
        path=event['source']
        if event.get('kind')=='exclude':
            blocked.add(path)
        elif event.get('kind')=='interior':
            removed[path].append(tuple(event['before']))
        elif event.get('before') and event.get('after'):
            a,b=event['before']
            c,d=event['after']
            if a<c:
                removed[path].append((a,c))
            if d<b:
                removed[path].append((d,b))
    return occupied,removed


def _unused_shots(cuts,rows,report,blocked):
    """Only unused, stable angles. All coordinates here are native [in,out)."""
    from picture_join import frame_count, native_guard
    occupied,removed=_reservations(cuts,rows,report,blocked)
    for row in rows:
        path=row['path']
        if (path in blocked or not row.get('picture_evidence') or row.get('frame_clock_drift')
                or row.get('local_dialogue_repairs') or row.get('unused_reason')
                or row.get('visual',{}).get('silent_use')=='drop'
                or row.get('action_placement') or not row.get('units')):
            continue
        guard=native_guard(row)
        bounds=[0,*hard_cuts(row),row['n']]
        for first,last in silent_windows(row,0,row['n']):
            # A spare handle on an already visible angle is not a new shot.
            lo=max(f for f in bounds if f<=first)
            hi=min(f for f in bounds if f>first)
            if any(a<hi and b>lo for a,b in occupied[path]):
                continue
            first=max(first,lo+guard if lo else 0)
            last=min(last,hi-guard if hi<row['n'] else hi)
            for a,b in sorted(removed[path])+[(row['n']+guard,row['n']+guard)]:
                stop=min(last,a-guard)
                if frame_count(row,stop-first)>=21:
                    yield row,(first,stop),(lo,hi)
                first=max(first,b+guard)
                if first>=last:
                    break


def _same_scene(left,right):
    return bool(left and right and left.get('scene') and left['scene']==right.get('scene')
                and not right.get('transition_before') and left['line']+1==right['line']
                and 0<=right['record_start_s']-left['record_end_s']<=3)


def _matching_voice(row,group):
    """A second take needs explicit words, not a shared character or a nearby filename."""
    if row is group['row']:
        return group['a'],group['b']
    text=clean(group['text'])
    if len(text)<4:
        return None
    if group.get('script_start') is None or group.get('script_end') is None:
        return None
    positions=range(group['script_start'],group['script_end'])
    if len(positions)!=len(text):
        return None
    mapping=row.get('map',{})
    hits=[(c,mapping[k]) for c,k in zip(text,positions) if k in mapping]
    if (len(hits)<.8*len(text) or sum(c==row['units'][j][0] for c,j in hits)<.75*len(text)
            or any(not 0<b[1]-a[1]<=2 for a,b in zip(hits,hits[1:]))):
        return None
    return row['units'][hits[0][1]][1],row['units'][hits[-1][1]][2]


def _nearby_angle(row,window,group,neighbors):
    """Require an uninterrupted link to this line or the adjoining turn on screen."""
    from picture_join import spoken
    fps=row['fps']
    first,last=window
    voice=_matching_voice(row,group)
    if voice:
        a,b=voice
        if last<=a*fps and a*fps-last<=fps*3 and not spoken(row,last,math.floor(a*fps)):
            return '本句前的独立机位' if row is group['row'] else '同句备选的前镜'
        if first>=b*fps and first-b*fps<=fps*3 and not spoken(row,math.ceil(b*fps),first):
            return '本句后的独立机位' if row is group['row'] else '同句备选的后镜'
    for neighbor,prior in neighbors:
        if neighbor and neighbor['path']==row['path']:
            lo,hi=native_range(neighbor,row)
            if prior and 0<=first-hi<=fps and not spoken(row,hi,first):
                return '同场上句后的独立机位'
            if not prior and 0<=lo-last<=fps and not spoken(row,last,lo):
                return '同场下句前的独立机位'
    return None


def _distinct_join(join, same_source):
    if not join or join['same_framing'] or join['kind'] in {'same_composition_jump','repeat_at_join'}:
        return False
    if join['kind']!='picture_backtrack':
        return join['kind']=='natural_cut'
    # join_evidence marks *any* reverse seek within one file as a backtrack.
    # Only consider a different, wholly unused hard-cut angle, and still
    # require the model to rule out a repeated action and changes of state.
    return (same_source and join.get('source_gap_frames',0)<-1
            and not join.get('rewind_match_lag_frames') and join['composition_distance']>=.101)


_TURN, _DETAIL = review.TURN, review.DETAIL


def _reaction_window(cut,group,beat,next_beat):
    """Place the cut after an audible cue within a single original camera angle."""
    row=group['row']
    fps=row['fps']
    first,last=native_range(cut,row)
    at=round(cut['record_start_s']*25)
    def record(seconds):
        return at+math.ceil((float(seconds)-cut['source_in_s'])*25-1e-6)
    units=[(text,record(stop)) for text,start,stop in row['units']
           if group['a']-1e-6<=start<stop<=group['b']+1e-6]
    if not units:
        return
    # Reserve the opening of the line and never reveal an object before
    # the actual words naming it. Use a later caption group on a long line.
    onset=record(group['a'])
    end=round(beat['record_end_s']*25)
    # A trigger on the LAST word cannot fit a 21-frame reaction in an
    # allowance of 20 frames. A quiet, unprotected release can carry it.
    limit=end+25
    if next_beat:
        limit=min(limit,round(next_beat['record_start_s']*25)-3)
    if (group.get('protected_tail') is not None or (next_beat and
            (next_beat.get('action_before') or not _same_scene(beat,next_beat)))):
        limit=min(limit,end)
    for _,a,b in row['units']:
        if a<b and record(a)>=end:
            limit=min(limit,record(a)-2)
            break
    text=''.join(c for c,_ in units)
    clue=_DETAIL.search(text) or review.IDENTITY.search(text) or _TURN.search(text)
    k=clue.end() if clue else min(len(text),max(2,len(text)//3))
    for chars,trigger in units:
        k-=len(chars)
        if k<=0:
            break
    low=max(trigger,onset+6,round(beat['record_start_s']*25)+10)
    # Do not displace a different speaker or the following stage direction.
    tail=25 if trigger>=end-2 else 20
    high=min(limit,record(group['b'])+tail)
    bounds=[first,*[f for f in hard_cuts(row) if first<f<last],last]
    for a,b in zip(bounds,bounds[1:]):
        start=max(low,record(a/fps)+14)
        stop=min(high,record(b/fps)-14)
        if stop-start>=21 and start-trigger<=16 and start<=record(group['b'])+4:
            return (start,stop)


def shot_candidates(cuts,rows,groups,beats,report,*,context=None):
    from performance_edit import covers_action
    by_path={r['path']:r for r in rows}
    by_line={beat['line']:i for i,beat in enumerate(beats)}
    bridged={entry[key] for entry in report.get('performance_bridges',()) for key in ('source','previous')}
    blocked=bridged | superseded_picture_sources(report)
    pool=list(_unused_shots(cuts,rows,report,blocked))
    scenes={path:set() for path in by_path}
    recorded,references=context or review.words_and_turns(cuts,groups,beats,report)
    for group in groups:
        if group['line'] in by_line:
            scenes[group['row']['path']].add(beats[by_line[group['line']]].get('scene'))
    rejected=report.setdefault('picture_candidate_constraints',{})

    def exclude(reason):
        rejected[reason]=rejected.get(reason,0)+1

    if not pool:
        exclude('没有独立、无对白且未用过的稳定机位')
        return
    for i,cut in enumerate(cuts):
        own=by_path[cut['path']]
        if (not own.get('picture_evidence') or not cut.get('has_audio') or cut['path'] in blocked or own.get('frame_clock_drift')
                or own.get('local_dialogue_repairs') or own.get('action_placement')):
            continue
        prev=cuts[i-1] if i else None
        nxt=cuts[i+1] if i+1<len(cuts) else None
        for g in groups:
            if (g['row'] is not own or g['line'] not in by_line
                    or g['a']<cut['source_in_s']-1e-6 or g['b']>cut['source_out_s']+1e-6):
                continue
            if not recorded.get(g['line']):
                exclude('台词位置或原声内容尚待复核')
                continue
            if own.get('untimed') and (g.get('script_start') is None or g.get('script_end') is None
                    or any(g['script_start']<=k<g['script_end'] for k in own['untimed'])):
                exclude('本句存在未定位字音')
                continue
            pos=by_line[g['line']]
            beat=beats[pos]
            before=beats[pos-1] if pos else None
            after=beats[pos+1] if pos+1<len(beats) else None
            if not beat.get('scene') or beat.get('transition_before') or g.get('entry_action'):
                continue
            if not _same_scene(before,beat):
                before=None
            following=after if _same_scene(beat,after) else None
            neighbors=[]
            for neighbor,context,prior in ((prev,before,True),(nxt,following,False)):
                if not neighbor or not context:
                    continue
                near=by_path[neighbor['path']]
                adjacent=[x for x in groups if x['row'] is near and x['a']>=neighbor['source_in_s']-1e-6
                          and x['b']<=neighbor['source_out_s']+1e-6]
                if adjacent and adjacent[-1 if prior else 0]['line']==context['line']:
                    neighbors.append((neighbor,prior))
            bounds=_reaction_window(cut,g,beat,after)
            if not bounds:
                continue
            for row,window,shot in pool:
                if scenes[row['path']] - {beat['scene']}:
                    continue
                mode=_nearby_angle(row,window,g,neighbors)
                if not mode:
                    continue
                parts=replacement(cut,own,row,bounds[0]/25,window,record_window=bounds)
                if not parts:
                    exclude('接入或接回会破坏同期位置或产生残镜')
                    continue
                left,clip,right=parts
                if covers_action(own,cut,clip):
                    exclude('原镜有连续动作，保留其起落和口型')
                    continue
                incoming,outgoing=left[-1],right[0]
                joins=(seam(incoming,clip,by_path),seam(clip,outgoing,by_path))
                if not all(_distinct_join(j,row is own) for j in joins):
                    exclude('进出至少一侧视角过近或动作倒跳')
                    continue
                # Quote only words heard by the first frame of the overlay.
                at=review.start(clip)
                heard=review.heard(recorded,beat['line'],at)
                if len(clean(heard))<2 and not (before or beat.get('action_before')):
                    continue
                movement=review.local_change(row,*native_range(clip,row))
                if movement is None or not review.original_safe(own,native_range(incoming,own)[1],native_range(outgoing,own)[0]):
                    exclude('逐帧证据缺失、表演发生变化或跨镜')
                    continue
                ref=review.listener(beat,(before,following),references)
                if not ref and row is not own:
                    ref=review.listener(beat,(before,following),references,preferred=row['path'])
                if not _DETAIL.search(heard) and not (ref and movement['response']):
                    exclude('未听到具体物名，也没有可与参照核对的听者变化')
                    continue
                current=dict(beat,heard=heard,prior=review.heard(recorded,before['line'],at)[-90:] if before else '',
                             prior_recent=bool(before and at-round(before['record_end_s']*25)<=30),
                             following=following['text'][:90] if following else '',
                             previous_speaker=before['speaker'] if before else '',
                             next_speaker=following['speaker'] if following else '',
                             donor_shot=shot,source_relation=mode,listener=ref,movement=movement)
                yield i,parts,current,mode,incoming,outgoing,joins


def strip_frames(ffmpeg,file,start,end):
    from PIL import Image
    # Actual pictures nearest four interior timestamps, no scene-crossing extrapolation.
    result=Image.new('RGB',(4*144,208))
    # Four seeks per shot are expensive for long GOPs. On ordinary CFR
    # footage decode once and stop at the fourth frame. Keep the ffmpeg
    # fallback for rotated material and runtimes without the optional reader.
    try:
        import av
        with av.open(str(file)) as source:
            stream=source.streams.video[0]
            if stream.average_rate and stream.sample_aspect_ratio in (None,1):
                origin=stream.start_time or 0
                base=float(stream.time_base)
                source.seek(origin+int(start/base),stream=stream)
                times=[start+(end-start)*fraction for fraction in (.08,.34,.62,.90)]
                index=0
                for frame in source.decode(stream):
                    if frame.pts is None or getattr(frame,'rotation',0):
                        break
                    time=(frame.pts-origin)*base
                    if time >= end:
                        break
                    if time+1e-6 < times[index]:
                        continue
                    factor=min(144/frame.width,208/frame.height)
                    width,height=max(1,round(factor*frame.width)),max(1,round(factor*frame.height))
                    scaled=frame.reformat(width=width,height=height,format='rgb24').to_image()
                    result.paste(scaled,(144*index+(144-width)//2,(208-height)//2))
                    index+=1
                    if index==4:
                        return result
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError, IndexError):
        pass
    for i,f in enumerate((.08,.34,.62,.90)):
        t=start+(end-start)*f
        raw=subprocess.check_output([ffmpeg,'-nostdin','-v','error','-ss',f'{t:.6f}','-i',file,
             '-map','0:v:0','-an','-frames:v','1','-vf',
             'scale=144:208:force_original_aspect_ratio=decrease,pad=144:208:(ow-iw)/2:(oh-ih)/2',
             '-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1'])
        if len(raw)!=144*208*3: raise ValueError('局部候选镜头缺少可读画面')
        result.paste(Image.frombytes('RGB',(144,208),raw),(i*144,0))
    return result


def compare_bridge(request, job, row, windows, action):
    """Select between two physical cuts. The model cannot write times or move dialogue."""
    from PIL import Image,ImageDraw
    board=Image.new('RGB',(576,224*3))
    draw=ImageDraw.Draw(board)
    for y,((a,b),label) in enumerate(zip(windows,('A BEFORE','B MOTION','C NEXT SHOT'))):
        draw.text((4,y*224+1),label,fill='white')
        board.paste(strip_frames(job['ffmpeg'],row['path'],float(a/row['fps']),float(b/row['fps'])),(0,y*224+16))
    buf=io.BytesIO()
    board.save(buf,'JPEG',quality=88)
    prompt=('三行原片按 A B C 顺序，每行四帧从左到右。A 和 B 连续，B 末帧直接切 C 首帧。'
            '逐项观察同一件物品。a_object 用下方动作原文的名词写物品名，无则写无。'
            'b_observed 分别描述 B 末帧、C 首帧哪一面朝上或开合状态。'
            '为 A 末帧、B 末帧、C 首帧各填一个可见物理状态。front 是屏幕面或正面朝上，back 是后盖或背面朝上，'
            '无论亮屏与否。open 为打开，closed 为合上。物件不同、看不清、只有人物、其他情形填 unknown。'
            'f_place 描述 B 末和 C 首是否为同一物品处于相同地点。'
            'g_rest 描述 B 最后一帧、C 第一帧物体是否都已在平面上放稳。均已放稳选 resting，有一边仍在被翻转、'
            '举动或交接选 moving，看不准选 unclear。只观察物品本身，手是否在附近不算。'
            '只记录可见事实。邻近动作 '+action[:140])
    state=dict(type='string',enum=['front','back','open','closed','unknown'])
    props=dict(a_object=dict(type='string',maxLength=12),b_observed=dict(type='string',maxLength=40),
               c_end_a=state,d_end_b=state,e_start_c=state,
               f_place=dict(type='string',enum=['same','different','unclear']),
               g_rest=dict(type='string',enum=['resting','moving','unclear']))
    schema=dict(type='object',properties=props,additionalProperties=False,required=list(props))
    return shot_cache.answer(request,job,dict(messages=[dict(role='user',content=[
        dict(type='text',text=prompt),dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+
        base64.b64encode(buf.getvalue()).decode()))])],temperature=0,max_tokens=190,
        chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_schema',
        json_schema=dict(name='object_continuity',strict=True,schema=schema))))


def _picture_payload(job,original,overlay,beat,incoming,outgoing):
    from PIL import Image,ImageDraw
    length=overlay['record_length_frames']/25
    a=original['source_in_s']+overlay['record_start_s']-original['record_start_s']
    end=min(a+length,original['source_out_s'])
    if incoming and outgoing and incoming['path']==original['path']==outgoing['path']:
        a,end=incoming['source_out_s'],outgoing['source_in_s']
    strips=[('2 ORIGINAL SPEAKER',original['path'],a,end),
            ('3 CANDIDATE',overlay['path'],overlay['source_in_s'],overlay['source_out_s'])]
    if incoming:
        b=incoming['source_out_s']
        strips.insert(0,('1 INCOMING',incoming['path'],max(incoming['source_in_s'],b-.48),b))
    if outgoing:
        b=outgoing['source_in_s']
        strips.append(('4 OUTGOING',outgoing['path'],b,min(outgoing['source_out_s'],b+.48)))
    reference=beat.get('listener')
    if reference:
        strips.append(('5 REFERENCE ONLY',reference['path'],reference['source_in_s'],reference['source_out_s']))
    board=Image.new('RGB',(576,226*len(strips)))
    draw=ImageDraw.Draw(board)
    for i,(label,path,a,b) in enumerate(strips):
        y=i*226
        draw.text((4,y+2),label,fill='white')
        board.paste(strip_frames(job['ffmpeg'],path,a,b),(0,y+17))
    buf=io.BytesIO(); board.save(buf,'JPEG',quality=86)
    prompt=('短剧仅改画面，原声连续。每行四帧从左到右，原剪1→2→4，备选1→3→4。第5行若有，仅核对听者身份，不入剪。'
            '2行若会损失重读口型、神情转折、视线变化、动作起落、道具、停顿或伏笔，original填protect。'
            '普通说话且没有这些损失填safe，看不清填uncertain。保护、存疑、收益相当一律keep。'
            '检查1末→3首、3末→4首的视线方向、人物在场位置、物件状态和动作顺序。换人或变景别本身不算跳轴。'
            '合理正反打允许切回发言者。视线和空间明确一致填coherent。只有可见矛盾、穿帮、倒跳才填jump，存疑填uncertain。'
            '第3行只取明确增益。发言人正脸、开口、重复动作、空镜、仅闭口不动均keep。闭口或纯物件填silent。'
            'reaction须是与第5行同一听者，reference填match，写明受哪句触发、神态从何种状态变为什么。'
            'detail须显示已说到的具体物件的新细节，reference填object，cause和note都写出同一物名。'
            'visible_text只抄第3行实际可辨认的关键文字，否则空串，不得靠猜测补全屏幕。'
            'cause摘录切入前已听到的原声2至16字。人物反应不得早于触发词，物件不得展示后文才发生的结果。'
            '仅当未提前泄露才填known。整句和下句仅作资料，不能作为触发。'
            '切入和接回均合适填fits。若新信息已确认且唯一问题是过早切入或过晚接回，保留reaction或detail并填enter_later或return_earlier。'
            'note简述新增事实与两侧可见证据，勿复述剧情。' + beat.get('timing_instruction','') +
            ('第5行是同场相邻台词的画面。' if reference else '本次没有听者参照，不能选reaction。') +
            '场景 '+beat['scene']+'。上句 '+beat['previous_speaker']+' '+beat['prior']+'。此前动作 '+beat.get('action_before','')[-120:]+
            '。当前发声人 '+beat['speaker']+('。截至反应开始已经听到 ' if beat.get('split_kind')=='J' else '。截至切入已经听到 ')+beat['heard'][-100:]+
            '。整句 '+beat['text'][:120]+'。下句 '+beat['next_speaker']+' '+beat['following']+'。候选来源 '+beat['source_relation'])
    edge=dict(type='string',enum=['clear_cut','jump','uncertain'])
    fields=dict(original=dict(type='string',enum=['protect','safe','uncertain']),
                subject=dict(type='string',enum=['listener','object','speaking_actor','uncertain']),
                cause=dict(type='string',maxLength=16),entry=edge,exit=edge,
                axis=dict(type='string',enum=['coherent','crossed','uncertain']),
                reference=dict(type='string',enum=['match','object','different','uncertain']),
                lips=dict(type='string',enum=['silent','speaking','uncertain']),
                reveal=dict(type='string',enum=['known','future','uncertain']),
                visible_text=dict(type='string',maxLength=28),
                timing=dict(type='string',enum=['fits','enter_later','return_earlier','uncertain']),
                note=dict(type='string',minLength=1,maxLength=shot_cache.PICTURE_NOTE_LIMIT),
                choice=dict(type='string',enum=['reaction','detail','keep']))
    schema=dict(type='object',additionalProperties=False,required=list(fields),properties=fields)
    return dict(messages=[dict(role='user',content=[
        dict(type='text',text=prompt),dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()))])],
        temperature=0,max_tokens=480,response_format=dict(type='json_schema',json_schema=dict(name='picture_cutaway',strict=True,schema=schema)),
        chat_template_kwargs=dict(enable_thinking=False))


def compare(request,job,original,overlay,beat,incoming,outgoing):
    return shot_cache.answer(request,job,_picture_payload(job,original,overlay,beat,incoming,outgoing))


def _reusable_picture(verdict,beat):
    return verdict['choice']=='keep' or (not review.evidence_reason(verdict,beat) and _grounded_picture(verdict,beat))


def _grounded_picture(verdict,beat):
    if (verdict.get('original')!='safe' or verdict.get('entry')!='clear_cut'
            or verdict.get('exit')!='clear_cut' or not isinstance(verdict.get('note'),str)
            or not verdict['note'].strip()):
        return False
    cause=clean(verdict.get('cause') or '')
    if not 2<=len(cause)<=16:
        return False
    spoken=cause in clean(beat['heard'][-100:]) or cause in clean(beat['prior'])
    pair=verdict.get('choice'),verdict.get('subject')
    if pair==('reaction','listener'):
        return spoken
    return (pair==('detail','object') and (spoken or cause in clean(beat.get('action_before','')[-120:]))
            and cause in clean(verdict['note']))


def open_story_model(stack,job,work):
    use_gpu=model_can_use_gpu(job)
    try:
        return stack.enter_context(task_model(job,work,use_gpu))
    except (OSError,RuntimeError,subprocess.SubprocessError):
        if not use_gpu or job.get('model_profile'):
            raise
        return stack.enter_context(task_model(job,work,False))


def _retime(item, cuts, by_path, timing, words):
    """Try a single nested alternative. Never move an overlay earlier, reuse
    the original decision, or consume a second slot ahead of other turns."""
    from performance_edit import covers_action
    from shot_continuity import _unpack
    import numpy as np
    index,parts,beat,mode = item[:4]
    old = parts[1]
    cut = cuts[index]
    row,donor = by_path[cut['path']],by_path[old['path']]
    start,stop = review.start(old),review.end(old)
    for margin in (3,4,2):
        bounds = (start+margin,stop) if timing=='enter_later' else (start,stop-margin)
        if bounds[1]-bounds[0]<21:
            continue
        adjusted = replacement(cut,row,donor,bounds[0]/25,native_range(old,donor),record_window=bounds)
        if not adjusted:
            continue
        left,clip,right = adjusted
        if not left or not right or covers_action(row,cut,clip):
            continue
        incoming,outgoing = left[-1],right[0]
        joins = seam(incoming,clip,by_path),seam(clip,outgoing,by_path)
        if not all(_distinct_join(j,row is donor) for j in joins):
            continue
        movement = review.local_change(donor,*native_range(clip,donor))
        if not movement or (beat['movement']['response'] and not movement['response']):
            continue
        stop_new=native_range(clip,donor)[1]
        stop_old=native_range(old,donor)[1]
        if stop_new<stop_old:
            tail=_unpack(donor['picture_evidence']['_signature'],donor['n'])[stop_new-1:stop_old,:864]
            if np.max(np.ptp(tail,axis=0))>18:
                continue
        revised = dict(beat,heard=review.heard(words,beat['line'],review.start(clip)),movement=movement,
                       retimed_from=[start,stop], timing_instruction='独立比较当前版本，若时机仍不理想则保留原剪。')
        return index,adjusted,revised,mode,incoming,outgoing,joins


def _observation(item, original, verdict, reason, by_path):
    _,parts,beat,mode,incoming,outgoing,joins = item
    clip = parts[1]
    first,last = native_range(clip,by_path[clip['path']])
    a,b = native_range(original,by_path[original['path']])
    if incoming['path']==original['path']:
        a = native_range(incoming,by_path[original['path']])[1]
    if outgoing['path']==original['path']:
        b = native_range(outgoing,by_path[original['path']])[0]
    return dict(mode=mode,line=beat['line'],source=clip['path'],source_in_s=clip['source_in_s'],
                source_out_s=clip['source_out_s'],source_frames=[first,last],source_fps=clip['source_fps'],
                original_source=original['path'],original_frames=[a,b],
                original_in_s=float(a/by_path[original['path']]['fps']),original_out_s=float(b/by_path[original['path']]['fps']),
                record_start_s=clip['record_start_s'],record_length_frames=clip['record_length_frames'],
                joins=joins,accepted=False,reason=reason,heard=beat['heard'],source_shot=list(beat['donor_shot']),
                listener_reference=beat.get('listener'),movement=beat['movement'],
                retimed_from=beat.get('retimed_from'),**verdict)


def compose_picture(job,work,rows,groups,cuts,cues,beats,report):
    from shot_suggestions import suggestions
    from collections import deque
    from contextlib import ExitStack
    from local_evidence import model_identity
    dialogue=cuts
    if report.get('performance_bridges'):
        from performance_bridges import apply_picture_bridges
        cuts=apply_picture_bridges(cuts,report['performance_bridges'])
    report['picture_edits']=[]
    report['picture_candidates']=[]
    report['picture_suggestions']=[]
    report['picture_model_checks']=0
    limit=report['picture_review_limit']=7 if job.get('analysis_mode') in ('thorough','ultra') else 3
    report['picture_budget_skipped']=[]
    report['picture_candidate_windows']=0
    report['picture_candidate_constraints']={}
    report['superseded_picture_sources']=sorted(superseded_picture_sources(report))
    if not cuts or not all(k in job for k in ('ffmpeg','model_root')):
        return cuts
    report['source_shot_boundaries']={row['path']:shot_bounds(row,job['ffmpeg'])
                                      for row in rows if row.get('picture_evidence')}
    context=review.words_and_turns(dialogue,groups,beats,report)
    candidates=list(shot_candidates(cuts,rows,groups,beats,report,context=context))
    candidates.extend(suggestions(cuts,rows,beats,report,context))
    report['picture_candidate_windows']=len(candidates)
    if not candidates:
        return cuts
    primary,backup=review.distinct_beats(candidates)
    queue=deque(primary)
    backup=deque(backup)
    retries=deque()
    proposed={}
    advice=[]
    by_path={row['path']:row for row in rows}
    identities={row['path']:row.get('hash') or (row.get('picture_evidence') or {}).get('_source_key')
                for row in rows}
    profile=job.get('model_profile')
    local=bool(profile) and not is_api(profile)
    with ExitStack() as stack:
        request=model=None
        opening=False
        def open_request():
            nonlocal request,opening
            if request is None:
                opening=True
                request=open_story_model(stack,shot_cache.decision_job(job),work)
                opening=False
            return request

        while queue or retries or backup:
            item=queue.popleft() if queue else retries.popleft() if retries else backup.popleft()
            index,parts,beat,mode,incoming,outgoing,joins=item
            if index in proposed:
                continue
            before,clip,after=parts
            issue=review.verify_cues(cues,cuts[index],clip,beat)
            if issue:
                counts=report['picture_candidate_constraints']
                counts[issue]=counts.get(issue,0)+1
                continue
            if report['picture_model_checks']>=limit:
                report['picture_budget_skipped'].append(dict(line=beat['line'],source=clip['path'],
                                                               priority=review.priority(item)[0],mode=mode))
                continue
            report['picture_model_checks']+=1
            try:
                if model is None:
                    model=model_identity(Path(job['model_root']),job.get('model_profile'),job=job)
                if local:
                    inputs=(cuts[index],clip,beat,incoming,outgoing)
                    verdict=reaction_cache.decide(job,work,by_path,model,inputs,_picture_payload,
                                                  open_request,_reusable_picture,report)
                else:
                    # Preserve existing per-job API receipts and authorization checks.
                    reference=(beat.get('listener') or {}).get('path')
                    key=json.dumps([9,shot_cache.PICTURE_NOTE_LIMIT,model,identities[clip['path']],identities[cuts[index]['path']],identities.get(reference),
                                    cuts[index],clip,incoming,outgoing,beat],sort_keys=True,ensure_ascii=False)
                    cache=work/('reaction_'+hashlib.sha256(key.encode()).hexdigest()[:20]+'.json')
                    verdict=shot_cache.restore(cache,work,profile,shot_cache.picture)
                    if verdict is None:
                        verdict=compare(open_request(),job,cuts[index],clip,beat,incoming,outgoing)
                        if isinstance(verdict,dict) and shot_cache.picture(verdict):
                            if not review.evidence_reason(verdict,beat) or verdict['choice']=='keep':
                                shot_cache.store(cache,verdict,shot_cache.picture)
                if (not isinstance(verdict,dict) or not all(isinstance(v,str) for v in verdict.values())
                        or set(verdict)!={'original','subject','cause','entry','exit','note','choice',
                                          'axis','reference','lips','reveal','visible_text','timing'}):
                    raise ValueError('缺少可核对的画面取舍依据')
                reason=review.evidence_reason(verdict,beat)
                if not reason and not shot_cache.picture(verdict):
                    reason='判断触顶、存疑或字段不完整'
                if not reason and not _grounded_picture(verdict,beat):
                    reason='原剪保护或新增信息不足'
                observation=_observation(item,cuts[index],verdict,reason,by_path)
                report['picture_candidates'].append(observation)
                if reason:
                    continue
                timing=verdict['timing']
                if timing!='fits':
                    observation['reason']='候选有新增信息，但现有切入或接回时机不稳'
                    if (timing in ('enter_later','return_earlier') and not beat.get('split_kind')
                            and not beat.get('retimed_from')):
                        retry=_retime(item,cuts,by_path,timing,context[0])
                        if retry:
                            retries.append(retry)
                    continue
                if beat.get('split_kind'):
                    observation.update(applied=False,kind=beat['split_kind'],trigger_limit_frame=beat['trigger_limit_frame'],
                                       reason=mode+'。'+verdict['note']+'。仅供参考，原剪未变')
                    advice.append((item,observation))
                    continue
                proposed[index]=(item,observation)
            except (KeyError,ValueError,TypeError,IndexError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
                if job.get('_cancel_file'):
                    from native.state import check_cancel
                    check_cancel(job,work)
                report['warnings'].append('候选画面未核实，沿用同期镜头：'+str(exc))
                # A local board can fail before the lazy client is needed.
                # Preserve the remaining candidates unless the client itself failed.
                if request is None and (not local or model is None or opening):
                    break
    chosen={}
    occupied={(c['path'],*native_range(c,by_path[c['path']])) for c in (*dialogue,*cuts)}
    for index,(item,observation) in sorted(proposed.items()):
        _,(before,clip,after),beat,mode,*_=item
        reason=review.verify_return(item,cuts,by_path,cues,occupied)
        if reason:
            observation['reason']=reason
            continue
        clip['why']=('道具细节' if observation['choice']=='detail' else '听者反应')+' · '+mode+'。'+observation['note']
        occupied.add((clip['path'],*native_range(clip,by_path[clip['path']])))
        chosen[index]=[*before,clip,*after]
        observation.update(accepted=True,reason=clip['why'],return_verified=True)
        report['picture_edits'].append(observation)
    for item,observation in advice:
        index,_,beat=item[:3]
        neighbor=index-1 if beat['split_kind']=='J' else index+1
        if index in chosen or neighbor in chosen:
            observation['reason']='相邻镜头已采用其他特写，撤下基于原剪的错切建议'
        else:
            report['picture_suggestions'].append(observation)
    return [s for i,cut in enumerate(cuts) for s in chosen.get(i,[cut])]

def _observed_action(verdict, available):
    """Bind a visible, distinctive cue rather than trusting a guessed line number."""
    observed=verdict.get('observed')
    if (not isinstance(observed,list) or not observed or verdict.get('role')!='unsure'
            or verdict.get('line') or verdict.get('shot') or verdict.get('end_shot')):
        # Lexical evidence can resolve an abstention. It cannot displace
        # the model's explicit choice of a shot or a rejected take.
        return verdict
    from cut_decisions import word_stops
    from performance_edit import _ACTION
    generic={'男子','女子','男人','女人','一人','一名','一个','有人','另一','同学','大家','桌边','对面','前方',
             '年轻','深色','浅色','白色','黑色','双手','左手','右手','视线','随后','拿起','拿着','坐在','站在',
             '起身','站立','打开','关上','看向','低头','抬头','放下','离开','转身','走向','举起','抬起','取出'}
    anchors={}
    for shot,text in enumerate(observed,1):
        if not isinstance(text,str):
            return verdict
        stops=[0,*sorted(word_stops(text))]
        for a,b in zip(stops,stops[1:]):
            word=text[a:b]
            if not 2<=len(word)<=6 or word in generic or clean(word)!=word:
                continue
            hits=[n for n,action in available.items() if word in action]
            if len(hits)==1:
                # The object and a matching action must belong to the same
                # visible clause. A nearby static object proves no handling.
                def verbs(description):
                    return {v.group() for part in re.split(r'[，,、。；;！!?？]',description) if word in part
                            for v in _ACTION.finditer(part.replace(word,''))}
                if verbs(text) & verbs(available[hits[0]]):
                    anchors.setdefault(hits[0],set()).add(shot)
    if len(anchors)!=1:
        return verdict
    line,shots=next(iter(anchors.items()))
    first,last=min(shots),max(shots)
    if last-first>=3 or len(shots)!=last-first+1:
        return verdict
    return dict(verdict,role='match',line=line,shot=first,end_shot=last)


def anchor_actions(job,work,rows,groups,lines,report):
    """Locate a silent action by its visible shot and script beat before ordering the assembly."""
    selected={g['row']['path'] for g in groups}
    silent=[r for r in rows if r['path'] not in selected and not r['units'] and not r.get('frame_clock_drift')]
    if not silent or not all(k in job for k in ('ffmpeg','model_root')): return
    available={}
    for index,g in enumerate(groups):
        n=g['line']
        if index and groups[index-1]['line']==n: continue
        if index and groups[index-1]['row'] is g['row'] and groups[index-1]['b']>g['a']: continue
        action=lines[n-1].get('action_before','')
        if action: available[n]=action[-170:]
    if not available: return
    from contextlib import ExitStack
    from PIL import Image,ImageDraw
    from local_evidence import model_identity, is_api
    remote=is_api(job.get('model_profile'))
    report['action_placements']=[]
    with ExitStack() as stack:
        request=None
        for row in silent:
            if remote and row['visual'].get('silent_use')=='drop':
                continue
            try:
                bounds=shot_bounds(row,job['ffmpeg'])
                windows=[(a,b) for a,b in zip(bounds,bounds[1:]) if (b-a)/row['fps']>=.5]
                if not windows: continue
                if len(windows)>8:
                    windows=[windows[round(i*(len(windows)-1)/7)] for i in range(8)]
                # Only the displayed, labelled continuous shot may be used.
                model=model_identity(Path(job['model_root']),job.get('model_profile'),job=job)
                key=json.dumps([3 if remote else 6,model,available,windows,row.get('hash') or row['path'],
                                str(row['fps'])],ensure_ascii=False,sort_keys=True)
                cache=row['cache']/('action_'+hashlib.sha256(key.encode()).hexdigest()[:16]+'.json')
                def complete(result):
                    return shot_cache.action(result,remote,windows,available)
                verdict=shot_cache.restore(cache,work,job.get('model_profile'),complete)
                if verdict is None:
                    if request is None:
                        request=open_story_model(stack,shot_cache.decision_job(job),work)
                    board=Image.new('RGB',(576,224*len(windows)))
                    draw=ImageDraw.Draw(board)
                    for i,(a,b) in enumerate(windows):
                        draw.text((2,i*224),str(i+1),fill='white')
                        board.paste(strip_frames(job['ffmpeg'],row['path'],float(a/row['fps']),float(b/row['fps'])),(0,i*224+16))
                    payload=io.BytesIO();board.save(payload,'JPEG',quality=82)
                    prompt=('为没有识别到对白的短剧原素材选段。按行从上到下是镜头编号，每行四帧从左到右是动作过程。'
                            '看人物做了什么、道具状态在何时改变、表情与视线有何回应。避免以没有台词为由删掉关键反应、'
                            '交接、揭示、出入场或建立场景。先在 a1、a2 等逐行各写 6 到 12 个中文字，仅写动作和具体物品。'
                            '每行都只写这一行直接看见的事，不写背景、长相、衣服、人物姓名或镜头编号。'
                            '再找与画面最吻合的一项剧本动作编号 b_line。每个编号包含多件事，能独特对应其中一件就够了，'
                            '不需要整句的所有动作都发生。人物姓名不确定但独特动作明确也可匹配。明确对应选 c_role=match。'
                            '从起势镜头 d_shot 到动作落点 e_end，单镜两者相等。最多选连续三镜。选择一次完整表演，去掉重拍、'
                            '无关尾镜和景别重复。不靠衣着猜身份。明确是打板或摄影失误选 reject，不确定或只有普通站立选 unsure。'
                            '后两类的所有编号都填0。剧本动作编号 '+json.dumps(available,ensure_ascii=False))
                    shot_id=dict(type='integer',enum=[0,*range(1,len(windows)+1)])
                    props={f'a{i+1}':dict(type='string',maxLength=22) for i in range(len(windows))}
                    props.update(b_line=dict(type='integer',enum=[0,*available]),
                                 c_role=dict(type='string',enum=['match','reject','unsure']),d_shot=shot_id,e_end=shot_id)
                    if remote:
                        # Keep the existing provider schema, model identity and cache contract.
                        prompt=('每行四帧是同一编号镜头。只有当镜头行里实际可辨的动作/物件/角色关系明确对应下列某项独特剧本动作，'
                                '才选择该镜头shot及动作编号line。普通站立、难以确认人物、没有对应动作都选0。不要凭衣着猜身份。'
                                '给出简短可见证据note。'+json.dumps(available,ensure_ascii=False))
                        props=dict(shot=shot_id,line=dict(type='integer',enum=[0,*available]),note=dict(type='string',maxLength=50))
                    schema=dict(type='object',additionalProperties=False,required=list(props),properties=props)
                    seen=shot_cache.answer(request,job,dict(messages=[dict(role='user',content=[
                        dict(type='text',text=prompt),dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+
                             base64.b64encode(payload.getvalue()).decode()))])],temperature=0,max_tokens=200,
                        chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_schema',
                        json_schema=dict(name='action_match',strict=True,schema=schema))))
                    if 'shot' in seen and 'note' in seen and 'line' in seen:
                        verdict=seen
                    else:
                        observed=[seen[f'a{i+1}'] for i in range(len(windows))]
                        verdict=dict(note=' / '.join(observed),line=seen['b_line'],role=seen['c_role'],
                                     shot=seen['d_shot'],end_shot=seen['e_end'],observed=observed)
                    shot_cache.store(cache,verdict,complete)
                if not isinstance(verdict,dict) or not verdict.get('note'):
                    continue
                verdict=_observed_action(verdict,available)
                shot=verdict.get('shot',0)
                end=verdict.get('end_shot',shot)
                # A rejection cannot cover shots which were never displayed
                # to the model (short inserts or a sampled long card).
                if (verdict.get('role')=='reject' and verdict.get('line')==shot==end==0
                        and sum(b-a for a,b in windows)==row['n']
                        and row['visual'].get('silent_use')!='keep'):
                    row['unused_reason']='整段无对白，分镜观察为废拍。'+verdict['note']
                    continue
                if not (verdict.get('role','match')=='match' and verdict.get('line') in available
                        and isinstance(shot,int) and isinstance(end,int)
                        and 1<=shot<=end<=min(shot+2,len(windows))):
                    continue
                if any(windows[i-1][1]!=windows[i][0] for i in range(shot,end)):
                    continue  # never smuggle undisplayed or too-short shots into the selection
                record=dict(line=verdict['line'],source_frames=(windows[shot-1][0],windows[end-1][1]),
                            observation=verdict['note'])
                if not remote and shot > 1 and windows[shot-2][1] == windows[shot-1][0]:
                    from performance_edit import action_preroll
                    begin,finish=record['source_frames']
                    lead=action_preroll(row,windows[shot-2][0],begin,report)
                    if lead < begin:
                        record.update(model_source_frames=(begin,finish),source_frames=(lead,finish),
                                      lead_reason='两镜间运动与同期声连续，向前保留起势和冲击声')
                row['action_placement']=record
                report['action_placements'].append(dict(path=row['path'],**record))
            except (OSError,RuntimeError,TypeError,ValueError,KeyError,IndexError,subprocess.SubprocessError) as exc:
                if job.get('_cancel_file'):
                    from native.state import check_cancel
                    check_cancel(job,work)
                report['warnings'].append('无对白镜头未能定位动作：'+str(exc))
                if request is None: break
