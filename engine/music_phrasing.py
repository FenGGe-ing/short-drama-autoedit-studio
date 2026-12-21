"""Select musical phrase entrances on the final picture and speech clock.

A change of recording can express development *within* a scene. It need not
assert a new location, a new emotion or a narrative beat. Only the planner
with a real catalogue requests those editorial opportunities.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import math
import subprocess

from local_evidence import clean


def _spans(cues, lines, beats, end, fps):
    """Merge the display fragments of one line before looking for a breath."""
    by_line = defaultdict(list)
    for cue in cues:
        if cue.get('evidence')=='caption_only':
            continue
        number = cue.get('line')
        start = cue.get('speech_start_frame',round(cue['start_s']*fps))
        stop = cue.get('speech_end_frame',round(cue['end_s']*fps))
        if type(number) is int and 0<=start<stop<=end:
            by_line[number].append((start,stop))
    named = {b['line']:b for b in beats if b.get('line')}
    for number,b in named.items():
        if (number not in by_line and not cues and b.get('record_start_s') is not None
                and b.get('record_end_s') is not None and b.get('evidence')!='caption_only'):
            a,z = (round(b[k]*fps) for k in ('record_start_s','record_end_s'))
            if 0<=a<z<=end:
                by_line[number].append((a,z))
    result = []
    for number,intervals in by_line.items():
        line = lines[number-1] if 0<number<=len(lines) else named.get(number,{})
        actor = (line.get('speaker') or '').split('（')[0].split('(')[0].strip()
        result.append((min(a for a,b in intervals),max(b for a,b in intervals),number,actor))
    return sorted(result)


def _dominant(sections, lo, hi, default):
    """The longer response supplies colour, never an isolated reaction."""
    weights = Counter()
    for s in sections:
        count = min(hi,s['end_frame'])-max(lo,s['start_frame'])
        if count>0 and s['score'] and s['kind']!='silence':
            weights[s.get('score_kind',s['kind'])]+=count
    if not weights:
        return default,0
    role,count = weights.most_common(1)[0]
    return role,count/max(1,hi-lo)


def _action_ranges(sections,picture):
    for s in sections:
        yield from s.get('timing',{}).get('protected_action_frames',())
    for p in picture:
        for h in p.get('protected_actions',()):
            if h.get('record_frames'):
                yield h['record_frames']


def _phrases(sections, cues, picture, lines, beats, intervals, fps):
    """Rank local changes of purpose above cut rhythm, above speech spacing."""
    end = sections[-1]['end_frame']
    cuts = sorted({t for item in picture for t in (item.get('start_frame'),*item.get('source_shot_frames',()))
                   if type(t) is int and 0<t<end})
    locked = list(_action_ranges(sections,picture))
    actions = {e for span in locked for e in span}
    words = _spans(cues,lines,beats,end,fps)
    facts = defaultdict(dict)
    for i,at in enumerate(cuts):
        left = at-(cuts[i-1] if i else 0)
        right = (cuts[i+1] if i+1<len(cuts) else end)-at
        if min(left,right)>=fps:
            # A cut can mark a change of pacing, never a location on its own.
            facts[at].update(cut=True,pace=min(2.,abs(math.log2(right/left))))
    for a,b in intervals:
        if a:
            facts[a]['resume']=True
    for at in actions:
        facts[at]['action']=True
    for i,s in enumerate(sections[1:],1):
        at=s['start_frame']
        if not s['score'] or s['kind']=='silence' or s.get('music_bridge'):
            continue
        timing=s.get('timing',{})
        basis=timing.get('basis')
        source=s.get('evidence_type') or ''
        text=clean(s.get('evidence') or '')
        if (basis in ('caption_context','source_cut_estimate') or source in ('N','C','P')
                or source and len(text)<3 and not s.get('phase')):
            continue
        prior=sections[i-1]
        known=bool(s.get('phase') or s.get('activity_phrase') or source in ('D','V') or source.startswith('A'))
        facts[at].update(section=i,entry=known and s.get('music_treatment') in ('enter','beat'),
                         phase=bool(s.get('phase') and s['phase']!=prior.get('phase')),
                         authored=known)
    # Prefer an actual cut or a complete response in a speech gap. Avoid a
    # subtitle wrap, the middle of an overlapping answer, or a mere speaker tag.
    prior_end=0
    for n,(at,stop,line,actor) in enumerate(words):
        if n and at>=prior_end:
            prev=words[n-1]
            changes=bool(actor and prev[3] and actor!=prev[3])
            for point in {at,*(c for c in cuts if prior_end<=c<=at)}:
                facts[point].update(breath=at-prior_end,reply=changes,spoken=True,line=line)
        prior_end=max(prior_end,stop)
    # Neither the reaction nor the return cut alone is a new musical event.
    reaction_edges={s[key] for s in sections if s.get('music_bridge') for key in ('start_frame','end_frame')}
    for at,proof in sorted(facts.items()):
        if not 0<at<end:
            continue
        if at in reaction_edges and not (proof.get('phase') or proof.get('action') or proof.get('resume')):
            continue
        if any(a<at<b for a,b,_,_ in words) and not (proof.get('entry') or proof.get('resume') or proof.get('phase')):
            continue
        if any(lo<at<hi for lo,hi in locked):
            continue
        yield at,proof,words


def _proposal(at, proof, words, sections, owner, left, right, fps):
    # Compare adjacent phrases only. Don't borrow evidence through a retained
    # recording or a pause, and don't move the edit to a fraction of the show.
    previous = owner['kind']
    lo,hi = max(left,at-8*fps), min(right,at+8*fps)
    before,_ = _dominant(sections,lo,at,previous)
    after,share = _dominant(sections,at,hi,previous)
    idx=proof.get('section')
    observed=sections[idx] if idx is not None else None
    role=observed.get('score_kind',observed['kind']) if observed else None
    # A brief inserted mood does not own the following passage. A first
    # entrance during the subsequent recovery can still qualify.
    if observed and role!=previous and (role!=after or share<.60) and not proof.get('resume'):
        return None
    if (observed and role!=previous and observed['end_frame']-at<7*fps
            and idx+1<len(sections) and sections[idx+1]['kind']!=role
            and not proof.get('phase') and not proof.get('resume')):
        return None
    # Never advance a future discovery to a preceding cut or breath.
    changed=bool(observed and after==role and share>=.60 and after!=before)
    kind=after if changed else previous
    if observed and not changed and not proof.get('resume'):
        if (observed.get('music_bridge') or
                not proof.get('phase') and observed['end_frame']-at<fps*2 and not proof.get('spoken')):
            return None
    def power(a,b):
        pieces=[(min(b,s['end_frame'])-max(a,s['start_frame']),s.get('score_intensity',s['intensity']))
                for s in sections if s['score'] and s['start_frame']<b and s['end_frame']>a]
        return sum(t*v for t,v in pieces)/max(1,sum(t for t,v in pieces)) if pieces else owner['intensity']
    old,new=power(lo,at),power(at,hi)
    step=new-old
    def spoken_fraction(a,b):
        return min(1.,sum(max(0,min(b,z)-max(a,x)) for x,z,_,_ in words)/max(1,b-a))
    density=spoken_fraction(at,hi)-spoken_fraction(lo,at)
    score = (5*changed + 4*proof.get('phase',False) + 3*proof.get('entry',False)
             + 2.5*proof.get('action',False) + 4*proof.get('resume',False)
             + 1.4*proof.get('reply',False) + 1.6*proof.get('cut',False)
             + min(2.8,proof.get('breath',0)/fps*2) + proof.get('pace',0)*.55
             + min(3.,abs(step)*2) + abs(density)*2 + .4*proof.get('authored',False))
    if proof.get('resume'):
        why='原音乐或指定停乐结束，按后续段落另起乐句'
    elif changed:
        why='相邻乐句的主要情绪发生变化，保留首次有依据的转向'
    elif proof.get('phase') or proof.get('entry'):
        why='同场叙事进入下一阶段，在已有动作或对白落点转换配乐'
    elif abs(step)>=.5:
        why='表演强度持续变化，在段落交接处调整配乐层次'
    elif proof.get('action'):
        why='沿实际动作边界另起乐句，保留完整表演'
    elif proof.get('spoken'):
        why='在完整对白交接处改变配乐织体，保持原有情绪方向'
    elif proof.get('cut'):
        why='在成片镜头交接处衔接同方向配乐，不另判换场'
    else:
        why='同一情绪延续，在段落交接处调整配乐织体'
    if not (proof.get('spoken') or proof.get('cut') or proof.get('action') or proof.get('resume')
            or proof.get('authored') or changed or abs(step)>=.5):
        return None
    # Shift in dialogue density affects orchestration, never the emotion label.
    arc = ('build' if step>=.45 else 'release' if step<=-.45 or density>.28 else 'steady')
    selected=dict(owner,start_frame=at,kind=kind,score_kind=kind,arc=arc,hard_boundary=False,
                  change_reason=why,reason=why,narrative_boundary='phrase',prefer_distinct=True,
                  phase='',trigger_line=proof.get('line'),music_treatment='enter',carry=False)
    for key in ('beat_entrance','activity_phrase','resolve_at','turn_support','score_intensity',
                'scene_pickup','return_kind','evidence','evidence_type','timing'):
        selected.pop(key,None)
    if observed and role==kind:
        for key in ('phase','trigger_line','evidence','evidence_type','timing','score_intensity','music_treatment'):
            if key in observed:
                selected[key]=observed[key]
    selected['intensity']=min(4,max(1,round(new)))
    if not changed and owner.get('score_intensity') and not proof.get('entry'):
        selected['score_intensity']=owner['score_intensity']
    selected['phrase_evidence']=dict(**proof,prior_kind=before,following_kind=kind,
                                     intensity_delta=round(step,2),dialogue_delta=round(density,2))
    return score,selected


def plan_recordings(entrances, sections, cues, picture, lines, beats, protected, audit, fps):
    """Reserve meaningful changes before the continuation and fallback passes."""
    from music_arrangement import uncovered_intervals
    from music_turn import separate_reason

    end=sections[-1]['end_frame']
    spans=list(uncovered_intervals(0,end,protected))
    # Short reactions are already handled by the dramatic planner. Additional
    # phrase edits need two playable passages besides their fade handles.
    body=8*fps
    if not audit['enabled'] or audit['available_frames']<2*body or not entrances:
        return entrances
    starts=[e['start_frame'] for e in entrances]
    bounds=[*starts,end]
    playable=[sum(b-a for a,b in uncovered_intervals(lo,hi,protected)) for lo,hi in zip(starts,bounds[1:])]
    live=[i for i,n in enumerate(playable) if n>=body]
    regular=audit['available_frames']>=3*body
    if len(live)<2 and regular:
        # A real scene cut can support a shorter concluding phrase. It is
        # already part of the dramatic plan, not a new subdivision.
        live=[i for i,n in enumerate(playable) if n>=5*fps]
    if len(live)>1:
        # Retain the original hard/soft semantics. An independent audition
        # may fall back to a verified continuation if the library is sparse.
        ranking=[]
        for a,b in zip(live,live[1:]):
            prior,w=entrances[a],entrances[b]
            required=bool(separate_reason(prior,w))
            change=prior['kind']!=w['kind']
            entry=w.get('music_treatment') in ('enter','beat')
            weight=(int(required),int(change),int(entry),int(bool(w.get('hard_boundary'))),
                    abs(w['intensity']-prior['intensity']),min(playable[a],playable[b]))
            ranking.append((weight,b))
            if required or change and entry:
                w['prefer_distinct']=True
        if regular:
            entrances[max(ranking)[1]]['prefer_distinct']=True
    # Don't invent subdivisions when genuine dramatic windows already
    # provide the arc. One isolated shot or a freeze is not a second passage.
    distinct_opportunity=any(0<playable[i] and playable[i-1]>0 and separate_reason(entrances[i-1],w)
                             for i,w in enumerate(entrances) if i)
    if len(live)<=1 and regular and not distinct_opportunity:
        options=[]
        for at,proof,words in _phrases(sections,cues,picture,lines,beats,spans,fps):
            i=bisect_right(starts,at)-1
            if i<0 or at==starts[i] or (live and i!=live[0]):
                continue
            owner=entrances[i]
            if owner.get('resolve_at') or owner.get('return_kind'):
                continue
            if at<=(owner.get('opening_pickup') or {}).get('frame',-1):
                continue
            span=next(((x,y) for x,y in spans if x<=at<y),None)
            if not span:
                continue
            left,right=max(span[0],starts[i]),min(span[1],bounds[i+1])
            before=at-left
            if proof.get('resume'):
                before=max((b-max(starts[i],a) for a,b in spans if b<=at),default=0)
            if min(before,right-at)<body:
                continue
            item=_proposal(at,proof,words,sections,owner,left,right,fps)
            if item:
                options.append(item)
        # A single strong rise followed by a separately grounded resolution
        # can justify another phrase. Breaths alone never generate a series.
        taken=[]
        for weight,candidate in sorted(options,key=lambda t:-t[0]):
            proof=candidate['phrase_evidence']
            developed=abs(proof['intensity_delta'])>=1 and weight>=6
            changed=(weight>=7 and proof['following_kind']!=proof['prior_kind']
                     and candidate['kind']!=entrances[-1]['kind'])
            if taken and not ((developed or changed) and (proof.get('phase') or proof.get('entry'))):
                continue
            if any(abs(at-candidate['start_frame'])<2*body for at in taken):
                continue
            taken.append(candidate['start_frame'])
            entrances.append(candidate)
        entrances.sort(key=lambda w:w['start_frame'])
    audit['choices']=[dict(frame=w['start_frame'],kind=w['kind'],reason=w['change_reason'],
                           basis=w.get('phrase_evidence') or w.get('narrative_boundary'))
                      for w in entrances if w.get('prefer_distinct')]
    audit['listen_for_exit']=regular and len(entrances)==1 and any(b-a>=2*body for a,b in spans)
    return entrances


def musical_exit(job, work, stem, sections, protected, fps, picture=()):
    """Find a measured cadence when a long take has no usable editorial seam."""
    from music_arrangement import uncovered_intervals
    from music_features import analyze

    if not stem or not job.get('ffmpeg') or stem['window'].get('requested_kind'):
        return
    try:
        profile=analyze(job,stem['row']['path'],work)
    except (OSError,ValueError,subprocess.SubprocessError):
        return
    body=8*fps
    spans=list(uncovered_intervals(0,sections[-1]['end_frame'],protected))
    locked=list(_action_ranges(sections,picture))
    def room(at):
        return (any(a+body<=at<=b-body for a,b in spans)
                and not any(a<at<b for a,b in locked))
    loop=stem['level'].get('phrase_join')
    origin=stem['render_start']
    if loop:
        # A measured loop seam already has an audible exit. Prefer that
        # exit to repeating the exact same passage to the end.
        for at in range(origin+loop['exit_frame'],stem['end'],loop['period_frames']):
            if room(at):
                return at,dict(method='phrase_exit',repetition_avoided=True)
    selected=stem['match']
    samples=profile.get('windows',())
    choices=[]
    for i,sample in enumerate(samples):
        if i<3 or i+3>=len(samples):
            continue
        at=origin+round((sample['at']+.5*sample['duration']-selected['start_s'])*fps)
        if not room(at) or at>=origin+stem['level']['source_passage_frames']:
            continue
        level=sample['rms_db']
        if level>min(samples[i-1]['rms_db'],samples[i+1]['rms_db']):
            continue
        before=sum(s['rms_db'] for s in samples[i-3:i])/3
        after=sum(s['rms_db'] for s in samples[i+1:i+4])/3
        drop=min(before,after)-level
        motion=abs(samples[i+1]['activity']-samples[i-1]['activity'])
        if drop>=.6 or motion>=.045:
            choices.append((min(drop,9.)+motion*6,at,round(drop,2)))
    if choices:
        _,at,dip=max(choices,key=lambda entry:entry[0])
        return at,dict(method='measured_breath',dip_db=dip)


def describe_recordings(audit, cues, pool, catalog, attempts, blocked, fps):
    """Explain the final sources after removals, loops and retained passages."""
    paths={c['library_source'] for c in cues}
    audit.update(distinct_recordings=len(paths))
    audit.pop('listen_for_exit',None)
    audit.pop('enabled',None)
    if len(paths)>1:
        status,reason='multiple',f'实际采用 {len(paths)} 首不同录音'
    elif not audit['available_frames']:
        status,reason='protected','正片已由保留音乐或停乐区间覆盖'
    elif not pool:
        status,reason='empty','没有可用的音乐素材'
    elif not paths:
        status,reason='unavailable','候选未通过时长、选段或人声核验'
    elif len(pool)==1:
        status,reason=('explicit','已指定单首音乐，按原曲铺设') if pool[0]['explicit'] else ('limited','素材库仅有一首候选')
    elif not audit['choices'] and audit['available_frames']<24*fps:
        status,reason='short','扣除保留区间后仅余较短乐句，原曲可连续承接' if blocked else '片段较短，沿用适合前后情境的同一录音'
    elif any(v.get('prominent') for a in attempts for v in a.get('vocal_candidates',())):
        status,reason='vocal','有候选乐段人声突出，未找到另一首通过全部检查的音乐'
    elif catalog.duplicate_hits or catalog.neighbor_hits:
        status,reason='limited','排除重复录音与相邻集用曲后，未找到另一首适用的音乐'
    elif blocked and not audit['choices']:
        status,reason='protected','保留原声和停乐后，没有足够的连续空间交接第二首音乐'
    elif not audit['choices']:
        status,reason='no_seam','缺少能让两首音乐自然交接的剧情落点或原曲乐句'
    else:
        status,reason='limited','已在段落交接处试选，未找到另一首通过情绪、长度和声音检查的音乐'
    audit.update(status=status,reason=reason)
