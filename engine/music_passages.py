"""Evidence used for phrase boundaries, separate from decisions to add effects."""
import re

# An establishing shot is not itself an event. Check a change of activity
# against the following observations before suggesting a fresh audition.
_ACTIVITIES = {
    'travel': re.compile(r'行走|并肩走|步行|上行|下行|沿.{0,7}(?:前行|向前走|走来|走去)|走在|跋涉|赶路|奔跑|跑过|跑向|骑行|骑车|行驶|驶过|疾驰'),
    'performance': re.compile(r'演奏|弹奏|拉琴|起舞|跳舞|演唱|挥动鼓槌|击鼓'),
    'work': re.compile(r'切菜|翻炒|揉面|擀面|收割|耕作|挥锄|采摘|挥锤|焊接|刷漆|搬运'),
    'contest': re.compile(r'运球|投篮|挥拍|击球|冲刺|竞速|对练|出拳|挥剑'),
}
_UNCERTAIN = re.compile(r'无法|不清|猜测|似乎|看似|好像|可能|疑似|并未|没有|未见|并非|不再|停止|准备|欲要|将要|假装|照片|屏幕里|画中画|字幕|静止|定格|倒放')
_HARMLESS = {'neutral','warmth','light','romance','aftermath'}

_ARMED = re.compile(r'(?:持|举|拔|抽|挥|架|亮出|握紧|拉开|交叉|瞄准)[^，。！？；]{0,5}'
                    r'(?:刀|剑|刃|枪|长矛|棍棒|利斧|战斧|长弓|弓箭|武器)')
_ATTACK = re.compile(r'挥(?:拳|刀|剑|棍|枪)|出拳|猛击|刺向|劈向|扑向|冲扑|飞踢|踹向|'
                     r'射击|开枪|横扫|砍向|斩下|击中|撞飞|格挡|还击|交手|扭打|搏斗|挥砍')
_RESULT = re.compile(r'击倒|倒地|摔倒|撞倒|击飞|摔落|倒下|缴械|放下武器|收刀|收剑|瘫坐|被制伏|被制服')
_NOT_LIVE = re.compile(r'海报|玩具|表演|排练|彩排|演习|练习|尚未|未曾|仿佛|谈论|回忆|转述|比划|示范|收起|模拟|比喻')


def _combat_view(text):
    if not text or _UNCERTAIN.search(text) or _NOT_LIVE.search(text):
        return ''
    if _RESULT.search(text):
        return 'result'
    if _ATTACK.search(text):
        return 'attack'
    if _ARMED.search(text):
        return 'ready'
    if '挥臂' in text:
        return 'motion'
    return ''


def combat_phrases(entrances,sections,picture,observations,protected,fps):
    """Recover a sustained action cue even when both entries were labelled suspense.

    The structured music intentions and separate picture observations must
    agree. Free-form model explanations cannot trigger a new recording.
    """
    views={o['frame']:o for o in observations if type(o.get('frame')) is int and o.get('text')}
    cuts={c for p in picture for c in (p.get('start_frame'),*p.get('source_shot_frames',()))}
    if not views or not entrances:
        return

    def grounded(s):
        t=s['start_frame']
        timing=s.get('timing') or {}
        shot=timing.get('picture_record_frames') or []
        observation=views.get(t,{})
        delta=observation.get('visual_change') or {}
        return (t in cuts and timing.get('basis')=='edited_picture_cut' and len(shot)==2
                and t==shot[0]<shot[1] and s.get('evidence_type')=='V'
                and s.get('decision_source') in ('local_model','api_model')
                and (delta.get('area') or 0)>=.10 and (delta.get('mean') or 0)>=10)

    def strong(s):
        return (s.get('score') and s['intensity']>=3 and s.get('music_treatment') in ('enter','beat')
                and s['kind'] in ('suspense','menace','danger','action') and grounded(s)
                and _combat_view(s.get('evidence')) in ('ready','attack')
                and _combat_view(views[s['start_frame']]['text']) in ('ready','attack'))

    for i in range(1,len(sections)-2):
        first,second=sections[i:i+2]
        at,peak=first['start_frame'],second['start_frame']
        if (sections[i-1]['intensity']>=first['intensity'] or not strong(first) or not strong(second)
                or not fps//2<=peak-at<=4*fps or first['evidence']==second['evidence']
                or views[at]['text']==views[peak]['text']):
            continue
        # Additional sustained shots need not repeat the instruction to enter.
        j=i+2
        while (j<len(sections) and sections[j]['intensity']>=3 and sections[j]['score']
               and sections[j]['kind'] in ('suspense','menace','danger','action')):
            j+=1
        if j==len(sections):
            continue
        landing=sections[j]
        end=landing['start_frame']
        if (end-at<6*fps or landing['intensity']>=first['intensity'] or not grounded(landing)
                or landing['kind'] not in ('aftermath','neutral','warmth','light')
                or _combat_view(views[end]['text'])!='result' or _combat_view(landing.get('evidence'))!='result'
                or any(s.get('scene_change') or s.get('scene')!=first.get('scene') for s in sections[i:j+1])):
            continue
        action=next((t for t in sorted(views) if peak+fps//2<=t<end and
                     _combat_view(views[t]['text']) in ('attack','motion')
                     and views[t]['text'] not in (views[at]['text'],views[peak]['text'])),None)
        if action is None:
            continue
        # Never consume another change, a time reset or the closing reveal.
        pos=next((j for j,w in enumerate(entrances) if w['start_frame']>=at),len(entrances))
        if not pos:
            continue
        owner=entrances[pos-1]
        stop=entrances[pos]['start_frame'] if pos<len(entrances) else sections[-1]['end_frame']
        if (owner['kind'] not in ('suspense','menace','neutral') or at-owner['start_frame']<8*fps
                or end>stop or stop-at<8*fps or owner.get('resolve_at') or owner.get('return_kind')
                or stop-end>min(12*fps,1.5*(end-at))
                or any(a<stop and b>at-8*fps for a,b in protected)):
            continue
        cue=dict(first,kind='action',score_kind='action',carry=False,music_bridge=False,
                 arc='release' if stop-end>=2*fps else 'steady',prefer_distinct=True,
                 narrative_boundary='turn',hard_boundary=False,
                 activity_phrase=dict(activity='combat',confirmed_frame=peak,motion_frame=action,
                                      release_frame=end,entry_frame=at,stop_frame=stop),
                 change_reason='连续实切两次要求加压，后续动作和结果画面相互印证，先推进再收束')
        entrances.insert(pos,cue)


def _role(text):
    if not text or _UNCERTAIN.search(text):
        return None
    return next((role for role,pattern in _ACTIVITIES.items() if pattern.search(text)),None)


def activity_phrases(sections, picture, observations, protected, fps):
    """Require the musical entry, a physical cut and repeated independent activity.
    Only a local change in scoring purpose is proposed. Never manufacture an FX
    event or declare a change of location from these observations.
    """
    if not observations:
        return {}
    by_frame = {o['frame']:o for o in observations if type(o.get('frame')) is int and o.get('text')}
    cuts = {t for shot in picture for t in (shot.get('start_frame'),*shot.get('source_shot_frames',()))
            if type(t) is int}
    result = {}
    for s in sections:
        at = s['start_frame']
        if (at not in cuts or at not in by_frame or not s['score'] or
                s.get('music_treatment') not in ('enter','beat') or s.get('evidence_type')!='V'
                or s.get('timing',{}).get('basis')!='edited_picture_cut'):
            continue
        motion = _role(by_frame[at]['text'])
        delta = by_frame[at].get('visual_change') or {}
        if (not motion or _role(s.get('evidence'))!=motion or (delta.get('area') or 0)<.10
                or (delta.get('mean') or 0)<10):
            continue
        before = [o['text'] for t,o in by_frame.items() if at-6*fps<=t<at]
        if len(set(before))<2 or any(_role(text)==motion for text in before):
            continue
        stop = min(at+6*fps,sections[-1]['end_frame'])
        later = [(t,o['text']) for t,o in by_frame.items() if at<t<stop and _role(o['text'])==motion]
        if not later or len({by_frame[at]['text'],*(text for _,text in later)})<3:
            continue
        last = max(t for t,_ in later)
        if last-at<2*fps or any(a<=last and b>at for a,b in protected):
            continue
        result[at] = dict(activity=motion, confirmed_through=last)
    return result


def rebase_after_cut(local, sections, at, beats, protected, fps):
    """An outgoing sentence can overhang the picture cut by a few frames.
    Keep the edit point and choose the incoming scene's evidenced cue instead.
    """
    if not at or len(local)<2:
        return
    spill,main = local[:2]
    start = main['start_frame']
    if (spill['start_frame']!=at or spill['end_frame']!=start or not 0<start-at<=2*fps
            or spill['kind']==main['kind'] or main['kind']=='neutral'
            or spill.get('phase') or any(at<=b<=start for b in beats)
            or main['end_frame']-start<6*fps
            or not any(sections[i]['start_frame']<at for i in spill['section_indexes'])
            or any(a<main['end_frame'] and b>at for a,b in protected)):
        return
    proof = []
    for i in main['section_indexes']:
        part = sections[i]
        if not (part['score'] and start<=part['start_frame']<main['end_frame']
                and part['kind']==main['kind'] and part.get('score_kind',part['kind'])==main['kind']):
            continue
        timing = part.get('timing',{})
        basis = timing.get('basis')
        shot = timing.get('picture_record_frames') or ()
        words = (part.get('evidence') or '').strip()
        verified = ((part.get('evidence_type')=='D' and basis in ('speech','heard_trigger'))
                    or (part.get('evidence_type')=='V' and basis in ('edited_picture','edited_picture_cut')
                        and len(shot)==2 and shot[0]<=part['start_frame']<shot[1]))
        if verified and len(words)>=4:
            proof.append((words,min(main['end_frame'],part['end_frame'])-part['start_frame']))
    if len(set(w for w,_ in proof))<2 or sum(n for _,n in proof)<6*fps:
        return
    local[:2] = [dict(main,start_frame=at,scene_pickup=dict(overhang=start-at,from_kind=spill['kind'],
                      confirmed_frames=sum(n for _,n in proof)),
                      reason='跨场余音保留在原位置，按新场连续证据确定配乐。'+main.get('reason',''))]


def long_contrast(rows, evidence, i, protected, beats, fps):
    """Two independent shots/lines can frame a very short insert.
    Do not promote an isolated reaction, a protected interval or a new scene.
    """
    first = rows[i]
    base = evidence[i]
    if (not base['entered'] or first['kind']=='neutral' or base['frames']<4*fps
            or first.get('music_treatment')!='enter'):
        return 0
    # A long, split passage should give the same decision as the contiguous
    # version. Keep the original rows for arc, timing and source restrictions.
    if (base['frames']>=16*fps and (base['shots']>=2 and base['views']>=2
                                   or base['spoken'] and base['views'])):
        return base['frames']
    if i+2>=len(rows):
        return 0
    bridge,last = rows[i+1:i+3]
    final = evidence[i+2]
    a,b = first['start_frame'],last['end_frame']
    if (first['end_frame']!=bridge['start_frame'] or bridge['end_frame']!=last['start_frame']
            or bridge['end_frame']-bridge['start_frame']>fps*3//2
            or bridge['kind'] not in _HARMLESS or bridge.get('phase')
            or bridge['intensity']>1 or last['kind']!=first['kind']
            or final['frames']<4*fps or not (final['spoken'] or final['views'])
            or first.get('evidence')==last.get('evidence')
            or any(a<=t<b for t in beats) or any(lo<b and hi>a for lo,hi in protected)):
        return 0
    if not (base['spoken'] or final['spoken']):
        if (first.get('timing',{}).get('picture_record_frames')==
                last.get('timing',{}).get('picture_record_frames')):
            return 0
    frames = base['frames']+final['frames']
    return frames if frames>=16*fps else 0


def dramatic_exchange(rows, sections, evidence, i, protected, beats, fps):
    """Recognize a brief developing reversal, including its resolved return.

    A cutaway or a generic close-up alone cannot open a music window. Require
    an observed disruption, an independently timed line, and another shot
    confirming the disruption, followed by a sustained resolution.
    """
    if i+2>=len(rows):
        return None
    opening,peak,back=rows[i:i+3]
    a,b=opening['start_frame'],back['start_frame']
    if (opening['kind'] not in ('melancholy','suspense','aftermath','reveal')
            or peak['kind'] not in ('suspense','menace','reveal','argument')
            or opening['end_frame']!=peak['start_frame'] or peak['end_frame']!=b
            or back['kind'] not in ('warmth','light','romance')
            or not (evidence[i]['entered'] and evidence[i]['views'] and evidence[i+2]['entered'])
            or evidence[i+2]['frames']<8*fps or not 5*fps<=b-a<=14*fps
            or peak['end_frame']-peak['start_frame']<(b-a)/2
            or any(a<=t<=b for t in beats) or any(lo<back['end_frame'] and hi>a for lo,hi in protected)):
        return None
    views=set()
    activation=spoken=False
    for idx in peak['section_indexes']:
        part=sections[idx]
        frame=part['start_frame']
        timing=part.get('timing',{})
        text=(part.get('evidence') or '').strip()
        if (not a<=frame<b or part['kind']!=peak['kind'] or len(text)<4 or _UNCERTAIN.search(text)):
            continue
        if part.get('evidence_type')=='D' and timing.get('basis') in ('speech','heard_trigger'):
            spoken |= part.get('music_treatment') in ('enter','beat')
        elif part.get('evidence_type')=='V' and timing.get('basis') in ('edited_picture','edited_picture_cut'):
            shot=timing.get('picture_record_frames') or ()
            if len(shot)==2 and shot[0]<=frame<shot[1]:
                views.add(tuple(shot))
                activation |= part['intensity']>=2
    if not (spoken and activation and len(views)>=2):
        return None
    return dict(peak,start_frame=a,end_frame=b,section_indexes=opening['section_indexes']+peak['section_indexes'],
                arc='build',music_treatment='enter',carry=False,resolve_at=b,
                change_reason='动作、实录对白和独立后续画面共同证实短转折')
