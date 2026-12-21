"""Plan and verify audio track roles without loading or changing Resolve projects."""
import copy
import math


ALIASES={'sfx':'音效','music':'配乐','音乐':'配乐','情绪音效':'音效','背景音乐':'配乐'}
ROLES={'配乐','音效','环境声','旁白'}
SOURCE_TRACKS=(1,2)
MUSIC_TRACKS=(3,4)
EFFECT_TRACKS=(5,6)
TAIL_TRACK=6
TAIL_FREEZE_FRAMES=32
TAIL_OVERLAY_FRAMES=55
FIXED_NAMES={'1':'同期原声 1','2':'同期原声 2','3':'配乐 1','4':'配乐 2','5':'音效 1','6':'音效 2'}
LIBRARY_TRACKS={'配乐':MUSIC_TRACKS,'音效':EFFECT_TRACKS,'环境声':EFFECT_TRACKS}
NATIVE_LAYOUT_VERSION=3
SOURCE_ROLE='同期原声'
TRANSITION_EDGES=('transition_in','transition_out')
FADE_FIELDS=('fade_in','fade_out')


def audio_role(value):
    role=ALIASES.get(value,value)
    if role not in ROLES:
        raise ValueError('未知音轨用途：'+str(value))
    return role


def fixed_layout(plan):
    return plan.get('audio_track_contract',{}).get('version') in (2,NATIVE_LAYOUT_VERSION)


def native_layout(plan):
    return plan.get('audio_track_contract',{}).get('version')==NATIVE_LAYOUT_VERSION


def original_tracks(plan):
    return SOURCE_TRACKS if fixed_layout(plan) else SOURCE_TRACKS[:1]


def role_tracks(plan,tail_has_audio=False):
    if fixed_layout(plan):
        roles={'同期原声':SOURCE_TRACKS[0],'配乐':MUSIC_TRACKS[0],'音效':EFFECT_TRACKS[0]}
        if tail_has_audio:
            roles['片尾原声']=TAIL_TRACK
        return roles
    roles={'同期原声':1}
    for row in plan.get('audio',[]):
        role=audio_role(row['role'])
        roles.setdefault(role,len(roles)+1)
    if tail_has_audio:
        roles['片尾原声']=len(roles)+1
    return roles


def expected_names(plan,tail_has_audio):
    roles=role_tracks(plan,tail_has_audio)
    fixed=fixed_layout(plan)
    native=native_layout(plan)
    if fixed:
        names=FIXED_NAMES.copy()
    else:
        names={str(index):role+' 1' for role,index in roles.items()}
        originals=plan.get('dialogue_segments',plan.get('segments',[]))
        if not any(row.get('has_audio',True) for row in originals):
            names['1']='备用音轨 1'
    declared=plan.get('track_names',{}).get('audio')
    if declared is not None or native:
        if declared is None or {str(k):v for k,v in declared.items()}!=names:
            raise ValueError('计划音轨名称与实际用途或片尾有声状态不符')
        for row in plan.get('audio',[]):
            role=audio_role(row['role'])
            allowed=LIBRARY_TRACKS.get(role,()) if fixed else (roles[role],)
            track=row.get('track')
            if track not in allowed or (native and type(track) is not int):
                raise ValueError('计划音轨编号与片段用途不符')
        if fixed and any(row.get('track') not in SOURCE_TRACKS for row in plan.get('dialogue_segments',())):
            raise ValueError('视频素材音频须写入 A1 或 A2')
        contract=plan.get('audio_track_contract',{})
        if contract.get('tail_has_audio') is not tail_has_audio:
            raise ValueError('片尾有声状态与已接受的音轨计划不同')
    if native:
        dialogue=[_window(row) for row in plan.get('dialogue_segments',())]
        music=[_window(row) for row in plan.get('audio',()) if audio_role(row['role'])=='配乐']
        source_tracks,_=dialogue_layout(dialogue)
        if any(type(row['track_index']) is not int or row['track_index']!=track
               for row,track in zip(dialogue,source_tracks)):
            raise ValueError('无交叠的同期声须在 A1，已标注的交叠转场须分轨')
        checked_transitions(music,'配乐')
    return names


def _frames(seconds):
    return math.floor(float(seconds)*25+.5+1e-9)


def _duration(row):
    if 'record_length_frames' in row:
        return row['record_length_frames']
    return _frames(row['source_out_s'])-_frames(row['source_in_s'])


def _window(spec):
    start=_frames(spec['record_start_s'])
    return dict(spec,start_frame=start,end_frame=start+_duration(spec),track_index=spec.get('track'))


def fit_music_fades(row, duration):
    """Reserve one native frame on a free edge without moving either side of a crossfade.

    Old accepted plans and destination-rate rounding can leave exactly zero body.
    Do not repair malformed plans or change the accepted plan in place.
    """
    fades=row.get('native_fades')
    if (not isinstance(fades,dict) or set(fades)!=set(FADE_FIELDS)
            or any(type(v) is not int or v<0 for v in fades.values())
            or sum(fades.values())!=duration or duration<1):
        return row
    for side in ('out','in'):
        field='fade_'+side
        if 'transition_'+side in row or not fades[field]:
            continue
        adjusted=fades[field]-1
        closing=row.get('closing_fade') if side=='out' else None
        if closing is not None and (not adjusted or not isinstance(closing,dict)
                or type(closing.get('start_frame')) is not int or type(closing.get('end_frame')) is not int
                or closing['end_frame']-closing['start_frame']!=fades[field]):
            continue
        result=dict(row,native_fades={**fades,field:adjusted})
        if closing is not None:
            result['closing_fade']=dict(closing,start_frame=closing['start_frame']+1)
        if field+'_s' in row:
            result[field+'_s']=adjusted/25
        return result
    return row


def _check_fade_frames(row, role):
    start,end=row['start_frame'],row['end_frame']
    if type(start) is not int or type(end) is not int or not 0<=start<end:
        raise ValueError(f'{role}的时间线范围无效')
    if 'native_fades' not in row:
        return
    fades=row['native_fades']
    if (not isinstance(fades,dict) or set(fades)!=set(FADE_FIELDS)
            or any(type(value) is not int or value<0 for value in fades.values())
            or sum(fades.values())>end-start):
        raise ValueError(f'{role}的原生淡入淡出帧数无效')


def _check_transition(transition, role):
    kinds=('crossfade',) if role==SOURCE_ROLE else ('crossfade','beat_cut')
    if (not isinstance(transition,dict) or not isinstance(transition.get('id'),str)
            or not transition['id'].strip() or transition.get('kind') not in kinds
            or any(type(transition.get(key)) is not int for key in ('start_frame','end_frame','anchor_frame'))
            or not 0<=transition['start_frame']<=transition['anchor_frame']<=transition['end_frame']):
        raise ValueError(f'{role}转场标注的编号、类型或时码无效')


def checked_transitions(rows, role, *, check_fades=True):
    """Match both sides to the exact record windows and prove no other overlap."""
    halves={}
    for row in rows:
        _check_fade_frames(row,role)
        for edge in TRANSITION_EDGES:
            if edge not in row:
                continue
            transition=row[edge]
            _check_transition(transition,role)
            sides=halves.setdefault(transition['id'],{})
            if edge in sides:
                raise ValueError(f'{role}转场的同一侧被重复标注')
            sides[edge]=row
    ordered=sorted(rows,key=lambda row:row['start_frame'])
    positions={id(row):index for index,row in enumerate(ordered)}
    verified=[]
    overlaps=set()
    for sides in halves.values():
        outgoing=sides.get('transition_out')
        incoming=sides.get('transition_in')
        if (outgoing is None or incoming is None or outgoing['transition_out']!=incoming['transition_in']
                or positions[id(incoming)]!=positions[id(outgoing)]+1):
            raise ValueError(f'{role}转场须在相邻两段填写一致的进出标注')
        transition=outgoing['transition_out']
        first,last=transition['start_frame'],transition['end_frame']
        if transition['kind']=='crossfade':
            if not (outgoing['start_frame']<first==incoming['start_frame']
                    <last==outgoing['end_frame']<incoming['end_frame']):
                raise ValueError(f'{role}的交叉淡化须等于两段真实交叠的范围')
            overlaps.add((id(outgoing),id(incoming)))
        elif not first==last==outgoing['end_frame']==incoming['start_frame']:
            raise ValueError(f'{role}的卡点硬切须在两段首尾相接的位置')
        if check_fades and (outgoing.get('native_fades',{}).get('fade_out')!=last-first
                            or incoming.get('native_fades',{}).get('fade_in')!=last-first):
            raise ValueError(f'{role}转场两侧的原生淡化帧数与转场范围不符')
        verified.append((transition,outgoing,incoming))
    for index,row in enumerate(ordered[1:],1):
        previous=ordered[index-1]
        if previous['end_frame']>row['start_frame'] and (id(previous),id(row)) not in overlaps:
            raise ValueError(f'{role}出现未标注的交叠')
        if index>=2 and ordered[index-2]['end_frame']>row['start_frame']:
            raise ValueError(f'{role}同一帧最多允许两段交叠')
    return verified


def _dialogue_fades(row):
    fades={}
    for edge,field in zip(TRANSITION_EDGES,FADE_FIELDS):
        transition=row.get(edge)
        fades[field]=transition['end_frame']-transition['start_frame'] if transition else 0
    return fades


def dialogue_layout(rows, *, check_fades=True):
    """Return one A1/A2 assignment per input item and the paired transitions."""
    pairs=checked_transitions(rows,SOURCE_ROLE,check_fades=check_fades)
    tracks=[SOURCE_TRACKS[0]]*len(rows)
    previous_end=0
    previous_track=SOURCE_TRACKS[0]
    for index,row in sorted(enumerate(rows),key=lambda entry:entry[1]['start_frame']):
        if not row.get('has_audio',True):
            raise ValueError('同期声来自无声素材')
        if 'source_cut_fade_out' in row:
            duration=row['source_cut_fade_out']
            if (type(duration) is not int or not 1<=duration<=3
                    or duration*2>row['end_frame']-row['start_frame']
                    or any(edge in row for edge in TRANSITION_EDGES)
                    or row.get('native_fades')!=dict(fade_in=0,fade_out=duration)):
                raise ValueError('同期声切口淡出须与独立的短尾音计划一致')
        elif any(edge in row for edge in TRANSITION_EDGES):
            expected=_dialogue_fades(row)
            if sum(expected.values())>=row['end_frame']-row['start_frame']:
                raise ValueError('同期声转场须保留片段自身的一段有效原声')
            if (check_fades or 'native_fades' in row) and row.get('native_fades')!=expected:
                raise ValueError('同期声原生淡化须等于真实交叠范围')
        elif 'native_fades' in row:
            raise ValueError('同期声原生淡化需要配对的交叠转场')
        if row['start_frame']<previous_end:
            tracks[index]=SOURCE_TRACKS[1] if previous_track==SOURCE_TRACKS[0] else SOURCE_TRACKS[0]
        previous_end=row['end_frame']
        previous_track=tracks[index]
    return tracks,pairs


def _place_library_audio(rows,lanes,tail_start=None):
    ends={track:0 for track in lanes}
    ordered=sorted(rows,key=lambda item:item['record_start_s'])
    group_start=0
    for index,row in enumerate(ordered):
        start=_frames(row['record_start_s'])
        stop=start+_duration(row)
        if start>=max(ends.values()):
            group_start=index
        order=lanes[::-1] if lanes==MUSIC_TRACKS and index%2 else lanes
        track=next((lane for lane in order if ends[lane]<=start),None)
        if track==TAIL_TRACK and tail_start is not None and stop>tail_start:
            # The incoming effect needs A5. Swap only the connected overlap
            # group, and only if every preceding effect ends before the tail.
            main=EFFECT_TRACKS[0]
            if ends[main]<=tail_start:
                for prior in ordered[group_start:index]:
                    prior['track']=TAIL_TRACK if prior['track']==main else main
                ends[TAIL_TRACK]=ends[main]
                track=main
            else:
                track=None
        if track is None:
            raise ValueError(f'第 {start/25:.2f} 秒的{audio_role(row["role"])}无法在指定音轨内放置')
        row['track']=track
        ends[track]=stop


def new_plan(plan,tail_has_audio):
    if type(tail_has_audio) is not bool:
        raise ValueError('生成音轨计划前必须核实片尾是否含声音')
    result=copy.deepcopy(plan)
    # This function is only called for a newly produced plan. Never retrofit an
    # accepted historical plan: native verification can derive its legacy layout.
    if 'audio' in result.get('track_names',{}):
        expected_names(result,tail_has_audio)
        return result
    library={MUSIC_TRACKS:[],EFFECT_TRACKS:[]}
    for row in result.get('audio',[]):
        lanes=LIBRARY_TRACKS.get(audio_role(row['role']))
        if lanes is None:
            raise ValueError('固定音轨的旁白须来自视频素材音频')
        library[lanes].append(row)
    story_end=result.get('timeline_frames')
    if tail_has_audio and story_end is None:
        story_end=sum(_duration(row) for row in result.get('segments',()))
    tail_start=max(0,story_end+TAIL_FREEZE_FRAMES-TAIL_OVERLAY_FRAMES) if tail_has_audio else None
    _place_library_audio(library[MUSIC_TRACKS],MUSIC_TRACKS)
    _place_library_audio(library[EFFECT_TRACKS],EFFECT_TRACKS,tail_start)
    originals=result.get('dialogue_segments',[])
    assignments,_=dialogue_layout([_window(row) for row in originals],check_fades=False)
    for row,track in zip(originals,assignments):
        row['track']=track
        if any(edge in row for edge in TRANSITION_EDGES):
            row['native_fades']=_dialogue_fades(row)
    result['audio_track_contract']=dict(version=NATIVE_LAYOUT_VERSION,tail_has_audio=tail_has_audio,
                                        source_tracks=list(SOURCE_TRACKS))
    result['audio_track_contract']['role_tracks']=role_tracks(result,tail_has_audio)
    result.setdefault('track_names',{})['audio']=FIXED_NAMES.copy()
    expected_names(result,tail_has_audio)
    return result


def verify_readback(timeline,plan,tail_has_audio):
    names=expected_names(plan,tail_has_audio)
    count=timeline.GetTrackCount('audio')
    if count!=len(names):
        raise RuntimeError('保存后音轨数量与计划不符')
    observed={str(i):timeline.GetTrackName('audio',i) for i in range(1,count+1)}
    if observed!=names:
        raise RuntimeError('保存重开后音轨名称与用途计划不符')
    return dict(expected=names,observed=observed,tail_has_audio=tail_has_audio,
                role_tracks=role_tracks(plan,tail_has_audio),status='verified',
                source_tracks=list(original_tracks(plan)),
                planned='audio' in plan.get('track_names',{}))
