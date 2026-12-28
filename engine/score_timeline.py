"""Read and replace audio on one explicitly identified Resolve timeline copy."""
import hashlib
import json
import re
from bisect import bisect_left
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

from audio_track_contract import (EFFECT_TRACKS, FIXED_NAMES, MUSIC_TRACKS, TRANSITION_EDGES,
                                  audio_role, checked_transitions, fit_music_fades)
from native import clips
from native.state import check
from native_media_preflight import _source_facts, _tc_frames
from subtitle_proofread import _call, snapshot


MUSIC_NAMES=re.compile(r'^(?:配乐|背景音乐|音乐|music|bgm|score)(?:[\s_\-]*\d+)?$',re.I)
EFFECT_NAMES=re.compile(r'^(?:音效|效果声|sfx|fx|foley)(?:[\s_\-]*\d+)?$',re.I)
VOICE_NAMES=re.compile(r'同期|对白|人声|配音|现场录音|dialog|voice|lav|boom|production audio',re.I)
AMBIENT_NAMES=re.compile(r'环境|氛围底声|ambien|room[ _-]?tone',re.I)
TAIL_NAMES=re.compile(r'片尾|尾帧|尾卡|结束卡|end[ _-]?card|tail[ _-]?template|outro',re.I)
GENERATED_AUDIO=re.compile(r'^(?:事件音效|叙事音效)_\d+_[0-9a-f]{16}$')
GENERATED_SCORE=re.compile(r'^配乐\d{2}_.+_.+$')
NATIVE_CROSSFADE=re.compile(r'(?:交叉淡变|交叉淡化|cross\s*fade)\s*(?:0|[+−-]3)\s*dB',re.I)
TARGET_TRACKS=(*MUSIC_TRACKS,*EFFECT_TRACKS)


class UnsafeScoreEdit(RuntimeError):
    """Resolve's active project or write context needs to be re-established."""


def rate(value):
    raw=str(value).split()[0]
    matched={'23.976':'24000/1001','29.97':'30000/1001','47.952':'48000/1001',
             '59.94':'60000/1001','119.88':'120000/1001'}.get(raw,raw)
    parsed=Fraction(matched)
    return check(parsed>0,'无法读取时间线帧率') and parsed


def timecode(state,frame):
    fps=rate(state['fps'])
    code=state.get('start_timecode') or ''
    start=_tc_frames(code,fps)
    if start is None:
        return f'帧 {frame}'
    cursor=start+frame-state['start_frame']
    nominal=round(fps)
    separator=';' if ';' in code else ':'
    if separator==';':
        drop=nominal//15
        minute=nominal*60-drop
        blocks,remainder=divmod(cursor,nominal*600-drop*9)
        cursor+=drop*(9*blocks+max(0,(remainder-drop)//minute))
    seconds,frames=divmod(cursor,nominal)
    minutes,seconds=divmod(seconds,60)
    hours,minutes=divmod(minutes,60)
    return f'{hours:02}:{minutes:02}:{seconds:02}{separator}{frames:02}'


def timelines(project):
    for position in range(1,project.GetTimelineCount()+1):
        if timeline:=project.GetTimelineByIndex(position):
            yield timeline


def project_timeline(manager,project_id,timeline_id=None):
    project=manager.GetCurrentProject()
    if not project or project.GetUniqueId()!=project_id:
        raise UnsafeScoreEdit('当前达芬奇工程已切换，请重新选择时间线')
    if timeline_id is None:
        return project
    timeline=next((item for item in timelines(project) if item.GetUniqueId()==timeline_id),None)
    return project,check(timeline,'所选达芬奇时间线不存在')


def _media_details(row,item):
    media=item.GetMediaPoolItem()
    speed=item.GetSpeed() or {}
    row.update(media_uid=media.GetUniqueId() if media else None,speed=speed.get('Percentage'),speed_details=speed,
               source=_source_facts(media.GetClipProperty()) if media and row.get('path') else None)
    for field,method in (('start_subframe','GetStart'),('end_subframe','GetEnd')):
        row[field]=_call(item,method,True)
    if row['kind']=='video':
        row['video_fades']=_call(item,'GetFades')
    if row['kind']=='audio':
        row.update(gain=clips.audio_gain(item),fades=clips.read_native_fades(item),isolation=clips.read_voice_isolation(item))
        row['audio_mapping']=_call(item,'GetSourceAudioChannelMapping')


def written_audio(item,track):
    media=item.GetMediaPoolItem()
    row=dict(uid=item.GetUniqueId(),kind='audio',track=track,text=item.GetName(),start=item.GetStart(),end=item.GetEnd(),
             enabled=item.GetClipEnabled(),properties=_call(item,'GetProperties',default={}),
             markers=_call(item,'GetMarkers',default={}),color=_call(item,'GetClipColor'),
             flags=_call(item,'GetFlagList',default=[]),path=media.GetClipProperty('File Path') if media else None,
             source_in=item.GetSourceStartFrame(),source_out=item.GetSourceEndFrame(),
             fusion_count=_call(item,'GetFusionCompCount',default=0),fusion_names=_call(item,'GetFusionCompNameList',default=[]),
             links=[])
    _media_details(row,item)
    return row


def inspect(project,timeline):
    """Keep item IDs for writes and stable record addresses for comparing duplicates."""
    timeline_id=timeline.GetUniqueId()
    current=project.GetCurrentTimeline()
    if not current or current.GetUniqueId()!=timeline_id:
        raise UnsafeScoreEdit('达芬奇已切换时间线，已暂停时间线核对')
    state=snapshot(timeline)
    check(callable(getattr(timeline,'GetMarkers',None)) and isinstance(state['markers'],dict),
          '无法核对时间线标记')
    state['markers']=deepcopy(state['markers'])
    state['fps']=str(rate(timeline.GetSetting('timelineFrameRate')))
    state['start_timecode']=_call(timeline,'GetStartTimecode')
    items,addresses={},{}
    for track in state['tracks']:
        kind,index=track['kind'],track['index']
        if kind=='audio':
            track['subtype']=_call(timeline,'GetTrackSubType',kind,index)
        found=timeline.GetItemListInTrack(kind,index) or []
        found=sorted(found,key=lambda item:(item.GetStart(),item.GetEnd(),item.GetName()))
        check(len(found)==len(track['items']),'读取期间时间线片段发生变化')
        for row,item in zip(track['items'],found):
            uid=check(item.GetUniqueId(),'无法核实时间线片段身份')
            check(uid not in items and (item.GetStart(),item.GetEnd(),item.GetName())==
                  (row['start'],row['end'],row['text']),'读取期间时间线片段身份发生变化')
            items[uid]=item
            row.update(uid=uid,kind=kind,track=index)
            addresses[uid]=[kind,index,row['start'],row['end'],row['text'],row.get('path') or '']
            if kind=='subtitle':
                continue
            _media_details(row,item)
    for track in state['tracks']:
        for row in track['items']:
            peers=[]
            if row['kind']!='subtitle':
                for linked in items[row['uid']].GetLinkedItems() or []:
                    ident=linked.GetUniqueId()
                    if ident!=row['uid'] and ident in addresses:
                        peers.append(addresses[ident])
            row['links']=sorted(peers)
    current=project.GetCurrentTimeline()
    if not current or current.GetUniqueId()!=timeline_id:
        raise UnsafeScoreEdit('达芬奇已切换时间线，已暂停时间线核对')
    return state,items


def fingerprint(state):
    # Resolve markers use numeric indices. Normalize them before sorting JSON keys.
    normalized=json.loads(json.dumps(state,ensure_ascii=False))
    return hashlib.sha256(json.dumps(normalized,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def compare_copy(source,copy):
    def content(state):
        return dict(state,tracks=[dict(tr,items=[{k:v for k,v in row.items() if k!='uid'}
                                                for row in tr['items']]) for tr in state['tracks']])
    check(content(source)==content(copy),'副本与源时间线的画面、轨道或剪点属性不一致')


def index_libraries(music_paths, effects_paths, *, registered=None):
    """Resolve library aliases once for this task, without caching live timeline paths."""
    if not registered:
        return tuple(frozenset(clips.file_key(path) for path in paths) for paths in (music_paths, effects_paths))
    from library_selection import verified_path_keys
    return tuple(frozenset(verified_path_keys(paths, registered.get(role), clips.file_key))
                 for role, paths in (('music', music_paths), ('sfx', effects_paths)))


def classify(state, music_paths, effects_paths, *, include_music=True, include_sfx=True, library_index=None):
    """Return explicitly replaceable clips and the source audio/tail to keep."""
    picture=[row for tr in state['tracks'] if tr['kind']=='video' and tr['enabled']
             for row in tr['items'] if row['enabled'] and row['end']>row['start']]
    check(picture,'所选时间线没有可用的画面')
    first=min(row['start'] for row in picture)
    last=max(row['end'] for row in picture)
    visual_paths={clips.file_key(row['path']) for row in picture if row.get('path')}
    music,effects=library_index if library_index is not None else index_libraries(music_paths,effects_paths)
    selected={role for role,enabled in (('music',include_music),('sfx',include_sfx)) if enabled}
    both_indexed=bool(include_music and include_sfx and music and effects)
    targets={index for role,lanes in (('music',MUSIC_TRACKS),('sfx',EFFECT_TRACKS))
             if role in selected for index in lanes}
    remove,source,tail,retained_mix,retained_effects=[],[],[],[],[]
    crossfades=[]
    for track in state['tracks']:
        if track['kind']!='audio':
            continue
        name=str(track['name'] or '').strip()
        index=track['index']
        named_role='music' if MUSIC_NAMES.fullmatch(name) else 'sfx' if EFFECT_NAMES.fullmatch(name) else None
        for row in track['items']:
            path=row.get('path') or ''
            asset=clips.file_key(path) if path else None
            origin=row.get('source') or {}
            video_links=[peer for peer in row['links'] if peer[0]=='video']
            stem=Path(path).stem
            desc=' '.join((name,row['text'],stem))
            where=f'A{index} · {row["text"]}（{timecode(state,row["start"])}）'
            audible=track['enabled'] and row['enabled']
            # Resolve can expose a Fairlight transition as a separate TimelineItem.
            # Keep its ID for native rendering and copy verification, never as a file.
            if (not path and index not in TARGET_TRACKS and not row['links']
                    and not any(row.get(k) is not None for k in ('media_uid','source','source_in','source_out'))
                    and NATIVE_CROSSFADE.fullmatch(row['text'].strip())):
                if audible:
                    crossfades.append((row,where))
                continue
            long_source=video_links or asset in visual_paths or origin.get('media_kind')=='video'
            ambience=bool(not long_source and AMBIENT_NAMES.search(desc))
            identified_tail=(TAIL_NAMES.search(name) or long_source and TAIL_NAMES.search(desc)
                             or any(TAIL_NAMES.search(peer[4]) for peer in video_links)
                             or index in EFFECT_TRACKS and re.search(r'片尾原声|尾帧音效|尾卡音效',row['text']))
            if identified_tail and row['end']>=last-round(2*rate(state['fps'])):
                check(index in EFFECT_TRACKS or index not in targets,
                      f'A{index} 的尾帧原声占用了配乐轨 · {row["text"]}')
                tail.append(row)
                continue
            if long_source or ambience or VOICE_NAMES.search(name) or name.startswith('原声'):
                check(index not in targets,f'{where} 有要保留的素材声音')
                if audible:
                    source.append(dict(row,ambient_only=ambience))
                continue
            roles={role for role,paths in (('music',music),('sfx',effects)) if asset in paths}
            if GENERATED_AUDIO.fullmatch(stem):
                roles={'sfx'}
            elif GENERATED_SCORE.fullmatch(stem):
                roles={'music'}
            elif named_role and path and origin.get('media_kind')=='audio':
                roles.add(named_role)
            elif not both_indexed and roles<=selected:
                # A single-role worker never indexes the other library. A path
                # alone cannot prove how this particular recording was used.
                roles.clear()
            if (roles and roles<=selected and (not named_role or named_role in selected)
                    and (len(roles)==1 or named_role in roles)):
                check(not row['links'] and not track['locked'],f'{where} 是已链接或锁定的旧音频')
                remove.append(dict(row,score_role=next(iter(roles)) if len(roles)==1 else named_role))
            elif roles or named_role and named_role not in selected or index in TARGET_TRACKS and index not in targets:
                if audible and row['start']<last and row['end']>first:
                    retained_mix.append(row)
                    if roles=={'sfx'} or (not roles and named_role=='sfx'):
                        retained_effects.append(row)
            elif VOICE_NAMES.search(desc):
                check(index not in targets,f'{where} 有要保留的素材声音')
                if audible:
                    source.append(dict(row,ambient_only=False))
            elif audible:
                # Unlabelled recordings may be the only dialogue available. Keep
                # them in the listening reference, never in a replacement or
                # isolation plan. native_rows reserves every occupied interval.
                if not origin and NATIVE_CROSSFADE.fullmatch(row['text'].strip()):
                    raise ValueError(f'{where} 无法核对交叉淡变的媒体信息')
                if not path and not row.get('media_uid') and any(
                        other is not row and other['start']<row['end'] and row['start']<other['end']
                        for other in track['items']):
                    raise ValueError(f'{where} 有无媒体来源的重叠条目，无法核对原剪点')
                source.append(dict(row,ambient_only=False,preserve_only=True))
    for fade,where in crossfades:
        first_frame,last_frame=fade['start'],fade['end']
        adjacent=[s for s in source if s['track']==fade['track'] and s.get('path')
                  and s['start']<last_frame and s['end']>first_frame]
        if not (len(adjacent)==2 and adjacent[0]['start']<=first_frame<adjacent[0]['end']==adjacent[1]['start']
                <last_frame<=adjacent[1]['end']):
            raise ValueError(f'{where} 无法确认交叉淡变两端的原声')
        source.append(dict(fade,ambient_only=True,native_transition=True))
    return dict(picture=picture,source=source,tail=tail,remove=remove,retained_mix=retained_mix,
                retained_effects=retained_effects,first=first,end=last)


def name_copy(project,source,*,label='配乐音效'):
    prefix='配乐' if label=='配乐音效' else label
    base=prefix+'_'+source.GetName()
    names={item.GetName() for item in timelines(project)}
    index=1
    name=base
    while name in names or name+'_处理中' in names:
        index+=1
        name=f'{base}_{index:02d}'
    return name


def _effect_end(spec,source,first,end,limit,fps):
    """Prefer the complete, metered WAV over a one-frame trim from rounding two boundaries."""
    if (fps==25 or spec.get('sfx_reference')=='original' or not spec.get('sfx_peak_profile') or spec['source_in_s']!=0
            or not source.get('fps') or source.get('start')!=0):
        return end
    duration=round(Fraction(str(spec['source_out_s']))*fps)
    whole_end=first+duration
    if duration<=0 or whole_end>limit or abs(whole_end-end)!=1:
        return end
    candidate={'path':str(spec['path']),'in':0,'out':clips.source_frame(spec['source_out_s'],source['fps']),
               'duration':duration,'timeline_fps':float(fps)}
    return whole_end if clips.full_pcm_window(candidate,source) else end


def native_rows(specs,facts,state,selection,*,attacks=None):
    fps=rate(state['fps'])
    origin=selection['first']-state['start_frame']
    stop=selection['end']-state['start_frame']
    plan_end=max(1,round(Fraction(stop-origin)*25/fps))

    def boundary(frame):
        return stop if frame==plan_end else origin+round(Fraction(frame)*fps/25)

    def transition(edge):
        result=dict(edge,**{field:boundary(edge[field]) for field in ('start_frame','end_frame','anchor_frame')})
        if result['start_frame']==result['end_frame']:
            result.update(kind='beat_cut',anchor_frame=result['start_frame'])
        return result

    rows=[]
    occupied=defaultdict(set)
    removed={row['uid'] for row in selection.get('remove',())}
    unavailable=set()
    for track in state['tracks']:
        if track['kind']!='audio' or track['index'] not in TARGET_TRACKS:
            continue
        lane=track['index']
        protected=[item for item in track['items'] if item['uid'] not in removed]
        if track['locked'] or (protected and not track['enabled']):
            unavailable.add(lane)
        occupied[lane].update((item['start']-state['start_frame'],item['end']-state['start_frame'])
                              for item in protected)
    for tail in selection['tail']:
        occupied[tail['track']].add((tail['start']-state['start_frame'],tail['end']-state['start_frame']))
    reserved=[(item['start']-state['start_frame'],item['end']-state['start_frame'])
              for item in (*selection['tail'],*selection.get('retained_effects',()))]

    def free_lane(lanes,first,end):
        return next((track for track in lanes if track not in unavailable and
                     all(end<=a or b<=first for a,b in occupied[track])),None)

    ordered=sorted(specs,key=lambda item:item['record_start_s'])
    # Pre-reserve the start of the next non-overlapping effect. An optional
    # one-frame extension cannot consume its first frame on the only free lane.
    effect_starts=[boundary(round(item['record_start_s']*25)) for item in ordered
                   if item.get('music_reference')!='original']
    for spec in ordered:
        clips.check_original_effect(spec)
        start=round(spec['record_start_s']*25)
        length=spec.get('record_length_frames',round((spec['source_out_s']-spec['source_in_s'])*25))
        first,end=boundary(start),boundary(start+length)
        planned=first,end
        music=spec.get('music_reference')=='original'
        source=facts[clips.file_key(spec['path'])]
        attack=spec.get('attack_frame')
        if not music:
            following=bisect_left(effect_starts,end)
            limit=effect_starts[following] if following<len(effect_starts) else stop
            limit=min(limit,stop,min((left for left,_ in reserved if left>=end),default=stop))
        if not music and attacks and attack in attacks:
            delta=attacks[attack]-state['start_frame']-boundary(attack)
            if (abs(delta)<=max(1,round(fps/25)) and origin<=first+delta<end+delta<=limit
                    and all(end+delta<=left or right<=first+delta for left,right in reserved)):
                first,end=first+delta,end+delta
        if not music:
            end=_effect_end(spec,source,first,end,limit,fps)
        lanes=MUSIC_TRACKS if music else EFFECT_TRACKS
        # The crossfade needs two tracks, while adjacent one-track effects can reuse A5.
        lane=free_lane(lanes,first,end)
        # Sub-frame alignment is optional. Do not lose an otherwise writable
        # episode because the extra frame would touch a protected clip.
        if lane is None and not music and (first,end)!=planned:
            first,end=planned
            if all(end<=left or right<=first for left,right in reserved):
                lane=free_lane(lanes,first,end)
        check(lane is not None,f'帧 {first+state["start_frame"]} 没有可用的 A{lanes[0]}／A{lanes[1]} 音轨')
        check(origin<=first<end<=stop,'新增音频超出可见画面或缺少可用帧')
        row=clips.library_row(spec,source,lane,first,end-first,timeline_fps=fps)
        row.update(role='配乐' if music else '音效',spec=spec)
        if 'display_name' in spec:
            row['display_name']=spec['display_name']
        if not music:
            clips.add_effect_fades(row,spec,length,fps)
        else:
            check(audio_role(spec['role'])=='配乐','仅配乐可以引用原曲及其转场')
            if 'native_fades' in spec:
                row['native_fades']=dict(fade_in=boundary(start+spec['native_fades']['fade_in'])-first,
                                         fade_out=end-boundary(start+length-spec['native_fades']['fade_out']))
            for side,edge in zip(('in','out'),TRANSITION_EDGES):
                if edge in spec:
                    row[edge]=transition(spec[edge])
                    row['native_fades']['fade_'+side]=row[edge]['end_frame']-row[edge]['start_frame']
            # Fit in destination frames only after both transition edges are mapped.
            row=fit_music_fades(row,row['duration'])
        occupied[lane].add((first,end))
        rows.append(row)
    checked_transitions([clips.audio_window(row) for row in rows if row['role']=='配乐'],'配乐')
    return rows


def verify_preserved(baseline,current,removed,added,isolation,enabled_tracks,created_tracks=(),*,added_markers=None):
    expected_markers=baseline['markers']
    if added_markers:
        check(not expected_markers.keys() & added_markers.keys(),'新增复核标记与副本原有标记冲突')
        expected_markers={**expected_markers,**added_markers}
    check(current['settings']==baseline['settings'] and current['markers']==expected_markers and
          current['start_frame']==baseline['start_frame'] and current.get('fps')==baseline.get('fps') and
          current.get('start_timecode')==baseline.get('start_timecode'),'副本的时间线设定或标记发生变化')
    now=[row['uid'] for track in current['tracks'] for row in track['items']]
    check(len(now)==len(set(now)) and added<=set(now) and not removed.intersection(now),
          '新增或移除的音频身份读回不一致')
    by_track={(track['kind'],track['index']):track for track in current['tracks']}
    for old in baseline['tracks']:
        identity=old['kind'],old['index']
        found=check(by_track.pop(identity,None),'副本缺少受保护的原有轨道')
        expected=[]
        for row in old['items']:
            if row['uid'] not in removed:
                expected.append(dict(row,isolation=isolation[row['uid']]) if row['uid'] in isolation else row)
        actual=[row for row in found['items'] if row['uid'] not in added]
        check(len(expected)==len(actual),'副本有受保护的片段数量发生变化')
        for wanted,observed in zip(expected,actual):
            if wanted['uid'] in isolation:
                # Resolve stores the same isolation state in clip properties as well.
                keys={'AudioVoiceIsolationEnabled','AudioVoiceIsolationAmount'}
                wanted=dict(wanted,properties={k:v for k,v in wanted['properties'].items() if k not in keys})
                observed=dict(observed,properties={k:v for k,v in observed['properties'].items() if k not in keys})
            check(wanted==observed,f'副本有受保护的片段发生变化 · {wanted["text"]}')
        check(old['name']==found['name'] and old['locked']==found['locked'] and old.get('subtype')==found.get('subtype') and
              found['enabled']==(identity in enabled_tracks or old['enabled']), '副本有受保护的轨道发生变化')
    check(set(by_track)==set(created_tracks) and all(tr['name']==FIXED_NAMES[str(index)] and not tr['locked']
              and all(row['uid'] in added for row in tr['items'])
              for (_,index),tr in by_track.items()),'副本出现本任务以外的新增轨道或剪点')
    check(all(track['enabled'] for key,track in by_track.items() if key in enabled_tracks),
          '副本新增的配乐或音效轨道未启用')
