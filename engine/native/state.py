from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import time

if __package__=='native':
    from audio_track_contract import (FIXED_NAMES,LIBRARY_TRACKS,NATIVE_LAYOUT_VERSION,SOURCE_ROLE,
        SOURCE_TRACKS,TAIL_TRACK,checked_transitions,dialogue_layout)
else:
    from ..audio_track_contract import (FIXED_NAMES,LIBRARY_TRACKS,NATIVE_LAYOUT_VERSION,SOURCE_ROLE,
        SOURCE_TRACKS,TAIL_TRACK,checked_transitions,dialogue_layout)


class CancelledError(RuntimeError):
    pass


class RetryableEditError(RuntimeError):
    """A journal-backed Resolve operation can safely be repeated once."""


@contextmanager
def episode_readback(number):
    """Identify a failed live readback without changing its exception type.

    Only wrap checks of a specific owned timeline, never project-wide errors,
    cancellation or an arbitrary timeline identified by its display name.
    """
    try:
        yield
    except (CancelledError,RetryableEditError):
        raise
    except (RuntimeError,ValueError,KeyError) as error:
        if number is not None:
            error.source_edge_episode=str(number)
        raise


def restore_source_edges(work,record):
    """A truncated journal must not hide a track from the owned attempt."""
    attempt=Path(record['attempt']).resolve()
    check(attempt.parent==work/'attempts','制作记录的分集路径不属于本任务')
    evidence=attempt/'源片边界核对.json'
    if not evidence.is_file():
        return
    saved=read(evidence)
    recorded=record.get('source_edges',[])
    check(isinstance(saved,list) and isinstance(recorded,list),'源片边界记录格式异常，已保留时间线')
    merged={}
    for edge in saved+recorded:
        check(isinstance(edge,dict) and isinstance(edge.get('row'),dict)
              and isinstance(edge.get('proof'),dict),'源片边界记录不完整，已保留时间线')
        row=edge['row']
        address=(row.get('kind'),row.get('track'),row.get('at'))
        check(address not in merged or merged[address]==edge,
              '同一剪点的两份源片边界记录冲突，已保留时间线')
        merged[address]=edge
    if merged:
        record['source_edges']=list(merged.values())


def temporary_edit_error(error):
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    if isinstance(error, OSError):
        return getattr(error, 'winerror', None) in (32, 33)
    # These are explicit native API failures, after an owned rollback or a
    # recorded save barrier. Identity, fingerprint and input errors stay final.
    return isinstance(error, RuntimeError) and str(error).startswith((
        '无法保存追加分集', '保存新工程失败', '无法关闭刚保存的新工程', '无法重开新工程',
        '无法创建轨道 ', '无法命名轨道 ', '音画链接失败', '无法导入媒体 ',
        '无法恢复已保存的分集时间线', '片尾滤色设置失败',
    ))


def cancel_requested(job,work):
    return Path(job.get('_cancel_file',Path(work)/'cancel.requested')).is_file()


def check_cancel(job,work):
    if cancel_requested(job,work):
        raise CancelledError('任务已取消；已保存的时间线和制作记录保留，可重试继续核对')

def check(cond, message):
    if not cond:
        raise RuntimeError(message)
    return cond


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path=Path(path)
    # Separate writers must not share a predictable .tmp file. Flush the
    # write-ahead journal before its atomic replace and before native saves.
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                                         prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            json.dump(value,stream,indent=2,ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(10):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if getattr(error,'winerror',None) not in (5,32,33) or attempt==9:
                    raise
                time.sleep(.05)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _audio_transitions(rows):
    sources=[row for row in rows if row['role']==SOURCE_ROLE]
    tracks,source_pairs=dialogue_layout(sources)
    check([row['track_index'] for row in sources]==tracks,'原生同期声切点与分轨计划不符')
    music=[row for row in rows if row['role']=='配乐']
    music_pairs=checked_transitions(music,'配乐')
    return [dict(transition,role=outgoing['role'],outgoing_track_index=outgoing['track_index'],
                 incoming_track_index=incoming['track_index'])
            for transition,outgoing,incoming in source_pairs+music_pairs]


def native_audio_plan(rows, *, previous=None):
    from .clips import audio_window
    items=list(previous['items']) if previous else []
    existing={(row['track_index'],row['start_frame']) for row in items}
    items.extend(audio_window(row) for row in rows
                 if row['kind']=='audio' and (row['track'],row['at']) not in existing)
    items.sort(key=lambda row:(row['track_index'],row['start_frame']))
    ends={}
    for row in items:
        role,track=row['role'],row['track_index']
        allowed=SOURCE_TRACKS if role==SOURCE_ROLE else LIBRARY_TRACKS.get(role,())
        if role=='片尾原声':
            allowed=(TAIL_TRACK,)
        check(track in allowed,'片段用途与原生音轨编号不符')
        check(ends.get(track,0)<=row['start_frame']<row['end_frame'],
              '同一音轨的音频片段发生交叠，无法保留完整剪点')
        ends[track]=row['end_frame']
    return dict(version=NATIVE_LAYOUT_VERSION,items=items,transitions=_audio_transitions(items))


def verify_native_audio(timeline, evidence, *, project_uid=None):
    """Read the requested native audio fields again on a saved or imported timeline."""
    if evidence is None:
        return None
    from .clips import file_key, observed_audio_fields, verify_library_media
    check(evidence['version']==NATIVE_LAYOUT_VERSION,'原生音频核对版本与计划不符')
    origin=timeline.GetStartFrame()
    check(timeline.GetTrackCount('audio')==len(FIXED_NAMES),'原生音轨数量与计划不符')
    observed=[]
    remap={}
    for track in range(1,len(FIXED_NAMES)+1):
        check(timeline.GetTrackName('audio',track)==FIXED_NAMES[str(track)],'原生音轨名称与计划不符')
        planned=[row for row in evidence['items'] if row['track_index']==track]
        items=sorted(timeline.GetItemListInTrack('audio',track) or [],key=lambda item:item.GetStart())
        check(len(items)==len(planned),f'A{track} 原生音频片段数量与计划不符')
        if planned:
            check(timeline.GetIsTrackEnabled('audio',track) is True,f'A{track} 原生音轨被静音')
        for item,row in zip(items,planned):
            start,end=item.GetStart()-origin,item.GetEnd()-origin
            check((start,end)==(row['start_frame'],row['end_frame']),f'A{track} 原生音频的起止帧与计划不符')
            check(item.GetClipEnabled() is True,f'A{track} 原生音频片段未启用')
            clip=item.GetMediaPoolItem()
            path=clip.GetClipProperty('File Path') if clip else None
            check(path and file_key(path)==file_key(row['path']),f'A{track} 原生音频片段引用的素材与计划不符')
            if 'library_identity' in row:
                verify_library_media(clip,row['path'],row['library_identity'],project_uid=project_uid,
                                     remap=remap,readback=True)
            observed.append(dict(row,track_index=track,start_frame=int(start),end_frame=int(end),path=path,
                                 **observed_audio_fields(item,row)))
    check(len(observed)==len(evidence['items']),'原生音频核对记录引用了无效音轨')
    if any('gain_envelope' in row for row in observed):
        from .volume_keys import verify_timeline
        verify_timeline(timeline,observed)
    transitions=_audio_transitions(observed)
    check(transitions==evidence['transitions'],'原生音频转场与计划不符')
    return dict(version=NATIVE_LAYOUT_VERSION,items=observed,transitions=transitions)


def snapshot(p,t,*,audio_evidence=None):
    from .clips import read_voice_isolation
    origin=t.GetStartFrame()
    tracks = []
    for k in ("video","audio","subtitle"):
        for tr in range(1,t.GetTrackCount(k)+1):
            items = []
            live=t.GetItemListInTrack(k,tr) or []
            if live and k in ('video','subtitle'):
                label='画面' if k=='video' else '字幕'
                check(t.GetIsTrackEnabled(k,tr) is True,f'{label}第 {tr} 条轨道未启用，无法确认成片')
            for item in live:
                d = {"name":item.GetName(), "start":item.GetStart()-origin,
                     "end":item.GetEnd()-origin, "enabled":item.GetClipEnabled()}
                if k != "subtitle":
                    clip = item.GetMediaPoolItem()
                    d.update(path=clip.GetClipProperty("File Path") if clip else None,
                             source_in=item.GetSourceStartFrame(), source_out_native=item.GetSourceEndFrame(),
                             clip_uid=clip.GetUniqueId() if clip else None)
                    if k == "audio":
                        props=item.GetProperties() or {}
                        d["audio_gain_db"] = props.get("AudioVolume")
                        if tr in SOURCE_TRACKS:
                            isolation=read_voice_isolation(item,props)
                            if isolation and isolation['enabled']:
                                d['voice_isolation']=isolation
                items.append(d)
            track={"kind":k,"index":tr,"name":t.GetTrackName(k,tr),"items":items}
            if k == 'audio' and any('voice_isolation' in item for item in items):
                track['enabled']=t.GetIsTrackEnabled(k,tr)
            tracks.append(track)
    settings = t.GetSetting() if hasattr(t, "GetSetting") and callable(t.GetSetting) else t.GetSettings()
    state={"project":p.GetName(),"uid":p.GetUniqueId(),"timeline":t.GetName(),"timeline_uid":t.GetUniqueId(),
           "fps":settings.get("timelineFrameRate"), "width":settings.get("timelineResolutionWidth"),
           "height":settings.get("timelineResolutionHeight"),"start_frame":origin,
           "duration":t.GetEndFrame()-origin,"tracks":tracks}
    if audio_evidence is not None:
        state['native_audio']=verify_native_audio(t,audio_evidence,project_uid=state['uid'])
    check(t.GetStartFrame()==origin,'核对期间时间线起点发生变化，已停止读取')
    return state


