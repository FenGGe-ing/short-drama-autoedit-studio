"""Build and verify a new editable 25 fps vertical episode in Resolve."""
import json
from pathlib import Path
import subprocess
import time

from native_media_preflight import _source_facts
import resolve_edit
from fusion_zoom import apply_linear_zoom, read_zoom_evidence, validate_linear_values
from tail_screen import apply_tail_screen, inspect_tail_screen
from . import clips, finished_bin, markers, scaling, source_bins, templates
from .state import check, check_cancel, native_audio_plan, snapshot, write
if __package__ == 'native':
    from review_issues import build_issues
    from audio_track_contract import (NATIVE_LAYOUT_VERSION,SOURCE_ROLE,TAIL_FREEZE_FRAMES,TAIL_OVERLAY_FRAMES,
        TRANSITION_EDGES,expected_names,native_layout,role_tracks,verify_readback)
else:
    from ..review_issues import build_issues
    from ..audio_track_contract import (NATIVE_LAYOUT_VERSION,SOURCE_ROLE,TAIL_FREEZE_FRAMES,TAIL_OVERLAY_FRAMES,
        TRANSITION_EDGES,expected_names,native_layout,role_tracks,verify_readback)


def new_timeline(project, episode, template, job=None):
    job={} if job is None else job
    guard=job.get('_native_guard',lambda:None)
    register=job.get('_native_register',lambda kind,item:None)
    guard()
    if job.get('project_mode','new')!='current':
        for key, value in [('timelineFrameRate','25'), ('timelineResolutionWidth','1080'), ('timelineResolutionHeight','1920')]:
            if str(project.GetSetting(key)) != value:
                check(project.SetSetting(key, value), '无法设置工程 ' + key)
    pool = project.GetMediaPool()
    finished_bin.find(pool.GetRootFolder())  # Detect ambiguous output bins before importing the DRT.
    folder = source_bins.prepare(pool, episode, register, guard)
    guard()
    timeline = check(pool.ImportTimelineFromFile(str(template)), '达芬奇无法导入字幕 DRT：'+str(template))
    register('timeline',timeline)
    check(timeline.SetName(episode) and project.SetCurrentTimeline(timeline), '无法选中分集时间线')
    register('timeline',timeline)
    if job.get('project_mode','new')=='current':
        # Imported DRT keeps its own 25fps format. Never change the parent project.
        check(timeline.SetSetting('useCustomSettings','1'),'无法使用新分集独立时间线设置')
    check(timeline.SetStartTimecode('01:00:00:00'), '无法设置时间线起点')
    state = snapshot(project, timeline)
    check(float(state['fps'])==25,'字幕模板的原生时间线不是25 fps：'+str(template))
    check((str(state['width']),str(state['height']))==('1080','1920'),'字幕模板画幅需为1080×1920：'+str(template))
    check(not any(t['items'] for t in state['tracks']), '字幕模板含样片或示例字幕：'+str(template))
    check(timeline.GetTrackCount('subtitle')>=1,'字幕模板缺少原生字幕轨：'+str(template))
    check(timeline.GetIsTrackEnabled('subtitle',1) or timeline.SetTrackEnable('subtitle',1,True),'无法启用模板的第一条字幕轨')
    check(not timeline.GetIsTrackLocked('subtitle',1) or timeline.SetTrackLock('subtitle',1,False),'无法解锁模板的第一条字幕轨')
    timeline_id = check(timeline.GetUniqueId(), '分集时间线缺少身份')
    job['_finished_bin'] = finished_bin.place(
        pool, timeline, folder, lambda: _guard_destination(project, timeline_id, guard),
        job.get('_protected_media_uids', ()))
    return timeline


def _aac_seconds(job, key):
    """ADTS format.duration is a bitrate estimate. Count decoded samples instead."""
    probe=job.get('ffprobe') or Path(job['ffmpeg']).with_name('ffprobe.exe')
    try:
        result=subprocess.run([str(probe), '-v', 'error', '-select_streams', 'a:0', '-show_frames',
                               '-show_entries', 'frame=nb_samples:stream=sample_rate', '-of', 'json', str(key)],
                              capture_output=True, timeout=20, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode or result.stderr.strip():
            return None
        data=json.loads(result.stdout)
        rate=int(data['streams'][0]['sample_rate'])
        samples=[int(frame['nb_samples']) for frame in data['frames']]
        if rate>0 and samples and min(samples)>0:
            return sum(samples)/rate
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError, KeyError, IndexError, OverflowError):
        pass
    return None


def _complete_audio(item,key,job,durations):
    if not job.get('ffprobe') and not job.get('ffmpeg'):
        return False
    if key not in durations:
        from music_score import source_duration
        durations[key]=(_aac_seconds(job,key) if Path(key).suffix.lower()=='.aac' else source_duration(job,key))
    source=_source_facts(item.GetClipProperty() or {})
    length=durations[key]
    return (source['media_kind']=='audio' and source['start']==0 and source['out'] is not None and source['fps'] and
            length is not None and length>0 and abs(source['out']/source['fps']-length)<=2/source['fps'])


def _original_audio_paths(audio):
    paths=set()
    for spec in audio:
        clips.check_original_effect(spec)
        if spec.get('music_reference')=='original' or spec.get('sfx_reference')=='original':
            paths.add(spec['path'])
    return paths


def audio_media_items(pool, paths, job, durations, *, folder=None):
    """When a destination is given only reuse its directly contained sources."""
    pending=set(paths)
    result={}
    folders=[folder if folder is not None else pool.GetRootFolder()] if pending else []
    while folders and pending:
        current=folders.pop()
        for item in current.GetClipList() or []:
            path=item.GetClipProperty('File Path')
            if path and (key:=clips.file_key(path)) in pending and _complete_audio(item,key,job,durations):
                result[key]=item
                pending.remove(key)
        if folder is None:
            folders.extend(current.GetSubFolderList() or [])
    return result


def import_sources(pool, paths, job=None, *, reuse=(), library=None, folder=None, reuse_video=(), optional=None):
    job=job or {}
    guard=job.get('_native_guard',lambda:None)
    reuse={clips.file_key(path) for path in reuse}
    durations={}
    library=library or {}
    # Only a caller that owns an optional sound-effect cue may handle a failed
    # read. Never turn a path, folder, digest or project identity error into a skip.
    optional={} if optional is None else optional
    check(optional.keys()<=reuse, '仅原文件音效允许在导入前替补')
    check(library.keys()<=reuse,'虚拟库原件缺少完整音频核验')
    bound={}
    available=audio_media_items(pool,reuse,job,durations,folder=folder)
    before = source_bins.members(folder) if folder is not None else {}
    video_keys = {clips.file_key(path) for path in reuse_video}
    if video_keys:
        check(folder is not None and not video_keys & reuse, '视频素材复用范围无效')
        for item in before.values():
            path = item.GetClipProperty('File Path')
            if path and (key := clips.file_key(path)) in video_keys:
                if key in available:
                    # DRT re-import may assign a second ID to the shared tail.
                    # Match the standalone tail writer, never guess for footage.
                    check(folder.GetUniqueId() == pool.GetRootFolder().GetUniqueId(),
                          '同一媒体夹内有多个相同路径的视频，无法确认原件：'+path)
                    from shared_tail import _verify_tail_aliases
                    pair = (available[key], item)
                    _verify_tail_aliases(pair, Path(path).resolve())
                    item = min(pair, key=lambda clip: clip.GetUniqueId())
                available[key] = item
    sources = {}
    facts = {}
    for path in sorted(set(map(Path, paths))):
        guard()
        key = clips.file_key(path)
        if key in sources:
            continue
        clip = available.get(key)
        if clip is None:
            if folder is not None:
                source_bins.require_selected(pool, folder)
            imported=pool.ImportMedia([str(path)])
            if not imported and key in optional:
                guard()
                if folder is not None:
                    source_bins.require_selected(pool,folder)
                optional[key]='达芬奇未返回导入素材'
                continue
            check(imported, '无法导入媒体 ' + str(path))
            if key in library or key in optional:
                check(len(imported)==1,'虚拟库单个原件未能唯一导入')
            clip=imported[0]
            if folder is not None and clip.GetUniqueId() not in before:
                _register_import(job,folder,clip,path)
            if key in reuse and not _complete_audio(clip,key,job,durations):
                # Resolve can populate the native duration shortly after ImportMedia.
                # Re-read the same handle once, without importing another copy.
                if key in optional and durations.get(key):
                    time.sleep(.12)
                    guard()
                if key not in optional or not _complete_audio(clip,key,job,durations):
                    props=clip.GetClipProperty() or {}
                    native=_source_facts(props)
                    reason=(f"达芬奇未读回完整的原始音频：{path}（文件 {durations.get(key)} 秒，"
                            f"媒体池 {native['start']}–{native['out']} 帧，帧率 {native['fps']}）")
                    check(key in optional,reason)
                    guard()
                    actual=clip.GetClipProperty('File Path')
                    check(actual and clips.file_key(actual)==key and (not props.get('File Path') or
                          clips.file_key(props['File Path'])==key),'媒体路径与导入文件不符')
                    if folder is not None:
                        source_bins.require_selected(pool,folder)
                        check(clip.GetUniqueId() in source_bins.members(folder),'未能在指定媒体夹核对音效')
                    optional[key]=reason
                    continue
        if job.get('_protected_media_uids') and clip.GetUniqueId() in job['_protected_media_uids']:
            job.setdefault('_shared_media_receipts',[]).append(dict(path=str(path),media_uid=clip.GetUniqueId(),mode='readonly_reuse'))
        actual=clip.GetClipProperty('File Path')
        check(actual and clips.file_key(actual)==key, '媒体路径与导入文件不符')
        sources[key] = clip
        props=clip.GetClipProperty()
        facts[key] = _source_facts(props)
        if key in library:
            uid=check(clip.GetUniqueId(),'虚拟库原件缺少媒体池身份')
            check(bound.setdefault(uid,key)==key,'不同虚拟库原件被映射到同一个媒体池身份')
            check(not props.get('File Path') or clips.file_key(props['File Path'])==key,
                  '虚拟库原件的媒体池属性与导入路径不符')
            proof=dict(library[key],media_uid=uid,fps=facts[key]['fps'],out=facts[key]['out'])
            clips.verify_library_media(clip,path,proof)
            facts[key]['library_identity']=proof
        if key in durations:
            facts[key]['file_duration_s']=durations[key]
    check(library.keys()<=sources.keys()|{key for key,reason in optional.items() if reason},'部分虚拟库原件未导入')
    if folder is not None:
        guard()
        actual = source_bins.members(folder)
        check(all(item.GetUniqueId() in actual for item in sources.values()),
              '未能在指定媒体夹核对全部导入素材，保留其他媒体夹中的原件')
    return sources, facts


def _register_import(job,folder,clip,path):
    inventory=job.get('_native_imports')
    if inventory is None:
        return
    uid=check(clip.GetUniqueId(),'新导入素材缺少媒体池身份')
    if uid not in job.get('_protected_media_uids',()):
        inventory[uid]=dict(folder_uid=folder.GetUniqueId(),path=str(path))


def import_tail(pool, tail, job, folder):
    """The tail picture and its linked original sound share one root-level MOV."""
    guard=job.get('_native_guard',lambda:None)
    guard()
    source_bins.require_selected(pool,folder)
    root=pool.GetRootFolder()
    source_bins.select(pool,root)
    try:
        return import_sources(pool,[tail],job,folder=root,reuse_video=[tail])
    finally:
        guard()
        source_bins.require_selected(pool,root)
        source_bins.select(pool,folder)


def tail_row(path, kind, track, start, duration, gain=None):
    return dict(kind=kind, track=track, at=start, duration=duration, path=str(path), source_fps=25,
                gain_db=gain, **{'in': 0, 'out': duration})


def write_freeze(job, source, frame, freeze):
    # A 32-frame static shot needs CBR filler to attain the minimum actual bitrate.
    subprocess.run([str(job['ffmpeg']),'-nostdin','-n','-v','error','-i',str(source),'-vf',
                    f'select=eq(n\\,{frame}),loop=loop=31:size=1:start=0,setpts=N/(25*TB)',
                    '-r','25','-frames:v','32','-an','-c:v','libx264','-pix_fmt','yuv420p',
                    '-b:v','10000k','-minrate','10000k','-maxrate','10000k','-bufsize','20000k',
                    '-x264-params','nal-hrd=cbr:vbv-init=1.0:filler=1',
                    '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',str(freeze)],check=True)
    info=json.loads(subprocess.check_output([str(job['ffprobe']),'-v','error','-select_streams','v:0',
                    '-show_packets','-show_streams','-show_entries','packet=size:stream=bit_rate,avg_frame_rate,duration',
                    '-of','json',str(freeze)]))
    stream=info['streams'][0]
    packets=info['packets']
    rate=int(sum(int(p['size']) for p in packets)*8*25/32)
    check(len(packets)==32 and stream['avg_frame_rate']=='25/1' and float(stream['duration'])==32/25 and
          min(rate,int(stream['bit_rate']))>=7_000_000,'片尾定格帧数、时长或视频流码率不符')
    return rate


def check_tail(app, timeline, selected=None, expected_gain=None, tail_track=None):
    end = timeline.GetEndFrame()
    end_clip = max(timeline.GetItemListInTrack('video',1), key=lambda item: item.GetEnd())
    check(end_clip.GetEnd() == end and end_clip.GetStart() == end-32, '片尾定格须占用最后 32 帧')
    zoom = read_zoom_evidence(end_clip, timeline_fps=25, expected_source_fps=25, expected_source_range=[0,32])
    check(zoom['status'] == 'verified_zoom_graph', '片尾推近未保留')
    values = zoom['compositions'][0]['size_values']
    check(len(values) == 32, '片尾定格的可编辑推近没有覆盖 32 帧')
    validate_linear_values(values, 1.0, 1.1)
    overlays = [item for item in timeline.GetItemListInTrack('video',2) or [] if item.GetEnd() == end]
    check(len(overlays) == 1, '未能定位与时间线末帧对齐的片尾叠画')
    overlay = overlays[0]
    check(inspect_tail_screen(app,overlay)['status'] == 'verified_screen', '片尾滤色未保留')
    if selected is None:
        return
    tail_frames = TAIL_OVERLAY_FRAMES if selected['tail_is_original'] else min(TAIL_OVERLAY_FRAMES, end-timeline.GetStartFrame())
    check(overlay.GetStart() == end-tail_frames and timeline.GetIsTrackEnabled('video',2),
          f'片尾叠画须启用并覆盖最后 {tail_frames} 帧')
    media = overlay.GetMediaPoolItem()
    props = media.GetClipProperty()
    facts = _source_facts(props)
    source_path = Path(selected['tail_source'])
    source_key = clips.file_key(source_path)
    expected = dict(templates.tail_range(facts,tail_frames), path=str(source_path),
                    at=end-tail_frames-timeline.GetStartFrame(), duration=tail_frames)
    clips.validate(overlay,timeline,expected,facts)
    sounds = []
    for index in range(1,timeline.GetTrackCount('audio')+1):
        for sound in timeline.GetItemListInTrack('audio',index) or []:
            media = sound.GetMediaPoolItem()
            path = media.GetClipProperty('File Path') if media else None
            if path and sound.GetStart()==end-tail_frames and clips.file_key(path)==source_key:
                sounds.append((index,sound))
    check(len(sounds) == int(selected['tail_has_audio']), '已保存的片尾原声数量与所选 MOV 不一致')
    if sounds:
        index,sound = sounds[0]
        correct_track = index==tail_track if tail_track is not None else timeline.GetTrackName('audio',index)=='片尾原声 1'
        check(correct_track and timeline.GetIsTrackEnabled('audio',index), '片尾原声音轨位置或启用状态不符')
        clips.validate(sound,timeline,dict(expected,gain_db=expected_gain),facts)
        check(any(item.GetUniqueId() == sound.GetUniqueId() for item in overlay.GetLinkedItems() or []),
              '保存后原版尾帧画面与原声失去链接')
    return dict(sha256=selected['tail_sha256'], overlay_frames=tail_frames, freeze_frames=32,
                freeze_zoom=[1.0,1.1], screen=True, linked_audio=bool(sounds),
                audio_track=sounds[0][0] if sounds else None,
                audio_gain_db=(sound.GetProperties() or {}).get('AudioVolume') if sounds else None)


def reopen_new_project(manager, project, guard):
    name, uid = project.GetName(), project.GetUniqueId()
    guard()
    check(manager.SaveProject(),'保存新工程失败')
    guard()
    check(manager.CloseProject(project),'无法关闭刚保存的新工程')
    active = manager.GetCurrentProject()
    check(not active or (active.GetName() in ('Untitled Project','未命名项目','无标题项目')
                         and not active.GetTimelineCount()), '检测到用户已切换达芬奇工程，停止恢复本次新工程')
    project = check(manager.LoadProject(name),'无法重开新工程')
    check(project.GetUniqueId()==uid,'重开的工程不是本次新建工程')
    return project


def activate_timeline(project, timeline_id):
    timeline = next((item for i in range(1,project.GetTimelineCount()+1)
                     if (item:=project.GetTimelineByIndex(i)).GetUniqueId()==timeline_id),None)
    check(timeline and project.SetCurrentTimeline(timeline),'无法恢复已保存的分集时间线')
    return timeline


def _guard_destination(project, timeline_id, guard):
    # MediaPool.AppendToTimeline targets the active timeline even if the
    # caller still holds a valid handle to the intended one.
    guard()
    current=project.GetCurrentTimeline()
    check(timeline_id and current and current.GetUniqueId()==timeline_id,'分集时间线已切换，已停止写入')


def _selected_audio(job,work,plan,facts):
    """Resolve pending sound effects before any of their media enter a bin."""
    audio=plan.get('audio',[])
    if not any(spec.get('requires_isolated_a1_check') for spec in audio):
        return audio, None
    from isolation_sound import source_effects
    if 'timeline_frames' not in plan:
        # Legacy plans without an accepted frame count need the native V1 clock.
        _,pairs,_,_=clips.add_rows(dict(plan,audio=[]),facts)
        plan=dict(plan,timeline_frames=sum(picture['duration'] for picture,_ in pairs))
    selected=source_effects(job,work,plan)
    return [spec for index,spec in enumerate(audio)
            if not spec.get('requires_isolated_a1_check') or index in selected], selected


def _import_audio(pool,folder,job,work,plan,selected,project_uid,timeline_uid):
    from .effect_import import prepare
    audio=plan['audio']
    indices=[i for i,spec in enumerate(audio)
             if selected is None or not spec.get('requires_isolated_a1_check') or i in selected]
    active=[(selected or {}).get(i,audio[i]) for i in indices]
    library=clips.library_identities(active,project_uid,timeline_uid)

    def load(specs,proofs,optional):
        return import_sources(pool,{Path(row['path']).resolve() for row in specs},job,
                              reuse=_original_audio_paths(specs),folder=folder,library=proofs,optional=optional)

    sources,facts,resolved,events=prepare(job,work,active,library,load,plan)
    skipped=set()
    if events:
        # Keep the signed plan, original effect indices and fixed lanes intact.
        audio=list(audio)
        for i,prior,current in zip(indices,active,resolved):
            if current is None:
                skipped.add(i)
            elif current is not prior:
                audio[i]=current
        plan=dict(plan,audio=audio)
    return sources,facts,plan,skipped


def _timeline_rows(job,work,plan,rows,*,selected=None):
    """Keep planned track assignments, including those of legacy resumed jobs."""
    if not any('isolated_sfx_index' in row for row in rows):
        return rows
    from isolation_sound import source_effects

    if selected is None:
        selected=source_effects(job,work,plan)
    result=[]
    for row in rows:
        index=row.get('isolated_sfx_index')
        if index is None:
            result.append(row)
        elif index in selected:
            result.append(dict(row,gain_db=selected[index].get('gain_db')))
    return result


def _verify_markers(timeline,work,receipt,*,current_mode):
    if current_mode:
        from append_project import verify_saved_markers
        verify_saved_markers(timeline,receipt)
    else:
        markers.verify(timeline,receipt,'reopened')
    write(work/'复核标记.json',receipt)


def verify_source_edges(timeline, receipts):
    """Re-prove exceptional mixed-rate cuts on the currently loaded media.

    The native snapshot remains raw and is independently compared byte for
    byte. A matching raw pair alone cannot verify its speed or timebase.
    """
    if not receipts:
        return
    items=clips.index_track_items(timeline,[entry['row'] for entry in receipts])
    for entry in receipts:
        row=entry['row']
        item=check(items.get(clips.row_address(row)),'源片边界复核时未找到对应片段')
        media=check(item.GetMediaPoolItem(),'源片边界复核时素材缺失')
        facts=_source_facts(media.GetClipProperty())
        actual=clips.validate(item,timeline,row,facts)
        before=entry['proof']
        paired_frames=(actual.get('source_start_time_basis')=='frame_coordinate'
                       and actual.get('source_end_time_basis')=='frame_coordinate'
                       and actual.get('raw_start')==row['in'])
        if before.get('source_start_time_basis')=='frame_coordinate':
            check(paired_frames or actual.get('source_start_seconds') is not None,
                  '重新读取时原生起止时间缺少成对证据：'+row['path'])
        if before.get('source_start_seconds') is not None and not paired_frames:
            # Earlier receipts stored a literal zero in the seconds field.
            # Its unit is ambiguous, but the same exact zero has not moved.
            same_zero=(before['source_start_seconds']==0 and actual.get('source_start_time_raw')==0
                       and actual.get('raw_start')==row['in'])
            check(same_zero or (actual.get('source_start_seconds') is not None
                  and abs(actual['source_start_seconds']-before['source_start_seconds'])<=2e-6),
                  '重新读取时源起始时间缺失或有变化：'+row['path'])
        check(all(actual.get(key)==before[key] for key in (
            'native_start','native_out','raw_start','raw_end','start','end_exclusive',
            'endpoint_convention','timeline_duration','timeline_fps','source_fps','last_projected_frame')),
            '重新读取的源片区间或时间基有变化：'+row['path'])


def build(app, manager, project, job, work, plan, selected=None, scale_report=None):
    guard=job.get('_native_guard',lambda:None)
    current_mode=job.get('project_mode','new')=='current'
    guard()
    if scale_report is None:
        scale_report = scaling.new_report(job)
    episode = resolve_edit.canonical_episode(job['episode'])
    selected=selected or templates.prepare(job,work)
    audio_names=expected_names(plan,selected['tail_has_audio'])
    editable=native_layout(plan)
    tail=Path(selected['tail_source'])
    timeline = new_timeline(project, episode, Path(selected['drt']),job)
    timeline_id = timeline.GetUniqueId()
    media = Path(job['media']).resolve()
    pictures = {Path(entry['path']).resolve() for entry in plan['segments']}
    paths = pictures | {Path(entry['path']).resolve() for entry in plan.get('dialogue_segments',[])}
    check(paths and all(path.is_file() and (path == media or media in path.parents) for path in paths), '选段引用了本次素材目录以外的文件')
    pool = project.GetMediaPool()
    folder = check(source_bins.find(pool.GetRootFolder(),episode),'无法回读本集媒体夹')
    source_bins.require_selected(pool,folder)
    sources, facts = import_sources(pool,paths,job,folder=folder,reuse_video=paths)
    active_audio,selected_effects = _selected_audio(job,work,plan,facts)
    skipped_effects=set()
    if active_audio:
        audio_sources,audio_facts,plan,skipped_effects=_import_audio(
            pool,folder,job,work,plan,selected_effects,project.GetUniqueId(),timeline_id)
        sources.update(audio_sources)
        facts.update(audio_facts)
    from . import volume_draft
    plan,selected_effects,skipped_effects,volume_notice=volume_draft.plan_for_write(
        app,pool,plan,facts,selected_effects,skipped_effects)
    audio=plan.get('audio',[])
    for source in sorted(pictures):
        guard()
        if current_mode:
            from append_project import protect_scaling
            protect_scaling(scale_report,source,sources[clips.file_key(source)],'source',job)
        else:
            scaling.apply(scale_report, source, sources[clips.file_key(source)], 'source')
    rows, pairs, _, subtitles = clips.add_rows(plan, facts, selected_effects=selected_effects,
                                             skipped_effects=skipped_effects)
    isolated_tracks = {row['track'] for row in rows if row.get('voice_isolation',{}).get('enabled')}
    story_end = sum(picture['duration'] for picture,sound in pairs)
    check(story_end > 0, '正片没有有效画面')
    if selected['tail_is_original']:
        check(story_end >= 23, '正片不足 23 帧，无法在保留末尾 32 帧定格的同时完整叠加 55 帧原版片尾。')
    if 'timeline_frames' in plan:
        check(story_end == plan['timeline_frames'], '素材原生帧率和剪辑计划时长不同')
    last = pairs[-1][0]
    freeze = work/'片尾定格.mp4'
    frame = last['out'] - facts[clips.file_key(last['path'])]['start'] - 1
    write_freeze(job,last['path'],frame,freeze)
    guard()
    new_sources,new_facts = import_sources(pool, [freeze],job,folder=folder)
    sources.update(new_sources)
    facts.update(new_facts)
    local_ids={check(clip.GetUniqueId(),'无法核对分集素材身份') for clip in sources.values()}
    tail_sources,tail_facts = import_tail(pool,tail,job,folder)
    tail_uid=check(tail_sources[clips.file_key(tail)].GetUniqueId(),'无法核对尾帧素材身份')
    sources.update(tail_sources)
    facts.update(tail_facts)
    if current_mode:
        from append_project import protect_scaling
        protect_scaling(scale_report,freeze,sources[clips.file_key(freeze)],'freeze',job)
    else:
        scaling.apply(scale_report, freeze, sources[clips.file_key(freeze)], 'freeze')
    end = story_end+TAIL_FREEZE_FRAMES
    tail_frames = min(TAIL_OVERLAY_FRAMES, end)
    start = end-tail_frames
    hold = tail_row(freeze,'video',1,story_end,TAIL_FREEZE_FRAMES)
    overlay = tail_row(tail,'video',2,start,tail_frames)
    overlay.update(templates.tail_range(facts[clips.file_key(tail)],tail_frames))
    rows.extend([hold,overlay])
    linked = [(v,a) for v,a in pairs if a is not None]
    tail_gain = plan.get('tail_gain_db', 0 if selected['tail_is_original'] else -12)
    tail_track = role_tracks(plan,selected['tail_has_audio']).get('片尾原声')
    if selected['tail_has_audio']:
        accent = dict(overlay,kind='audio',track=tail_track,gain_db=tail_gain)
        if editable:
            accent['role']='片尾原声'
        rows.append(accent)
        linked.append((overlay,accent))
    rows=_timeline_rows(job,work,dict(plan,timeline_frames=story_end),rows,selected=selected_effects)
    guard()
    check_cancel(job,work)
    if editable:
        native_audio_plan(rows)
    enabled_tracks={row['track'] for row in rows if row['kind']=='audio'} if editable else isolated_tracks
    for kind,names in [('video',['剧情画面','片尾叠画']),
                       ('audio',[audio_names[str(i)] for i in range(1,len(audio_names)+1)]),
                       ('subtitle',['对白字幕'])]:
        guard()
        while timeline.GetTrackCount(kind) < len(names):
            added = timeline.AddTrack(kind,'stereo') if kind=='audio' else timeline.AddTrack(kind)
            check(added,'无法创建轨道 '+kind)
        for idx,name in enumerate(names,1):
            check(timeline.SetTrackName(kind,idx,name),'无法命名轨道 '+name)
        for idx in range(timeline.GetTrackCount(kind),len(names),-1):
            check(not timeline.GetItemListInTrack(kind,idx) and timeline.DeleteTrack(kind,idx),'空模板轨移除失败')
    for track in (1,2):
        guard()
        check(timeline.GetIsTrackEnabled('video',track) or timeline.SetTrackEnable('video',track,True),
              f'无法启用 V{track} 画面轨')
    for track in sorted(enabled_tracks):
        guard()
        check(timeline.GetIsTrackEnabled('audio',track) or timeline.SetTrackEnable('audio',track,True),
              f'无法启用 A{track} 音轨')
    volume_receipt=None
    if any('gain_envelope' in row for row in rows):
        check(editable and plan.get('music_volume_keys')==1,'未登记的配乐音量曲线，停止写入')
        timeline,volume_receipt=volume_draft.install_episode(
            app,project,timeline,rows,work,job,folder,sources,facts)
        timeline_id=timeline.GetUniqueId()
    def guard_destination():
        _guard_destination(project,timeline_id,guard)
    source_bins.require_selected(pool,folder)
    subtitle=clips.subtitle_import(pool,timeline,subtitles,work,guard=guard_destination)
    if subtitle:
        local_ids.add(check(subtitle.GetUniqueId(),'无法确认本集字幕素材身份'))
        _register_import(job,folder,subtitle,work/'匹配剧本台词.srt')
    job['_source_bins']=dict(episode=episode,folder_uid=folder.GetUniqueId(),
                             media_uids=sorted(local_ids),tail_uid=tail_uid)
    source_bins.verify(pool,job['_source_bins'])
    # Capture the accepted first append before any save/reopen. Rebuilding
    # these proofs from the reopened items would hide a changed endpoint.
    source_edges=[]
    for row in rows:
        if 'gain_envelope' in row:
            # Already present and checked in the imported music template.
            # Never apply the scalar level again or re-insert a missing curve.
            check(volume_receipt and clips.addressed_item(timeline,row),'整段配乐关键帧片段丢失')
            continue
        key = clips.file_key(row['path'])
        clips.append(timeline,pool,sources[key],row,facts[key],guard=guard_destination,source_edges=source_edges)
    # Linking and clip effects leave track membership and record positions intact.
    written_items = clips.index_track_items(timeline, rows)
    for picture,sound in linked:
        guard()
        pair = [written_items.get(clips.row_address(row)) for row in (picture, sound)]
        check(all(pair) and timeline.SetClipsLinked(pair,True),'音画链接失败')
    guard()
    apply_linear_zoom(check(written_items.get(clips.row_address(hold)), '片尾定格剪点缺失'),
                      1,1.1,scratch_dir=work/'fusion',timeline_fps=25,
                      expected_source_fps=25,expected_source_range=[0,32])
    guard()
    check(apply_tail_screen(app,check(written_items.get(clips.row_address(overlay)), '片尾叠画剪点缺失'))['status']
          =='verified_screen','片尾滤色设置失败')
    del written_items
    findings = build_issues(Path(job.get('_review_work',work.parent)), plan, selected.get('font_dependency', {}), snapshot(project, timeline))
    guard()
    marker_report = markers.apply(timeline, findings)
    guard()
    if not current_mode:
        if volume_receipt:
            # Once the first save can start, losing an export or proof file
            # must not cause the successfully saved timeline to be deleted.
            guard_destination()
            job['_native_register']('music_save',timeline)
        project = reopen_new_project(manager,project,guard)
    guard()
    timeline = activate_timeline(project,timeline_id)
    guard()
    finished_bin.verify(project.GetMediaPool(), timeline, job['_finished_bin'])
    source_bins.verify(project.GetMediaPool(),job['_source_bins'])
    check_cancel(job,work)
    _verify_markers(timeline,work,marker_report,current_mode=current_mode)
    stage='saved_current' if current_mode else 'reopened'
    scaling.verify(timeline, scale_report, stage)
    write(work/'超级缩放核对.json', scale_report)
    audio_evidence=native_audio_plan(rows) if editable else None
    state = snapshot(project,timeline,audio_evidence=audio_evidence)
    source_bins.verify_locations(state,tail,{tail_uid},local_ids)
    check(state['duration']==end and sum(len(tr['items']) for tr in state['tracks'] if tr['kind']!='subtitle')==len(rows),'已保存的剪点数量或时长不符')
    for track in isolated_tracks:
        check(timeline.GetIsTrackEnabled('audio',track),'保存后已做人声分离的同期原声轨被静音')
    saved_items = clips.index_track_items(timeline, rows)
    saved_audio=state.get('native_audio',{})
    audio_windows={(entry['track_index'],entry['start_frame']):entry for entry in saved_audio.get('items',())}
    score = []
    for row in rows:
        item = check(saved_items.get(clips.row_address(row)),'保存后对应剪点缺失：'+row['path'])
        bounds=clips.validate(item,timeline,row,facts[clips.file_key(row['path'])])
        if 'score' in row:
            check(timeline.GetIsTrackEnabled('audio',row['track']),'保存后配乐轨被静音')
            segment=dict(**row['score'],path=item.GetMediaPoolItem().GetClipProperty('File Path'),
                         track=timeline.GetTrackName('audio',row['track']),
                         start_frame=item.GetStart()-timeline.GetStartFrame(),
                         end_frame=item.GetEnd()-timeline.GetStartFrame())
            if editable:
                window=audio_windows[(row['track'],row['at'])]
                segment.update({key:window[key] for key in
                                ('track_index','native_fades','gain_envelope',*TRANSITION_EDGES) if key in window})
            if row['score'].get('music_reference')=='original':
                source=facts[clips.file_key(row['path'])]
                full=clips.full_pcm_window(row,source)
                segment.update(source_bounds=bounds,source_fps=row['source_fps'],media_uid=item.GetMediaPoolItem().GetUniqueId(),
                               media_source_start_frame=source['start'],source_start_frame=row['in'],source_end_frame=row['out'],
                               source_full_pcm=full,gain_db=clips.audio_gain(item))
                if full:
                    segment['source_trim_handles']=dict(left=item.GetLeftOffset(True),right=item.GetRightOffset(True),
                                                        duration=item.GetDuration(True))
            score.append(segment)
    effects=[(row,audio[row['sfx_peak_index']]) for row in rows if 'sfx_peak_index' in row]
    if effects:
        from sfx_guide import timeline_placement
        timeline_placement(work,effects,story_end/25)
    for picture,sound in linked:
        audio_id = saved_items[clips.row_address(sound)].GetUniqueId()
        picture_item = saved_items[clips.row_address(picture)]
        check(any(entry.GetUniqueId()==audio_id for entry in picture_item.GetLinkedItems() or []),'保存后同期声失去链接')
    track_receipt=verify_readback(timeline,plan,selected['tail_has_audio'])
    if editable:
        track_receipt.update(version=NATIVE_LAYOUT_VERSION,
            source_segments=[row for row in saved_audio['items'] if row['role']==SOURCE_ROLE],
            source_transitions=[row for row in saved_audio['transitions'] if row['role']==SOURCE_ROLE])
    write(work/'音轨命名核对.json',dict(track_receipt,stage=stage))
    if subtitles:
        receipt = resolve_edit.inspect_native_subtitles(timeline,{'subtitles':subtitles})
        check(receipt['status']=='verified', '保存后字幕与剧本计划不符 '+str(receipt.get('issues')))
    tail_receipt = check_tail(app,timeline,selected,tail_gain,tail_track)
    observed=templates.verify_style(app,timeline,selected['style_sha256'],work)
    write(work/'模板核对.json',dict(**selected,reopened_style_sha256=observed,tail_screen='verified',
                              tail_linked_audio=selected['tail_has_audio'],tail_timeline_range=[start,end],reopened_tail=tail_receipt,
                              verification_stage=stage,project_reloaded=not current_mode))
    write(work/'原生时间线.json',state)
    if source_edges:
        verify_source_edges(timeline,source_edges)
        write(work/'源片边界核对.json',source_edges)
        if '_source_edges' in job:
            job['_source_edges'].extend(source_edges)
    score_receipt=dict(fps=25,segments=score)
    if volume_receipt:
        score_receipt['music_keyframes']=volume_receipt
    if volume_notice:
        score_receipt['music_note']=volume_notice
    if editable:
        score_receipt.update(version=NATIVE_LAYOUT_VERSION,
                             transitions=[row for row in saved_audio['transitions'] if row['role']=='配乐'])
    write(work/'配乐分段核对.json',score_receipt)
    if current_mode:
        write(work/'共享媒体只读复用.json',dict(media=job.get('_shared_media_receipts',[])))
    return project,timeline,state
