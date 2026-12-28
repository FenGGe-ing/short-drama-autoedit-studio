"""Identity-bound append to an existing Resolve project; never replace its content."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import uuid

from native.state import check, read, write, check_cancel, cancel_requested, temporary_edit_error, RetryableEditError
from native.state import episode_readback, restore_source_edges

UNTITLED_NAMES=frozenset(('Untitled Project','未命名项目','无标题项目'))
RESUMABLE_PHASES=frozenset(('completed','save_pending','completed_receipt_pending','building','failed'))


def episode_numbers(name):
    """Recognize explicit episode labels anywhere, and customary numeric names."""
    from planner import number
    from episode_bin import episode_number
    text=str(name)
    values=set()
    fixed=episode_number(text)
    if fixed:
        values.add(str(fixed))
    for match in re.finditer(r'(?:第\s*)?([零〇一二两三四五六七八九十百千\d]+)\s*[集话]',text):
        try:
            value=number(match[1])
            if value>0: values.add(str(value))
        except (ValueError,KeyError):
            pass
    for match in re.finditer(r'(?<![A-Za-z0-9])(?:EPISODE|EP|E)\s*[#._-]?\s*(\d+)(?!\d)',text,re.I):
        if int(match[1])>0: values.add(str(int(match[1])))
    match=re.match(r'^\s*(\d+)(?=$|[\s_.-])',text)
    if match and int(match[1])>0:
        values.add(str(int(match[1])))
    # A range may be a compilation; mark it ambiguous rather than guessing.
    for match in re.finditer(r'(?:第\s*)?(\d+)\s*[-~～至到]\s*(\d+)\s*集',text):
        first,last=map(int,match.groups())
        if 0<first<=last and last-first<=1000:
            values.update(map(str,range(first,last+1)))
    return sorted(values,key=int)


def append_inventory(project):
    check(project,'请先在达芬奇打开要追加分集的工程')
    rows=[]
    for index in range(1,project.GetTimelineCount()+1):
        timeline=project.GetTimelineByIndex(index)
        name=timeline.GetName()
        numbers=episode_numbers(name)
        if not numbers:
            continue
        uid=timeline.GetUniqueId()
        for episode in numbers:
            rows.append(dict(episode=episode,timeline_uid=uid,name=name,ambiguous=len(numbers)>1))
    name=project.GetName()
    rate=project.GetSetting('timelineFrameRate')
    unnamed=name in UNTITLED_NAMES
    rendering=bool(project.IsRenderingInProgress())
    return dict(project_uid=project.GetUniqueId(),project=name,project_name=name,project_frame_rate=rate,
                existing_episodes=rows,append_supported=not unnamed and not rendering,
                append_note=('目标工程正在渲染，请完成后再追加' if rendering else '请先将工程命名保存后再追加' if unnamed else
                    f'新分集使用独立 25 fps、1080×1920 时间线；当前工程 {rate} fps 及已有时间线保持原样。'))


def assert_target(manager,job):
    project=manager.GetCurrentProject()
    check(job.get('project_mode','new')=='current','不是追加工程任务')
    check(isinstance(job.get('target_project_uid'),str) and job['target_project_uid'],'请重新读取当前工程后再提交追加任务')
    check(isinstance(job.get('target_project_name'),str) and job['target_project_name'],'缺少追加工程名称，请重新读取')
    check(project and project.GetUniqueId()==job['target_project_uid'],'达芬奇工程已切换，追加已停止；请打开提交时选择的工程重试')
    check(project.GetName()==job['target_project_name'],'目标工程已改名，请重新读取当前工程后再提交')
    check(not project.IsRenderingInProgress(),'目标工程正在渲染，请稍后追加')
    check(project.GetName() not in UNTITLED_NAMES,'请先将当前工程命名保存后再追加')
    return project


def _requested_rows(inventory,numbers):
    requested={str(int(n)) for n in numbers}
    result={}
    for row in inventory['existing_episodes']:
        if row['episode'] in requested:
            result.setdefault(row['episode'],[]).append(row)
    return result


def requested_existing(project,numbers):
    return _requested_rows(append_inventory(project),numbers)


def preflight(app,job,numbers):
    project=assert_target(app.GetProjectManager(),job)
    from export_recovery import guard as guard_export_recovery
    guard_export_recovery(project)
    inventory=append_inventory(project)
    inventory['requested_existing']=_requested_rows(inventory,numbers)
    return inventory


def _settings(project):
    values=project.GetSetting() or {}
    return {k:v for k,v in values.items() if k!='perfCacheClipsLocation'}


def media_inventory(pool):
    folders={}; clips={}
    def visit(folder):
        uid=folder.GetUniqueId()
        folders[uid]=dict(name=folder.GetName(),clips=[],folders=[])
        for item in folder.GetClipList() or []:
            item_id=item.GetUniqueId()
            folders[uid]['clips'].append(item_id)
            # Usage is a derived counter; adding a timeline need not alter media.
            props=item.GetClipProperty() or {}
            clips[item_id]=dict(name=item.GetName(),properties={k:v for k,v in props.items() if k not in ('Usage',)})
        for child in folder.GetSubFolderList() or []:
            folders[uid]['folders'].append(child.GetUniqueId())
            visit(child)
    visit(pool.GetRootFolder())
    return dict(folders=folders,clips=clips)


def _snapshot(project,timeline):
    from subtitle_proofread import live_snapshot
    # Marker frame keys are native integers; JSON journals turn them into text.
    # Compare the same lossless JSON representation on both sides of a restart.
    return json.loads(json.dumps(live_snapshot(project,timeline),ensure_ascii=False))


def owned_fingerprint(project,record):
    """Exact failed-scene evidence required before a later process may clean up."""
    timeline=None
    for i in range(1,project.GetTimelineCount()+1):
        candidate=project.GetTimelineByIndex(i)
        if candidate.GetUniqueId()==record.get('timeline_uid'):
            timeline=dict(uid=candidate.GetUniqueId(),name=candidate.GetName(),state=_snapshot(project,candidate))
            if record.get('music_binding'):
                from native.volume_keys import audio_fingerprint
                timeline['audio_fingerprint']=audio_fingerprint(candidate)
            break
    folder=None
    def visit(node):
        if node.GetUniqueId()==record.get('folder_uid'):
            return tree(node)
        for child in node.GetSubFolderList() or []:
            found=visit(child)
            if found:return found
    def tree(node):
        return dict(uid=node.GetUniqueId(),name=node.GetName(),
                    clips=sorted([dict(uid=item.GetUniqueId(),name=item.GetName(),
                        properties={k:v for k,v in (item.GetClipProperty() or {}).items() if k!='Usage'})
                        for item in node.GetClipList() or []],key=lambda r:r['uid']),
                    folders=sorted([tree(child) for child in node.GetSubFolderList() or []],key=lambda r:r['uid']))
    if record.get('folder_uid'):
        folder=visit(project.GetMediaPool().GetRootFolder())
    result=dict(timeline=timeline,folder=folder)
    if record.get('imports'):
        # A shared root or numeric episode bin is never owned. Compare only
        # this attempt's media identities before a later process can withdraw them.
        inventory=media_inventory(project.GetMediaPool())
        result['imports']={uid:dict(clip=inventory['clips'].get(uid),
                folder=next((key for key,row in inventory['folders'].items() if uid in row['clips']),None))
                for uid in record['imports']}
    return result


def _withdraw_imports(pool,record,protected,references,guard):
    """Never delete an existing folder or move a shared source during rollback."""
    if not record.get('imports'):
        return
    root=pool.GetRootFolder()
    folders={item.GetUniqueId():item for item in [root,*(root.GetSubFolderList() or [])]}
    removals=[]
    for parent in {row['folder_uid'] for row in record['imports'].values()}:
        folder=folders.get(parent)
        if not folder:
            continue
        for item in folder.GetClipList() or []:
            uid=item.GetUniqueId()
            receipt=record['imports'].get(uid)
            if (not receipt or receipt['folder_uid']!=parent or uid in protected or uid in references
                    or uid in record['preexisting_media_uids']):
                continue
            path=item.GetClipProperty('File Path')
            if path and Path(path).resolve()==Path(receipt['path']).resolve():
                removals.append(item)
    if removals:
        guard()
        check(pool.DeleteClips(removals),'无法撤回本次新增的分集素材')


def verify_retry_cleanup(project,record):
    expected=record.get('failure_fingerprint')
    check(isinstance(expected,dict),'上次中断留下的时间线或媒体夹没有可靠现场记录，已保留；请在达芬奇核对，不能自动删除后重试')
    check(owned_fingerprint(project,record)==expected,'上次未完成的时间线或媒体夹已被人工修改，已保留；请核对后另行处理')


def protected_state(project,guard):
    rows={}
    for i in range(1,project.GetTimelineCount()+1):
        guard()
        timeline=project.GetTimelineByIndex(i)
        rows[timeline.GetUniqueId()]=dict(name=timeline.GetName(),state=_snapshot(project,timeline))
    return dict(settings=_settings(project),timelines=rows,media=media_inventory(project.GetMediaPool()))


class SourceEdgeMismatch(RuntimeError):
    def __init__(self,episode,error):
        self.source_edge_episode=str(episode)
        super().__init__(f'第{episode}集的原生源边界核验失败，已保留时间线：{error}')


def _verify_source_edges(item,record):
    if record.get('source_edges'):
        from native.timeline import verify_source_edges
        try:
            verify_source_edges(item,record['source_edges'])
        except RuntimeError as error:
            raise SourceEdgeMismatch(item.GetName(),error) from error


def verify_protected(project,before,guard):
    from native.state import verify_native_audio

    guard()
    check(_settings(project)==before['settings'],'已有工程设置发生变化，停止继续追加')
    timelines={}
    for i in range(1,project.GetTimelineCount()+1):
        item=project.GetTimelineByIndex(i)
        timelines[item.GetUniqueId()]=item
    for uid,row in before['timelines'].items():
        guard()
        with episode_readback(row.get('task_episode')):
            check(uid in timelines and timelines[uid].GetName()==row['name'],'已有时间线身份或名称发生变化，停止继续追加')
            check(_snapshot(project,timelines[uid])==row['state'],'已有时间线的剪点、轨道、字幕或人工状态发生变化，停止继续追加')
            if 'native_audio' in row:
                verify_native_audio(timelines[uid],row['native_audio'])
            _verify_source_edges(timelines[uid],row)
    actual=media_inventory(project.GetMediaPool())
    for uid,row in before['media']['clips'].items():
        check(actual['clips'].get(uid)==row,'已有媒体属性发生变化，停止继续追加')
    for uid,row in before['media']['folders'].items():
        now=actual['folders'].get(uid)
        check(now and now['name']==row['name'] and set(row['clips']).issubset(now['clips'])
              and set(row['folders']).issubset(now['folders']),'已有媒体目录或内容发生变化，停止继续追加')
    guard()


def verify_saved_markers(timeline,receipt):
    from resolve_components.scripts import safe_markers
    inventory=safe_markers.read_markers(timeline)
    tokens=Counter(row.get('customData') for row in inventory.values())
    for row in receipt['markers']:
        actual=inventory.get(row['frame'])
        check(tokens[row['customData']]==1 and actual and safe_markers.marker_payload(actual)==safe_markers.marker_payload(row),
              '保存后无法核对分集复核标记')
    receipt['saved_current']=True
    return receipt


def protect_scaling(report,path,clip,role,job):
    """Shared media is reusable only without a source-property write."""
    from native import scaling
    if clip.GetUniqueId() not in job.get('_protected_media_uids',set()):
        return scaling.apply(report,path,clip,role)
    from super_scale import parse_resolution,classify_480p
    props=clip.GetClipProperty()
    dimensions=parse_resolution(props.get('Resolution')) or (None,None)
    classification=classify_480p(*dimensions)
    before=scaling.native_value(props.get('Super Scale'))
    target=report['multiplier'] if report['enabled'] else 1
    check(not classification['eligible'] or before==target,
          f'已有素材 {Path(path).name} 的超级缩放与本次请求不同；保留原属性，请使用独立素材或匹配原配置')
    report['sources'].append(dict(path=str(path),role=role,resolution=props.get('Resolution'),
        eligible=classification['eligible'],initial=before,applied=before,shared_readonly=True,media_uid=clip.GetUniqueId()))


def _export_backup(manager,project,path,guard,*,after_save=None):
    guard()
    check(manager.SaveProject(),'无法保存当前工程，未继续追加')
    guard()
    if after_save:
        after_save()
        guard()
    check(not path.exists(),'独立备份文件已存在')
    check(manager.ExportProject(project.GetName(),str(path),True) and path.is_file() and path.stat().st_size,'无法创建独立工程备份')
    guard()
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return dict(path=str(path),sha256=digest.hexdigest())


def append(job,work,prepared,on_episode,single):
    """Append only missing episodes. A task journal makes retries idempotent."""
    from native_export import resolve_lock,sdk
    from native import scaling,templates
    work=Path(work).resolve()
    check_cancel(job,work)
    root=work/'resolve'
    root.mkdir(parents=True,exist_ok=True)
    destination=Path(job['output_dir']).resolve()
    destination.mkdir(parents=True,exist_ok=True)
    task_id=check(job.get('id'),'追加任务缺少身份，请从工具箱重新提交')
    journal_path=root/'当前工程追加记录.json'
    journal={}
    selected=job.get('_selected_templates') or templates.prepare(job,root)
    templates.confirm_bound(selected)
    numbers=[str(int(entry['job']['episode'])) for entry in prepared]
    check(len(numbers)==len(set(numbers)) and numbers,'追加集号为空或重复')
    results=[]
    def progress(number,message):
        try:on_episode(number,message)
        except Exception as error:
            journal.setdefault('notification_errors',[]).append(dict(episode=number,error=str(error)))
    with resolve_lock(),sdk(job) as app:
        from native import finished_bin, source_bins, timeline
        from native.state import verify_native_audio
        # Read after taking the same lock as the writer; an earlier read may
        # miss a just-completed attempt and permit stale recovery decisions.
        if journal_path.is_file():
            journal=read(journal_path)
            check(journal.get('task_id')==task_id and journal.get('project_uid')==job.get('target_project_uid'),'已有追加记录属于其他任务或工程')
        else:
            journal=dict(schema_version=1,task_id=task_id,project_uid=job.get('target_project_uid'),episodes={},backups=[])
        manager=app.GetProjectManager()
        guard=lambda:assert_target(manager,job)
        project=guard()
        from export_recovery import guard as guard_export_recovery
        guard_export_recovery(project)
        original_timeline=project.GetCurrentTimeline()
        original_uid=original_timeline.GetUniqueId() if original_timeline else None
        original_tc=original_timeline.GetCurrentTimecode() if original_timeline else None
        original_page=app.GetCurrentPage()
        pool=project.GetMediaPool()
        original_folder=pool.GetCurrentFolder()
        selected['font_dependency']=templates.prepare_fonts(job,selected)
        write(root/'模板选择.json',selected)
        owned_timelines=set()
        owned_folders={}
        def save_journal():
            write(journal_path,journal)
        def publish_receipts(entry,record,repair=False):
            published=Path(entry['work']).resolve()/'resolve'
            attempt=Path(record['attempt']).resolve()
            check(attempt.parent==published/'attempts','追加记录的制作路径不属于本任务')
            def publish(path,value):
                if repair:
                    try:
                        if read(path)==value:
                            return
                    except (OSError,ValueError):
                        pass
                write(path,value)
            for file in attempt.glob('*.json'):
                if file.name=='源片边界核对.json' and record.get('source_edges'):
                    continue
                publish(published/file.name,read(file))
            if record.get('source_edges'):
                publish(published/'源片边界核对.json',record['source_edges'])
            receipt=published/'当前工程追加核验.json'
            backup=record.get('backup')
            if not backup and repair:
                try:
                    old=read(receipt)
                    if old.get('binding')==record['binding'] and old.get('backup') in journal['backups']:
                        backup=old['backup']
                except (OSError,ValueError):
                    pass
            publish(receipt,dict(verified=True,original_timelines_preserved=True,
                    binding=record['binding'],backup=backup or journal['backups'][-1],project_reloaded=False))
        def find_timeline(uid):
            return next((item for i in range(1,project.GetTimelineCount()+1)
                         if (item:=project.GetTimelineByIndex(i)).GetUniqueId()==uid),None)
        def verify_bin(item,record):
            if record.get('finished_bin'):
                finished_bin.verify(pool,item,record['finished_bin'])
            if record.get('source_bins'):
                source_bins.verify(pool,record['source_bins'])
        def verify_saved_edges():
            # The backup itself saves again. Verify only this task's known
            # edge-bearing timelines before exporting, not arbitrary user cuts.
            edges=[(uid,row) for uid,row in baseline['timelines'].items() if row.get('source_edges')
                   or any('gain_envelope' in s for s in row.get('native_audio',{}).get('items',()))]
            if not edges:
                return
            # As in live_snapshot, Resolve can expose incomplete properties
            # for an inactive timeline. Restore the saved selection for export.
            saved=project.GetCurrentTimeline()
            current=saved
            try:
                for uid,row in edges:
                    guard()
                    if not current or current.GetUniqueId()!=uid:
                        current=timeline.activate_timeline(project,uid)
                    _verify_source_edges(current,row)
                    if any('gain_envelope' in s for s in row.get('native_audio',{}).get('items',())):
                        with episode_readback(row.get('task_episode')):
                            verify_native_audio(current,row['native_audio'])
            finally:
                if saved and current and saved.GetUniqueId()!=current.GetUniqueId():
                    guard()
                    check(project.SetCurrentTimeline(saved),'无法恢复导出前选中的时间线')
        def cleanup(record):
            guard()
            check(not record.get('music_pending'),'整段配乐副本交接未完成，保留现场，禁止自动撤回')
            uid=record.get('timeline_uid')
            if uid:
                check(uid not in baseline['timelines'] or record.get('phase')=='building','拒绝撤回已有完成时间线')
                item=find_timeline(uid)
                if item:
                    check(item.GetName()==record.get('timeline_name'),'未完成时间线已改名，保留人工状态并停止自动撤回')
                    verify_bin(item,record)
                    if record.get('music_binding'):
                        from native.volume_keys import check_unused
                        verify_retry_cleanup(project,record)
                        check_unused(project,item)
                    guard()
                    check(pool.DeleteTimelines([item]),'无法撤回本次未完成时间线')
            folder_id=record.get('folder_uid')
            folder=owned_folders.get(folder_id)
            if folder is None and folder_id:
                def find(node):
                    if node.GetUniqueId()==folder_id: return node
                    for child in node.GetSubFolderList() or []:
                        value=find(child)
                        if value:return value
                folder=find(pool.GetRootFolder())
            references=set()
            if folder or record.get('imports'):
                for ti in range(1,project.GetTimelineCount()+1):
                    other=project.GetTimelineByIndex(ti)
                    for kind in ('video','audio','subtitle'):
                        for track in range(1,other.GetTrackCount(kind)+1):
                            for item in other.GetItemListInTrack(kind,track) or []:
                                source=item.GetMediaPoolItem()
                                if source: references.add(source.GetUniqueId())
            if folder:
                check(folder.GetName()==record.get('folder_name'),'未完成媒体夹已改名，保留人工状态')
                children=folder.GetClipList() or []
                check(not folder.GetSubFolderList(),'未完成媒体夹中有新增子目录，保留人工状态')
                child_ids={item.GetUniqueId() for item in children}
                unknown='imports' in record and not child_ids.issubset(record['imports'])
                if unknown or child_ids & (protected_media|references):
                    record['retained_shared_media_folder']=folder.GetName()
                else:
                    guard()
                    check(pool.DeleteFolders([folder]),'无法撤回本次未完成媒体夹')
            _withdraw_imports(pool,record,protected_media,references,guard)
            guard()
        try:
            # live_snapshot activates each timeline. A failed first read or
            # journal write must also restore the user's original selection.
            baseline=protected_state(project,guard)
            write(root/('追加前保护状态_'+uuid.uuid4().hex[:8]+'.json'),baseline)
            protected_media=set(baseline['media']['clips'])
            # A failed prior attempt is removable only through this task's exact IDs.
            for number in numbers:
                record=journal['episodes'].get(number)
                if record and record.get('phase') in ('building','failed') and (record.get('timeline_uid') or record.get('folder_uid')):
                    verify_retry_cleanup(project,record)
                    # The baseline includes interrupted objects; exclude only exact
                    # task-owned IDs, never an unrelated timeline inferred by name.
                    uid=record.get('timeline_uid')
                    if uid:
                        baseline['timelines'].pop(uid,None)
                        # The output bin is shared. Exclude only this failed timeline's
                        # verified media-pool item, whose ID differs from its timeline ID.
                        item=find_timeline(uid)
                        if item and record.get('finished_bin'):
                            verify_bin(item,record)
                            binding=record['finished_bin']
                            media_id=binding['media_uid']
                            check(media_id not in record['preexisting_media_uids'],'拒绝撤回已有成片')
                            baseline['media']['folders'][binding['folder_uid']]['clips'].remove(media_id)
                            baseline['media']['clips'].pop(media_id)
                            protected_media.discard(media_id)
                    folder_id=record.get('folder_uid')
                    if folder_id in baseline['media']['folders']:
                        for clip_id in baseline['media']['folders'][folder_id]['clips']:
                            if clip_id not in record.get('preexisting_media_uids',[]):
                                baseline['media']['clips'].pop(clip_id,None)
                                protected_media.discard(clip_id)
                        baseline['media']['folders'].pop(folder_id,None)
                        for row in baseline['media']['folders'].values():
                            row['folders']=[f for f in row['folders'] if f!=folder_id]
                    for clip_id,receipt in record.get('imports',{}).items():
                        parent=baseline['media']['folders'].get(receipt['folder_uid'])
                        if parent and clip_id in parent['clips'] and clip_id not in record['preexisting_media_uids']:
                            parent['clips'].remove(clip_id)
                            baseline['media']['clips'].pop(clip_id,None)
                            protected_media.discard(clip_id)
                    cleanup(record)
                    record.update(phase='retry_ready',timeline_uid=None,folder_uid=None)
                    save_journal()
            existing=requested_existing(project,numbers)
            pending=[]
            for entry,number in zip(prepared,numbers):
                previous=journal['episodes'].get(number,{})
                plan_hash=hashlib.sha256(json.dumps(entry['plan'],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
                if previous.get('phase') in ('completed','save_pending','completed_receipt_pending'):
                    guard()
                    item=find_timeline(previous.get('timeline_uid'))
                    with episode_readback(number):
                        check(item and previous.get('plan_sha256')==plan_hash,'已完成追加任务的时间线或计划已变动，不会覆盖；请核对原任务')
                        verify_bin(item,previous)
                        check(previous.get('verified_state') is not None and previous.get('frames') is not None,
                              '保存中断记录缺少核验状态，时间线已保留；请先人工核对，不会自动覆盖')
                        check(_snapshot(project,item)==previous['verified_state'],'本任务已保存的时间线又被人工修改，已保留，不能用旧计划覆盖')
                        verify_native_audio(item,previous.get('native_audio'))
                    # Only trust the owned attempt after checking plan and UID.
                    try:
                        restore_source_edges(Path(entry['work']).resolve()/'resolve',previous)
                    except (OSError,ValueError,RuntimeError) as error:
                        raise SourceEdgeMismatch(number,error) from error
                    _verify_source_edges(item,previous)
                    baseline['timelines'][item.GetUniqueId()]['task_episode']=number
                    if previous.get('source_edges'):
                        baseline['timelines'][item.GetUniqueId()]['source_edges']=previous['source_edges']
                    if 'native_audio' in previous:
                        baseline['timelines'][item.GetUniqueId()]['native_audio']=previous['native_audio']
                    if previous['phase']!='completed':
                        # A successful native SaveProject can precede a disk error or
                        # process exit. Never delete that possible commit on retry.
                        verify_protected(project,baseline,guard)
                        guard()
                        check(manager.SaveProject(),'无法保存恢复中的追加分集，现状已保留')
                        guard()
                        with episode_readback(number):
                            check(_snapshot(project,item)==previous['verified_state'],'恢复保存后的时间线不一致，现状已保留')
                            verify_bin(item,previous)
                            verify_native_audio(item,previous.get('native_audio'))
                            _verify_source_edges(item,previous)
                        publish_receipts(entry,previous)
                        previous.update(phase='completed',recovered_receipt=True)
                        previous.pop('error',None)
                        save_journal()
                    else:
                        # A completed 0.7.3 journal may outlive its published receipts.
                        # Restore them from this same attempt after verifying the live UID and edit.
                        publish_receipts(entry,previous,repair=True)
                    results.append(dict(episode=number,binding=previous['binding'],frames=previous['frames'],resumed=True))
                    progress(number,'分集时间线已保存并核对')
                elif number in existing:
                    if single:
                        raise RuntimeError('第'+number+'集已存在，未修改已有时间线')
                    results.append(dict(episode=number,skipped=True,existing=existing[number],message='已有本集时间线，已跳过并保留全部版本'))
                    progress(number,'已有分集，已跳过')
                else:
                    pending.append((entry,number,plan_hash))
            if pending:
                backup=destination/('追加前_'+uuid.uuid4().hex[:10]+'.drp')
                journal['backups'].append(_export_backup(manager,project,backup,guard,after_save=verify_saved_edges))
                save_journal()
            for entry,number,plan_hash in pending:
                guard()
                if cancel_requested(job,work):
                    results.append(dict(episode=number,cancelled=True,error='已取消，未继续写入本集'))
                    continue
                # Check again after potentially long analysis / prior episodes.
                if requested_existing(project,[number]):
                    check(not single,'第'+number+'集已在处理期间出现，已保留原时间线，未重复追加')
                    results.append(dict(episode=number,skipped=True,message='本集已在处理期间出现，已跳过'))
                    continue
                attempt=Path(entry['work']).resolve()/'resolve'/'attempts'/uuid.uuid4().hex[:10]
                attempt.mkdir(parents=True,exist_ok=False)
                record=dict(phase='building',plan_sha256=plan_hash,attempt=str(attempt),timeline_name=number,imports={},
                            backup=journal['backups'][-1],
                            preexisting_media_uids=sorted(protected_media))
                journal['episodes'][number]=record
                save_journal()
                def register(kind,item):
                    guard()
                    if kind=='music_candidate':
                        candidate=item.GetUniqueId()
                        draft=record.get('timeline_uid')
                        check(draft and draft in owned_timelines and candidate and candidate not in owned_timelines
                              and candidate not in baseline['timelines'] and not record.get('music_pending'),
                              '整段配乐副本缺少新的独立身份')
                        record['music_pending']=dict(draft=draft,candidate=candidate)
                    elif kind=='music_commit':
                        candidate=item.GetUniqueId()
                        draft=record.get('timeline_uid')
                        check(record.get('music_pending')==dict(draft=draft,candidate=candidate)
                              and item.GetName()==number and draft in owned_timelines,
                              '整段配乐最终身份与本集记录不符')
                        record.update(timeline_uid=candidate,timeline_name=number,
                                      music_binding=record.pop('music_pending'))
                        owned_timelines.remove(draft)
                        owned_timelines.add(candidate)
                    elif kind=='folder':
                        check(item.GetUniqueId() not in baseline['media']['folders'],'拒绝接管已有媒体夹')
                        record.update(folder_uid=item.GetUniqueId(),folder_name=item.GetName())
                        owned_folders[item.GetUniqueId()]=item
                    else:
                        check(item.GetUniqueId() not in baseline['timelines'],'拒绝接管已有时间线')
                        record.update(timeline_uid=item.GetUniqueId(),timeline_name=item.GetName())
                        owned_timelines.add(item.GetUniqueId())
                    save_journal()
                subjob=dict(entry['job'],project_mode='current',_native_guard=guard,_native_register=register,_source_edges=[],
                            _protected_media_uids=protected_media,_review_work=str(Path(entry['work']).resolve()),
                            _native_imports=record['imports'])
                progress(number,'正在追加并核对可编辑时间线')
                committed=False
                try:
                    scale_report=scaling.new_report(subjob)
                    project,created,state=timeline.build(app,manager,project,subjob,attempt,entry['plan'],selected,scale_report)
                    if subjob.get('_finished_bin'):
                        record['finished_bin']=subjob['_finished_bin']
                    if subjob.get('_source_bins'):
                        record['source_bins']=subjob['_source_bins']
                    guard()
                    verify_protected(project,baseline,guard)
                    verified=_snapshot(project,created)
                    binding=dict(project=project.GetName(),project_uid=project.GetUniqueId(),timeline=created.GetName(),timeline_uid=created.GetUniqueId())
                    # Durable write-ahead barrier: even a crash inside SaveProject
                    # must not leave a journal that authorizes deleting this scene.
                    record.update(phase='save_pending',binding=binding,frames=state['duration'],verified_state=verified)
                    if subjob['_source_edges']:
                        record['source_edges']=subjob['_source_edges']
                    if 'native_audio' in state:
                        record['native_audio']=state['native_audio']
                    save_journal()
                    committed=True
                    guard()
                    check(manager.SaveProject(),'无法保存追加分集')
                    guard()
                    verify_bin(created,record)
                    check(_snapshot(project,created)==verified,'追加分集保存后读回不一致')
                    verify_native_audio(created,record.get('native_audio'))
                    _verify_source_edges(created,record)
                    record.update(phase='completed',binding=binding,frames=state['duration'],verified_state=verified)
                    # Publish only finished receipts. The attempts remain available.
                    publish_receipts(entry,record)
                    results.append(dict(episode=number,binding=binding,frames=state['duration']))
                    save_journal()
                    progress(number,'分集时间线已保存并核对')
                    # Subsequent episodes must preserve earlier successful additions too.
                    baseline['timelines'][created.GetUniqueId()]=dict(name=created.GetName(),state=verified,task_episode=number)
                    if record.get('source_edges'):
                        baseline['timelines'][created.GetUniqueId()]['source_edges']=record['source_edges']
                    if 'native_audio' in record:
                        baseline['timelines'][created.GetUniqueId()]['native_audio']=record['native_audio']
                    media_now=media_inventory(pool)
                    baseline['media']=media_now
                    protected_media=set(media_now['clips'])
                except Exception as error:
                    if committed:
                        # A UI / receipt / persistence error cannot withdraw an
                        # already saved, verified timeline. Retain it for recovery.
                        record.update(phase='completed_receipt_pending',error=str(error),timeline_uid=created.GetUniqueId(),
                                      binding=dict(project=project.GetName(),project_uid=project.GetUniqueId(),timeline=created.GetName(),timeline_uid=created.GetUniqueId()))
                        try:save_journal()
                        except Exception:pass
                        message=f'第{number}集已进入保存阶段，但保存或结果记录未完成；时间线已保留，可在原工程重试核对：{error}'
                        if temporary_edit_error(error):
                            raise RetryableEditError(message) from error
                        raise RuntimeError(message) from error
                    record.update(phase='failed',error=str(error))
                    if subjob.get('_finished_bin'):
                        record['finished_bin']=subjob['_finished_bin']
                    try:
                        guard()
                        record['failure_fingerprint']=owned_fingerprint(project,record)
                    except Exception:
                        record.pop('failure_fingerprint',None)
                    save_journal()
                    try:
                        cleanup(record)
                        record.update(timeline_uid=None,folder_uid=None)
                        verify_protected(project,baseline,guard)
                        check(manager.SaveProject(),'无法保存失败后的原工程状态')
                    except Exception as recovery:
                        record['recovery_error']=str(recovery)
                        save_journal()
                        mismatch=getattr(recovery,'source_edge_episode',getattr(error,'source_edge_episode',None))
                        with episode_readback(mismatch):
                            raise RuntimeError(f'第{number}集追加中止：{error}；保留现状：{recovery}') from error
                    save_journal()
                    if getattr(error,'source_edge_episode',None) is not None:
                        raise
                    retryable=temporary_edit_error(error)
                    results.append(dict(episode=number,error=str(error),retryable=retryable))
                    progress(number,'本集失败，已保留之前时间线')
                    if single:
                        if retryable:
                            raise RetryableEditError(str(error)) from error
                        raise
            verify_protected(project,baseline,guard)
            saved=[row for row in results if row.get('binding')]
            drp=None
            if saved:
                final=destination/('追加后_'+uuid.uuid4().hex[:10]+'.drp')
                receipt=_export_backup(manager,project,final,guard,after_save=verify_saved_edges)
                journal['last_export']=receipt
                save_journal()
                drp=str(final)
            return dict(drp=drp,episodes=results,project_mode='current',project_uid=project.GetUniqueId(),backup_paths=[r['path'] for r in journal['backups']])
        finally:
            current=manager.GetCurrentProject()
            if current and current.GetUniqueId()==job['target_project_uid']:
                if original_uid:
                    restored=find_timeline(original_uid)
                    if restored:
                        project.SetCurrentTimeline(restored)
                        if original_tc: restored.SetCurrentTimecode(original_tc)
                if original_folder: pool.SetCurrentFolder(original_folder)
                if original_page and app.GetCurrentPage()!=original_page: app.OpenPage(original_page)
