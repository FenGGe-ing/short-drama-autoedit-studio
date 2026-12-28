"""Build an isolated Resolve project in the current local database and export it."""
from contextlib import contextmanager
import copy
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import re
import sys
import tempfile
import uuid

if __package__:
    from .native.state import episode_readback, restore_source_edges
    from .native.state import check, read, snapshot, write, check_cancel, cancel_requested, temporary_edit_error, RetryableEditError, CancelledError
    from .native import finished_bin, markers, templates
else:
    from native.state import episode_readback, restore_source_edges
    from native.state import check, read, snapshot, write, check_cancel, cancel_requested, temporary_edit_error, RetryableEditError, CancelledError
    from native import finished_bin, markers, templates


@contextmanager
def resolve_lock():
    path=Path(tempfile.gettempdir())/'xiaozhi-autoedit-resolve.lock'
    with path.open('a+b') as lock:
        if lock.tell()==0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as error:
            raise RuntimeError('另一项自动剪辑正在使用达芬奇') from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def _executor_scripts(job):
    """Use this engine's validation code when resuming a bundled portable job.

    The archived absolute path may point at an older portable copy. Only
    rebind the built-in executor layout; retain explicit external scripts
    and all media/template paths and fingerprints in the saved job.
    """
    configured=Path(job['plugin_scripts']).resolve()
    if tuple(part.casefold() for part in configured.parts[-3:])==('engine','resolve_components','scripts'):
        return Path(__file__).resolve().parent/'resolve_components'/'scripts'
    return configured


@contextmanager
def sdk(job):
    scripts=_executor_scripts(job)
    app_home=Path(job['resolve_home']).resolve()
    if app_home.is_file():
        app_home=app_home.parent
    default_sdk=Path(os.environ.get('PROGRAMDATA','C:/ProgramData'))/'Blackmagic Design/DaVinci Resolve/Support/Developer/Scripting'
    modules=Path(os.environ.get('RESOLVE_SCRIPT_API',str(default_sdk)))/'Modules'
    if not (modules/'DaVinciResolveScript.py').is_file():
        modules=default_sdk/'Modules'
    check((app_home/'fusionscript.dll').is_file() and (modules/'DaVinciResolveScript.py').is_file(),'找不到本机达芬奇脚本接口')
    check((scripts/'resolve_edit.py').is_file(),'缺少剪辑组件 resolve_edit.py')
    old_lib=os.environ.get('RESOLVE_SCRIPT_LIB')
    old_path=sys.path[:]
    os.environ['RESOLVE_SCRIPT_LIB']=str(app_home/'fusionscript.dll')
    sys.path[:0]=[str(scripts),str(modules)]
    try:
        with os.add_dll_directory(str(app_home)):
            import resolve_edit
            if __package__:
                from .native.volume_keys import export_session
            else:
                from native.volume_keys import export_session
            app = resolve_edit.connect()
            with export_session(app):
                yield app
    finally:
        sys.path[:]=old_path
        if old_lib is None:
            os.environ.pop('RESOLVE_SCRIPT_LIB',None)
        else:
            os.environ['RESOLVE_SCRIPT_LIB']=old_lib


def original_project(app,manager,allow_switch):
    project=manager.GetCurrentProject()
    current=dict(name=None,id=None,page=app.GetCurrentPage(),timeline=None,playhead=None)
    if not project:
        return current
    check(not project.IsRenderingInProgress(),'达芬奇正在渲染，请稍后启动自动剪辑')
    name=project.GetName()
    if name not in (manager.GetProjectListInCurrentFolder() or []):
        folder=project.GetMediaPool().GetRootFolder()
        check(not project.GetTimelineCount() and not folder.GetClipList() and not folder.GetSubFolderList()
              and name in ('Untitled Project','未命名项目','无标题项目'),
              '请先将当前达芬奇工程保存到当前项目库，以便剪辑后恢复')
        return current
    check(allow_switch is True,'请从工具箱确认保存当前工程并临时切换至新工程')
    from export_recovery import guard as guard_export_recovery
    guard_export_recovery(project)
    check(manager.SaveProject(),'当前达芬奇工程保存失败，已停止切换')
    timeline=project.GetCurrentTimeline()
    current.update(name=name,id=project.GetUniqueId(),timeline=timeline.GetUniqueId() if timeline else None,
                   playhead=timeline.GetCurrentTimecode() if timeline else None)
    return current


def restore(app,manager,previous,owned):
    active=manager.GetCurrentProject()
    if active and active.GetName() not in owned and active.GetName() not in ('Untitled Project','未命名项目','无标题项目'):
        if previous['id'] and active.GetUniqueId()==previous['id']:
            return
        raise RuntimeError('检测到用户已切换至其他工程，保留当前工程')
    if previous['name']:
        project=check(manager.LoadProject(previous['name']),'请从项目库重开原工程 '+previous['name'])
        check(project.GetUniqueId()==previous['id'],'恢复的原工程身份不符')
        if previous['timeline']:
            timeline=next((t for i in range(1,project.GetTimelineCount()+1)
                           if (t:=project.GetTimelineByIndex(i)).GetUniqueId()==previous['timeline']),None)
            check(timeline and project.SetCurrentTimeline(timeline),'无法恢复原时间线')
            if previous['playhead'] and timeline.GetCurrentTimecode()!=previous['playhead']:
                check(timeline.SetCurrentTimecode(previous['playhead']),'无法恢复原播放位置')
    elif active and active.GetName() in owned:
        check(manager.CloseProject(active),'无法返回初始空白工程')
    if previous['page'] and app.GetCurrentPage()!=previous['page']:
        app.OpenPage(previous['page'])


def structure(state):
    result=copy.deepcopy(state)
    for k in ('project','uid','timeline_uid'):
        result.pop(k,None)
    for track in result['tracks']:
        for item in track['items']:
            item.pop('clip_uid',None)
    return result


def _timelines(project):
    return [project.GetTimelineByIndex(index) for index in range(1, project.GetTimelineCount()+1)]


def _edit_fingerprint(project,timeline):
    from append_project import _snapshot
    return _snapshot(project,timeline)


def _roundtrip(app, manager, project, drp, states, check_tail, expected_current=None):
    """Compare every exported timeline with the reopened source; imported object IDs may differ."""
    name, uid = project.GetName(), project.GetUniqueId()
    def guard(expected):
        active=manager.GetCurrentProject()
        check(active and active.GetUniqueId()==expected,'达芬奇工程已切换，停止工程核验并保留当前工程')
    temp = 'xz_verify_' + uuid.uuid4().hex
    check(temp not in (manager.GetProjectListInCurrentFolder() or []), '核验工程名称冲突')
    guard(uid)
    check(manager.SaveProject(), '无法保存导出前工程状态')
    guard(uid)
    check(manager.ExportProject(name, str(drp), True) and drp.is_file() and drp.stat().st_size,
          '导出达芬奇工程失败')
    guard(uid)
    check(manager.ImportProject(str(drp), temp), '回导核验工程失败')
    try:
        guard(uid)
        imported = check(manager.LoadProject(temp), '重开核验工程失败')
        imported_uid=imported.GetUniqueId()
        if expected_current is not None:
            active=imported.GetCurrentTimeline()
            check(active and active.GetName()==expected_current,'回导工程的默认时间线不符')
        timelines = _timelines(imported)
        check([t.GetName() for t in timelines] == list(states), '回导的时间线及集号顺序与剪辑计划不同')
        for t in timelines:
            guard(imported_uid)
            episode = t.GetName()
            check(imported.SetCurrentTimeline(t), '无法选择核验时间线 '+episode)
            with episode_readback(episode):
                audio_evidence = states[episode].get('native_audio')
                actual = (snapshot(imported, t, audio_evidence=audio_evidence)
                          if audio_evidence is not None else snapshot(imported, t))
                check(structure(states[episode]) == structure(actual), '第'+episode+'集回导后的轨道、时码、字幕或媒体有变化')
            for track in actual['tracks']:
                for item in track['items']:
                    if item.get('path'):
                        check(Path(item['path']).is_file(), '素材离线 '+item['path'])
            check_tail(app,t,actual)
    finally:
        active = manager.GetCurrentProject()
        if active and active.GetName() == temp:
            check(manager.CloseProject(active), '无法关闭核验副本')
        active = manager.GetCurrentProject()
        check(not active or active.GetUniqueId()==uid or active.GetName() in ('Untitled Project','未命名项目','无标题项目'),
              '检测到用户已切换达芬奇工程，停止恢复剪辑工程')
        project = check(manager.LoadProject(name), '重开剪辑工程失败')
        check(project.GetUniqueId()==uid, '重开的剪辑工程身份不符')
        check(manager.DeleteProject(temp), '清理本次核验副本失败')
    return project


def _recover_episode(manager, uid, name, episode, before, *, created_uid=None, finished=None):
    # Only withdraw the timeline created by this iteration in our isolated project.
    project = manager.GetCurrentProject()
    if not project or project.GetName() in ('Untitled Project','未命名项目','无标题项目'):
        project = manager.LoadProject(name)
    check(project and project.GetUniqueId()==uid, '无法安全恢复新工程，保留当前达芬奇状态')
    check(not project.IsRenderingInProgress(), '现有渲染未停止，保留本集时间线')
    timelines = [(t.GetUniqueId(),t) for t in _timelines(project)]
    extra = [t for identity,t in timelines if identity not in before]
    if extra:
        check(created_uid and len(extra)==1 and extra[0].GetUniqueId()==created_uid
              and extra[0].GetName()==episode
              and [identity for identity,t in timelines if identity!=created_uid]==before,
              '发现未识别的时间线，停止改动工程')
        if finished:
            finished_bin.verify(project.GetMediaPool(), extra[0], finished)
        check(project.GetMediaPool().DeleteTimelines(extra), '无法撤回本集未完成的时间线')
    check([t.GetUniqueId() for t in _timelines(project)]==before and manager.SaveProject(),
          '未能确认已成功保存的时间线')
    return project


def _episode_paths(prepared):
    entries = []
    numbers = set()
    for item in prepared:
        number = str(item['job']['episode'])
        check(re.fullmatch(r'[0-9]+',number) and int(number)>0, '集数须为正整数')
        number = str(int(number))
        check(number not in numbers, '同一批次出现重复集号 '+number)
        numbers.add(number)
        work = Path(item['work']).resolve()/'resolve'
        work.mkdir(parents=True,exist_ok=True)
        entries.append(dict(job=item['job'],plan=item['plan'],number=number,work=work))
    return entries


def _export(job, work, prepared, on_episode, single):
    from traceback import format_exc
    mode=job.get('project_mode','new')
    check(mode in ('new','current'),'工程模式无效')
    if mode=='current':
        from append_project import append
        return append(job,work,prepared,on_episode,single)
    check_cancel(job,work)
    job=dict(job,_cancel_file=str(job.get('_cancel_file',Path(work)/'cancel.requested')))
    check(prepared,'缺少可写入工程的分集计划')
    work=Path(work).resolve()/'resolve'
    work.mkdir(parents=True,exist_ok=True)
    destination=Path(job['output_dir']).resolve()
    destination.mkdir(parents=True,exist_ok=True)
    title=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',str(job['title'])).strip('. ')[:52] or '短剧'
    token=uuid.uuid4().hex[:10]
    name = (f'{title}_第{int(prepared[0]["job"]["episode"])}集_剪辑_{token}' if single
            else f'{title}_多集剪辑_{token}')
    entries = _episode_paths(prepared)
    selected = job.get('_selected_templates') or templates.prepare(job,work)
    templates.confirm_bound(selected)
    drp = destination/(name+'.drp')
    partial_drp = destination/(name+'.校验中.drp')
    failed = {}
    retryable=set()
    cancelled=set()
    states, bindings = {}, {}
    journal_path=work/'新工程制作记录.json'
    if not journal_path.is_file():
        legacy=[work/'工程切换.json',*(entry['work']/name for entry in entries
                 for name in ('原生时间线.json','工程回导核验.json','制作异常.json'))]
        check(not any(path.is_file() for path in legacy),
              '旧任务已有工程制作记录，但缺少可靠的工程身份与完成日志；已保留原工程，请先人工核对，不能自动重建')
    journal={}
    def progress(number,message):
        # UI/status storage is not the native transaction; failure here must
        # never withdraw verified timelines or abort later episodes.
        try:on_episode(number,message)
        except Exception as error:
            journal.setdefault('notification_errors',[]).append(dict(episode=number,error=str(error)))
    def save_journal():
        write(journal_path,journal)
    def failed_episode(entry,error):
        number=entry['number']
        failed[number]=str(error) or type(error).__name__
        write(entry['work']/'制作异常.json',dict(episode=number,error=failed[number],detail=format_exc()))
        if temporary_edit_error(error):
            retryable.add(number)
            if single:
                raise RetryableEditError(str(error)) from error
        if single:
            raise error
    with resolve_lock(), sdk(job) as app:
        if __package__:
            from .native import isolated_audio, scaling, source_bins, timeline
        else:
            from native import isolated_audio, scaling, source_bins, timeline
        selected['font_dependency']=templates.prepare_fonts(job,selected)
        write(work/'模板选择.json',selected)
        manager = app.GetProjectManager()
        plans={entry['number']:hashlib.sha256(json.dumps(entry['plan'],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
               for entry in entries}
        if journal_path.is_file():
            journal=read(journal_path)
            check(journal.get('task_id')==job.get('id'),'已有新工程记录属于其他任务')
            for number,record in journal.get('episodes',{}).items():
                if number in plans:
                    check(record['plan_sha256']==plans[number],'已接受计划已变动，不会覆盖历史时间线')
            name=journal['project_name']
            drp=Path(journal['drp'])
            check(drp.parent==destination,'工程交付路径已变动，不会覆盖历史交付')
            partial_drp=destination/(name+'.核验_'+uuid.uuid4().hex[:8]+'.drp')
        else:
            check(name not in (manager.GetProjectListInCurrentFolder() or []),'新工程名称冲突')
            journal=dict(task_id=job.get('id'),project_name=name,drp=str(drp),episodes={})
        previous = original_project(app,manager,job.get('allow_project_switch'))
        write(work/'工程切换.json',dict(original=previous,new_project=name))
        owned=set()
        render_recovery_required=False
        try:
            if journal.get('project_uid'):
                project=check(manager.LoadProject(name),'找不到本任务的新工程，已保留制作记录；请先恢复工程')
                check(project.GetUniqueId()==journal['project_uid'],'同名工程身份已变动，拒绝接管')
            else:
                # A crash immediately after CreateProject must not permit a
                # subsequent attempt to claim a same-named project by name.
                check(name not in (manager.GetProjectListInCurrentFolder() or []),'本任务的新工程身份尚未登记，已保留；请先核对')
                save_journal()
                project=check(manager.CreateProject(name),'新建剪辑工程失败')
                journal['project_uid']=project.GetUniqueId()
                save_journal()
            uid=project.GetUniqueId()
            owned.add(name)
            def identity_guard():
                active=manager.GetCurrentProject()
                check(active and active.GetUniqueId()==uid,'达芬奇工程已切换，停止本次制作并保留当前工程')
                return active
            def guard():
                active=identity_guard()
                check(not active.IsRenderingInProgress(),'本次工程正在渲染，停止改动')
                return active
            scale_reports = {}
            marker_reports = {}
            template_reports = {}
            # Validate every earlier verified scene before any new write.
            receipt_roots={entry['number']:entry['work'] for entry in entries}
            known_uids=set()
            for number,record in journal['episodes'].items():
                if record['phase'] in ('verified','verified_receipt_pending'):
                    guard()
                    with episode_readback(number):
                        current=next((t for t in _timelines(project) if t.GetUniqueId()==record['state']['timeline_uid']),None)
                        check(current,
                              '已完成时间线已被人工修改或移除，已保留，不能用原计划覆盖')
                        if record.get('finished_bin'):
                            finished_bin.verify(project.GetMediaPool(),current,record['finished_bin'])
                        if record.get('source_bins'):
                            source_bins.verify(project.GetMediaPool(),record['source_bins'])
                        # The edit fingerprint activates this timeline. Resolve only
                        # exposes clip-level audio effects on the active timeline.
                        check(record.get('edit_fingerprint') is not None and _edit_fingerprint(project,current)==record['edit_fingerprint'],
                              '已完成时间线的轨道状态、标记或片段属性已被人工修改，已保留，不能用原计划覆盖')
                        audio_evidence=record['state'].get('native_audio')
                        current_state=(snapshot(project,current,audio_evidence=audio_evidence)
                                       if audio_evidence is not None else snapshot(project,current))
                        check(current_state==record['state'],
                              '已完成时间线已被人工修改或移除，已保留，不能用原计划覆盖')
                        if number in receipt_roots:
                            restore_source_edges(receipt_roots[number],record)
                        if record.get('source_edges'):
                            timeline.verify_source_edges(current,record['source_edges'])
                        known_uids.add(record['state']['timeline_uid'])
                elif record['phase']=='building':
                    raise RuntimeError('上次制作中断，尚无可靠完成记录；已保留新工程，请先核对未完成时间线')
                else:
                    check(record['phase']=='failed','分集制作记录状态无法识别，已保留新工程')
            for entry in entries:
                number=entry['number']
                guard()
                progress(number,'写入并核对可编辑时间线')
                record=journal['episodes'].get(number,{})
                if record.get('phase') in ('verified','verified_receipt_pending'):
                    attempt=Path(record['attempt']).resolve()
                    check(attempt.parent==entry['work']/'attempts','制作记录中的分集路径不属于本任务')
                    if record['phase']=='verified_receipt_pending':
                        record.update(template_report=read(attempt/'模板核对.json'),marker_report=read(attempt/'复核标记.json'),phase='verified')
                        save_journal()
                    for file in attempt.glob('*.json'):
                        if file.name!='源片边界核对.json':
                            write(entry['work']/file.name,read(file))
                    if record.get('source_edges'):
                        write(entry['work']/'源片边界核对.json',record['source_edges'])
                    states[number]=record['state']
                    scale_reports[number]=record['scale_report']
                    template_reports[number]=record['template_report']
                    marker_reports[number]=record['marker_report']
                    continue
                if cancel_requested(job,work):
                    failed[number]='已取消，未继续写入本集'
                    cancelled.add(number)
                    journal.setdefault('cancelled_episodes',[]).append(number)
                    save_journal()
                    continue
                # Never start another import on a retry if an unjournaled
                # timeline is already present, even if its name matches.
                before=[t.GetUniqueId() for t in _timelines(project)]
                check(len(before)==len(known_uids) and set(before)==known_uids,
                      '新工程中有未登记或缺失的时间线，已保留，停止自动写入')
                record=dict(phase='building',plan_sha256=plans[number])
                journal['episodes'][number]=record
                save_journal()
                built=False
                subjob={}
                created_uid=None
                def register(kind,item):
                    nonlocal created_uid
                    if kind=='music_candidate':
                        candidate=item.GetUniqueId()
                        check(created_uid and candidate and candidate!=created_uid and candidate not in before
                              and not record.get('music_pending'), '整段配乐副本缺少新的独立身份')
                        record['music_pending']=dict(draft=created_uid,candidate=candidate)
                        save_journal()
                    elif kind=='music_commit':
                        candidate=item.GetUniqueId()
                        check(record.get('music_pending')==dict(draft=created_uid,candidate=candidate)
                              and item.GetName()==number, '整段配乐最终身份与本集记录不符')
                        created_uid=candidate
                        record['music_binding']=record.pop('music_pending')
                        save_journal()
                    elif kind=='music_save':
                        check(record.get('music_binding',{}).get('candidate')==item.GetUniqueId()==created_uid
                              and item.GetName()==number, '配乐保存前的时间线身份不符')
                        record.update(music_save_started=True,attempt=str(attempt))
                        save_journal()
                    elif kind=='timeline':
                        identity=item.GetUniqueId()
                        check(identity and identity not in before and created_uid in (None,identity),
                              '新导入的分集时间线身份不符，已保留原时间线')
                        created_uid=identity
                try:
                    scale_reports[number] = scaling.new_report(entry['job'])
                    attempt=entry['work']/'attempts'/uuid.uuid4().hex[:10]
                    attempt.mkdir(parents=True,exist_ok=False)
                    subjob=dict(entry['job'],_native_guard=guard,
                                _native_register=register,_source_edges=[],
                                _cancel_file=job['_cancel_file'],_review_work=str(entry['work'].parent))
                    project,created,state=timeline.build(app,manager,project,subjob,attempt,entry['plan'],
                                                   selected,scale_reports[number])
                    built=True
                    guard()
                    if subjob.get('_finished_bin'):
                        record['finished_bin']=subjob['_finished_bin']
                    if subjob.get('_source_bins'):
                        record['source_bins']=subjob['_source_bins']
                    record.update(phase='verified_receipt_pending',state=state,scale_report=scale_reports[number],attempt=str(attempt),
                                  edit_fingerprint=_edit_fingerprint(project,created))
                    if subjob['_source_edges']:
                        record['source_edges']=subjob['_source_edges']
                    save_journal()
                    template_reports[number] = read(attempt/'模板核对.json')
                    marker_reports[number] = read(attempt/'复核标记.json')
                    states[number]=state
                    known_uids.add(state['timeline_uid'])
                    record.update(phase='verified',state=state,scale_report=scale_reports[number],
                                  template_report=template_reports[number],marker_report=marker_reports[number],attempt=str(attempt))
                    save_journal()
                    for file in attempt.glob('*.json'):
                        write(entry['work']/file.name,read(file))
                except Exception as error:
                    if isinstance(error,isolated_audio.IsolatedAudioRecoveryError):
                        render_recovery_required=True
                        record.update(error=str(error),attempt=str(attempt))
                        save_journal()
                        raise
                    if built:
                        # build() has saved and verified this timeline. Disk/UI
                        # failures afterward do not authorize deleting it.
                        message='分集已保存，制作记录未完成；时间线已保留，可在原任务重试核对：'+str(error)
                        # A verified state must already exist *on disk* before
                        # handing the same job back to the guarded journal path.
                        durable=read(journal_path)['episodes'].get(number,{})
                        if temporary_edit_error(error) and durable.get('phase') in ('verified_receipt_pending','verified'):
                            raise RetryableEditError(message) from error
                        raise RuntimeError(message) from error
                    if record.get('music_save_started'):
                        record.update(error=str(error),attempt=str(attempt))
                        save_journal()
                        raise RuntimeError(f'第{number}集已进入保存阶段，整段配乐时间线已保留，请核对：{error}') from error
                    if record.get('music_pending'):
                        record.update(error=str(error),attempt=str(attempt))
                        save_journal()
                        raise RuntimeError(f'第{number}集配乐副本交接未完成，保留现场供核对：{error}') from error
                    project=_recover_episode(manager,uid,name,number,before,created_uid=created_uid,
                                             finished=subjob.get('_finished_bin'))
                    record.update(phase='failed',error=str(error))
                    if isinstance(error,CancelledError):
                        cancelled.add(number)
                        journal.setdefault('cancelled_episodes',[]).append(number)
                    save_journal()
                    failed_episode(entry,error)
            # Saved episodes are read-only on resume. Never queue a delayed audio
            # render or change clip gains after a timeline has been verified.
            if states:
                guard()
                first=next(iter(states))
                # An earlier failed episode can be added after a later saved
                # episode on retry. Preserve that native order; do not reorder
                # or recreate successful timelines to match input order.
                native_order=[t.GetName() for t in _timelines(project)]
                check(len(native_order)==len(states) and set(native_order)==set(states),'新工程中有未登记的时间线，已保留，停止自动交付')
                states={number:states[number] for number in native_order}
                check(project.SetCurrentTimeline(next(t for t in _timelines(project) if t.GetName()==first)),
                      '无法设置工程默认时间线')
                def check_imported(app,t,actual):
                    report = template_reports[t.GetName()]
                    if journal['episodes'][t.GetName()].get('finished_bin'):
                        finished_bin.verify(manager.GetCurrentProject().GetMediaPool(),t)
                    if journal['episodes'][t.GetName()].get('source_bins'):
                        source_bins.verify_reimport(manager.GetCurrentProject().GetMediaPool(),actual,selected['tail_source'])
                    edges=journal['episodes'][t.GetName()].get('source_edges')
                    if edges:
                        with episode_readback(t.GetName()):
                            timeline.verify_source_edges(t,edges)
                    reopened = report['reopened_tail']
                    report['reimported_tail'] = timeline.check_tail(app,t,selected,reopened['audio_gain_db'],
                                                                  reopened.get('audio_track'))
                    templates.verify_style(app,t,selected['style_sha256'],work)
                    scaling.verify(t, scale_reports[t.GetName()], 'reimported')
                    markers.verify(t, marker_reports[t.GetName()], 'reimported')
                project=_roundtrip(app,manager,project,partial_drp,states,check_imported,expected_current=first)
                templates.confirm_bound(selected)
                digest=hashlib.sha256(partial_drp.read_bytes()).hexdigest()
                get_attributes = getattr(manager,'GetProjectAttributesInCurrentFolder',None)
                attributes = (get_attributes() or {}).get(name,{}) if callable(get_attributes) else {}
                for entry in entries:
                    number = entry['number']
                    if number in states:
                        saved = states[number]
                        write(entry['work']/'模板核对.json', template_reports[number])
                        write(entry['work']/'超级缩放核对.json', scale_reports[number])
                        write(entry['work']/'复核标记.json', marker_reports[number])
                        bindings[number] = dict(project=name,project_uid=uid,timeline=saved['timeline'],
                            timeline_uid=saved['timeline_uid'],creation_date=attributes.get('creationDate'))
                        write(entry['work']/'工程回导核验.json',dict(project=name,drp_sha256=digest,
                              timeline=number,frames=states[number]['duration'],verified=True,
                              reimported_subtitle_style_sha256=selected['style_sha256']))
                        progress(number,'分集时间线已保存并核对')
                if not single:
                    write(work/'工程回导核验.json',dict(project=name,drp_sha256=digest,timelines=list(states),verified=True))
                if drp.exists():
                    # Retain every prior deliverable instead of replacing an
                    # exported file that may have been handed to a reviewer.
                    drp=destination/(name+'_恢复_'+uuid.uuid4().hex[:8]+'.drp')
                partial_drp.rename(drp)
                journal.update(drp=str(drp),drp_sha256=digest)
                save_journal()
        finally:
            if render_recovery_required:
                write(work/'工程恢复.json',dict(original=previous,restored=False,
                      reason='保留需核对的同期声渲染现场'))
            elif owned or (previous['name'] and manager.GetCurrentProject() is None):
                restore(app,manager,previous,owned)
                write(work/'工程恢复.json',dict(original=previous,restored=True))
    result=[]
    for entry in entries:
        number=entry['number']
        if number in failed:
            result.append(dict(episode=number,error=failed[number],cancelled=number in cancelled,retryable=number in retryable))
        else:
            result.append(dict(episode=number,binding=bindings[number],frames=states[number]['duration']))
    return dict(drp=str(drp) if states else None,episodes=result)


def export_batch(job:dict,work:Path,prepared:list,on_episode=None)->dict:
    """Write all prepared episodes to one editable project and preserve their live timeline IDs."""
    return _export(job,work,prepared,on_episode or (lambda number,message:None),False)


def export(job:dict,work:Path,plan:dict)->dict:
    result = _export(job,work,[dict(job=job,work=work,plan=plan)],lambda number,message:None,True)
    return dict(drp=result['drp'],binding=result['episodes'][0]['binding'],project_mode=result.get('project_mode','new'))
