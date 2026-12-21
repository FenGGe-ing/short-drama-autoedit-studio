"""Locate live, editable Resolve timelines for navigation and explicit delivery."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import traceback

from native.state import check, write
from native_export import _timelines, original_project, resolve_lock, restore, sdk


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def episode_list(values):
    check(isinstance(values,list) and values,'请选择集号')
    result = []
    for value in values:
        text = str(value)
        check(re.fullmatch(r'[1-9]\d*',text) and text not in result,'集号无效或重复')
        result.append(text)
    return result


def timeline_inventory(project):
    check(project, '请先在达芬奇中打开工程')
    rows = []
    for t in _timelines(project):
        name = t.GetName()
        m = re.match(r'^\s*(?:第\s*(\d+)\s*集|EP(?:ISODE)?\s*(\d+)|(\d+)(?=$|[\s_.-]))',name,re.I)
        number = int(next(value for value in m.groups() if value)) if m else None
        rows.append(dict(name=name,timeline_uid=t.GetUniqueId(),number=number))
    # Non-episode names and duplicate versions get individual, visible selection numbers.
    # UID remains the final authority even if the user reorders or renames timelines.
    occupied = {r['number'] for r in rows if r['number']}
    assigned = set()
    fallback = 1
    for row in rows:
        number = row.pop('number')
        if not number or number in assigned:
            while fallback in occupied or fallback in assigned:
                fallback += 1
            number = fallback
        assigned.add(number)
        row['episode'] = str(number)
    return dict(project=project.GetName(),project_uid=project.GetUniqueId(),episodes=rows)


def task_bindings(work, job, request):
    check(request.get('id') == job['id'],'不是同一剪辑任务，请重新打开任务')
    status = read(work/'status.json')
    check(status.get('id')==job['id'] and status.get('state') in ('completed','partial'),
          '当前任务没有可查看的已保存时间线')
    requested = episode_list(request.get('episodes'))
    rows = {str(r['episode']):r for r in status['episodes']} if job.get('episodes') else {str(job['episode']):status}
    result = []
    for ep in requested:
        row = rows.get(ep)
        check(row and row.get('state')=='completed',f'第{ep}集没有已完成的时间线')
        binding = row.get('binding')
        if not binding:
            folder = work/'分集'/ep if job.get('episodes') else work
            snap = read(folder/'resolve'/'原生时间线.json')
            binding = dict(project=snap['project'],project_uid=snap['uid'],timeline=snap['timeline'],timeline_uid=snap['timeline_uid'])
        check(binding.get('project_uid') and binding.get('timeline_uid'),'缺少达芬奇工程或时间线身份')
        result.append((ep,binding))
    check(len({r['project_uid'] for _,r in result})==1,'分集来自不同达芬奇工程，请分别导出')
    return result


def current_bindings(project, request):
    check(project and project.GetUniqueId()==request.get('project_uid'),'当前工程已切换，请重新读取时间线')
    eps = episode_list(request.get('episodes'))
    uids = request.get('timeline_uids')
    if isinstance(uids,list):
        check(len(uids)==len(eps),'所选集数和时间线数量不符')
        uids = dict(zip(eps,uids))
    check(isinstance(uids,dict),'请选择读取到的时间线')
    check(all(isinstance(uids.get(ep),str) and uids[ep] for ep in eps),'所选时间线身份缺失')
    check(len({uids[ep] for ep in eps})==len(eps),'所选时间线有重复')
    return [(ep,dict(project=project.GetName(),project_uid=request['project_uid'],timeline_uid=uids[ep])) for ep in eps]


def lookup_project(manager, binding):
    # Newer Resolve versions expose creation date, including after a project rename.
    names = manager.GetProjectListInCurrentFolder() or []
    get_attrs = getattr(manager,'GetProjectAttributesInCurrentFolder',None)
    date = binding.get('creation_date')
    if date and callable(get_attrs):
        found = [name for name,attrs in (get_attrs() or {}).items() if attrs.get('creationDate')==date]
        if binding['project'] in found:
            return binding['project']
        if len(found)==1:
            return found[0]
    check(binding['project'] in names,'请在达芬奇项目库打开该剪辑工程后重试，工程可能已移动或改名')
    return binding['project']


def resolve_targets(project, bindings):
    project_uid=project.GetUniqueId() if project else None
    check(project_uid and all(project_uid==binding['project_uid'] for _,binding in bindings),
          '工程身份不符，请打开原剪辑工程；独立副本可从“当前工程”选择')
    check(len({binding['timeline_uid'] for _,binding in bindings})==len(bindings),
          '分集绑定的时间线有重复，请重新选择')
    timelines = {t.GetUniqueId():t for t in _timelines(project)}
    targets = []
    for ep,binding in bindings:
        uid=binding['timeline_uid']
        check(uid in timelines,f'第{ep}集原时间线已被移除或替换，请从当前工程选择新的时间线')
        targets.append((ep,timelines[uid]))
    return targets


@contextmanager
def selected_project(app, manager, binding, keep_on_success):
    previous = manager.GetCurrentProject()
    if previous and previous.GetUniqueId()==binding['project_uid']:
        check(not previous.IsRenderingInProgress(),'当前工程正在渲染，请稍后再试')
        timeline = previous.GetCurrentTimeline()
        page = app.GetCurrentPage()
        tc = timeline.GetCurrentTimecode() if timeline else None
        success = False
        try:
            yield previous
            success = True
        finally:
            if not keep_on_success or not success:
                active = manager.GetCurrentProject()
                check(active and active.GetUniqueId()==binding['project_uid'],'工程已切换，无法恢复原时间线')
                if timeline:
                    now = active.GetCurrentTimeline()
                    if not now or now.GetUniqueId()!=timeline.GetUniqueId():
                        check(active.SetCurrentTimeline(timeline),'无法恢复原时间线')
                    if tc and timeline.GetCurrentTimecode()!=tc:
                        check(timeline.SetCurrentTimecode(tc),'无法恢复原播放位置')
                if page and app.GetCurrentPage()!=page:
                    check(app.OpenPage(page),'无法恢复原达芬奇页面')
        return
    name = lookup_project(manager,binding)
    origin = original_project(app,manager,True)
    try:
        loaded = manager.LoadProject(name)
        check(loaded, '无法打开剪辑工程 '+name)
        check(loaded.GetUniqueId()==binding['project_uid'],'该名称对应另一个工程，请打开原工程再试')
        check(not loaded.IsRenderingInProgress(),'剪辑工程正在渲染，请稍后再试')
        yield loaded
    except BaseException:
        restore(app,manager,origin,{name})
        raise
    else:
        if not keep_on_success:
            restore(app,manager,origin,{name})


def operate(app, job, work, request, directory, notify):
    manager = app.GetProjectManager()
    action=request.get('action')
    source=request.get('source','task')
    check(action in ('inventory','append_inventory','proofread_inventory','timeline','materials','proofread','recovery','restore_export'),'未知的操作')
    check(source in ('current','task'),'未知的时间线来源')
    if action=='inventory':
        return timeline_inventory(manager.GetCurrentProject())
    if action=='append_inventory':
        from append_project import append_inventory
        return append_inventory(manager.GetCurrentProject())
    if action=='proofread_inventory':
        from subtitle_episode_match import EpisodeIndex
        project=manager.GetCurrentProject()
        inventory=timeline_inventory(project)
        index=EpisodeIndex(request['script'])
        with selected_project(app,manager,{'project_uid':inventory['project_uid']},False):
            timelines={t.GetUniqueId():t for t in _timelines(project)}
            for row in inventory['episodes']:
                row.update(index.timeline(project,timelines[row['timeline_uid']]))
        return inventory
    if action in ('recovery','restore_export'):
        from export_recovery import review
        current = manager.GetCurrentProject()
        check(current, '请先打开需要恢复的达芬奇工程。')
        if source=='current':
            return review(app,current,request)
        binding=task_bindings(work,job,request)[0][1]
        if current.GetUniqueId()==binding['project_uid']:
            return review(app,current,request)
        with selected_project(app,manager,binding,False) as project:
            return review(app,project,request)
    bindings = (current_bindings(manager.GetCurrentProject(),request) if source=='current'
                else task_bindings(work,job,request))
    if action=='timeline':
        check(len(bindings)==1,'查看时间线时请选择一集')
    with selected_project(app,manager,bindings[0][1],action=='timeline') as project:
        targets = resolve_targets(project,bindings)
        if action=='proofread':
            from export_recovery import guard
            guard(project)
            from subtitle_proofread import proofread
            from subtitle_episode_match import EpisodeIndex
            index=EpisodeIndex(request['script'])
            for ep,t in targets:
                selected=(request.get('subtitle_tracks') or {}).get(t.GetUniqueId())
                finding=index.timeline(project,t,selected)
                check(not finding['script_episode'] or finding['script_episode']==ep,
                      f"「{t.GetName()}」的对白对应第{finding['script_episode']}集，与所填第{ep}集不符，请重新核对。")
            return proofread(manager,project,targets,{**request,'_export_drt':app.EXPORT_DRT},directory,notify)
        if action=='timeline':
            ep,t=targets[0]
            check(project.SetCurrentTimeline(t) and project.GetCurrentTimeline().GetUniqueId()==t.GetUniqueId(),'没有选中指定时间线')
            check(app.GetCurrentPage()=='edit' or app.OpenPage('edit'),'达芬奇无法打开剪辑页面')
            return dict(episode=ep,project=project.GetName(),project_uid=project.GetUniqueId(),timeline=t.GetName(),timeline_uid=t.GetUniqueId())
        from material_delivery import export_materials
        def update(ep,message,percent=10,phase='native'):
            notify('running',percent,f'第{ep}集 · {message}' if ep else str(message),phase=phase)
        dest = Path(request.get('output_dir',''))
        check(dest.is_absolute() and dest.is_dir(),'请选择有效的本地物料输出目录')
        return export_materials(job,directory,manager,project,targets,request.get('versions'),dest,update)


def main(work, request_file):
    folder = request_file.parent
    req = {}
    def notify(state,percent,message,**more):
        write(folder/'status.json',dict(state=state,progress=percent,message=message,**more))
    def finish(state, percent, message, **more):
        result = dict(more, state=state, progress=percent, message=message,
                      action_id=req.get('action_id'))
        try:
            write(folder/'status.json',result)
        except Exception as error:
            result['status_write_error'] = str(error)
        # The parent binds this final record to this worker's action_id. It can
        # recover the real outcome if a disk/permission failure prevents status.
        try:
            print('XIAOZHI_ACTION_RESULT=' + json.dumps(result, ensure_ascii=True), flush=True)
        except OSError:
            traceback.print_exc()
        return 0 if state=='completed' else 1
    try:
        req = read(request_file)
        runtime = req.get('job') or {}
        if req.get('source')=='current' or req.get('action')=='inventory':
            job = dict(runtime)
        else:
            job = read(work/'job.json')
            job.update({key:runtime[key] for key in ('ffmpeg','ffprobe','resolve_home','plugin_scripts') if key in runtime})
        notify('running',2,'正在连接达芬奇')
        if (folder/'cancel.requested').is_file():
            return finish('failed',0,'已取消本次操作。',cancelled=True)
        with resolve_lock(), sdk(job) as app:
            result = operate(app,job,work,req,folder,notify)
        if req['action']=='materials':
            state = {'complete':'completed','completed':'completed','partial':'partial','failed':'failed'}[result['status']]
            message = f"已输出 {len(result.get('files',[]))} 个物料文件。"
            issues = result.get('issues') or []
            if issues:
                issue=issues[0]
                message+=' '+str(issue.get('message') if isinstance(issue,dict) else issue)
        elif req['action'] in ('recovery','restore_export'):
            state='completed'
            message=result['notice']
        elif req['action']=='proofread':
            state={'complete':'completed','completed':'completed','partial':'partial','failed':'failed'}[result['status']]
            message=result.pop('message', f"字幕校对结束，已修改 {result.get('changed_count',0)} 条。")
        else:
            state='completed'
            message='已读取当前工程时间线。' if req['action'] in ('inventory','append_inventory','proofread_inventory') else '已打开时间线 '+result['timeline']
        if result.get('cancelled'):
            message='已取消物料导出，已完成的文件保留。 '+message
        return finish(state,100,message,**result)
    except Exception as exc:
        traceback.print_exc()
        return finish('failed',0,str(exc)[:1000] or '时间线操作失败',
                      cancelled=type(exc).__name__=='ExportCancelled')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--request',type=Path,required=True)
    args=parser.parse_args()
    raise SystemExit(main(args.work.resolve(),args.request.resolve()))
