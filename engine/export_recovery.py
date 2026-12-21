"""Review and recover only the active project's indexed delivery journal."""
import hashlib
import json
import re
from pathlib import Path
import uuid


def guard(project):
    """Block state-dependent writes only for a proved pending export here.

    This is deliberately read-only. Missing/archived legacy receipts do not
    establish temporary native state, and must not block unrelated operations.
    Export/recovery itself keeps its stricter missing-journal checks.
    """
    try:
        import material_export as native
    except ModuleNotFoundError as error:
        if error.name != 'material_export':
            raise
        from resolve_components.scripts import material_export as native
    uid = str(project.GetUniqueId())
    index = native._state_root() / hashlib.sha256(uid.encode()).hexdigest() / 'recovery-index.json'
    try:
        record = native.read_json(index)
        if not isinstance(record, dict) or record.get('project_uid') != uid:
            return
        journal = record.get('journal')
        if not isinstance(journal, str):
            return
        path = Path(journal)
        if not path.is_absolute() or not path.is_file():
            return
        log = native.read_json(path)
        if (not isinstance(log, dict) or log.get('kind') != 'material_export_recovery'
                or not isinstance(log.get('project'), dict) or str(log['project'].get('uid')) != uid):
            return
    except (OSError, ValueError, TypeError):
        return
    if log.get('status') != 'restored':
        raise ValueError('此工程有未完成的导出，请先点击“检查并恢复上次导出”，再进行剪辑或字幕校对。原日志：' + str(path))


def _indexed(native, project):
    uid = str(project.GetUniqueId())
    index = native._state_root() / hashlib.sha256(uid.encode()).hexdigest() / 'recovery-index.json'
    if not index.is_file():
        return None, None, None
    try:
        record = native.read_json(index)
        if not isinstance(record, dict) or not isinstance(record.get('journal'), str):
            raise ValueError('invalid recovery index')
    except (OSError, ValueError) as error:
        raise ValueError('无法读取上次导出的索引，请保留记录并检查文件权限：' + str(index)) from error
    if record.get('project_uid') != uid:
        raise ValueError('导出索引与当前工程不符，请保留原日志。')
    path = Path(record['journal'])
    if not path.is_absolute() or not path.is_file():
        raise ValueError('上次导出的原日志已移动或缺失，请从原位置或备份恢复日志。')
    try:
        raw = path.read_bytes()
        log = json.loads(raw.decode('utf-8-sig'))
        if not isinstance(log, dict):
            raise ValueError('invalid recovery journal')
    except (OSError, ValueError) as error:
        raise ValueError('无法读取上次导出日志，请保留原文件并检查权限或备份：' + str(path)) from error
    if (log.get('kind') != 'material_export_recovery' or not isinstance(log.get('project'), dict)
            or str(log['project'].get('uid')) != uid):
        raise ValueError('导出日志不属于当前工程，请保留原日志。')
    token = hashlib.sha256(str(path.resolve()).encode() + b'\0' + raw).hexdigest()
    return path, log, token


def recover_before_delivery(native, app, project, notify):
    """Retry an identified legacy codec-only failure once on a new export request."""
    _, log, token = _indexed(native, project)
    if not log or log.get('status') != 'recovery_required' or log.get('recovery_error') not in (
            'Could not restore render format/codec', 'Render format restore readback failed'):
        return
    if not re.fullmatch(r'DramaAutoEdit_recovery_[a-f0-9]{32}', str(log.get('render_preset', ''))):
        return
    if log.get('queue_add_uncertain') or not (log.get('baseline') or {}).get('fingerprint'):
        return
    notify(None, '正在恢复上次导出的格式和编码', 3, 'native')
    result = review(app, project, dict(action='restore_export', project_uid=str(project.GetUniqueId()),
                                       token=token), verify_unmodified=True)
    if result['pending']:
        raise ValueError(result['notice'])


def review(app, project, request, *, verify_unmodified=False):
    import material_export as native
    uid = str(project.GetUniqueId())
    if request.get('project_uid') and request['project_uid'] != uid:
        raise ValueError('当前工程已切换，请重新检查上次导出。')
    path, log, token = _indexed(native, project)
    result = dict(project=project.GetName(), project_uid=uid, pending=bool(log and native.recovery_pending(log)))
    if request.get('action') != 'restore_export':
        return dict(result, token=token, notice='发现未完成的导出。' if result['pending'] else '此工程没有待恢复的导出。')
    if not result['pending'] or request.get('token') != token:
        raise ValueError('导出记录已变化，请重新检查。')
    with native._project_guard(uid, recovery_journal=path):
        current = app.GetProjectManager().GetCurrentProject()
        if not current or str(current.GetUniqueId()) != uid or _indexed(native, current)[2] != token:
            raise ValueError('工程或导出记录已变化，请重新检查。')
        if current.IsRenderingInProgress():
            raise ValueError('达芬奇仍在渲染，请在交付页等待完成或手动停止后再恢复。')
        if verify_unmodified:
            baseline = log['baseline']
            timeline = native._find_timeline(current, baseline['uid'])
            if (native.fingerprint(baseline) != baseline['fingerprint'] or
                    native.inspect_timeline(timeline)['fingerprint'] != baseline['fingerprint']):
                raise ValueError('上次导出后时间线已有变化，请点击「检查并恢复上次导出」核对后再导出。')
        backup = path.with_name(path.name + '.' + uuid.uuid4().hex[:8] + '.bak')
        with backup.open('xb') as stream:
            stream.write(path.read_bytes())
        recovered = native._recover_unlocked(app, path)
        final = native.read_json(path)
        if final.get('status') != 'restored':
            raise RuntimeError('未能核实恢复结果，请保留原日志。')
    cleanup = final.get('render_queue_cleanup') or {}
    pending = native.recovery_pending(final)
    notice = ('时间线设置已恢复；'+str(cleanup.get('manual_instruction') or cleanup.get('reason') or '渲染队列仍需核对，请保留原日志。')
              if pending else '已恢复导出前的设置并清理本次渲染任务，可重新导出所需物料。')
    return dict(result, pending=pending, backup=str(backup), notice=notice, render_queue_cleanup=cleanup)
