"""Read-only, live reconciliation for a self-contained editing task.

Never opens/saves a project or edits a clip. The owning project must already be
current. Authoritative snapshot reads may select timelines; the original
timeline is restored in a finally block. Receipts are generated from this live
inspection, never accepted as an input that can bypass it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resolve_edit as engine


_PRE_EXECUTION = {None, 'new', 'pending', 'not_started', 'indexed',
                  'evidence_ready', 'planned', 'validated', 'ready',
                  'awaiting_evidence', 'awaiting_decision', 'needs_preparation',
                  'needs_evidence', 'needs_decisions', 'preparation_incomplete', 'planning_incomplete'}
_SUCCESS = {'built', 'built_with_pending'}


def task_digest(task):
    return engine.plan_digest(task)


def _utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00', 'Z')


def _read_document(path):
    data = Path(path).read_bytes()
    return json.loads(data.decode('utf-8-sig')), hashlib.sha256(data).hexdigest()


def _absolute_path(value, field):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(field + ' must be an absolute path')
    return Path(value)


def _validate_task(task):
    if not isinstance(task, dict) or task.get('schema_version') != 1:
        raise ValueError('Task schema_version must be 1')
    for key in ('task_id', 'script_title'):
        if not isinstance(task.get(key), str) or not task[key].strip():
            raise ValueError('Task requires ' + key)
    episodes = task.get('episodes')
    if (not isinstance(episodes, list) or not episodes
            or any(not isinstance(ep, str) or engine.canonical_episode(ep) != ep for ep in episodes)
            or len(set(episodes)) != len(episodes)):
        raise ValueError('Task needs distinct canonical episode strings')
    if not isinstance(task.get('records'), dict):
        raise ValueError('Task requires records')
    if not isinstance(task.get('paths'), dict):
        raise ValueError('Task requires paths')
    _absolute_path(task['paths'].get('project_registry'), 'project_registry')
    return episodes


def _inputs(task, episodes, report):
    """Load exact local bindings; presence of any checkpoint counts as history."""
    prepared = {}
    has_history = bool(task.get('native_reconciliation_required') or task.get('last_batch_state'))
    for episode in episodes:
        record = task['records'].get(episode, {})
        row = {'status': 'unverified', 'plan_sha256': None, 'checkpoint_sha256': None}
        report['episodes'][episode] = row
        prepared[episode] = {'record': record, 'row': row, 'plan': None, 'checkpoint': None}
        if not isinstance(record, dict):
            row['reason'] = 'invalid_episode_record'
            has_history = True
            continue
        if record.get('status') not in _PRE_EXECUTION:
            has_history = True
        try:
            plan_path = record.get('plan_path')
            if plan_path:
                path = _absolute_path(plan_path, 'plan_path')
                plan, _ = _read_document(path)
                if not isinstance(plan, dict):
                    raise ValueError('Plan must be an object')
                digest = engine.plan_digest(plan)
                row['plan_sha256'] = digest
                if record.get('plan_sha256') != digest:
                    raise ValueError('Task plan digest differs from plan content')
                if plan.get('script_title') != task['script_title'] or plan.get('timeline') != episode:
                    raise ValueError('Plan title/episode differs from task')
                prepared[episode]['plan'] = plan
            checkpoint_path = record.get('checkpoint_path')
            if checkpoint_path:
                path = _absolute_path(checkpoint_path, 'checkpoint_path')
                if path.exists():
                    has_history = True
                    checkpoint, digest = _read_document(path)
                    row['checkpoint_sha256'] = digest
                    if not isinstance(checkpoint, dict):
                        raise ValueError('Checkpoint must be an object')
                    prepared[episode]['checkpoint'] = checkpoint
        except (OSError, ValueError, TypeError) as error:
            row['reason'] = 'invalid_local_binding'
            row['detail'] = str(error)
            # A damaged record is never evidence that nothing ran.
            has_history = True
    return prepared, has_history


def _reject(report, reason, status='reconciliation_required', **details):
    report.update(status=status, reason=reason, can_clear_reconciliation=False,
                  safe_to_edit_other_episodes=False, **details)
    for row in report['episodes'].values():
        row.setdefault('reason', reason)
    return report


def _pid_state(pid):
    """Observe process existence without signalling/terminating it on Windows."""
    if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        return 'unknown'
    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel.WaitForSingleObject.restype = wintypes.DWORD
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel.CloseHandle.restype = wintypes.BOOL
            handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
            if not handle:
                return 'exited' if ctypes.get_last_error() == 87 else 'unknown'
            try:
                result = kernel.WaitForSingleObject(handle, 0)
                return 'alive' if result == 258 else 'exited' if result == 0 else 'unknown'
            finally:
                kernel.CloseHandle(handle)
        except Exception:
            return 'unknown'
    try:
        os.kill(pid, 0)  # POSIX existence query; never a termination signal.
        return 'alive'
    except ProcessLookupError:
        return 'exited'
    except (PermissionError, OSError, OverflowError):
        return 'unknown'


def _process_created_at_utc(pid):
    """Read Windows process creation FILETIME without signalling the process."""
    if os.name != 'nt' or type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        return None
    try:
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME))
        kernel.GetProcessTimes.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION only
        if not handle:
            return None
        try:
            created, exited, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
            if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                          ctypes.byref(kernel_time), ctypes.byref(user_time)):
                return None
            ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
            if ticks <= 0:
                return None
            return dt.datetime(1601, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(microseconds=ticks // 10)
        finally:
            kernel.CloseHandle(handle)
    except Exception:
        return None


def _confirm_reused_pid(log, check):
    if (check['state'] != 'alive' or log.get('status') != 'completed' or
            type(log.get('exit_code')) is not int or log.get('wrapper_exit_code') != 0 or
            log.get('reconcile_required') is not False):
        return
    try:
        finished = dt.datetime.fromisoformat(str(log.get('finished_at_utc', '')).replace('Z', '+00:00'))
        if finished.tzinfo is None:
            return
        created = _process_created_at_utc(log['pid'])
        if created is None or created.tzinfo is None:
            check['pid_creation_time_status'] = 'unavailable'
            return
        finished, created = finished.astimezone(dt.timezone.utc), created.astimezone(dt.timezone.utc)
        check.update(current_process_created_at_utc=created.isoformat(), logged_finished_at_utc=finished.isoformat())
        if created > finished:
            check.update(state='exited', observed_pid_state='alive', reason='pid_reused_after_logged_exit')
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        # Missing timestamps or query failures never turn a live PID into proof
        # that the recorded writer has exited.
        return


def _execution_process_checks(task):
    """A snapshot cannot reconcile a writer which might still be appending."""
    result = {'status': 'no_recorded_batch', 'checks': [], 'safe': True}
    batch_path = task.get('last_batch_state')
    if not batch_path:
        return result
    try:
        batch_path = _absolute_path(batch_path, 'last_batch_state')
        batch, digest = _read_document(batch_path)
        result.update(batch_state_path=str(batch_path), batch_state_sha256=digest)
        if not isinstance(batch, dict) or not isinstance(batch.get('episodes'), dict):
            raise ValueError('Last batch state has no readable episode records')
        if batch.get('script_title') not in (None, task['script_title']):
            raise ValueError('Last batch belongs to a different script')
        logs = {}
        for episode, record in batch['episodes'].items():
            if not isinstance(record, dict):
                raise ValueError('Last batch has an invalid episode record')
            references = []
            if record.get('run_log'):
                references.append(('build', record['run_log']))
            marker = record.get('failure_marker', {})
            if isinstance(marker, dict) and marker.get('run_log'):
                references.append(('failure_marker', marker['run_log']))
            if not references and record.get('status') not in ('failed_offline', 'deferred', 'pending', 'ready'):
                result['checks'].append({'episode': episode, 'state': 'unknown', 'reason': 'native_run_log_missing'})
            for kind, path in references:
                path = _absolute_path(path, 'run_log')
                logs.setdefault(str(path.resolve()), {'episode': episode, 'kind': kind})
        if not batch['episodes'] and batch.get('status') == 'running':
            result['checks'].append({'state': 'unknown', 'reason': 'batch_running_without_child_receipts'})
        for path, owner in logs.items():
            check = {**owner, 'path': path, 'state': 'unknown'}
            result['checks'].append(check)
            try:
                log, digest = _read_document(path)
                if not isinstance(log, dict):
                    raise ValueError('Native run log must be an object')
                pid = log.get('pid')
                check.update(log_sha256=digest, pid=pid, log_status=log.get('status'),
                             reconcile_required=log.get('reconcile_required'))
                if pid is None and (log.get('native_operation_status') == 'not_started'
                                    and log.get('status') == 'failed' and log.get('reconcile_required') is False):
                    check['state'] = 'not_started'
                else:
                    # Completed logs still require OS evidence. A later Windows
                    # creation time proves a live PID belongs to another process.
                    check['state'] = _pid_state(pid)
                    _confirm_reused_pid(log, check)
            except (OSError, ValueError, TypeError) as error:
                check.update(reason='native_run_log_unreadable', detail=str(error))
        result['safe'] = all(check['state'] in ('exited', 'not_started') for check in result['checks'])
        result['status'] = 'writers_exited' if result['safe'] else 'writer_alive_or_unverified'
    except (OSError, ValueError, TypeError) as error:
        result.update(status='batch_state_unreadable', safe=False, detail=str(error))
    return result


def _snapshot_preserving_timeline(pm, project):
    original = project.GetCurrentTimeline()
    if original is None and project.GetTimelineCount():
        raise RuntimeError('Current timeline is unreadable; refusing a selection that cannot be restored')
    original_uid = engine.native_uid(original, 'Timeline') if original is not None else None
    project_uid = engine.native_uid(project, 'Project')
    try:
        return engine.snapshot(project)
    finally:
        current_project = pm.GetCurrentProject()
        if current_project is None or engine.native_uid(current_project, 'Project') != project_uid:
            raise RuntimeError('Current project changed during read-only inspection')
        if original is not None:
            current = project.GetCurrentTimeline()
            if current is None or engine.native_uid(current, 'Timeline') != original_uid:
                if project.SetCurrentTimeline(original) is not True:
                    raise RuntimeError('Could not restore original current timeline')
            restored = project.GetCurrentTimeline()
            if restored is None or engine.native_uid(restored, 'Timeline') != original_uid:
                raise RuntimeError('Original current timeline restoration was not verified')


def _compare_episode(episode, prepared, actual, project_name, project_uid):
    row, plan, checkpoint = prepared['row'], prepared['plan'], prepared['checkpoint']
    if row.get('reason'):
        return
    matches = [timeline for timeline in actual['timelines'] if timeline.get('name') == episode]
    if len(matches) > 1:
        row['reason'] = 'duplicate_native_timeline_name'
        return
    if checkpoint is None:
        if not matches:
            row.update(status='not_written', reason='timeline_absent_in_verified_owned_project')
        else:
            row.update(reason='native_timeline_exists_without_successful_checkpoint',
                       timeline_uid=matches[0].get('uid'))
        return
    # Even an exactly matching partial build is not permission to append again.
    if checkpoint.get('status') not in _SUCCESS:
        row.update(reason='partial_or_unsuccessful_checkpoint', checkpoint_status=checkpoint.get('status'))
        return
    if plan is None or checkpoint.get('plan_sha256') != row['plan_sha256']:
        row['reason'] = 'checkpoint_plan_binding_unverified'
        return
    if (plan.get('project') != project_name or checkpoint.get('project') != project_name
            or checkpoint.get('project_uid') != project_uid or checkpoint.get('timeline') != episode):
        row['reason'] = 'checkpoint_project_or_episode_identity_changed'
        return
    saved = checkpoint.get('snapshot')
    if (checkpoint.get('snapshot_schema_version') != 2 or not isinstance(saved, dict)
            or saved.get('project_uid') != project_uid or not isinstance(saved.get('timelines'), list)):
        row['reason'] = 'checkpoint_snapshot_schema_or_identity_unverified'
        return
    expected = [timeline for timeline in saved['timelines']
                if isinstance(timeline, dict) and timeline.get('name') == episode]
    if len(expected) != 1 or not checkpoint.get('timeline_uid'):
        row['reason'] = 'checkpoint_timeline_identity_unverified'
        return
    if not matches:
        row.update(status='manual_modified', reason='saved_timeline_missing')
        return
    current = matches[0]
    row['timeline_uid'] = current.get('uid')
    if current.get('uid') != checkpoint['timeline_uid'] or expected[0].get('uid') != checkpoint['timeline_uid']:
        row['reason'] = 'timeline_identity_changed'
        return
    if engine.timeline_content(current) != engine.timeline_content(expected[0]):
        row.update(status='manual_modified', reason='native_content_differs_from_saved_checkpoint')
        return
    source_paths = {item.get('path') for track in current.get('tracks', []) for item in track.get('items', [])}
    missing = [path for path in actual.get('missing_media', []) if path in source_paths]
    if missing:
        row.update(reason='referenced_source_media_missing', missing_media=missing)
        return
    row.update(status='unchanged', reason='live_content_matches_successful_checkpoint',
               native_content_sha256=engine.plan_digest(engine.timeline_content(current)))


def unwritten_checkpoint_reason(record, plan, checkpoint, episode, script_title, project_name, project_uid):
    """Structural proof of a failed pre-timeline build, never an error-text guess."""
    if record.get('status') not in _PRE_EXECUTION | {'incomplete'}:
        return 'episode_state_not_known_unwritten'
    if checkpoint is None:
        return 'native_attempt_has_no_checkpoint' if record.get('native_attempted') or record.get('status') == 'incomplete' else None
    if (checkpoint.get('status') != 'incomplete' or checkpoint.get('completed') != [] or
            checkpoint.get('timeline_uid') or checkpoint.get('project_saved_after_error') is not True):
        return 'checkpoint_has_completed_or_unknown_native_edits'
    if (plan is None or checkpoint.get('plan_sha256') != engine.plan_digest(plan) or
            checkpoint.get('script_title') != script_title or checkpoint.get('project') != project_name or
            checkpoint.get('project_uid') != project_uid or checkpoint.get('timeline') != episode):
        return 'unwritten_checkpoint_identity_or_plan_changed'
    saved = checkpoint.get('snapshot')
    if (checkpoint.get('snapshot_schema_version') != 2 or not isinstance(saved, dict) or
            saved.get('project_uid') != project_uid or saved.get('project') != project_name or
            not isinstance(saved.get('timelines'), list) or
            any(not isinstance(item, dict) or not isinstance(item.get('name'), str) or not item.get('name') or
                not isinstance(item.get('uid'), str) or not item.get('uid') or item.get('name') == episode
                for item in saved['timelines'])):
        return 'checkpoint_does_not_prove_target_timeline_absent'
    if checkpoint.get('failure_marker', {}).get('status') == 'verified':
        return 'checkpoint_contains_written_failure_marker'
    native = record.get('native_result', {})
    if native and native.get('status') != 'incomplete':
        return 'native_result_not_known_pre_timeline_failure'
    return None


def _owned_failure_placeholder(task, episode, record, plan, project, registry):
    native_record = record.get('native_result', {})
    failure = native_record.get('failure_marker', {})
    native = failure.get('native', {})
    marker = native.get('marker', {})
    if (failure.get('status') != 'verified' or native.get('status') != 'verified' or
            native.get('marker_only_timeline_created') is not True or marker.get('status') != 'verified' or
            native.get('project') != project.GetName() or native.get('timeline') != episode or
            not native_record.get('run_id') or failure.get('run_id') != native_record['run_id'] or
            not isinstance(marker.get('token'), str) or not marker['token'].startswith('autoedit:error:')):
        raise ValueError('Existing timeline lacks this task\'s verified created failure-placeholder receipt')
    log, log_sha = _read_document(_absolute_path(failure.get('run_log'), 'failure_marker.run_log'))
    results = []
    for line in str(log.get('stdout_tail', '')).splitlines():
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                results.append(value)
        except ValueError:
            pass
    command = log.get('command', [])
    expected = {'--timeline': episode, '--script-title': task['script_title'],
                '--project': project.GetName(), '--token': marker['token'].split('autoedit:error:', 1)[1]}
    if (log.get('status') != 'completed' or log.get('wrapper_exit_code') != 0 or log.get('exit_code') != 0 or
            log.get('reconcile_required') is not False or not results or results[-1] != native or
            'mark-failure' not in command or
            any(command.count(key) != 1 or command.index(key) + 1 >= len(command) or
                command[command.index(key) + 1] != value for key, value in expected.items())):
        raise ValueError('Failure-placeholder native log/token/run binding changed')
    timeline = engine.owned_marker_timeline(project, plan, registry)
    if timeline is None:
        raise ValueError('Registered owned failure placeholder is missing')
    signature = engine.empty_marker_signature(timeline)
    payload = marker.get('payload')
    if (not isinstance(signature, dict) or not isinstance(payload, dict) or
            not any(isinstance(item, dict) and item.get('customData') == marker['token'] and
                    all(item.get(key) == value for key, value in payload.items())
                    for item in signature['markers'].values())):
        raise ValueError('Failure-placeholder marker payload changed')
    return {'placeholder_uid': signature['uid'], 'placeholder_signature': signature,
            'registry_marker_binding': (engine.script_binding(registry, task['script_title']) or {})['marker_timelines'][episode],
            'failure_marker_run_id': native_record['run_id'], 'failure_marker_log': str(failure['run_log']),
            'failure_marker_log_sha256': log_sha, 'failure_marker_token': marker['token']}


def _compare_unwritten(task, episode, prepared, actual, project_name, project_uid, project, registry):
    row = prepared['row']
    if row.get('reason'):
        return
    reason = unwritten_checkpoint_reason(prepared['record'], prepared['plan'], prepared['checkpoint'],
                                         episode, task['script_title'], project_name, project_uid)
    if reason:
        row['reason'] = reason
        return
    matches = [timeline for timeline in actual['timelines'] if timeline.get('name') == episode]
    if matches:
        try:
            if len(matches) != 1 or prepared['checkpoint'] is None or prepared['plan'] is None:
                raise ValueError('Existing timeline lacks one bound prewrite checkpoint')
            proof = _owned_failure_placeholder(task, episode, prepared['record'], prepared['plan'], project, registry)
            if matches[0].get('uid') != proof['placeholder_uid']:
                raise ValueError('Placeholder UID differs from native snapshot')
            row.update(status='owned_failure_placeholder', reason='verified_owned_empty_failure_placeholder_preserved', **proof)
        except Exception as error:
            row.update(reason='requested_native_timeline_exists', detail=str(error))
        return
    if prepared['record'].get('native_result', {}).get('failure_marker', {}).get('status') == 'verified':
        row['reason'] = 'previously_written_failure_placeholder_missing'
        return
    row.update(status='not_written', reason='live_timeline_absent_and_local_prewrite_evidence_verified',
               checkpoint_before_timeline_creation=prepared['checkpoint'] is not None)


def inspect_task(task, resolve, clock=None, verify_unwritten=False, episodes=None):
    """Generate a live receipt; known manual edits stay protected per episode.

    can_clear_reconciliation means there is no unknown native writer/state. A
    manual_modified episode still must not be edited, even when that flag is
    true and other not_written episodes can proceed.
    """
    report = {'schema_version': 1, 'task_id': task.get('task_id') if isinstance(task, dict) else None,
              'task_digest': task_digest(task), 'status': 'unavailable',
              'project_uid': None, 'library': {}, 'episodes': {},
              'no_edit_mutation_performed': True, 'can_clear_reconciliation': False,
              'safe_to_edit_other_episodes': False,
              'created_at': (clock or _utc_now)()}
    try:
        requested = _validate_task(task)
        if episodes is not None:
            if not verify_unwritten or not episodes or len(set(episodes)) != len(episodes) or any(ep not in requested for ep in episodes):
                raise ValueError('Explicit unwritten scope must be distinct requested episodes')
        else:
            episodes = requested
        report['scope_episodes'] = list(episodes)
        report['unwritten_verification'] = bool(verify_unwritten)
        prepared, has_history = _inputs(task, episodes, report)
        registry_path = Path(task['paths']['project_registry'])
        registry = engine.load_project_registry(registry_path)
        binding = engine.script_binding(registry, task['script_title'])
        target_name = binding.get('project') if isinstance(binding, dict) else task['script_title']
        pm = resolve.GetProjectManager()
        if pm is None:
            return _reject(report, 'project_manager_unavailable', 'unavailable')
        report['library'] = engine.project_library_identity(pm)
        project = pm.GetCurrentProject()
        active_name = project.GetName() if project is not None else None
        report['active_project_name'] = active_name
        report['target_project_name'] = target_name
        if project is None or active_name != target_name:
            if not has_history and not verify_unwritten:
                return _reject(report, 'safe_no_owned_native_state', 'verified',
                               safe_no_owned_native_state=True, target_project_inspected=False)
            return _reject(report, 'owning_project_not_current', target_project_inspected=False)
        report['project_uid'] = engine.native_uid(project, 'Project')
        if (not isinstance(binding, dict) or not binding.get('project_uid')
                or not isinstance(binding.get('database'), dict) or not binding['database']
                or not isinstance(binding.get('folder'), str)):
            return _reject(report, 'registered_project_identity_unverified')
        if binding['project_uid'] != report['project_uid']:
            return _reject(report, 'registered_project_uid_changed')
        if any(binding[key] != report['library'].get(key) for key in ('database', 'folder')):
            return _reject(report, 'registered_library_or_folder_changed')
        process_checks = _execution_process_checks(task)
        report['native_process_checks'] = process_checks
        if not process_checks['safe']:
            return _reject(report, 'native_writer_alive_or_unverified')
        actual = _snapshot_preserving_timeline(pm, project)
        report['target_project_inspected'] = True
        report['current_timeline_restored'] = True
        if actual.get('project_uid') != report['project_uid'] or not isinstance(actual.get('timelines'), list):
            return _reject(report, 'live_snapshot_identity_unverified')
        if verify_unwritten:
            for timeline in actual['timelines']:
                name = timeline.get('name') if isinstance(timeline, dict) else None
                if not name or not timeline.get('uid') or name not in requested:
                    return _reject(report, 'unknown_or_renamed_native_timeline')
                if name not in episodes:
                    other_report = {'episodes': {}}
                    other, _ = _inputs(task, [name], other_report)
                    _compare_episode(name, other[name], actual, target_name, report['project_uid'])
                    if other_report['episodes'][name]['status'] != 'unchanged':
                        return _reject(report, 'other_native_timeline_not_verified_unchanged')
        for episode in episodes:
            if verify_unwritten:
                _compare_unwritten(task, episode, prepared[episode], actual, target_name, report['project_uid'], project, registry)
            else:
                _compare_episode(episode, prepared[episode], actual, target_name, report['project_uid'])
        after_processes = _execution_process_checks(task)
        report['native_process_checks_after_snapshot'] = after_processes
        if (not after_processes['safe']
                or after_processes.get('batch_state_sha256') != process_checks.get('batch_state_sha256')):
            return _reject(report, 'native_writer_state_changed_during_audit')
        known = all(row['status'] in ('unchanged', 'not_written', 'manual_modified', 'owned_failure_placeholder')
                    for row in report['episodes'].values())
        verified = known and all(row['status'] != 'manual_modified' for row in report['episodes'].values())
        report.update(status='verified' if verified else 'reconciliation_required',
                      reason='owned_native_state_verified' if verified else 'episode_reconciliation_required',
                      can_clear_reconciliation=known, safe_to_edit_other_episodes=known)
        return report
    except Exception as error:
        return _reject(report, 'native_inspection_unavailable', 'unavailable', detail=str(error))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--verify-unwritten', action='store_true')
    parser.add_argument('--episode', action='append')
    args = parser.parse_args(argv)
    if Path(args.output).resolve() == Path(args.task).resolve():
        parser.error('The report output must not overwrite the task')
    task = None
    try:
        task, _ = _read_document(args.task)
        protected = [Path(args.task).resolve()]
        if isinstance(task, dict):
            paths = task.get('paths', {})
            if isinstance(paths, dict) and isinstance(paths.get('project_registry'), str):
                protected.append(Path(paths['project_registry']).resolve())
            records = task.get('records', {})
            if isinstance(records, dict):
                for record in records.values():
                    if isinstance(record, dict):
                        protected.extend(Path(record[key]).resolve() for key in ('plan_path', 'checkpoint_path')
                                         if isinstance(record.get(key), str))
        if Path(args.output).resolve() in protected:
            parser.error('The report output must not overwrite the task, registry, plan, or checkpoint')
        report = inspect_task(task, engine.connect(), verify_unwritten=args.verify_unwritten, episodes=args.episode)
    except Exception as error:
        report = {'schema_version': 1, 'task_id': task.get('task_id') if isinstance(task, dict) else None,
                  'task_digest': task_digest(task) if task is not None else None,
                  'status': 'unavailable', 'reason': 'native_connection_or_task_unavailable',
                  'detail': str(error), 'project_uid': None, 'library': {}, 'episodes': {},
                  'no_edit_mutation_performed': True, 'can_clear_reconciliation': False,
                  'safe_to_edit_other_episodes': False,
                  'created_at': _utc_now()}
    engine.write_json(args.output, report)
    print(json.dumps({'status': report['status'], 'task_id': report['task_id'],
                      'can_clear_reconciliation': report['can_clear_reconciliation'],
                      'report': str(Path(args.output).resolve())}, ensure_ascii=False))
    return 0 if report['status'] == 'verified' else 2


if __name__ == '__main__':
    raise SystemExit(main())
