"""Task-wide completion from saved native receipts, never from a sub-batch label."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _verified_saved(marker):
    return isinstance(marker, dict) and marker.get('status') == 'verified' and marker.get('saved') is True


def _failure_marker_saved(marker, project, episode):
    if _verified_saved(marker):
        return True
    # The batch failure-marker command saves, reopens and verifies the marker;
    # its wrapper keeps that native receipt instead of a flat saved flag.
    native = marker.get('native', {}) if isinstance(marker, dict) else {}
    return (isinstance(native, dict) and marker.get('status') == 'verified' and native.get('status') == 'verified' and
            native.get('project') == project and native.get('timeline') == episode and
            native.get('marker', {}).get('status') == 'verified')


def saved_episode(task, episode, binding):
    """Verify persisted identity/save facts; this is not a fresh native or creative audit."""
    row = task['records'][episode]
    try:
        if row.get('status') not in ('built', 'pending_review'):
            return {'saved': False, 'reason': 'episode_not_built'}
        native_result = row.get('native_result', {})
        if native_result.get('status') not in (None, 'built', 'pending_review'):
            raise ValueError('native_result_not_successful')
        if (type(task.get('target_fps')) not in (int, float) or task['target_fps'] != 25 or
                type(task.get('config', {}).get('fps')) not in (int, float) or task['config']['fps'] != 25):
            raise ValueError('task_target_fps_contract_unverified')
        if not isinstance(binding, dict) or not binding.get('project_uid'):
            raise ValueError('registered_project_identity_missing')
        plan, checkpoint = _read(row['plan_path']), _read(row['checkpoint_path'])
        from review_policy import quality_delivery, REPORT_ONLY, verify_review_report, verify_batch_review_report
        delivery = quality_delivery(task)
        if any(quality_delivery(value) != delivery for value in (plan, checkpoint)) or (
                native_result and quality_delivery(native_result) != delivery):
            raise ValueError('quality_delivery_policy_binding_changed')
        if checkpoint.get('status') not in ('built', 'built_with_pending'):
            raise ValueError('successful_checkpoint_missing')
        if row.get('plan_sha256') != _digest(plan) or checkpoint.get('plan_sha256') != row['plan_sha256']:
            raise ValueError('checkpoint_plan_binding_changed')
        if type(plan.get('fps')) not in (int, float) or plan['fps'] != 25:
            raise ValueError('saved_plan_target_fps_contract_unverified')
        project, uid = binding.get('project'), binding['project_uid']
        if (plan.get('script_title') != task['script_title'] or plan.get('project') != project or plan.get('timeline') != episode or
                checkpoint.get('script_title') != task['script_title'] or checkpoint.get('timeline') != episode or
                checkpoint.get('project') != project or checkpoint.get('project_uid') != uid):
            raise ValueError('checkpoint_project_or_episode_identity_changed')
        saved = checkpoint.get('snapshot')
        if (checkpoint.get('snapshot_schema_version') != 2 or not isinstance(saved, dict) or
                saved.get('project') != project or saved.get('project_uid') != uid or not isinstance(saved.get('timelines'), list)):
            raise ValueError('saved_snapshot_identity_unverified')
        timelines = [r for r in saved['timelines'] if isinstance(r, dict) and r.get('name') == episode]
        if len(timelines) != 1 or not checkpoint.get('timeline_uid') or timelines[0].get('uid') != checkpoint['timeline_uid']:
            raise ValueError('saved_timeline_identity_unverified')
        from resolve_edit import is_output_fps25
        if not is_output_fps25(timelines[0].get('settings', {}).get('timelineFrameRate')):
            raise ValueError('saved_native_timeline_fps_contract_unverified')
        save_receipt = checkpoint.get('project_save', {}) if delivery == REPORT_ONLY else checkpoint.get('marker_flush', {})
        if save_receipt.get('saved') is not True:
            raise ValueError('final_project_save_unverified')
        if delivery == REPORT_ONLY and (save_receipt.get('status') != 'verified' or
                save_receipt.get('project_uid') != uid or save_receipt.get('timeline_uid') != checkpoint['timeline_uid']):
            raise ValueError('final_project_save_identity_unverified')
        if (checkpoint.get('issues') or checkpoint.get('native_reconciliation_required') or
                native_result.get('issues') or native_result.get('native_reconciliation_required')):
            raise ValueError('unresolved_native_execution_failure')
        # Whole-batch warnings are appended after the child checkpoint. Keep
        # them in the handoff contract even when the child itself saved cleanly.
        pending = list({_digest(item): item for item in
                        checkpoint.get('pending_checks', []) + native_result.get('pending_checks', [])}.values())
        marker_facts = pending + checkpoint.get('warning_checks', []) + native_result.get('warning_checks', [])
        if delivery == REPORT_ONLY:
            review_saved, review_error = True, None
            try:
                verify_review_report(checkpoint, row['checkpoint_path'])
                if native_result:
                    verify_batch_review_report(native_result, checkpoint)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                review_saved, review_error = False, str(error)
            return {'saved': True, 'markers_saved': None, 'quality_delivery': delivery,
                    'review_saved': review_saved, 'report_error': review_error,
                    'pending_check_count': len(pending), 'unresolved_marker_count': 0,
                    'automatic_marker_repair_available': False,
                    'project_uid': uid, 'timeline_uid': checkpoint['timeline_uid'],
                    'checkpoint_path': row['checkpoint_path']}
        marked = (checkpoint.get('marker_flush', {}).get('status') == 'verified' and
                  all(_verified_saved(r.get('marker')) for r in marker_facts) and
                  (not native_result or _verified_saved(native_result.get('quality_marker_flush'))) and
                  ('failure_marker' not in native_result or
                   _failure_marker_saved(native_result['failure_marker'], project, episode)))
        return {'saved': True, 'markers_saved': marked, 'review_saved': marked,
                'quality_delivery': delivery, 'pending_check_count': len(pending),
                'unresolved_marker_count': sum(not _verified_saved(r.get('marker')) for r in marker_facts),
                'automatic_marker_repair_available': (not marked and row.get('marker_repair_attempts', 0) < 1 and
                                                       native_result.get('quality_marker_repair_attempts', 0) < 1),
                'project_uid': uid, 'timeline_uid': checkpoint['timeline_uid'],
                'checkpoint_path': row['checkpoint_path']}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {'saved': False, 'reason': str(error)}


def completion_summary(task):
    from resolve_edit import load_project_registry, script_binding
    from task_verification import verification_required
    binding = None
    try:
        binding = script_binding(load_project_registry(task['paths']['project_registry']), task['script_title'])
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        pass
    checked = {ep: saved_episode(task, ep, binding) for ep in task['episodes']}
    saved = [ep for ep, row in checked.items() if row['saved']]
    remaining = [ep for ep in task['episodes'] if ep not in saved]
    batch_required = verification_required(task)
    barrier = bool(batch_required or task.get('native_reconciliation_required') or
                   any(r.get('status') == 'executing' for r in task['records'].values()))
    all_saved = bool(task['episodes']) and not remaining and not barrier
    pending_markers = [ep for ep in saved if checked[ep].get('quality_delivery') != 'report_only' and not checked[ep]['markers_saved']]
    pending_reports = [ep for ep in saved if checked[ep].get('quality_delivery') == 'report_only' and not checked[ep]['review_saved']]
    complete = all_saved and not pending_markers and not pending_reports
    actions = []
    if barrier:
        actions.append({'action': 'reconcile', 'reason': 'batch_verification_required' if batch_required else 'native_state_unverified'})
    else:
        for ep in remaining:
            state = task['records'][ep].get('status')
            action = ('run' if state == 'ready' else 'decide' if state in ('needs_decisions', 'planning_incomplete')
                      else 'prepare' if state in ('needs_preparation', 'needs_evidence', 'preparation_incomplete')
                      else 'reconcile' if state in ('built', 'pending_review', 'reconcile_required') else 'resolve_issue')
            actions.append({'episode': ep, 'action': action, 'status': state,
                            'reason': checked[ep].get('reason')})
        actions.extend({'episode': ep,
                        'action': 'run' if checked[ep]['automatic_marker_repair_available'] else 'review_marker_repair_failure',
                        'reason': 'saved_pending_markers_require_verified_repair',
                        'automatic_action_available': checked[ep]['automatic_marker_repair_available']}
                       for ep in pending_markers)
        actions.extend({'episode': ep, 'action': 'repair_report',
                        'reason': 'saved_quality_report_missing_or_changed',
                        'automatic_action_available': False, 'native_marker_repair': False,
                        'detail': checked[ep].get('report_error')} for ep in pending_reports)
    return {'status': 'saved_edits_complete' if complete else 'work_remaining',
            'all_requested_saved': all_saved, 'handoff_complete': complete,
            'continue_work': not complete,
            'requested_episodes': list(task['episodes']), 'saved_episodes': saved,
            'remaining_episodes': remaining, 'pending_marker_episodes': pending_markers,
            'pending_report_episodes': pending_reports,
            'batch_verification_required': batch_required,
            'remaining_actions': actions,
            'save_evidence': checked, 'creative_quality': 'not_assessed',
            'instruction': ('All requested editable timelines and their review reports/legacy markers have saved receipts; summarize remaining quality findings.'
                            if complete else 'Continue the remaining actions in this task. Import, transcription, needs_decisions and a completed sub-batch are not final delivery. Report actual external blockers without claiming completion.')}
