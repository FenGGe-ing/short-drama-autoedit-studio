"""Bind a full live audit to the current requested plan/checkpoint set.

This receipt is separate from child timeline checks and remains required across
process interruption. Reading it never changes task or native state.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _document(path):
    data = Path(path).read_bytes()
    return json.loads(data.decode('utf-8-sig')), hashlib.sha256(data).hexdigest()


def bindings(task):
    records = {}
    for ep in task['episodes']:
        row = task['records'][ep]
        plan_path, checkpoint_path = row.get('plan_path'), row.get('checkpoint_path')
        plan_sha, checkpoint_sha = None, None
        if plan_path:
            plan, _ = _document(plan_path)
            plan_sha = _digest(plan)
            if plan_sha != row.get('plan_sha256'):
                raise ValueError('Current plan differs from accepted plan: ' + ep)
        if checkpoint_path and Path(checkpoint_path).exists():
            _, checkpoint_sha = _document(checkpoint_path)
        records[ep] = {'plan_path': plan_path, 'plan_sha256': plan_sha,
                       'checkpoint_path': checkpoint_path, 'checkpoint_sha256': checkpoint_sha}
    return {'task_id': task['task_id'], 'script_title': task['script_title'],
            'requested_episodes': list(task['episodes']), 'records': records}


def _validate_report(report, bound):
    if (report.get('task_id') != bound['task_id'] or
            report.get('scope_episodes') != bound['requested_episodes'] or
            set(report.get('episodes', {})) != set(bound['requested_episodes']) or
            report.get('unwritten_verification') is not False or
            report.get('target_project_inspected') is not True or not report.get('project_uid') or
            report.get('no_edit_mutation_performed') is not True or
            report.get('can_clear_reconciliation') is not True or
            report.get('native_process_checks', {}).get('safe') is not True or
            report.get('native_process_checks_after_snapshot', {}).get('safe') is not True):
        raise ValueError('Full requested-project live audit is not verified')
    for ep, record in bound['records'].items():
        observed = report['episodes'][ep]
        if (observed.get('status') not in ('unchanged', 'not_written', 'manual_modified') or
                observed.get('plan_sha256') != record['plan_sha256'] or
                observed.get('checkpoint_sha256') != record['checkpoint_sha256']):
            raise ValueError('Full audit plan/checkpoint binding differs: ' + ep)


def make_receipt(task, report, path):
    stored, hashed = _document(path)
    if stored != report or report.get('task_digest') != _digest(task):
        raise ValueError('Full audit does not bind the current task state')
    bound = bindings(task)
    _validate_report(report, bound)
    return {'path': str(path), 'sha256': hashed, 'status': report['status'],
            'scope': 'full_requested_project', 'bindings': bound,
            'project_uid': report['project_uid'], 'at': report.get('created_at')}


def verification_required(task):
    if task.get('batch_verification_required'):
        return True
    if task.get('native_snapshot_scope') != 'current_timeline':
        return False
    attempted = bool(task.get('last_batch_state')) or any(
        row.get('native_attempted') or row.get('native_result') or
        (row.get('checkpoint_path') and Path(row['checkpoint_path']).exists())
        for row in task.get('records', {}).values())
    if not attempted:
        return False
    try:
        receipt = task.get('last_batch_verification', {})
        bound = bindings(task)
        if receipt.get('scope') != 'full_requested_project' or receipt.get('bindings') != bound:
            return True
        report, hashed = _document(receipt['path'])
        if hashed != receipt.get('sha256') or receipt.get('project_uid') != report.get('project_uid'):
            return True
        _validate_report(report, bound)
        return False
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return True
