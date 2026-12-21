"""Explicit quality-report delivery, separate from native save and creative approval."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

LEGACY = 'timeline_markers'
REPORT_ONLY = 'report_only'
FACT_FIELDS = ('pending_checks', 'warning_checks', 'issues', 'planned_markers', 'clip_note_markers')
IDENTITY_FIELDS = ('script_title', 'project', 'project_uid', 'timeline', 'timeline_uid', 'plan_sha256')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def quality_delivery(document):
    value = document.get('quality_delivery', LEGACY)
    if value not in (LEGACY, REPORT_ONLY):
        raise ValueError('Unsupported quality_delivery policy')
    return value


def bind_quality_delivery(plan, state):
    policy = quality_delivery(plan)
    if state and quality_delivery(state) != policy:
        raise ValueError('Checkpoint quality delivery policy differs from accepted plan')
    if 'quality_delivery' in plan:
        state['quality_delivery'] = policy
    return policy


def not_applicable_marker():
    return {'status': 'not_applicable', 'reason': REPORT_ONLY}


def _facts(document):
    result = {}
    for field in FACT_FIELDS:
        rows = document.get(field, [])
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError('Unreadable quality findings: ' + field)
        # Native marker placement is not the finding itself. Its absence must
        # never silently remove a quality or technical-error fact.
        result[field] = [{key: copy.deepcopy(value) for key, value in row.items() if key != 'marker'} for row in rows]
    return result


def _timeline_digest(state):
    rows = [row for row in state.get('snapshot', {}).get('timelines', [])
            if isinstance(row, dict) and row.get('name') == state.get('timeline')]
    if len(rows) != 1:
        return None
    return digest({key: value for key, value in rows[0].items() if key != 'markers'})


def _checkpoint_payload(state):
    if quality_delivery(state) != REPORT_ONLY:
        raise ValueError('A report-only checkpoint policy is required')
    return {'schema_version': 1, 'kind': 'checkpoint_quality_report', 'quality_delivery': REPORT_ONLY,
            'identity': {key: state.get(key) for key in IDENTITY_FIELDS},
            'execution_status': state.get('status'), 'error': state.get('error'),
            'native_reconciliation_required': bool(state.get('native_reconciliation_required')),
            'native_save': copy.deepcopy(state.get('project_save', {})),
            'native_content_sha256': _timeline_digest(state),
            'findings': _facts(state), 'creative_quality_approved': False}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _persist(payload, path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)
    if _read(path) != payload:
        raise ValueError('Quality report readback failed')
    return {'status': 'verified', 'persisted': True, 'path': str(path), 'sha256': _file_sha(path),
            'quality_delivery': REPORT_ONLY, 'creative_quality_approved': False}


def persist_review_report(state, checkpoint_path):
    """Call after final status/snapshot and the actual SaveProject result exist."""
    if quality_delivery(state) != REPORT_ONLY:
        return None
    checkpoint_path = Path(checkpoint_path).resolve()
    path = checkpoint_path.with_name(checkpoint_path.stem + '.review.json')
    receipt = _persist(_checkpoint_payload(state), path)
    state['quality_report'] = receipt
    return receipt


def _verify(receipt, expected, expected_path=None):
    if (not isinstance(receipt, dict) or receipt.get('status') != 'verified' or
            receipt.get('persisted') is not True or receipt.get('quality_delivery') != REPORT_ONLY or
            receipt.get('creative_quality_approved') is not False):
        raise ValueError('Quality report receipt is missing or invalid')
    path = Path(receipt.get('path', ''))
    if not path.is_absolute() or (expected_path is not None and path.resolve() != Path(expected_path).resolve()):
        raise ValueError('Quality report path binding changed')
    if _file_sha(path) != receipt.get('sha256') or _read(path) != expected:
        raise ValueError('Quality report contents or hash changed')
    return True


def verify_review_report(state, checkpoint_path=None):
    path = None
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path).resolve()
        path = checkpoint_path.with_name(checkpoint_path.stem + '.review.json')
    return _verify(state.get('quality_report'), _checkpoint_payload(state), path)


def _batch_payload(record, checkpoint, checkpoint_path):
    if quality_delivery(record) != REPORT_ONLY or quality_delivery(checkpoint) != REPORT_ONLY:
        raise ValueError('Batch/checkpoint quality delivery policy differs')
    if (record.get('plan_sha256') != checkpoint.get('plan_sha256') or
            str(record.get('episode')) != str(checkpoint.get('timeline')) or
            (record.get('project') is not None and record['project'] != checkpoint.get('project'))):
        raise ValueError('Batch quality report plan/episode/project identity differs')
    return {'schema_version': 1, 'kind': 'batch_episode_quality_report', 'quality_delivery': REPORT_ONLY,
            'identity': {key: checkpoint.get(key) for key in IDENTITY_FIELDS},
            'episode': record.get('episode'), 'plan_sha256': record.get('plan_sha256'),
            'execution_status': record.get('status'), 'error': record.get('error'),
            'native_checkpoint': {'path': str(Path(checkpoint_path).resolve()), 'sha256': _file_sha(checkpoint_path)},
            'checkpoint_report': copy.deepcopy(checkpoint.get('quality_report')),
            'findings': _facts(record), 'creative_quality_approved': False}


def persist_batch_review_report(record, checkpoint, path):
    """Bind post-child whole-batch findings without another native invocation."""
    verify_review_report(checkpoint, record['checkpoint_path'])
    receipt = _persist(_batch_payload(record, checkpoint, record['checkpoint_path']), path)
    record['quality_report'] = receipt
    return receipt


def verify_batch_review_report(record, checkpoint):
    return _verify(record.get('quality_report'), _batch_payload(record, checkpoint, record['checkpoint_path']))


def persist_failure_report(record, path):
    """Record real offline/unknown execution errors; this never proves a native save."""
    if quality_delivery(record) != REPORT_ONLY:
        raise ValueError('Failure report policy differs')
    payload = {'schema_version': 1, 'kind': 'episode_failure_report', 'quality_delivery': REPORT_ONLY,
               'episode': record.get('episode'), 'plan_sha256': record.get('plan_sha256'),
               'execution_status': record.get('status'), 'error': record.get('error', record.get('reason')),
               'findings': _facts(record), 'native_save_verified': False, 'creative_quality_approved': False}
    record['quality_report'] = _persist(payload, path)
    return record['quality_report']
