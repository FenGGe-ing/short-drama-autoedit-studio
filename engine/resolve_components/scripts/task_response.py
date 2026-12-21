"""Bounded task responses; complete evidence remains in immutable task files."""
from __future__ import annotations

import copy


def detail_level(value):
    if value not in ('compact', 'full'):
        raise ValueError('Detail must be compact or full')
    return value


def record_summary(record):
    keys = ('status', 'reason', 'input_digest', 'inventory_path', 'script_snapshot',
            'authority_path', 'inventory_sha256', 'script_sha256', 'evidence_path',
            'evidence_sha256', 'evidence_summary', 'plan_path', 'plan_sha256',
            'preflight_path', 'checkpoint_path', 'draft_path', 'facts_path',
            'planning_error_path', 'planning_attempts', 'preparation_error',
            'marker_repair_error', 'native_batch_state')
    result = {key: copy.deepcopy(record[key]) for key in keys if key in record}
    preflight = record.get('preflight_summary')
    if isinstance(preflight, dict):
        groups = preflight.get('groups', [])
        result['preflight_summary'] = {
            'status': preflight.get('status'), 'issue_count': preflight.get('issue_count', 0),
            'groups': [{key: row[key] for key in ('code', 'severity', 'count') if key in row}
                       for row in groups[:8]],
            'group_count': len(groups), 'detail_path': record.get('preflight_path')}
    return result


def completion_summary(completion, episode=None):
    result = {key: copy.deepcopy(value) for key, value in completion.items()
              if key not in ('save_evidence', 'remaining_actions')}
    evidence = completion.get('save_evidence', {})
    relevant = ([episode] if episode in evidence else [])
    relevant.extend(ep for ep, row in evidence.items()
                    if ep != episode and (not row.get('saved') or not row.get('review_saved', row.get('markers_saved'))))
    result['save_evidence'] = {ep: copy.deepcopy(evidence[ep]) for ep in relevant[:8]}
    result['save_evidence_count'] = len(evidence)
    result['save_evidence_omitted'] = len(evidence) - len(result['save_evidence'])
    result['counts'] = {key: len(completion.get(key, [])) for key in
                       ('requested_episodes', 'saved_episodes', 'remaining_episodes', 'pending_marker_episodes')}
    return result


def completion_fields(completion, episode=None):
    actions = completion.get('remaining_actions', [])
    return {'completion_summary': completion_summary(completion, episode),
            'continue_work': completion['continue_work'],
            'remaining_actions': copy.deepcopy(actions[:8]),
            'remaining_action_count': len(actions),
            'detail_hint': 'Use --detail full for full diagnostics; original evidence stays in task.json and referenced reports.'}
