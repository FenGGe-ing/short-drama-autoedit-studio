"""Explicit migration of untouched planning tasks, with immutable provenance."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import uuid


_UNTOUCHED = {'needs_preparation', 'needs_evidence', 'needs_decisions', 'preparation_incomplete',
              'planning_incomplete'}
_PLAN_FIELDS = ('plan_path', 'plan_sha256', 'draft_path', 'facts_path', 'preflight_path',
                'checkpoint_path', 'native_result', 'native_state', 'dependencies')


def _exclusive(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(payload)


def _rule_files(api, task):
    root = api.rules_root(task)
    snapshot = task.get('rule_snapshot')
    if not isinstance(snapshot, dict) or not snapshot or api.digest(snapshot) != task.get('rules_digest'):
        raise ValueError('Original task rules digest is missing or changed')
    for relative, expected in snapshot.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or api.sha(path) != expected:
            raise ValueError('Original task rule snapshot missing or changed: ' + relative)
    return root


def _untouched(row):
    return (isinstance(row, dict) and not row.get('native_attempted') and row.get('status') in _UNTOUCHED and
            not any(row.get(key) for key in _PLAN_FIELDS) and all(_untouched(old) for old in row.get('history', [])))


def _resource_bindings(api, task, previous):
    """Use an explicit, runtime-verified backup only for pinned built-in files.

    Installers may evict the original cache. Its recorded absolute paths remain
    provenance, not proof those paths still exist. Custom user assets never use
    this fallback, and an existing but changed original file is never hidden.
    """
    from bundled_resources import resolve_defaults
    backup_resources = resolve_defaults(task['subtitle_profile'], root=previous)
    new_resources = resolve_defaults(task['subtitle_profile'], root=api.PLUGIN)
    recorded = task.get('packaged_resources')
    if not isinstance(recorded, dict) or not isinstance(recorded.get('resource_root'), str):
        raise ValueError('Original built-in resource root is missing')
    original_root = Path(recorded['resource_root'])
    if not original_root.is_absolute():
        raise ValueError('Original built-in resource root must be absolute')
    # Reconstruct the exact originally bound metadata from the verified backup
    # inventory. Do not accept arbitrary suffix matches or outside-root paths.
    expected = copy.deepcopy(backup_resources)
    expected['resource_root'] = str(original_root)
    for key in ('font_path', 'timeline_template', 'subtitle_preset', 'tail_template', 'tail_provenance'):
        relative = Path(backup_resources[key]).relative_to(previous)
        destination = original_root / relative
        if not destination.resolve().is_relative_to(original_root.resolve()):
            raise ValueError('Original built-in resource path escapes its root: ' + str(destination))
        expected[key] = str(destination)
    expected['license_paths'] = [str(original_root / Path(path).relative_to(previous))
                                 for path in backup_resources['license_paths']]
    if recorded != expected or backup_resources['files'] != new_resources['files']:
        raise ValueError('Migration requires identical original/new built-in resource content and paths')
    old_builtins = {str(original_root / name): value for name, value in backup_resources['files'].items()}
    if any(task.get('resource_files', {}).get(path) != value for path, value in old_builtins.items()):
        raise ValueError('Original built-in resource bindings are incomplete or changed')
    evidence, replacements = [], {}
    for path, expected_hash in task.get('resource_files', {}).items():
        original_path = Path(path)
        exists = original_path.exists()
        verified_path, method = original_path, 'original_path'
        if path in old_builtins:
            if not original_path.resolve().is_relative_to(original_root.resolve()):
                raise ValueError('Original built-in resource path escapes its root: ' + path)
            relative = original_path.relative_to(original_root)
            replacements[path] = str(api.PLUGIN / relative)
            if not exists:
                verified_path, method = previous / relative, 'verified_previous_plugin_backup'
        if not verified_path.is_file() or api.sha(verified_path) != expected_hash:
            raise ValueError('Original bound resource missing or changed: ' + path)
        evidence.append({'original_path': path, 'original_path_exists': exists,
                         'sha256': expected_hash, 'verified_path': str(verified_path),
                         'verification_source': method, 'built_in': path in old_builtins,
                         'new_path': replacements.get(path, path)})
    tail = task.get('config', {}).get('tail_template')
    if tail and tail != recorded['tail_template']:
        # Older init records did not seal an explicit user tail in resource_files.
        # Preserve it, but do not let cache fallback disguise its absence.
        if not Path(tail).is_file():
            raise ValueError('Configured user tail resource missing: ' + str(tail))
        if tail not in task.get('resource_files', {}):
            evidence.append({'original_path': tail, 'original_path_exists': True, 'sha256': api.sha(tail),
                             'verification_source': 'current_unbound_user_resource', 'built_in': False,
                             'new_path': tail, 'original_bound_sha256': None})
    return new_resources, replacements, evidence


def _unwritten_bindings(api, task, episodes, binding, resource_evidence):
    """Seal active plans/checkpoints and dependencies before detaching anything."""
    from task_native import unwritten_checkpoint_reason
    if not isinstance(binding, dict) or not binding.get('project_uid') or not binding.get('project'):
        raise ValueError('Verified-unwritten recovery requires a registered project UID')
    substitutions = {row['original_path']: row for row in resource_evidence}
    artifacts, dependencies, rejected_changes = {}, {}, []

    def document(path, expected=None):
        if not isinstance(path, str) or not Path(path).is_absolute() or not Path(path).is_file():
            raise ValueError('Recovery artifact missing: ' + str(path))
        actual = api.sha(path)
        if expected is not None and actual != expected:
            raise ValueError('Recovery artifact changed: ' + path)
        artifacts[path] = actual
        return api.read(path)

    for ep in episodes:
        row = task['records'][ep]
        for previous in row.get('unwritten_revisions', []):
            if api.digest(previous.get('record')) != previous.get('record_digest'):
                raise ValueError('Archived unwritten record changed: ' + ep)
            proof = previous.get('native_inspection', {})
            audit = document(proof.get('path'), proof.get('sha256'))
            receipt = document(previous.get('recovery_receipt'))
            if audit.get('task_id') != task['task_id'] or receipt.get('task_id') != task['task_id'] or receipt.get('status') != 'applied':
                raise ValueError('Archived unwritten recovery identity changed: ' + ep)
            recovery = receipt.get('recovery') or receipt.get('verified_unwritten_recovery') or {}
            if recovery.get('archived_artifacts') != previous.get('archived_artifacts'):
                raise ValueError('Archived unwritten artifact manifest changed: ' + ep)
            for archived in previous.get('archived_artifacts', {}).values():
                path = Path(archived['backup'])
                if not path.is_file() or api.sha(path) != archived['sha256']:
                    raise ValueError('Archived unwritten artifact missing or changed: ' + ep)
        if row.get('history') and any(old.get('native_attempted') or old.get('status') in api.EXECUTED
                                     for old in row['history']):
            raise ValueError('Recovery refuses unverified historical native state: ' + ep)
        plan = document(row['plan_path']) if row.get('plan_path') else None
        checkpoint = document(row['checkpoint_path']) if row.get('checkpoint_path') and Path(row['checkpoint_path']).exists() else None
        reason = unwritten_checkpoint_reason(row, plan, checkpoint, ep, task['script_title'], binding['project'], binding['project_uid'])
        if reason:
            raise ValueError('Episode is not proved pre-timeline: ' + ep + ': ' + reason)
        if plan is not None:
            if (api.digest(plan) != row.get('plan_sha256') or plan.get('script_title') != task['script_title'] or
                    plan.get('project') != binding['project'] or str(plan.get('timeline')) != ep):
                raise ValueError('Accepted plan identity/hash changed: ' + ep)
            contract = plan.get('planning_contract', {})
            if contract.get('task_id') != task['task_id'] or contract.get('rules_digest') != task['rules_digest']:
                raise ValueError('Accepted plan task/rules binding changed: ' + ep)
            reports = {}
            for key in ('draft_path', 'facts_path', 'preflight_path'):
                if not row.get(key):
                    raise ValueError('Accepted plan is missing its original submission/report: ' + ep)
                reports[key] = document(row[key])
            rejected = (row.get('status') == 'planning_incomplete' and not row.get('native_attempted') and checkpoint is None and
                        not row.get('native_result') and row.get('preflight_summary', {}).get('status') == 'invalid' and
                        reports['preflight_path'].get('status') == 'invalid')
            if not isinstance(row.get('dependencies'), dict) or not row['dependencies']:
                raise ValueError('Accepted plan dependency bindings missing: ' + ep)
            for path, expected in row['dependencies'].items():
                source = Path(path)
                substituted = substitutions.get(path)
                if not source.is_file() and substituted and substituted['sha256'] == expected:
                    source = Path(substituted['verified_path'])
                actual = api.sha(source) if source.is_file() else None
                fact = {'episode': ep, 'path': path, 'expected_sha256': expected, 'current_sha256': actual,
                        'verified_path': str(source), 'matches': actual == expected}
                dependencies[ep + ':' + path] = fact
                if actual != expected:
                    if not rejected:
                        raise ValueError('Accepted/executed plan dependency changed: ' + path)
                    rejected_changes.append(fact)
            native = row.get('native_result', {})
            for key in ('plan_snapshot', 'checkpoint_snapshot', 'run_log'):
                if native.get(key):
                    data = document(native[key])
                    if key == 'plan_snapshot' and api.digest(data) != row['plan_sha256']:
                        raise ValueError('Native saved plan snapshot changed: ' + ep)
                    if key == 'checkpoint_snapshot' and checkpoint is not None and data != checkpoint:
                        raise ValueError('Native checkpoint snapshot differs from active checkpoint: ' + ep)
            if native.get('failure_marker', {}).get('run_log'):
                document(native['failure_marker']['run_log'])
            if native and (native.get('plan_sha256') != row['plan_sha256'] or native.get('episode') != ep or
                           native.get('plan_path') != row['plan_path'] or native.get('checkpoint_path') != row['checkpoint_path']):
                raise ValueError('Native result plan/checkpoint binding changed: ' + ep)
        elif row.get('native_attempted') or row.get('native_result'):
            raise ValueError('Native attempt has no bound accepted plan: ' + ep)
    state_paths = {task.get('last_batch_state')} | {task['records'][ep].get('native_batch_state') for ep in episodes}
    for state_path in state_paths - {None, ''}:
        state = document(state_path)
        if state.get('script_title') != task['script_title']:
            raise ValueError('Native batch belongs to another task title')
        manifest = document(state.get('manifest_snapshot'))
        if state.get('manifest_sha256') != api.digest(manifest) or manifest.get('script_title') != task['script_title']:
            raise ValueError('Native batch manifest changed')
        for ep in episodes:
            row = task['records'][ep]
            if row.get('native_result') and row.get('native_batch_state', task.get('last_batch_state')) == state_path:
                if state.get('episodes', {}).get(ep) != row['native_result']:
                    raise ValueError('Native batch result differs from task record: ' + ep)
    # Detached prewrite checkpoints remain in place. Any additional native
    # checkpoint must bind to a current or explicitly archived task revision;
    # an orphaned successful build cannot be ignored merely because it was
    # removed from the active record.
    revisions = {}
    for ep in episodes:
        row = task['records'][ep]
        candidates = [row] + [entry.get('record', {}) for entry in row.get('unwritten_revisions', [])]
        for candidate in candidates:
            if candidate.get('plan_path'):
                old_plan = document(candidate['plan_path'])
                if api.digest(old_plan) != candidate.get('plan_sha256'):
                    raise ValueError('Historical accepted plan changed: ' + ep)
                revisions[(ep, candidate['plan_sha256'])] = candidate, old_plan
    for path in (Path(task['root']) / 'native').rglob('*checkpoint*.json'):
        data = document(str(path))
        ep = data.get('timeline')
        if ep not in episodes:
            if episodes == task['episodes'] and ep not in task['episodes']:
                raise ValueError('Unowned native checkpoint requires inspection: ' + str(path))
            continue
        known = revisions.get((ep, data.get('plan_sha256')))
        if known is None:
            raise ValueError('Native checkpoint has no bound task plan: ' + str(path))
        reason = unwritten_checkpoint_reason(known[0], known[1], data, ep, task['script_title'], binding['project'], binding['project_uid'])
        if reason:
            raise ValueError('Historical checkpoint is not proved pre-timeline: ' + reason)
    return {'artifacts': artifacts, 'dependencies': dependencies, 'rejected_draft_dependency_changes': rejected_changes}


def _verified_unwritten_audit(api, task, file, episodes, binding):
    report, path = api.native_audit(task, file, verify_unwritten=True,
                                   episodes=None if episodes == task['episodes'] else episodes)
    if (report.get('status') != 'verified' or report.get('unwritten_verification') is not True or
            report.get('target_project_inspected') is not True or report.get('no_edit_mutation_performed') is not True or
            report.get('can_clear_reconciliation') is not True or report.get('task_id') != task['task_id'] or
            report.get('task_digest') != api.digest(task) or report.get('project_uid') != binding['project_uid'] or
            report.get('target_project_name') != binding['project'] or set(report.get('episodes', {})) != set(episodes) or
            any(row.get('status') not in ('not_written', 'owned_failure_placeholder') for row in report['episodes'].values())):
        raise ValueError('Recovery requires fresh matching UID and verified absence of every scoped timeline')
    for ep, observed in report['episodes'].items():
        if observed['status'] == 'owned_failure_placeholder':
            registered = binding.get('marker_timelines', {}).get(ep, {})
            if (not observed.get('placeholder_uid') or observed.get('registry_marker_binding') != registered or
                    observed.get('placeholder_signature') != registered.get('signature') or
                    observed['placeholder_uid'] != registered.get('signature', {}).get('uid') or
                    not observed.get('failure_marker_log_sha256') or not observed.get('failure_marker_token')):
                raise ValueError('Owned failure-placeholder audit proof is incomplete or changed')
    return {'path': str(path), 'sha256': api.sha(path), 'project_uid': report['project_uid'],
            'requested_episodes': episodes, 'observed_episodes': copy.deepcopy(report['episodes'])}


def _archive_unwritten(api, task, updated, episodes, base, receipt_path, proof, evidence):
    archived = {}
    for original, expected in evidence['artifacts'].items():
        target = base / 'artifacts' / (expected + '-' + Path(original).name)
        if target.exists():
            if api.sha(target) != expected:
                raise ValueError('Immutable recovery archive conflict')
        else:
            _exclusive(target, Path(original).read_bytes())
        if api.sha(target) != expected:
            raise ValueError('Recovery artifact changed while archiving')
        archived[original] = {'sha256': expected, 'backup': str(target)}
    detached = []
    fields = set(_PLAN_FIELDS) | {'native_attempted', 'preflight_summary', 'native_batch_state', 'native_revision_id',
                                  'marker_repair_attempts', 'marker_repair_error', 'reason', 'planning_error_path'}
    for ep in episodes:
        row = task['records'][ep]
        if not any(row.get(key) for key in _PLAN_FIELDS) and not row.get('native_attempted'):
            continue
        old = {key: copy.deepcopy(value) for key, value in row.items() if key != 'unwritten_revisions'}
        new = {key: copy.deepcopy(value) for key, value in row.items() if key not in fields}
        new.setdefault('unwritten_revisions', []).append({'record': old, 'record_digest': api.digest(old),
            'recovery_receipt': str(receipt_path), 'native_inspection': proof, 'archived_artifacts': archived})
        new.update(status='needs_decisions' if row.get('input_digest') else 'needs_preparation',
                   native_revision_id=uuid.uuid4().hex)
        updated['records'][ep] = new
        detached.append(ep)
    updated.setdefault('unwritten_recovery_receipts', []).append(str(receipt_path))
    if episodes == task['episodes']:
        updated.setdefault('execution_history', []).append({'last_batch_state': task.get('last_batch_state'),
            'native_reconciliation_required': task.get('native_reconciliation_required'), 'receipt': str(receipt_path)})
        updated.pop('last_batch_state', None)
        updated.pop('recovery_id', None)
        updated['native_reconciliation_required'] = False
    return {'detached_episodes': detached, 'archived_artifacts': archived, **evidence}


def recover_unwritten(task, file, episodes, *, api):
    """Same-version, explicit recovery of failed builds before timeline creation."""
    file = Path(file).resolve()
    original = file.read_bytes()
    if api.read(file) != task:
        raise ValueError('Task changed before unwritten recovery')
    api.check_target_fps(task)
    api.check_rules(task)
    if not episodes or len(set(episodes)) != len(episodes) or any(ep not in task['episodes'] for ep in episodes):
        raise ValueError('Recovery scope must contain distinct requested episodes')
    episodes = [ep for ep in task['episodes'] if ep in episodes]
    if episodes != task['episodes'] and (task.get('native_reconciliation_required') or
            any(row.get('status') in ('executing', 'reconcile_required') for row in task['records'].values())):
        raise ValueError('Scoped recovery cannot clear unknown native state elsewhere in this task')
    inventory = api.relevant_inventory(task)
    input_identity = api.input_identity(inventory)
    for ep in episodes:
        api.check_inputs(task, ep, inventory)
    from resolve_edit import load_project_registry, script_binding
    registry = load_project_registry(task['paths']['project_registry'])
    binding = script_binding(registry, task['script_title'])
    _, _, resources = _resource_bindings(api, task, api.PLUGIN)
    evidence = _unwritten_bindings(api, task, episodes, binding, resources)
    proof = _verified_unwritten_audit(api, task, file, episodes, binding)
    base = file.parent / 'recoveries' / uuid.uuid4().hex
    receipt_path = base / 'receipt.json'
    _exclusive(base / 'task.before.json', original)
    updated = copy.deepcopy(task)
    recovery = _archive_unwritten(api, task, updated, episodes, base, receipt_path, proof, evidence)
    updated['updated_at'] = api.now()
    receipt = {'schema_version': 1, 'kind': 'verified_unwritten_recovery', 'status': 'prepared',
               'task_id': task['task_id'], 'episodes': episodes, 'original_task_backup': str(base / 'task.before.json'),
               'old_task_sha256': hashlib.sha256(original).hexdigest(), 'old_task_digest': api.digest(task),
               'new_task_digest': api.digest(updated), 'native_inspection': proof, 'recovery': recovery,
               'no_native_edit_performed': True, 'created_at': api.now()}
    if (file.read_bytes() != original or load_project_registry(task['paths']['project_registry']) != registry or
            api.input_identity(api.relevant_inventory(task)) != input_identity or
            _unwritten_bindings(api, task, episodes, binding, resources) != evidence):
        raise ValueError('Recovery inputs or native evidence changed during validation')
    api.check_rules(task)
    _exclusive(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2).encode('utf-8'))
    api.atomic_json(file, updated)
    receipt.update(status='applied', new_task_sha256=api.sha(file))
    api.atomic_json(receipt_path, receipt)
    task.clear()
    task.update(updated)
    return {'status': 'recovered_unwritten', 'recovery_receipt': str(receipt_path), **api.summary(task)}


def migrate_task(task, file, previous_plugin, mode, *, api, allow_verified_unwritten=False):
    """Never rewrite accepted plans, bypass native inspection, or edit Resolve."""
    file, previous = Path(file).resolve(), Path(previous_plugin).resolve()
    original = file.read_bytes()
    if api.read(file) != task:
        raise ValueError('Task changed before migration')
    if mode not in ('evidence_assisted', 'strict'):
        raise ValueError('Unsupported task audio_review_mode')
    if (not (previous / 'plugin.json').is_file() or not (previous / 'scripts').is_dir() or
            api.runtime_identity(previous) != task.get('runtime_identity')):
        raise ValueError('Previous plugin does not match the original task runtime_identity')
    old_rules = _rule_files(api, task)
    if not allow_verified_unwritten and (task.get('native_reconciliation_required') or 'last_batch_state' in task or task.get('recovery_receipts')):
        raise ValueError('Migration refuses native execution/recovery history')
    for ep, row in task['records'].items():
        if not allow_verified_unwritten and not _untouched(row):
            raise ValueError('Migration only supports episodes without accepted plans or native state: ' + ep)
    # Orphaned plan/checkpoint files are also execution evidence, even if a
    # manually edited record no longer points at them.
    root = file.parent
    if not allow_verified_unwritten and (any((root / 'native').glob('*checkpoint*.json')) or any((root / 'native').glob('*.state.json')) or
            any((root / 'episodes').glob('*/plans/*/plan.json'))):
        raise ValueError('Migration found plan/checkpoint files outside the task records')
    if task.get('config', {}).get('fps') != api.TARGET_FPS or task.get('target_fps', api.TARGET_FPS) != api.TARGET_FPS:
        raise ValueError('Migration cannot retime an existing task configuration')
    if not Path(task['script_path']).is_file() or not Path(task['media_root']).is_dir():
        raise ValueError('Migration requires the original readable source inputs')
    inventory = api.relevant_inventory(task)
    source_identity = api.input_identity(inventory)
    for ep, row in task['records'].items():
        if row.get('input_digest'):
            api.check_inputs(task, ep, inventory)
        elif row.get('status') != 'needs_preparation':
            raise ValueError('Prepared episode has no verifiable source identity: ' + ep)
    new_resources, replacements, resource_evidence = _resource_bindings(api, task, previous)
    from resolve_edit import load_project_registry, script_binding
    registry_before = load_project_registry(task['paths']['project_registry'])
    binding = script_binding(registry_before, task['script_title'])
    native_receipt = None
    unwritten_evidence = None
    if allow_verified_unwritten:
        unwritten_evidence = _unwritten_bindings(api, task, task['episodes'], binding, resource_evidence)
        native_receipt = _verified_unwritten_audit(api, task, file, task['episodes'], binding)
    elif binding is not None:
        report, audit_path = api.native_audit(task, file)
        if (report.get('status') != 'verified' or report.get('target_project_inspected') is not True or
                report.get('no_edit_mutation_performed') is not True or report.get('can_clear_reconciliation') is not True or
                report.get('task_id') != task['task_id'] or report.get('task_digest') != api.digest(task) or
                not isinstance(binding, dict) or not binding.get('project_uid') or
                report.get('project_uid') != binding['project_uid'] or
                report.get('target_project_name') != binding.get('project') or
                set(report.get('episodes', {})) != set(task['episodes']) or
                any(row.get('status') != 'not_written' for row in report['episodes'].values())):
            raise ValueError('Migration requires a fresh inspected matching project UID with every requested timeline absent')
        native_receipt = {'path': str(audit_path), 'sha256': api.sha(audit_path),
                          'project_uid': report['project_uid'], 'requested_episodes': list(task['episodes'])}
    migration_id = uuid.uuid4().hex
    base = root / 'migrations' / migration_id
    new_rules = root / 'rules' / 'revisions' / migration_id
    new_runtime = api.runtime_identity()
    new_snapshot = {}
    _exclusive(base / 'task.before.json', original)
    for relative in task['rule_snapshot']:
        _exclusive(base / 'rules.before' / relative, (old_rules / relative).read_bytes())
    for source in (api.PLUGIN / 'skills').rglob('*.md'):
        relative = source.relative_to(api.PLUGIN)
        destination = new_rules / relative
        _exclusive(destination, source.read_bytes())
        new_snapshot[relative.as_posix()] = api.sha(destination)
    updated = copy.deepcopy(task)
    updated.update(audio_review_mode=mode, target_fps=api.TARGET_FPS,
                   plugin_version=api.read(api.PLUGIN / 'plugin.json')['version'], runtime_identity=new_runtime,
                   rule_snapshot_root=str(new_rules), rule_snapshot=new_snapshot,
                   rules_digest=api.digest(new_snapshot), packaged_resources=new_resources, updated_at=api.now())
    updated['resource_files'] = {replacements.get(path, path): value
                                 for path, value in task['resource_files'].items()}
    if task['config'].get('tail_template') == task['packaged_resources']['tail_template']:
        updated['config']['tail_template'] = new_resources['tail_template']
    receipt_path = base / 'receipt.json'
    updated.setdefault('migration_receipts', []).append(str(receipt_path))
    recovery = (_archive_unwritten(api, task, updated, task['episodes'], base, receipt_path, native_receipt, unwritten_evidence)
                if allow_verified_unwritten else None)
    receipt = {'schema_version': 1, 'migration_id': migration_id, 'status': 'prepared',
               'task_id': task['task_id'], 'previous_plugin': str(previous), 'new_plugin': str(api.PLUGIN),
               'old_task_sha256': hashlib.sha256(original).hexdigest(), 'old_task_digest': api.digest(task),
               'new_task_digest': api.digest(updated), 'old_runtime_digest': api.digest(task['runtime_identity']),
               'new_runtime_digest': api.digest(new_runtime), 'old_rules_digest': task['rules_digest'],
               'new_rules_digest': updated['rules_digest'], 'old_audio_review_mode': api.audio_review_mode(task),
               'new_audio_review_mode': mode, 'original_task_backup': str(base / 'task.before.json'),
               'original_rules_backup': str(base / 'rules.before'), 'new_rules_root': str(new_rules),
               'source_identity_digest': api.digest(source_identity), 'native_inspection': native_receipt,
               'original_packaged_resources': copy.deepcopy(task['packaged_resources']),
               'original_resource_files': copy.deepcopy(task['resource_files']),
               'original_tail_template': task['config'].get('tail_template'),
               'resource_verification': resource_evidence,
               'verified_unwritten_recovery': recovery,
               'created_at': api.now(), 'no_native_edit_performed': True}
    # Revalidate immediately before the single atomic task replacement.
    if (file.read_bytes() != original or api.runtime_identity() != new_runtime or
            api.runtime_identity(previous) != task['runtime_identity'] or
            api.input_identity(api.relevant_inventory(task)) != source_identity or
            load_project_registry(task['paths']['project_registry']) != registry_before):
        raise ValueError('Migration inputs/runtime changed during validation; original task retained')
    _rule_files(api, task)
    if allow_verified_unwritten and _unwritten_bindings(api, task, task['episodes'], binding, resource_evidence) != unwritten_evidence:
        raise ValueError('Unwritten recovery evidence changed during validation')
    if _resource_bindings(api, task, previous) != (new_resources, replacements, resource_evidence):
        raise ValueError('Migration resource evidence changed during validation; original task retained')
    api.check_rules(updated)
    _exclusive(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2).encode('utf-8'))
    api.atomic_json(file, updated)
    receipt.update(status='applied', new_task_sha256=api.sha(file))
    api.atomic_json(receipt_path, receipt)
    task.clear()
    task.update(updated)
    return {'status': 'migrated', 'migration_receipt': str(receipt_path), **api.summary(task)}
