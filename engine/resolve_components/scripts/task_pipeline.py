"""Persistent local edit workflow. No network/model calls and no invented edit decisions.

The Codex skill supplies observations and a unit-labelled plan. This entrypoint
owns input preparation, immutable revisions, readiness, execution and recovery.
Every command works from task.json without any previous conversation.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from media_evidence import atomic_json

PLUGIN = Path(__file__).resolve().parents[1]
NATIVE_LOCK = Path(tempfile.gettempdir()) / 'xiaozhi-auto-edit-resolve.lock'
CONFIG_KEYS = ('python', 'resolve_python', 'ffmpeg', 'music_library', 'sfx_library',
               'tail_template', 'width', 'height', 'fps')
TARGET_FPS = 25
EXECUTED = {'executing', 'built', 'pending_review', 'incomplete', 'reconcile_required',
            'manual_modified', 'episode_conflict'}


class PlanIdentityError(ValueError):
    """Identity/state conflicts are hard refusals, never ordinary draft repairs."""


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    from source_hash_cache import sha256
    return sha256(Path(path))


def task_file(path):
    path = Path(path).resolve()
    return path if path.name == 'task.json' else path / 'task.json'


def load(path):
    file = task_file(path)
    task = read(file)
    if task.get('schema_version') != 1 or task.get('workflow') != 'task-v1':
        raise ValueError('Unsupported task record; do not guess or rebuild an existing project')
    if task.get('root') != str(file.parent):
        raise ValueError('Task directory moved: rebind explicit paths before editing')
    return task, file


def require_target_fps(value, label):
    if type(value) not in (int, float) or value != TARGET_FPS:
        raise ValueError(label + ' must be 25 fps; retain independently measured source fps unchanged')


def check_target_fps(task):
    # Older task records remain readable/reconcilable. Never silently convert
    # an accepted plan or a timeline that may already have native edits.
    if 'target_fps' not in task:
        raise ValueError('Task has no target_fps contract; explicit task migration required before accept/run. '
                         'Preserve existing plans and native timelines; inspect/reconcile them first')
    require_target_fps(task['target_fps'], 'Task target_fps')
    require_target_fps(task.get('config', {}).get('fps'), 'Task config fps')


def frame_rate_policy(task):
    return {'required_target_fps': TARGET_FPS, 'source_fps': 'retain_measured_source_rate',
            'status': 'bound' if task.get('target_fps') == TARGET_FPS and task.get('config', {}).get('fps') == TARGET_FPS
                      else 'migration_required',
            'legacy_task_policy': 'read_and_reconcile_only_until_explicit_migration; never_retime_existing_native_edits'}


def workflow_next(task, status, save_evidence=None, batch_verification=None):
    from task_verification import verification_required
    if frame_rate_policy(task)['status'] != 'bound':
        return 'Read/reconcile this task; explicit target_fps migration required before accept/run'
    if batch_verification is None:
        batch_verification = verification_required(task)
    if batch_verification:
        return 'reconcile: finish the full requested-project audit before claiming completion'
    if status in ('built', 'pending_review') and save_evidence is not None and not save_evidence.get('saved'):
        return 'reconcile: saved native identity/save receipts are incomplete; do not claim this episode complete'
    if status in ('built', 'pending_review') and save_evidence is not None and not save_evidence.get('review_saved', save_evidence.get('markers_saved')):
        if save_evidence.get('quality_delivery') == 'report_only':
            return 'report_repair_required: inspect the bound saved report; never rerun native edits merely to add quality markers'
        return ('run: fresh native audit, then one bounded marker repair using the original batch context'
                if save_evidence.get('automatic_marker_repair_available') else
                'Read the marker repair failure; the bounded automatic attempt is exhausted and handoff remains incomplete')
    return next_action(status, task['native_reconciliation_required'])


@contextmanager
def lock(path):
    """OS releases the advisory lock on process exit, including an interruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+b')
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write(b'0')
        handle.flush()
    handle.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, BlockingIOError):
        handle.close()
        raise ValueError('Another process owns this task/native writer; no second writer started')
    try:
        yield
    finally:
        handle.seek(0)
        if os.name == 'nt':
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def save(task, file, event=None, elapsed=None):
    task['updated_at'] = now()
    atomic_json(file, task)
    if event:
        with (file.parent / 'events.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps({'at': now(), 'event': event, 'seconds': elapsed}, ensure_ascii=False) + '\n')


def parse_episodes(value):
    result = []
    for part in value.replace('，', ',').split(','):
        span = part.strip().split('-')
        if len(span) not in (1, 2):
            raise ValueError('Episodes must be numbers or ranges, e.g. 1-3,5')
        first, last = int(span[0]), int(span[-1])
        if first < 1 or last < first or last - first > 10000:
            raise ValueError('Invalid episode range')
        result.extend(str(n) for n in range(first, last + 1))
    return list(dict.fromkeys(result))


def runtime_identity(root=None):
    """Content identity excludes install location and local library settings."""
    root = Path(root).resolve() if root is not None else PLUGIN
    rows = {}
    for folder, pattern in (('scripts', '*.py'), ('skills', '*.md')):
        for path in sorted((root / folder).rglob(pattern)):
            rows[path.relative_to(root).as_posix()] = sha(path)
    for name in ('hard_rules.json', 'sound_story_policy.json'):
        path = root / 'assets' / name
        if path.is_file():
            rows['assets/' + name] = sha(path)
    return rows


def rules_root(task):
    root = Path(task['root']).resolve()
    selected = Path(task.get('rule_snapshot_root') or root / 'rules').resolve()
    if not selected.is_relative_to(root / 'rules'):
        raise ValueError('Task rule snapshot must remain within the task rules directory')
    return selected


def audio_review_mode(task):
    mode = task.get('audio_review_mode', 'strict')
    if mode not in ('evidence_assisted', 'strict'):
        raise ValueError('Unsupported task audio_review_mode')
    return mode


def check_rules(task):
    if runtime_identity() != task['runtime_identity']:
        raise ValueError('Plugin code/rules changed since task creation; explicit task migration required')
    for relative, expected in task['rule_snapshot'].items():
        path = rules_root(task) / relative
        if not path.is_file() or sha(path) != expected:
            raise ValueError('Task rule snapshot missing or changed: ' + relative)
    for path, expected in task.get('resource_files', {}).items():
        if not Path(path).is_file() or sha(path) != expected:
            raise ValueError('Bound plugin resource missing or changed: ' + path)


def native_snapshot_scope(task):
    value = task.get('native_snapshot_scope', 'full_project')
    if value not in ('current_timeline', 'full_project'):
        raise ValueError('Unsupported native_snapshot_scope')
    return value


def production_model(task):
    return task.get('production_model', {'model': 'gpt-6.1-sol', 'reasoning_effort': 'high',
                                       'enforcement': 'host_configuration_required', 'session_model_verified': False})


def init_task(root, script, media, episodes, title, config=None, requirements='', profile='domestic',
              project_registry=None, music_ledger=None, sfx_ledger=None, audio_review_mode='evidence_assisted',
              quality_delivery='report_only', native_snapshot_scope='current_timeline'):
    root, script, media = Path(root).resolve(), Path(script).resolve(), Path(media).resolve()
    if not script.is_file() or not media.is_dir():
        raise ValueError('A readable screenplay and media directory are required')
    if not str(title).strip():
        raise ValueError('Use the actual script title; never invent an alternate project name')
    if audio_review_mode not in ('evidence_assisted', 'strict'):
        raise ValueError('Unsupported task audio_review_mode')
    from review_policy import quality_delivery as selected_quality_delivery
    selected_quality_delivery({'quality_delivery': quality_delivery})
    if native_snapshot_scope not in ('current_timeline', 'full_project'):
        raise ValueError('Unsupported native_snapshot_scope')
    if root.exists() and any(root.iterdir()):
        raise ValueError('Task directory already has data; use resume/context, not init')
    defaults = read(PLUGIN / 'assets' / 'defaults.json')
    from bundled_resources import resolve_defaults
    resources = resolve_defaults(profile, root=PLUGIN)
    settings = {key: defaults.get(key) for key in CONFIG_KEYS}
    # Packaged defaults are resolved against this plugin, never cwd or a former
    # machine's drive. An explicit project tail override remains authoritative.
    settings['tail_template'] = resources['tail_template']
    portable_ffmpeg = PLUGIN.parents[1] / 'runtime' / 'ffmpeg.exe'
    if portable_ffmpeg.is_file():
        settings['ffmpeg'] = str(portable_ffmpeg)
    if config:
        supplied = read(config)
        settings.update({key: supplied[key] for key in CONFIG_KEYS if key in supplied})
    require_target_fps(settings.get('fps'), 'New task config fps')
    settings['fps'] = TARGET_FPS
    settings['python'] = settings.get('python') or sys.executable
    from resolve_edit import default_project_registry
    from music_reuse import default_music_ledger
    from emotion_sfx import default_sfx_ledger
    paths = {'project_registry': str(Path(project_registry or default_project_registry()).resolve()),
             'music_ledger': str(Path(music_ledger or default_music_ledger()).resolve()),
             'sfx_ledger': str(Path(sfx_ledger or default_sfx_ledger()).resolve())}
    root.mkdir(parents=True, exist_ok=True)
    rule_snapshot = {}
    for path in (PLUGIN / 'skills').rglob('*.md'):
        relative = path.relative_to(PLUGIN)
        dest = root / 'rules' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        rule_snapshot[relative.as_posix()] = sha(dest)
    # Local settings and user requirements are explicit data; never copy API credentials.
    task = {'schema_version': 1, 'workflow': 'task-v1', 'task_id': uuid.uuid4().hex,
            'root': str(root), 'script_title': title.strip(), 'script_path': str(script),
            'media_root': str(media), 'episodes': episodes, 'subtitle_profile': profile,
            'target_fps': TARGET_FPS, 'audio_review_mode': audio_review_mode,
            'quality_delivery': quality_delivery, 'native_snapshot_scope': native_snapshot_scope,
            'production_model': production_model({}),
            'requirements': requirements, 'config': settings, 'paths': paths,
            'packaged_resources': resources,
            'resource_files': {str(PLUGIN / name): value for name, value in resources['files'].items()},
            'plugin_version': read(PLUGIN / 'plugin.json')['version'],
            'runtime_identity': runtime_identity(), 'rule_snapshot': rule_snapshot,
            'rules_digest': digest(rule_snapshot), 'created_at': now(),
            'native_reconciliation_required': False,
            'records': {ep: {'status': 'needs_preparation'} for ep in episodes}}
    save(task, root / 'task.json', 'initialized')
    return summary(task)


def relevant_inventory(task):
    """One scan for all requested episodes; unknown filenames remain visible."""
    from inspect_inputs import inspect_inputs
    return inspect_inputs(Path(task['script_path']), Path(task['media_root']))


def split_inventory(inventory, ep):
    data = json.loads(json.dumps(inventory))
    data['requested_episode'] = int(ep)
    data['script']['episodes'] = [row for row in data['script']['episodes'] if row['episode'] == int(ep)]
    files = [row for row in data['media']['files']
             if row.get('parsed_card') is None or row['parsed_card']['episode'] == int(ep)]
    for row in files:
        row['target_relation'] = 'unknown' if row.get('parsed_card') is None else 'requested_episode'
    data['media']['files'] = files
    data['media']['file_count'] = len(files)
    # This snapshot intentionally omits other episodes. The card gate must
    # compare the same scope while still finding all current/unknown additions.
    data['media']['inventory_scope'] = 'requested_episode_and_unassigned'
    data['media']['candidate_groups'] = [g for g in data['media']['candidate_groups'] if g['episode'] == int(ep)]
    return data


def input_identity(data):
    return {'script': [row['raw_text'] for row in data['script']['episodes']],
            'files': [{'path': row['path'], 'sha256': sha(row['path'])} for row in data['media']['files']]}


def prepare(task, file, extract=True, workers=2):
    started = time.monotonic()
    check_rules(task)
    inventory = relevant_inventory(task)
    ffmpeg = Path(task['config'].get('ffmpeg') or '')
    from media_evidence import tool_identity, process_video
    from script_subtitles import prepare_authority
    parameters = {'frame_interval_seconds': 2.0, 'max_frames': 30, 'max_dimension': 512,
                  'audio_sample_rate': 16000, 'audio_channels': 1, 'audio_window_seconds': 0.1,
                  'silence_threshold_dbfs': -40.0, 'minimum_silence_seconds': 0.2,
                  'timeout_seconds': 120.0}
    tool = tool_identity(ffmpeg) if extract else None
    for ep in task['episodes']:
        old = task['records'][ep]
        data = split_inventory(inventory, ep)
        try:
            identity = input_identity(data)
            key = digest(identity)
            if len(identity['script']) != 1 or not identity['files']:
                raise ValueError('Need exactly one script episode and its actual media; inspect missing/duplicate headings')
            changed = old.get('input_digest') not in (None, key)
            if changed and (old.get('native_attempted') or old.get('status') in EXECUTED or old.get('checkpoint_path') and Path(old['checkpoint_path']).exists()):
                old.update(status='input_changed_after_execution', reason='Preserve existing timeline; review a new revision before writing')
                continue
            base = file.parent / 'episodes' / ep / ('input-' + key[:16])
            base.mkdir(parents=True, exist_ok=True)
            script = base / 'script.txt'
            if not script.exists():
                script.write_bytes(identity['script'][0].encode('utf-8'))
            if script.read_bytes() != identity['script'][0].encode('utf-8'):
                raise ValueError('Episode script snapshot changed')
            data['script']['original_path'] = task['script_path']
            data['script']['path'] = str(script)
            inventory_path = base / 'inventory.json'
            if not inventory_path.exists():
                atomic_json(inventory_path, data)
            authority = base / 'dialogue_authority.json'
            if not authority.exists():
                atomic_json(authority, prepare_authority(script, int(ep), task['subtitle_profile']))
            record = dict(old) if not changed else {'history': old.get('history', []) + [old]}
            record.update(input_digest=key, input_identity=identity, inventory_path=str(inventory_path),
                          script_snapshot=str(script), authority_path=str(authority),
                          inventory_sha256=sha(inventory_path), script_sha256=sha(script))
            if extract:
                output = base / 'evidence'
                def one(row):
                    try:
                        return process_video(Path(row['path']), output, ffmpeg, tool, parameters)
                    except Exception as exc:
                        return {'source': row['path'], 'status': 'failed', 'error': str(exc)}
                with ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as pool:
                    reports = list(pool.map(one, data['media']['files']))
                report_path = base / 'evidence.json'
                atomic_json(report_path, {'schema_version': 1, 'parameters': parameters, 'tool': tool, 'files': reports,
                                         'meaning': 'Extracted evidence only; no viewing, listening or edit approval claimed'})
                record.update(evidence_path=str(report_path), evidence_sha256=sha(report_path),
                              evidence_summary={'total': len(reports), 'cache_hits': sum(bool(r.get('cache_hit')) for r in reports),
                                                'failed': sum(r.get('status') != 'ok' for r in reports)})
            native_state = (old.get('native_attempted') or old.get('status') in EXECUTED or
                            old.get('checkpoint_path') and Path(old['checkpoint_path']).exists())
            evidence_failed = extract and record['evidence_summary']['failed'] > 0
            retrying_evidence = old.get('preparation_error') == 'evidence_extraction_failed'
            if evidence_failed and not native_state:
                record.update(status='needs_evidence', preparation_error='evidence_extraction_failed',
                              reason=f"Evidence extraction failed for {record['evidence_summary']['failed']} source(s); "
                                     f"read {record['evidence_path']} for affected paths, repair the source/tool "
                                     "and run prepare again before accepting or executing the plan.")
            elif not native_state and (not old.get('plan_path') or changed or retrying_evidence):
                record['status'] = 'needs_decisions' if extract else 'needs_evidence'
                if extract and retrying_evidence:
                    record.pop('preparation_error', None)
                    record.pop('reason', None)
            task['records'][ep] = record
        except Exception as exc:
            old.update(status='preparation_incomplete', reason=str(exc))
        save(task, file)
    save(task, file, 'prepare', round(time.monotonic() - started, 3))
    return summary(task)


def check_inputs(task, ep, inventory=None):
    record = task['records'][ep]
    data = split_inventory(inventory or relevant_inventory(task), ep)
    if digest(input_identity(data)) != record.get('input_digest'):
        raise ValueError('Source/script inventory changed; prepare affected episode again before writing')
    for key in ('inventory', 'script'):
        path = record['inventory_path' if key == 'inventory' else 'script_snapshot']
        if sha(path) != record[key + '_sha256']:
            raise ValueError('Prepared ' + key + ' was modified; do not use stale decisions')


def next_episode(task):
    # Untried work comes before repeated planning/evidence failures. A conflict
    # remains visible but cannot monopolize every default continuation.
    priority = {'ready': 0, 'needs_decisions': 1, 'needs_preparation': 2,
                'needs_evidence': 3, 'planning_incomplete': 4, 'preparation_incomplete': 5,
                'reconcile_required': 6, 'manual_modified': 7, 'episode_conflict': 7,
                'incomplete': 7, 'built': 9, 'pending_review': 9}
    return min(task['episodes'], key=lambda ep: (priority.get(task['records'][ep]['status'], 8),
                                               task['records'][ep].get('planning_attempts', 0),
                                               task['episodes'].index(ep)))


def context(task, episode=None, detail='compact'):
    from task_response import detail_level, record_summary
    detail_level(detail)
    complete = completion_fields(task, detail='full')
    if episode is None and complete['completion_summary']['handoff_complete']:
        return {'status': 'saved_edits_complete', 'next_action': 'complete: all requested editable timelines are saved; report remaining quality findings once',
                **summary(task, detail=detail)}
    ep = episode or next_episode(task)
    if ep not in task['records']:
        raise ValueError('Episode is outside this task')
    record = task['records'][ep]
    completion = complete if detail == 'full' else response_completion(complete['completion_summary'], ep)
    evidence = complete['completion_summary']['save_evidence'][ep]
    from review_policy import quality_delivery
    return {'task_id': task['task_id'], 'task_path': str(Path(task['root']) / 'task.json'),
            'target_fps': task.get('target_fps'), 'frame_rate_policy': frame_rate_policy(task),
            'audio_review_mode': audio_review_mode(task),
            'quality_delivery': quality_delivery(task), 'native_snapshot_scope': native_snapshot_scope(task),
            'production_model': production_model(task), 'detail': detail,
            'script_title': task['script_title'], 'requirements': task['requirements'],
            'rules': str(rules_root(task) / 'skills' / 'drama-auto-edit' / 'SKILL.md'),
            'planning_contract': str(PLUGIN / 'skills' / 'drama-auto-edit' / 'references' / 'planning-contract.md'),
            'episode': ep, 'record': record if detail == 'full' else record_summary(record),
            'config': task['config'], 'shared_state': task['paths'],
            'packaged_resources': task.get('packaged_resources'),
            'next_action': workflow_next(task, record['status'], evidence),
            **completion,
            'constraints': ['Use real frame/audio evidence; extraction is not observation.',
                            'Project/timeline/output target is 25 fps; keep each source fps as measured.',
                            'Read current episode plus necessary adjacent scene continuity only.',
                            'Do not author a task-specific generator or fabricate timecodes.',
                            'Submit seconds plan + separately captured time facts through accept-plan.',
                            'Never modify a previously written timeline without reconciling actual state.']}


def next_action(status, barrier=False):
    if barrier:
        return 'reconcile: inspect actual native state before any more writes'
    if status in ('needs_preparation', 'needs_evidence', 'preparation_incomplete'):
        return 'prepare: build or reuse real local evidence'
    if status in ('needs_decisions', 'planning_incomplete'):
        return 'Read episode evidence, observe selected source windows, then accept-plan with real decisions and time facts'
    if status == 'ready':
        return 'run: fixed native executor, no new model planning'
    if status in ('built', 'pending_review'):
        return 'Saved editable timeline; native audit before reuse. Creative approval remains separate.'
    if status == 'incomplete':
        return 'recover-unwritten: verify the scoped project UID and timeline absence before accepting a revised plan; preserve any existing timeline'
    return 'Read this episode issue; preserve native content and continue other ready episodes'


def response_completion(completion, episode=None):
    from task_response import completion_fields as compact_fields
    return compact_fields(completion, episode)


def completion_fields(task, detail='full', episode=None):
    from task_completion import completion_summary
    completion = completion_summary(task)
    if detail == 'compact':
        return response_completion(completion, episode)
    return {'completion_summary': completion, 'continue_work': completion['continue_work'],
            'remaining_actions': completion['remaining_actions']}


def summary(task, detail='compact'):
    from task_response import detail_level
    from review_policy import quality_delivery
    from task_verification import verification_required
    detail_level(detail)
    completion = completion_fields(task, detail='full')
    batch_required = verification_required(task)
    return {'task': str(Path(task['root']) / 'task.json'), 'task_id': task['task_id'],
            'target_fps': task.get('target_fps'), 'frame_rate_policy': frame_rate_policy(task),
            'audio_review_mode': audio_review_mode(task),
            'quality_delivery': quality_delivery(task), 'native_snapshot_scope': native_snapshot_scope(task),
            'production_model': production_model(task),
            'native_reconciliation_required': task['native_reconciliation_required'],
            'batch_verification_required': batch_required,
            'episodes': {ep: {'status': row['status'], 'next': workflow_next(task, row['status'],
                                completion['completion_summary']['save_evidence'].get(ep), batch_required),
                              **({'reason': row['reason']} if row.get('reason') else {})}
                         for ep, row in task['records'].items()},
            **(completion if detail == 'full' else response_completion(completion['completion_summary'])),
            'creative_quality': 'not_assessed', 'exported': False}


def bind_plan(task, ep, source):
    check_target_fps(task)
    source = json.loads(json.dumps(source))
    record = task['records'][ep]
    from review_policy import quality_delivery
    for key, value in (('quality_delivery', quality_delivery(task)),
                       ('native_snapshot_scope', native_snapshot_scope(task))):
        if key in source and source[key] != value:
            raise PlanIdentityError('Plan policy differs from task: ' + key)
        # Old task/plan identities retain their original absent-field semantics.
        if key in task or key in source:
            source[key] = value
    for key, value in {'script_title': task['script_title'], 'project': task['script_title'],
                       'episode': ep, 'timeline': ep, 'bin': ep}.items():
        if key in source and str(source[key]) != value:
            raise PlanIdentityError('Plan identity differs from task: ' + key)
        source[key] = value
    require_target_fps(source.get('fps', TARGET_FPS), 'Draft timeline fps')
    source['fps'] = TARGET_FPS
    source['source_inventory_path'] = record['inventory_path']
    source['script_path'] = record['script_snapshot']
    source['subtitle_authority'] = 'script'
    if source.get('subtitle_profile', task['subtitle_profile']) != task['subtitle_profile']:
        raise PlanIdentityError('Subtitle profile differs from this task')
    source['subtitle_profile'] = task['subtitle_profile']
    resources = task.get('packaged_resources')
    if resources:
        source.setdefault('timeline_template', resources['timeline_template'])
        # Keep scene-specific tail/freeze indices and timing in the reviewed
        # plan. Only supply the already selected default style dependencies.
        if 'style_contract' in source and sha(source['timeline_template']) == resources['template_sha256']:
            contract = source['style_contract']
            contract.setdefault('subtitle_profile', task['subtitle_profile'])
            contract.setdefault('template_sha256', resources['template_sha256'])
            contract.setdefault('font_path', resources['font_path'])
            contract.setdefault('font_sha256', resources['font_sha256'])
    authority_path = source.get('script_dialogue_path') or record['authority_path']
    authority = read(authority_path)
    if (Path(authority.get('script', {}).get('path','')).resolve() != Path(record['script_snapshot']) or
            authority.get('script', {}).get('sha256') != sha(record['script_snapshot']) or
            str(authority.get('episode')) != ep):
        raise PlanIdentityError('Dialogue authority belongs to a different episode/script snapshot')
    source['script_dialogue_path'] = str(Path(authority_path).resolve())
    source['music_usage_ledger'] = task['paths']['music_ledger']
    source['emotion_sfx_usage_ledger'] = task['paths']['sfx_ledger']
    source['planning_contract'] = dict(source.get('planning_contract') or {}, schema_version=1,
                                       workflow='task-v1', task_id=task['task_id'], rules_digest=task['rules_digest'],
                                       audio_review_mode=audio_review_mode(task))
    source['execution_policy'] = {'save_interval_segments': 8}
    return source


def check_plan_policies(task, plan):
    from review_policy import quality_delivery
    if quality_delivery(plan) != quality_delivery(task):
        raise PlanIdentityError('Accepted quality_delivery differs from this task')
    if native_snapshot_scope(plan) != native_snapshot_scope(task):
        raise PlanIdentityError('Accepted native_snapshot_scope differs from this task')


def accept_plan(task, file, ep, draft, facts):
    started = time.monotonic()
    check_target_fps(task)
    audio_review_mode(task)
    check_rules(task)
    if ep not in task['records']:
        raise ValueError('Episode is outside this task')
    row = task['records'][ep]
    if row.get('native_attempted') or row['status'] in EXECUTED or row.get('checkpoint_path') and Path(row['checkpoint_path']).exists():
        raise ValueError('Episode already has native execution evidence; preserve it and reconcile before revising. '
                         'A proved pre-timeline failure can use recover-unwritten --episode ' + ep)
    check_inputs(task, ep)
    # Snapshot submitted bytes before validation so an invalid revision remains
    # reviewable even if the caller later overwrites its draft/facts files.
    submitted, attempt = {}, row.get('planning_attempts', 0) + 1
    try:
        for name, path in (('draft', draft), ('facts', facts)):
            submitted[name] = Path(path).read_bytes()
        return _accept_plan_revision(task, file, ep, draft, facts, started)
    except PlanIdentityError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        base = file.parent / 'episodes' / ep / 'planning-attempts' / (str(attempt) + '-' + uuid.uuid4().hex[:12])
        base.mkdir(parents=True, exist_ok=False)
        sources = {}
        for name, path in (('draft', draft), ('facts', facts)):
            sources[name] = {'submitted_path': str(Path(path).resolve())}
            if name in submitted:
                preserved = base / (name + '.json')
                with preserved.open('xb') as stream:
                    stream.write(submitted[name])
                sources[name].update(snapshot=str(preserved), sha256=sha(preserved))
        receipt_path = base / 'error.json'
        atomic_json(receipt_path, {'episode': ep, 'attempt': attempt, 'status': 'planning_incomplete',
                                  'error': str(error), 'error_type': type(error).__name__,
                                  'submitted': sources, 'created_at': now(), 'no_native_edit_attempted': True})
        row.update(status='planning_incomplete', planning_attempts=attempt, reason=str(error),
                   planning_error_path=str(receipt_path))
        save(task, file, 'planning_incomplete:' + ep, round(time.monotonic() - started, 3))
        return {'episode': ep, 'status': 'planning_incomplete', 'error': str(error),
                'report': str(receipt_path), **completion_fields(task, detail='compact', episode=ep)}


def _accept_plan_revision(task, file, ep, draft, facts, started):
    row = task['records'][ep]
    source = bind_plan(task, ep, read(draft))
    fact_data = read(facts)
    require_target_fps(fact_data.get('timeline', {}).get('fps'), 'Captured timeline fps')
    revision = digest({'draft': source, 'facts': fact_data})
    base = file.parent / 'episodes' / ep / 'plans' / revision[:16]
    base.mkdir(parents=True, exist_ok=True)
    draft_path, facts_path, plan_path = base / 'draft.json', base / 'facts.json', base / 'plan.json'
    if not plan_path.exists():
        atomic_json(draft_path, source)
        atomic_json(facts_path, fact_data)
        from plan_timing import write_compiled_plan
        plan = write_compiled_plan(draft_path, facts_path, plan_path)
    else:
        if read(draft_path) != source or read(facts_path) != fact_data:
            raise PlanIdentityError('Immutable plan revision has changed')
        plan = read(plan_path)
    require_target_fps(plan.get('fps'), 'Compiled timeline fps')
    if plan.get('subtitles'):
        from resolve_edit import prepare_bundled_plan_fonts
        prepare_bundled_plan_fonts(plan)
    from preflight import inspect_plan, compact
    report = inspect_plan(plan, project_registry=task['paths']['project_registry'])
    report_path = base / 'preflight.json'
    atomic_json(report_path, report)
    # Compute fallible dependency bindings before publishing an accepted row.
    dependencies = {str(path): sha(path) for path in dependency_paths(plan) if path.is_file()}
    checkpoint_root = file.parent / 'native'
    if row.get('native_revision_id'):
        checkpoint_root = checkpoint_root / 'revisions' / row['native_revision_id']
    row.update(status='planning_incomplete' if report['status'] == 'invalid' else 'ready',
               planning_attempts=row.get('planning_attempts', 0) + 1,
               plan_path=str(plan_path), plan_sha256=digest(plan),
               preflight_path=str(report_path), preflight_summary=compact(report),
               checkpoint_path=str(checkpoint_root / (ep + '_checkpoint.json')),
               draft_path=str(draft_path), facts_path=str(facts_path))
    # The gate checks referenced evidence; bind every dependency for later runs.
    row['dependencies'] = dependencies
    row.pop('reason', None)
    row.pop('planning_error_path', None)
    save(task, file, 'accept_plan:' + ep, round(time.monotonic() - started, 3))
    return {'episode': ep, 'status': row['status'], 'preflight': compact(report), 'report': str(report_path),
            **completion_fields(task, detail='compact', episode=ep)}


def dependency_paths(plan):
    """Bind actual input/receipt files recursively, including raw transcript refs."""
    found, visited = set(), set()
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, str) and (key.endswith('_path') or key in ('path', 'source', 'file')):
                    path = Path(item)
                    if path.is_absolute() and path.is_file():
                        found.add(path)
                        if path.suffix.lower() == '.json' and path not in visited and path.stat().st_size < 32_000_000:
                            visited.add(path)
                            try:
                                walk(read(path))
                            except (OSError, ValueError):
                                pass
                else:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(plan)
    # Usage ledgers are live shared state, not frozen plan dependencies.
    return found - {Path(plan[key]) for key in ('music_usage_ledger', 'emotion_sfx_usage_ledger') if key in plan}


def native_audit(task, file, verify_unwritten=False, episodes=None):
    from run_resolve import run_process
    native = task['config'].get('resolve_python')
    if not native or not Path(native).is_file():
        raise ValueError('ResolvePython path unavailable; no native edit attempted')
    base = file.parent / 'native' / ('audit-' + uuid.uuid4().hex[:12])
    output, log = base.with_suffix('.json'), base.with_suffix('.run.json')
    arguments = [native, str(PLUGIN / 'scripts' / 'task_native.py'), '--task', str(file), '--output', str(output)]
    if verify_unwritten:
        arguments.append('--verify-unwritten')
        for ep in episodes or []:
            arguments.extend(['--episode', ep])
    with lock(NATIVE_LOCK):
        result = run_process(arguments, log, 120)
    valid_exit = result.get('wrapper_exit_code') == 0 or (result.get('wrapper_exit_code') in (1, 2) and result.get('exit_code') == 2)
    if not valid_exit or not output.is_file():
        raise ValueError('Native audit unavailable; see ' + str(log))
    report = read(output)
    if report.get('task_id') != task['task_id'] or report.get('task_digest') != digest(task):
        raise ValueError('Native audit does not match current task state')
    if report.get('no_edit_mutation_performed') is not True:
        raise ValueError('Invalid native audit receipt')
    return report, output


def promote_verified_checkpoint(task, episode, audit_report, audit_path, repair_path, repair_sha256):
    """Adopt an explicitly pinned repair receipt; caller owns task lock/save.

    This changes task metadata only. It never turns the old failed native run
    into a successful run, discovers repair files, or changes a checkpoint.
    """
    from resolve_edit import script_binding, timeline_content
    from task_completion import saved_episode

    def require(condition, message):
        if not condition:
            raise ValueError('Repair reconciliation refused: ' + message)

    bound = {}

    def document(value):
        path = Path(value)
        require(path.is_absolute(), 'evidence paths must be absolute')
        path = path.resolve()
        data = path.read_bytes()
        hashed = hashlib.sha256(data).hexdigest()
        require(path not in bound or bound[path] == hashed, 'evidence changed during validation')
        bound[path] = hashed
        return json.loads(data.decode('utf-8-sig')), path, hashed

    def same_path(left, right):
        return isinstance(left, str) and Path(left).is_absolute() and Path(left).resolve() == Path(right).resolve()

    require(episode in task['episodes'], 'episode is outside this task')
    require(isinstance(repair_sha256, str) and len(repair_sha256) == 64 and
            all(c in '0123456789abcdef' for c in repair_sha256), 'explicit repair SHA-256 is required')
    repair, repair_path, repair_hash = document(repair_path)
    require(repair_path.is_relative_to(Path(task['root']).resolve() / 'repairs'),
            'repair receipt must be inside this task repairs directory')
    require(repair_hash == repair_sha256, 'explicit repair receipt hash changed')
    audit, audit_path, audit_hash = document(audit_path)
    require(audit == audit_report and audit.get('task_id') == task['task_id'] and
            audit.get('task_digest') == digest(task), 'fresh audit does not bind the current task')
    require(audit.get('status') == 'verified' and audit.get('target_project_inspected') is True and
            audit.get('can_clear_reconciliation') is True and audit.get('no_edit_mutation_performed') is True and
            audit.get('unwritten_verification') is False and
            audit.get('native_process_checks', {}).get('safe') is True and
            audit.get('native_process_checks_after_snapshot', {}).get('safe') is True,
            'fresh live inspection and exited writers are required')
    created = datetime.fromisoformat(str(audit.get('created_at', '')).replace('Z', '+00:00'))
    require(created.tzinfo is not None and -5 <= (datetime.now(timezone.utc) - created).total_seconds() <= 300,
            'audit must have been produced within five minutes')
    row = task['records'][episode]
    old = row.get('native_result', {})
    require(old.get('status') == 'incomplete' and isinstance(old.get('issues'), list) and old['issues'],
            'only a recorded incomplete run with explicitly resolved issues can be promoted')
    plan, plan_path, _ = document(row['plan_path'])
    checkpoint, checkpoint_path, checkpoint_hash = document(row['checkpoint_path'])
    registry, _, _ = document(task['paths']['project_registry'])
    binding = script_binding(registry, task['script_title'])
    observed = audit.get('episodes', {}).get(episode, {})
    require(isinstance(binding, dict) and binding.get('project_uid') and
            audit.get('project_uid') == binding['project_uid'] and observed.get('status') == 'unchanged' and
            observed.get('plan_sha256') == row['plan_sha256'] == digest(plan) and
            observed.get('checkpoint_sha256') == checkpoint_hash and
            observed.get('timeline_uid') == checkpoint.get('timeline_uid'),
            'live plan/checkpoint/project/timeline identity differs')
    require(repair.get('status') == 'verified' and repair.get('final_status') == checkpoint.get('status') and
            repair.get('final_checkpoint_sha256') == checkpoint_hash and
            same_path(repair.get('checkpoint'), checkpoint_path) and same_path(repair.get('plan_path'), plan_path) and
            repair.get('other_episodes_unchanged') is True and repair.get('exported') is False and
            repair.get('after_reopen', {}).get('native_content_verified') is True and
            repair.get('after_reopen', {}).get('status') in ('verified', 'pending'),
            'repair lacks matching final save/reopen evidence')
    result = repair.get('result', {})
    require(result.get('status') == checkpoint.get('status') and result.get('issues') == 0 and
            result.get('project') == binding.get('project') and result.get('timeline') == episode and
            same_path(result.get('checkpoint'), checkpoint_path), 'repair result is not bound to this checkpoint')
    before, before_path, before_hash = document(repair['original_checkpoint'])
    require(before_path.is_relative_to(Path(task['root']).resolve() / 'repairs') and
            before_hash == repair.get('old_checkpoint_sha256') and before.get('status') == 'incomplete' and
            before.get('issues') == old['issues'], 'original failed checkpoint proof differs')
    prior_snapshot, prior_snapshot_path, prior_snapshot_hash = document(old['checkpoint_snapshot'])
    require(digest(prior_snapshot) == digest(before), 'original failed checkpoint is not the native run snapshot')
    for key in ('project', 'project_uid', 'timeline', 'timeline_uid', 'plan_sha256'):
        require(before.get(key) == checkpoint.get(key), 'repair changed checkpoint identity: ' + key)
    require(old.get('episode') == episode and old.get('plan_sha256') == row['plan_sha256'] and
            same_path(old.get('plan_path'), plan_path) and same_path(old.get('checkpoint_path'), checkpoint_path),
            'original native result is not bound to this plan')
    batch, batch_path, batch_hash = document(row.get('native_batch_state') or task['last_batch_state'])
    require(batch.get('script_title') == task['script_title'] and
            batch.get('episodes', {}).get(episode) == old and not batch.get('native_reconciliation_required'),
            'original batch result changed or remains unreconciled')
    manifest, _, _ = document(batch['manifest_snapshot'])
    require(digest(manifest) == batch.get('manifest_sha256') and manifest.get('script_title') == task['script_title'],
            'original batch manifest changed')
    entries = manifest.get('context_episodes') or manifest['episodes']
    bindings = batch.get('emotion_sfx_preflight', {}).get('plan_bindings', {})
    require(set(bindings) == {entry['episode'] for entry in entries} and episode in bindings,
            'original batch plan context is incomplete')
    for entry in entries:
        current = task['records'].get(entry['episode'], {})
        context_plan, _, _ = document(entry['plan_path'])
        require(entry['plan_path'] == current.get('plan_path') and
                entry['checkpoint_path'] == current.get('checkpoint_path') and
                digest(context_plan) == bindings[entry['episode']] == current.get('plan_sha256'),
                'original batch plan context changed')
    resolutions = checkpoint.get('resolved_issues', [])
    require(all(any(resolution.get('issue') == issue and
                    same_path(resolution.get('repair_receipt'), repair_path) for resolution in resolutions)
                for issue in old['issues']), 'old issues lack exact explicit repair resolutions')
    for field in ('pending_checks', 'warning_checks'):
        # Marker positions/aggregation may legitimately change; the underlying
        # facts, including findings appended by the whole batch, must survive.
        fact = lambda item: digest({k: v for k, v in item.items() if k != 'marker'})
        current_facts = {fact(item) for item in checkpoint.get(field, [])}
        require(all(fact(item) in current_facts for item in old.get(field, []) + before.get(field, [])),
                'repair dropped original batch/checkpoint ' + field)
    timelines = [item for item in checkpoint.get('snapshot', {}).get('timelines', []) if item.get('name') == episode]
    require(len(timelines) == 1 and observed.get('native_content_sha256') == digest(timeline_content(timelines[0])),
            'live content is not the repaired saved timeline')
    tokens = {marker.get('customData') for marker in timelines[0].get('markers', {}).values()}
    retired = [issue.get('marker', {}).get('token') for issue in old['issues']]
    if old.get('failure_marker'):
        failure = old['failure_marker']
        token = failure.get('token')
        if not token:
            native = failure.get('native', {})
            require(failure.get('status') == 'verified' and native.get('status') == 'verified' and
                    native.get('project') == binding.get('project') and native.get('timeline') == episode and
                    native.get('marker', {}).get('status') == 'verified', 'failure marker ownership is unverified')
            token = native['marker'].get('token')
        retired.append(token)
    require(all(token and token not in tokens for token in retired) and not checkpoint.get('failure_marker') and
            not checkpoint.get('marker_retirement_queue') and not checkpoint.get('marker_summary_retirement_queue') and
            not checkpoint.get('marker_flush', {}).get('retirement_errors'),
            'resolved failure markers have no complete retirement evidence')
    require(all(item.get('marker', {}).get('token') in tokens for field in ('pending_checks', 'warning_checks')
                for item in checkpoint.get(field, [])), 'saved pending markers are absent from the repaired snapshot')
    proof = {'method': 'explicit_repair_and_fresh_native_audit', 'at': now(),
             'repair_receipt': str(repair_path), 'repair_sha256': repair_hash,
             'audit_path': str(audit_path), 'audit_sha256': audit_hash, 'audited_task_sha256': audit['task_digest'],
             'checkpoint_sha256': checkpoint_hash, 'original_checkpoint': str(before_path),
             'original_checkpoint_sha256': before_hash,
             'native_checkpoint_snapshot': str(prior_snapshot_path),
             'native_checkpoint_snapshot_sha256': prior_snapshot_hash,
             'original_checkpoint_content_sha256': digest(before), 'prior_native_result_sha256': digest(old),
             'prior_batch_state': str(batch_path), 'prior_batch_sha256': batch_hash,
             'project_uid': binding['project_uid'], 'timeline_uid': checkpoint['timeline_uid'],
             'native_content_sha256': observed['native_content_sha256']}
    replacement = {'episode': episode, 'plan_path': str(plan_path), 'checkpoint_path': str(checkpoint_path),
                   'plan_sha256': row['plan_sha256'], 'project': checkpoint['project'], 'timeline': episode,
                   'status': 'built' if checkpoint['status'] == 'built' else 'pending_review',
                   'issues': copy.deepcopy(checkpoint.get('issues', [])),
                   'pending_checks': copy.deepcopy(checkpoint.get('pending_checks', [])),
                   'warning_checks': copy.deepcopy(checkpoint.get('warning_checks', [])),
                   'quality_marker_flush': copy.deepcopy(checkpoint.get('marker_flush', {})),
                   'provenance': 'verified_checkpoint_reconciliation', 'reconciliation': proof}
    candidate = copy.deepcopy(task)
    candidate['records'][episode].update(status=replacement['status'], native_result=replacement)
    evidence = saved_episode(candidate, episode, binding)
    require(evidence.get('saved') is True and evidence.get('markers_saved') is True,
            'completed save/marker contract failed: ' + str(evidence.get('reason')))
    require(isinstance(row.get('native_result_history', []), list), 'native result history is malformed')
    require(all(hashlib.sha256(path.read_bytes()).hexdigest() == hashed for path, hashed in bound.items()),
            'bound evidence changed before task update')
    row.setdefault('native_result_history', []).append({'native_result': copy.deepcopy(old),
                                                       'reconciliation': copy.deepcopy(proof)})
    row.update(status=replacement['status'], native_result=replacement)
    return proof


def reconcile(task, file, episode=None, repair_receipt=None, repair_sha256=None):
    from task_verification import verification_required, make_receipt
    requested_repair = any(value is not None for value in (episode, repair_receipt, repair_sha256))
    if requested_repair and not all(value is not None for value in (episode, repair_receipt, repair_sha256)):
        raise ValueError('Repair reconciliation needs --episode, --repair-receipt and --repair-sha256 together')
    batch_required = verification_required(task)
    had_barrier = task['native_reconciliation_required'] or batch_required or any(r['status']=='executing' for r in task['records'].values())
    if batch_required:
        task['batch_verification_required'] = True
        save(task, file, 'batch_verification_recovery_started')
    report, path = native_audit(task, file)
    receipt = None
    if batch_required and report.get('can_clear_reconciliation') is True:
        receipt = make_receipt(task, report, path)
    if requested_repair:
        promote_verified_checkpoint(task, episode, report, path, repair_receipt, repair_sha256)
    task['last_native_audit'] = str(path)
    if receipt is not None:
        task['last_batch_verification'] = receipt
        task['batch_verification_required'] = False
    if report.get('can_clear_reconciliation') is True:
        task['native_reconciliation_required'] = False
        if had_barrier:
            # Retain interrupted batch state as history. A reconciled retry
            # gets a new attempt namespace, never a boolean bypass of old state.
            task['recovery_id'] = uuid.uuid4().hex[:12]
            task.setdefault('recovery_receipts', []).append({'path':str(path), 'sha256':sha(path),
                                                            'prior_batch_state':task.get('last_batch_state')})
    elif not report.get('safe_no_owned_native_state'):
        task['native_reconciliation_required'] = True
    for ep, observed in report.get('episodes', {}).items():
        row = task['records'].get(ep)
        if not row:
            continue
        if observed.get('status') == 'manual_modified':
            row.update(status='manual_modified', reason=observed.get('reason', 'Native content changed; no overwrite'))
        elif observed.get('status') == 'unchanged' and row.get('checkpoint_path'):
            checkpoint = read(row['checkpoint_path'])
            row['status'] = 'built' if checkpoint.get('status') == 'built' else 'pending_review'
        elif observed.get('status') == 'not_written' and row.get('plan_path'):
            row['status'] = 'ready'
    save(task, file, 'reconciled')
    return {'status': report['status'], 'report': str(path), **summary(task)}


def marker_repair_candidates(task):
    completion = completion_fields(task, detail='full')['completion_summary']
    return [ep for ep in completion['pending_marker_episodes']
            if completion['save_evidence'][ep]['automatic_marker_repair_available']]


def marker_repair_context(task, episode):
    """Recover the exact full-batch context; a one-episode recompute loses warnings."""
    row = task['records'][episode]
    state = read(row.get('native_batch_state') or task.get('last_batch_state'))
    if (state.get('native_reconciliation_required') or state.get('script_title') != task['script_title'] or
            state.get('episodes', {}).get(episode) != row.get('native_result')):
        raise ValueError('Marker repair needs the bound original native batch result')
    manifest = read(state['manifest_snapshot'])
    if digest(manifest) != state.get('manifest_sha256') or manifest.get('script_title') != task['script_title']:
        raise ValueError('Marker repair original batch manifest changed')
    context = manifest.get('context_episodes') or manifest['episodes']
    bindings = state.get('emotion_sfx_preflight', {}).get('plan_bindings', {})
    if set(bindings) != {entry['episode'] for entry in context} or episode not in bindings:
        raise ValueError('Marker repair requires the complete original batch plan bindings')
    verified = []
    for entry in context:
        ep = entry['episode']
        current = task['records'].get(ep, {})
        plan = read(entry['plan_path'])
        if (entry['plan_path'] != current.get('plan_path') or entry['checkpoint_path'] != current.get('checkpoint_path') or
                digest(plan) != bindings[ep] or current.get('plan_sha256') != bindings[ep] or
                plan.get('script_title') != task['script_title'] or str(plan.get('timeline')) != ep):
            raise ValueError('Marker repair original batch plan/episode binding changed: ' + ep)
        verified.append({'episode': ep, 'plan_path': entry['plan_path'], 'checkpoint_path': entry['checkpoint_path'],
                         'plan_sha256': bindings[ep]})
    return verified


def verify_finished_batch(task, file):
    """One full-project native readback after current-timeline child checks."""
    from task_verification import make_receipt
    task['batch_verification_required'] = True
    task['native_reconciliation_required'] = True
    save(task, file, 'batch_verification_started')
    report, path = native_audit(task, file)
    receipt = make_receipt(task, report, path) if report.get('can_clear_reconciliation') is True else None
    task['last_native_audit'] = str(path)
    if receipt is not None:
        task['last_batch_verification'] = receipt
        task['batch_verification_required'] = False
    task['native_reconciliation_required'] = report.get('can_clear_reconciliation') is not True
    for ep, observed in report.get('episodes', {}).items():
        if observed.get('status') == 'manual_modified' and ep in task['records']:
            task['records'][ep].update(status='manual_modified', reason=observed.get('reason', 'Native content changed; no overwrite'))
    save(task, file, 'batch_verification_finished')
    return {'status': report['status'], 'report': str(path)}


def run(task, file, detail='compact'):
    from task_verification import verification_required
    started = time.monotonic()
    try:
        check_target_fps(task)
    except ValueError as error:
        # Persist the refusal without changing any accepted plan/native state.
        task['frame_rate_error'] = str(error)
        save(task, file, 'frame_rate_contract_blocked')
        return {'status': 'migration_required', 'reason': str(error), **summary(task)}
    check_rules(task)
    task.pop('frame_rate_error', None)
    fresh_audit = None
    if verification_required(task):
        # The interrupted batch already wrote native state. Audit it first;
        # never replay those edits simply because final verification was lost.
        reconcile(task, file)
        if verification_required(task) or task['native_reconciliation_required']:
            return {'status': 'reconciliation_required', **summary(task, detail=detail)}
        if task.get('last_native_audit'):
            fresh_audit = read(task['last_native_audit'])
    if task['native_reconciliation_required'] or any(row['status'] == 'executing' for row in task['records'].values()):
        return {'status': 'reconciliation_required', **summary(task)}
    if fresh_audit is None and any(row['status'] in EXECUTED for row in task['records'].values()):
        reconcile(task, file)
        if task['native_reconciliation_required']:
            return {'status':'reconciliation_required', **summary(task)}
        if task.get('last_native_audit'):
            fresh_audit = read(task['last_native_audit'])
    repair = {}
    if fresh_audit is not None and not any(row['status'] == 'ready' for row in task['records'].values()):
        completion = completion_fields(task, detail='full')['completion_summary']
        for ep in completion['pending_marker_episodes']:
            evidence = completion['save_evidence'][ep]
            if (evidence['automatic_marker_repair_available'] and fresh_audit.get('target_project_inspected') is True and
                    fresh_audit.get('project_uid') == evidence['project_uid'] and
                    fresh_audit.get('episodes', {}).get(ep, {}).get('status') == 'unchanged'):
                repair[ep] = evidence
    inventory = relevant_inventory(task)
    from preflight import inspect_plan, compact
    entries, repair_context = [], {}
    for ep in task['episodes']:
        row = task['records'][ep]
        repairing = ep in repair
        if row['status'] != 'ready' and not repairing:
            continue
        if repairing:
            # Persist once even when local context/preflight prevents the native
            # retry. Do not loop endlessly over an unrepairable receipt.
            row['marker_repair_attempts'] = row.get('marker_repair_attempts', 0) + 1
        try:
            context_entries = marker_repair_context(task, ep) if repairing else []
            for entry in context_entries:
                if entry['episode'] in repair_context and repair_context[entry['episode']] != entry:
                    raise ValueError('Marker repair batch contexts disagree; preserve existing timelines')
            check_inputs(task, ep, inventory)
            plan = read(row['plan_path'])
            require_target_fps(plan.get('fps'), 'Accepted timeline fps')
            check_plan_policies(task, plan)
            if digest(plan) != row['plan_sha256']:
                raise ValueError('Accepted plan changed; submit a new immutable revision')
            for path, expected in row.get('dependencies', {}).items():
                if not Path(path).is_file() or sha(path) != expected:
                    raise ValueError('Plan evidence/source changed: ' + path)
            report = inspect_plan(plan, project_registry=task['paths']['project_registry'])
            row['preflight_summary'] = compact(report)
            if report['status'] == 'invalid':
                if repairing:
                    row['marker_repair_error'] = 'Existing saved plan no longer passes preflight; no native repair attempted'
                else:
                    row['status'] = 'planning_incomplete'
                continue
            entry = {'episode': ep, 'plan_path': row['plan_path'], 'checkpoint_path': row['checkpoint_path']}
            if repairing:
                entry['marker_repair_only'] = True
                repair_context.update({context['episode']: context for context in context_entries})
            entries.append(entry)
        except Exception as exc:
            if repairing:
                row['marker_repair_error'] = str(exc)
            else:
                row.update(status='planning_incomplete', reason=str(exc))
    save(task, file)
    if not entries:
        return {'status': 'no_ready_episodes', **summary(task)}
    # Stable content-addressed batch state; never pass the legacy boolean bypass.
    manifest = {'schema_version': 1, 'batch_id': task['task_id'] + '-' + digest(entries)[:12],
                'script_title': task['script_title'], 'episodes': entries}
    if 'quality_delivery' in task:
        from review_policy import quality_delivery
        manifest['quality_delivery'] = quality_delivery(task)
    if repair_context:
        manifest['context_episodes'] = list(repair_context.values())
    batch_path = file.parent / 'native' / ('batch-' + digest(manifest)[:16] + '.json')
    recovery = '-' + task['recovery_id'] if task.get('recovery_id') else ''
    state_path = batch_path.with_name(batch_path.stem + recovery + '.state.json')
    if state_path.is_file() and read(state_path).get('native_reconciliation_required'):
        task['native_reconciliation_required'] = True
        save(task, file)
        return {'status': 'reconciliation_required', **summary(task)}
    atomic_json(batch_path, manifest)
    from batch_edit import run_batch
    try:
        with lock(NATIVE_LOCK):
            task['native_reconciliation_required'] = True
            if native_snapshot_scope(task) == 'current_timeline':
                # Persist before native writes. This barrier survives the
                # successful-row save and closes only with a bound full audit.
                task['batch_verification_required'] = True
            for entry in entries:
                task['records'][entry['episode']].update(status='executing', native_attempted=True)
            task['last_batch_state'] = str(state_path)
            save(task, file, 'native_execution_started')
            result = run_batch(manifest, task['config']['resolve_python'], state_path,
                               project_registry=task['paths']['project_registry'])
        state = read(state_path)
        task['native_reconciliation_required'] = bool(state.get('native_reconciliation_required'))
        for ep, record in state.get('episodes', {}).items():
            row = task['records'][ep]
            row.update(status=record['status'], native_result=record, native_batch_state=str(state_path))
            if row['status'] == 'episode_conflict':
                row['status'] = 'manual_modified'
        save(task, file, 'native_execution_finished', round(time.monotonic() - started, 3))
        verified = None
        if native_snapshot_scope(task) == 'current_timeline' and not task['native_reconciliation_required']:
            verified = verify_finished_batch(task, file)
        from batch_edit import compact_batch_result
        return {'native_result': result if detail == 'full' else compact_batch_result(result, state_path),
                **({'batch_verification': verified} if verified else {}), **summary(task, detail=detail)}
    except BaseException:
        # Preserve the barrier even on Ctrl-C. An interrupted native call may have written.
        save(task, file, 'native_execution_interrupted')
        raise


def main(argv=None):
    # Stable machine-readable Chinese paths, including on Windows cp936 hosts.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for command in ('init', 'start'):
        p = subs.add_parser(command)
        p.add_argument('--task', required=True, type=Path)
        p.add_argument('--script', required=True, type=Path)
        p.add_argument('--media', required=True, type=Path)
        p.add_argument('--episodes', required=True)
        p.add_argument('--title', required=True)
        p.add_argument('--config', type=Path)
        p.add_argument('--requirements', default='')
        p.add_argument('--profile', choices=('domestic', 'overseas'), default='domestic')
        p.add_argument('--audio-review-mode', choices=('evidence_assisted', 'strict'), default='evidence_assisted')
        p.add_argument('--quality-delivery', choices=('report_only', 'timeline_markers'), default='report_only')
        p.add_argument('--native-snapshot-scope', choices=('current_timeline', 'full_project'), default='current_timeline')
        p.add_argument('--detail', choices=('compact', 'full'), default='compact')
        p.add_argument('--project-registry', type=Path)
        p.add_argument('--music-ledger', type=Path)
        p.add_argument('--sfx-ledger', type=Path)
    for command in ('status', 'context', 'prepare', 'accept-plan', 'run', 'reconcile', 'resume', 'migrate', 'recover-unwritten'):
        p = subs.add_parser(command)
        p.add_argument('--task', required=True, type=Path)
        p.add_argument('--detail', choices=('compact', 'full'), default='compact')
        if command in ('context', 'accept-plan'):
            p.add_argument('--episode', required=command == 'accept-plan')
        if command == 'reconcile':
            p.add_argument('--episode')
            p.add_argument('--repair-receipt', type=Path)
            p.add_argument('--repair-sha256')
        if command == 'accept-plan':
            p.add_argument('--draft', required=True, type=Path)
            p.add_argument('--facts', required=True, type=Path)
        if command == 'prepare':
            p.add_argument('--inventory-only', action='store_true')
            p.add_argument('--workers', type=int, default=2)
        if command == 'migrate':
            p.add_argument('--previous-plugin', required=True, type=Path)
            p.add_argument('--audio-review-mode', choices=('evidence_assisted', 'strict'), default='evidence_assisted')
            p.add_argument('--allow-verified-unwritten', action='store_true')
        if command == 'recover-unwritten':
            p.add_argument('--episode', action='append', help='Repeat to recover multiple episodes; omit for the complete task')
    args = parser.parse_args(argv)
    from source_hash_cache import clear
    clear()
    try:
        if args.command in ('init', 'start'):
            result = init_task(args.task, args.script, args.media, parse_episodes(args.episodes), args.title,
                               args.config, args.requirements, args.profile, args.project_registry,
                               args.music_ledger, args.sfx_ledger, args.audio_review_mode,
                               args.quality_delivery, args.native_snapshot_scope)
            if args.command == 'init':
                if args.detail == 'full':
                    initialized, _ = load(args.task)
                    result = summary(initialized, detail='full')
                print(json.dumps(result, ensure_ascii=False))
                return 0
        task, file = load(args.task)
        if args.command in ('context', 'status'):
            result = context(task, getattr(args, 'episode', None), args.detail) if args.command == 'context' else summary(task, args.detail)
        else:
            with lock(file.parent / '.task.lock'):
                # Reload after acquiring the lock to avoid stale read/modify/write.
                task, file = load(args.task)
                if args.command in ('prepare', 'start'):
                    result = prepare(task, file, not getattr(args, 'inventory_only', False), getattr(args, 'workers', 2))
                elif args.command == 'accept-plan':
                    result = accept_plan(task, file, args.episode, args.draft, args.facts)
                elif args.command == 'run':
                    result = run(task, file, detail=args.detail)
                elif args.command == 'reconcile':
                    result = reconcile(task, file, args.episode, args.repair_receipt, args.repair_sha256)
                elif args.command == 'migrate':
                    from task_migration import migrate_task
                    result = migrate_task(task, file, args.previous_plugin, args.audio_review_mode,
                                          api=sys.modules[__name__], allow_verified_unwritten=args.allow_verified_unwritten)
                elif args.command == 'recover-unwritten':
                    from task_migration import recover_unwritten
                    result = recover_unwritten(task, file, args.episode or task['episodes'], api=sys.modules[__name__])
                else:
                    from task_verification import verification_required
                    if verification_required(task) or task['native_reconciliation_required'] or any(r['status'] == 'executing' for r in task['records'].values()):
                        result = reconcile(task, file)
                    elif any(r['status'] == 'ready' for r in task['records'].values()) or marker_repair_candidates(task):
                        result = run(task, file, detail=args.detail)
                    elif task['records'][next_episode(task)]['status'] in ('needs_preparation', 'needs_evidence'):
                        result = prepare(task, file)
                    else:
                        result = context(task, detail=args.detail)
        if args.detail == 'full' and args.command not in ('context', 'status', 'run'):
            task, file = load(args.task)
            result.update(completion_fields(task))
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(json.dumps({'status': 'needs_attention', 'error': str(exc), 'no_success_claim': True}, ensure_ascii=False))
        return 2
    finally:
        clear()


if __name__ == '__main__':
    raise SystemExit(main())
