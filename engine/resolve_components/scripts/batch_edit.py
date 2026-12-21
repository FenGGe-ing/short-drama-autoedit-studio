"""Run episodes in one registered script project; retain legacy DRT grouping.

The default run command starts one bounded ResolvePython child per episode,
records incomplete edits, and defers later native writes if native state becomes
unknown. Each episode remains a separate timeline and media bin.

The legacy group command imports completed episode projects with DRT and checked
bins, only after explicit output and project-split authorization. DRT import has
no documented force-new-source-clips option in Resolve 21.1. Legacy grouping
therefore requires distinct source projects and rejects shared native media IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resolve_edit import (connect, read_json, require, safe_current, write_json,
                          validate_plan, plan_digest, default_project_registry,
                          load_project_registry, normalized_script_title, compact_pending_checks,
                          canonical_episode, validate_naming_contract, validated_project_name, script_binding)
from review_policy import (quality_delivery, REPORT_ONLY, not_applicable_marker,
                           persist_batch_review_report, persist_failure_report,
                           verify_review_report, verify_batch_review_report)


# User-confirmed minimum includes the normal freeze/tail already in duration.
# A short finished episode is a deferred batch warning, never a grouping stop.
MINIMUM_EPISODE_SECONDS = 40


def short_episode_warning(manifest, episode, plan):
    """Describe a checked final duration without inventing a shortage cause.

    Call only for native-verified completed episodes. duration/fps is the whole
    finished timeline; overlaid tail footage must not be counted a second time.
    Optional source evidence is descriptive and never a new legacy-plan gate.
    """
    actual_seconds = plan['duration'] / plan['fps']
    if actual_seconds >= MINIMUM_EPISODE_SECONDS:
        return None
    warning = {
        'code': 'episode_below_minimum_duration', 'severity': 'warning',
        'episode': episode, 'editor': manifest['editor'], 'timeline': plan['timeline'],
        'actual_seconds': actual_seconds, 'minimum_seconds': MINIMUM_EPISODE_SECONDS,
        'shortfall_seconds': (MINIMUM_EPISODE_SECONDS * plan['fps'] - plan['duration']) / plan['fps'],
        'includes_tail': True, 'reason': 'unverified',
    }
    evidence = plan.get('duration_evidence')
    if isinstance(evidence, dict):
        supplied = {key: evidence[key] for key in (
            'raw_source_seconds', 'effective_source_seconds', 'achievable_episode_seconds',
            'reason', 'evidence') if key in evidence}
        if supplied:
            warning['duration_evidence'] = supplied
        achievable = evidence.get('achievable_episode_seconds')
        reason = evidence.get('reason')
        if (type(achievable) in (int, float) and 0 <= achievable < MINIMUM_EPISODE_SECONDS
                and isinstance(reason, str) and reason.strip()):
            warning['reason'] = 'confirmed_effective_material_shortage'
    return warning


def record_short_episodes(manifest, plans, state):
    # Rebuild in manifest order, keyed by episode: resumes and completed reruns
    # cannot append duplicates. Old saved states need no manual migration.
    records = {}
    for entry in manifest['episodes']:
        episode = entry['episode']
        if episode in state.get('completed', {}):
            warning = short_episode_warning(manifest, episode, plans[episode])
            if warning:
                records[episode] = warning
    state['short_episode_records'] = records


def digest(value):
    # Matches resolve_edit.build's existing plan_sha256 convention.
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def path_key(path):
    return os.path.normcase(os.path.normpath(str(Path(path).resolve()))).casefold()


def uid(obj):
    return require(obj.GetUniqueId(), 'Native object has no unique identity')


def schema_example():
    return {
        'schema_version': 1, 'batch_id': 'three-episodes-r001',
        'editor': '剪辑师姓名', 'project': '用户明确指定的独立交付工程',
        'episodes': [
            {'episode': str(n), 'bin': str(n),
             'plan_path': 'D:/task/ep%d/edit_plan.json' % n,
             'checkpoint_path': 'D:/task/ep%d/build_checkpoint.json' % n}
            for n in (31, 32, 33)],
    }


def validate_manifest(manifest):
    require(isinstance(manifest, dict) and manifest.get('schema_version') == 1,
            'Manifest schema_version must be 1')
    for key in ('batch_id', 'editor', 'project'):
        require(isinstance(manifest.get(key), str) and manifest[key].strip(), key + ' is required')
    validated_project_name(manifest['project'])
    episodes = manifest.get('episodes')
    require(isinstance(episodes, list) and episodes, 'At least one episode is required')
    seen = {key: set() for key in ('episode', 'bin', 'project', 'timeline')}
    plans = {}
    formats = set()
    for entry in episodes:
        require(isinstance(entry, dict), 'Episode entries must be objects')
        for key in ('episode', 'bin', 'plan_path', 'checkpoint_path'):
            require(isinstance(entry.get(key), str) and entry[key].strip(), 'Episode needs ' + key)
        require(not any(c in entry['bin'] for c in '/\\\x00'), 'Bin must be one folder name')
        for key in ('plan_path', 'checkpoint_path'):
            require(Path(entry[key]).is_absolute() and Path(entry[key]).is_file(), 'Missing absolute ' + key)
        plan = read_json(entry['plan_path'])
        checkpoint = read_json(entry['checkpoint_path'])
        require(plan.get('schema_version') == 1, 'Source edit plan schema must be 1')
        validated_project_name(plan.get('project'))
        require(plan['project'] != manifest['project'], 'Target cannot equal a source project')
        require(isinstance(plan.get('timeline'), str) and plan['timeline'], 'Source timeline missing')
        require(checkpoint.get('status') in ('built','built_with_pending'), 'Source build is not complete: ' + entry['episode'])
        require(checkpoint.get('project') == plan['project'], 'Build checkpoint project differs')
        require(checkpoint.get('plan_sha256') == digest(plan), 'Source plan differs from its build checkpoint')
        if 'sound_story' in plan:
            from sound_story import validate_sound_story
            validate_sound_story(plan, required=True)
        for key, value in [('episode', entry['episode']), ('bin', entry['bin']),
                           ('project', plan['project']), ('timeline', plan['timeline'])]:
            require(value not in seen[key], 'Duplicate ' + key + ': ' + value)
            seen[key].add(value)
        require(type(plan.get('duration')) is int and plan['duration'] > 0, 'Source duration invalid')
        require(plan.get('fps') in (24, 25, 30), 'Unsupported source frame rate')
        require(plan.get('width', 0) > 0 and plan.get('height', 0) > 0, 'Source dimensions invalid')
        formats.add((plan['fps'], plan['width'], plan['height']))
        media_paths = {segment['path'] for kind in ('video', 'audio') for segment in plan.get(kind, [])}
        require(media_paths, 'Source plan has no media')
        for path in media_paths:
            require(Path(path).is_file(), 'Source media missing: ' + path)
        plans[entry['episode']] = plan
    require(len(formats) == 1, 'This grouping version requires matching episode fps and output dimensions')
    return plans


def legacy_quality_findings(manifest,plans):
    """Review declarations are retained QA work; source structure/files still validate separately."""
    findings={}
    for entry in manifest['episodes']:
        episode=entry['episode'];plan=plans[episode]
        checkpoint=read_json(entry['checkpoint_path'])
        rows=list(checkpoint.get('pending_checks',[]))+list(checkpoint.get('warning_checks',[]))
        if checkpoint.get('status')=='built_with_pending' and not rows:
            rows.append({'code':'saved_quality_review_pending','message':'Saved source requires human quality review'})
        if 'sound_story' in plan:
            from sound_review import validate_sound_review
            try:validate_sound_review(plan)
            except (OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
                rows.append({'code':'sound_review_pending','message':str(error)})
        if rows:findings[episode]=rows
    return findings


def timelines(project):
    return [project.GetTimelineByIndex(n) for n in range(1, project.GetTimelineCount() + 1)]


def find_timeline(project, name):
    found = [timeline for timeline in timelines(project) if timeline.GetName() == name]
    require(len(found) <= 1, 'Duplicate native timeline name: ' + name)
    return found[0] if found else None


def media_tree(folder, prefix=''):
    """Actual folder membership, not a guessed grouping from filenames."""
    result = {}
    for clip in folder.GetClipList() or []:
        identity = uid(clip)
        require(identity not in result, 'Duplicate media identity in a folder')
        result[identity] = {'object': clip, 'folder': prefix,
                            'path': clip.GetClipProperty('File Path') or '', 'name': clip.GetName()}
    for subfolder in folder.GetSubFolderList() or []:
        child = media_tree(subfolder, prefix + '/' + subfolder.GetName())
        require(not set(result).intersection(child), 'Media identity occurs in multiple bins')
        result.update(child)
    return result


def timeline_signature(project, timeline):
    """Semantic structure excludes native IDs, which may change on DRT import.

    This is a structural check, not rendered visual/audio equivalence. Fusion
    composition names/count and clip properties are recorded; keyframe/graph
    equivalence and a final rendered comparison remain separate QA requirements.

    Resolve 21 can report disabled tracks and omit audio-effect properties when
    reading a non-current timeline. Select the exact timeline before every
    signature read; do not relax these fields to hide that native context issue.
    """
    require(project.SetCurrentTimeline(timeline), 'Cannot activate timeline for a complete native signature')
    result = {'name': timeline.GetName(), 'start': timeline.GetStartFrame(),
              'end': timeline.GetEndFrame(), 'markers': timeline.GetMarkers() or {}, 'tracks': []}
    media = {}
    for kind in ('video', 'audio', 'subtitle'):
        for index in range(1, timeline.GetTrackCount(kind) + 1):
            track = {'kind': kind, 'index': index, 'name': timeline.GetTrackName(kind, index),
                     'enabled': timeline.GetIsTrackEnabled(kind, index), 'items': []}
            for item in timeline.GetItemListInTrack(kind, index) or []:
                clip = item.GetMediaPoolItem()
                path = clip.GetClipProperty('File Path') if clip else ''
                if clip:
                    require(path, 'Nested/generated media without a file path requires separate dependency QA')
                    require(Path(path).is_file(), 'Offline media in timeline: ' + str(path))
                    media[uid(clip)] = {'path': path_key(path), 'object': clip}
                track['items'].append({
                    'name': item.GetName(), 'type': item.GetType(),
                    'start': item.GetStart(), 'end': item.GetEnd(),
                    'source_start': item.GetSourceStartFrame(), 'source_end': item.GetSourceEndFrame(),
                    'path': path_key(path) if path else '', 'properties': item.GetProperties(),
                    'fades': item.GetFades(), 'speed': item.GetSpeed(),
                    'fusion_count': item.GetFusionCompCount() if kind == 'video' else 0,
                    'fusion_names': item.GetFusionCompNameList() if kind == 'video' else [],
                    'super_scale': clip.GetClipProperty('Super Scale') if clip and kind == 'video' else None,
                })
            result['tracks'].append(track)
    return result, media


def validate_state(state, manifest):
    require(state.get('schema_version') == 1 and state.get('manifest_sha256') == digest(manifest),
            'State belongs to a different manifest; do not change a running batch')
    require(state.get('project') == manifest['project'] and state.get('batch_id') == manifest['batch_id'],
            'State ownership mismatch')


def signature_without_timeline_name(signature):
    # Checkpoints round-trip JSON (including integer marker keys). Normalize
    # both sides the same way; ignore only the top-level timeline display name,
    # never clip names, paths, timing, tracks, effects or any other content.
    normalized = json.loads(json.dumps(signature, ensure_ascii=False))
    normalized.pop('name', None)
    normalized.pop('markers', None)
    return normalized


def content_signature(signature):
    normalized=json.loads(json.dumps(signature,ensure_ascii=False))
    normalized.pop('markers',None)
    return normalized


def pending_timeline(project, state, allow_absent=False):
    """Identify one newly imported timeline by the saved native-ID delta.

    Resolve can use the DRT filename as its timeline name. The name is not
    ownership evidence. A rename is allowed only after this function proves
    both a single new native object and an exact name-independent signature.
    """
    pending = require(state.get('pending'), 'No pending episode')
    before = set(pending['before_timeline_ids'])
    current = {uid(timeline): timeline for timeline in timelines(project)}
    require(before <= set(current), 'A pre-existing timeline disappeared during import')
    added = set(current) - before
    if not added and allow_absent:
        return None
    require(added, 'Import outcome is uncertain and no complete timeline exists; no automatic reimport')
    require(len(added) == 1, 'Ambiguous pending import: expected exactly one new timeline identity')
    timeline = current[next(iter(added))]
    actual, _ = timeline_signature(project, timeline)
    expected = state['sources'][pending['episode']]['signature']
    require(signature_without_timeline_name(actual) == signature_without_timeline_name(expected),
            'Pending native timeline differs from source; no rename or automatic reimport')
    return timeline


def load_target(pm, manifest, state):
    exists = manifest['project'] in (pm.GetProjectListInCurrentFolder() or [])
    if state and state.get('project_uid'):
        require(exists, 'Previously owned target is missing; refusing to recreate it')
        project = require(pm.LoadProject(manifest['project']), 'Could not load target')
        require(uid(project) == state['project_uid'], 'Target project identity changed; no mutation allowed')
        return project
    require(not exists, 'Target exists without proven batch ownership; no overwrite or adoption allowed')
    require(not state or not state.get('creation_started'),
            'Previous native project creation is uncertain; preserve it and reconcile its identity before retry')
    return None


def check_completed(project, manifest, plans, state, allow_pending=False):
    pool = media_tree(project.GetMediaPool().GetRootFolder())
    folders = project.GetMediaPool().GetRootFolder().GetSubFolderList() or []
    expected_names = set()
    expected_bins = set()
    for episode, saved in state.get('completed', {}).items():
        entry = next(entry for entry in manifest['episodes'] if entry['episode'] == episode)
        timeline = require(find_timeline(project, plans[episode]['timeline']), 'Completed timeline disappeared')
        signature, used = timeline_signature(project, timeline)
        expected_content=saved.get('content_signature_sha256')
        if expected_content is None and state.get('sources',{}).get(episode,{}).get('signature'):
            expected_content=digest(content_signature(state['sources'][episode]['signature']))
        require(digest(signature)==saved['signature_sha256'] or
                (expected_content is not None and digest(content_signature(signature))==expected_content),
                'Completed timeline changed: ' + episode)
        require(uid(timeline) == saved['timeline_uid'], 'Completed timeline identity changed: ' + episode)
        folder = require(next((f for f in folders if f.GetName() == entry['bin']), None), 'Completed episode bin disappeared')
        require(uid(folder) == saved['bin_uid'], 'Completed episode bin identity changed: ' + episode)
        members = {identity: row for identity, row in pool.items() if row['folder'] == '/' + entry['bin']}
        require(set(members) == set(saved['bin_media_ids']), 'Completed episode bin membership changed: ' + episode)
        require(set(used) <= set(members), 'Completed episode has media outside its bin')
        require(all(not row['path'] or Path(row['path']).is_file() for row in members.values()), 'Completed bin media is offline')
        expected_names.add(plans[episode]['timeline'])
        expected_bins.add(entry['bin'])
    pending = state.get('pending') if allow_pending else None
    if pending:
        entry = next(entry for entry in manifest['episodes'] if entry['episode'] == pending['episode'])
        expected_names.add(plans[entry['episode']]['timeline'])
        candidate = pending_timeline(project, state, allow_absent=True)
        if candidate:
            expected_names.add(candidate.GetName())
        expected_bins.add(entry['bin'])
    require({t.GetName() for t in timelines(project)} <= expected_names, 'Unexpected timeline in batch target')
    require(len({folder.GetName() for folder in folders}) == len(folders), 'Duplicate top-level bin names')
    require({folder.GetName() for folder in folders} <= expected_bins, 'Unexpected folder in batch target')
    require(all(not folder.GetSubFolderList() for folder in folders), 'Unexpected nested folders in batch target')
    if not pending:
        require(all(row['folder'] in {'/' + name for name in expected_bins} for row in pool.values()),
                'Unexpected media outside completed episode bins')
    return pool


def inspect_sources(pm, manifest, plans):
    names = set(pm.GetProjectListInCurrentFolder() or [])
    require(all(plan['project'] in names for plan in plans.values()), 'A source project is absent from current library folder')
    sources = {}
    for entry in manifest['episodes']:
        plan = plans[entry['episode']]
        project = require(pm.LoadProject(plan['project']), 'Could not load source ' + plan['project'])
        timeline = require(find_timeline(project, plan['timeline']), 'Source timeline missing')
        signature, media = timeline_signature(project, timeline)
        require(signature['end'] - signature['start'] == plan['duration'], 'Source duration differs from completed plan')
        expected_paths = {path_key(segment['path']) for kind in ('video', 'audio') for segment in plan.get(kind, [])}
        require({row['path'] for row in media.values()} == expected_paths, 'Source used-media paths differ from plan')
        sources[entry['episode']] = {'project_uid': uid(project), 'timeline_uid': uid(timeline),
                                    'signature': signature, 'signature_sha256': digest(signature),
                                    'plan_sha256': digest(plan)}
    return sources


def prepare_sources(resolve, manifest, plans, sources, state, state_path):
    pm = resolve.GetProjectManager()
    exchange = state_path.parent / (state_path.stem + '_drt')
    exchange.mkdir(parents=True, exist_ok=True)
    for index, entry in enumerate(manifest['episodes'], 1):
        episode = entry['episode']
        saved = state['sources'].get(episode)
        if saved:
            same_content=(saved['signature_sha256']==sources[episode]['signature_sha256'] or
                          content_signature(saved.get('signature',{}))==content_signature(sources[episode]['signature']))
            require(same_content and
                    saved['project_uid'] == sources[episode]['project_uid'] and
                    saved['plan_sha256'] == sources[episode]['plan_sha256'], 'Source changed since batch start: ' + episode)
            require(Path(saved['drt']).is_file() and file_digest(saved['drt']) == saved['drt_sha256'], 'Saved DRT changed or is missing')
            continue
        path = exchange / ('episode_%03d.drt' % index)
        require(not path.exists(), 'Untracked DRT already exists; choose a fresh state location')
        project = require(pm.LoadProject(plans[episode]['project']), 'Cannot reload source')
        timeline = require(find_timeline(project, plans[episode]['timeline']), 'Source timeline missing')
        require(timeline.Export(str(path), resolve.EXPORT_DRT, resolve.EXPORT_NONE), 'Official DRT export failed')
        require(path.is_file() and path.stat().st_size, 'Exported DRT missing')
        state['sources'][episode] = dict(sources[episode], drt=str(path), drt_sha256=file_digest(path))
        write_json(state_path, state)


def finish_pending(project, manifest, plans, state, state_path, pm):
    pending = require(state.get('pending'), 'No pending episode')
    episode = pending['episode']
    entry = next(entry for entry in manifest['episodes'] if entry['episode'] == episode)
    timeline = pending_timeline(project, state)
    expected_name = plans[episode]['timeline']
    same_name = find_timeline(project, expected_name)
    require(not same_name or uid(same_name) == uid(timeline), 'Expected timeline name is already occupied by another object')
    if timeline.GetName() != expected_name:
        previous_name = timeline.GetName()
        require(timeline.SetName(expected_name), 'Cannot name the verified imported timeline')
        require(timeline.GetName() == expected_name, 'Imported timeline name readback failed')
        pending['rename_evidence'] = {'timeline_uid': uid(timeline), 'before': previous_name,
                                      'after': expected_name, 'name_independent_signature_matched': True}
        write_json(state_path, state)
    signature, used = timeline_signature(project, timeline)
    require(content_signature(signature)==content_signature(state['sources'][episode]['signature']), 'Imported timeline differs from source')
    # Native IDs, not names/paths, decide whether two episode bins can be independent.
    before_ids = set(pending['before_media_ids'])
    require(not set(used).intersection(before_ids), 'DRT reused media from another episode; independent bins cannot be guaranteed')
    pool = check_completed(project, manifest, plans, state, allow_pending=True)
    current_timeline_ids = {uid(timeline) for timeline in timelines(project)}
    require(current_timeline_ids - set(pending['before_timeline_ids']) == {uid(timeline)}, 'Unexpected imported timeline identities')
    new_ids = set(pool) - before_ids
    timeline_item = require(timeline.GetMediaPoolItem(), 'Imported timeline has no media-pool item')
    require(set(used) | {uid(timeline_item)} <= new_ids, 'Imported dependencies are not newly owned media')
    extras = new_ids - set(used) - {uid(timeline_item)}
    require(all(pool[identity]['path'] and Path(pool[identity]['path']).suffix.lower() == '.srt' for identity in extras),
            'DRT imported unused dependencies other than native subtitle source files')
    folders = project.GetMediaPool().GetRootFolder().GetSubFolderList() or []
    folder = require(next((f for f in folders if f.GetName() == entry['bin']), None), 'Pending episode bin disappeared')
    require(uid(folder) == pending['bin_uid'], 'Pending bin identity changed')
    require(project.GetMediaPool().MoveClips([pool[identity]['object'] for identity in sorted(new_ids)], folder),
            'Could not place imported media and timeline in episode bin')
    require(pm.SaveProject(), 'Could not save imported episode')
    pool = media_tree(project.GetMediaPool().GetRootFolder())
    members = {identity for identity, row in pool.items() if row['folder'] == '/' + entry['bin']}
    require(members == new_ids, 'Episode bin contains missing or foreign media')
    require(all(pool[identity]['folder'] == '/' + entry['bin'] for identity in used), 'Used media remains outside episode bin')
    state['completed'][episode] = {'timeline_uid': uid(timeline), 'signature_sha256': digest(signature),
                                   'content_signature_sha256':digest(content_signature(signature)),
                                   'bin_uid': uid(folder), 'bin_media_ids': sorted(members),
                                   'used_media_ids': sorted(used), 'timeline': timeline.GetName(), 'bin': entry['bin']}
    state['pending'] = None
    state['status'] = 'ready'
    state.pop('error', None)
    record_short_episodes(manifest, plans, state)
    write_json(state_path, state)
    check_completed(project, manifest, plans, state)
    print(json.dumps({'episode_completed': episode, 'timeline': timeline.GetName(), 'bin': entry['bin']}, ensure_ascii=True), flush=True)


def verify_saved_target(pm, project, manifest, plans, state, state_path):
    """Prove completed episodes survive a native save/close/reopen boundary.

    SetName returning true is not durable evidence. Any persisted name, object
    identity, media ownership or full signature difference must fail closed;
    completed episodes are never renamed or reimported by this verification.
    """
    check_completed(project, manifest, plans, state)
    state['status'] = 'verifying_persistence'
    state['persistence_check'] = {'status': 'pending', 'completed_episodes': list(state['completed'])}
    write_json(state_path, state)
    require(pm.SaveProject(), 'Cannot save batch before persistence verification')
    require(pm.CloseProject(project), 'Cannot close owned batch for persistence verification')
    reopened = require(load_target(pm, manifest, state), 'Cannot reopen owned batch for persistence verification')
    check_completed(reopened, manifest, plans, state)
    state['persistence_check'] = {'status': 'passed', 'project_uid': uid(reopened),
                                  'completed_episodes': list(state['completed'])}
    return reopened


def flush_legacy_quality_markers(project,pm,state,state_path):
    """Write bounded per-episode QA notes without treating pending marker work as content failure."""
    from safe_markers import token_for,write_marker,read_markers,marker_payload
    previous=state.get('quality_markers',{})
    records={}
    for episode,rows in state.get('quality_findings',{}).items():
        if episode not in state.get('completed',{}):continue
        definition=state['completed'][episode]
        timeline=find_timeline(project,definition['timeline'])
        token=token_for('legacy-quality',str(state['project_uid'])+':'+definition['timeline_uid']+':'+episode)
        note=(f'UID={definition["timeline_uid"]}; episode={episode}; code=legacy_quality_pending\n'+
              ', '.join(str(row.get('code','review_pending')) for row in rows)[:240]+'\n'+
              str(rows[0].get('message','Saved episode requires human review'))[:240])
        records[episode]={'status':'pending','token':token,'reason':'native_write_pending'}
        state['quality_markers']={**previous,**records};write_json(state_path,state)
        records[episode]=write_marker(timeline,0,'Red',f'EP{episode} 质量待核',note,1,token,previous.get(episode))
    if any(row.get('status')=='verified' for row in records.values()):
        try:saved=bool(pm.SaveProject())
        except Exception:saved=False
        for episode,receipt in records.items():
            if receipt.get('status')!='verified':continue
            receipt['saved']=saved
            try:
                timeline=find_timeline(project,state['completed'][episode]['timeline'])
                if not saved:
                    receipt.update(status='pending',reason='project_save_failed_after_marker')
                elif marker_payload(read_markers(timeline).get(receipt['at'],{}))!=receipt['payload']:
                    receipt.update(status='pending',reason='saved_marker_readback_failed')
                else:receipt['saved_readback']=True
            except Exception as error:receipt.update(status='pending',reason=str(error))
    state['quality_markers']=records;write_json(state_path,state)
    return records


def group(resolve, manifest, state_path, stop_after=None):
    require(stop_after is None or type(stop_after) is int and stop_after > 0, '--stop-after must be a positive integer')
    plans = validate_manifest(manifest)
    state_path = Path(state_path).resolve()
    state = read_json(state_path) if state_path.exists() else None
    if state:
        validate_state(state, manifest)
    pm = resolve.GetProjectManager()
    safe_current(pm)
    # Ownership preflight happens before exports or any target mutations.
    target = load_target(pm, manifest, state)
    if target:
        check_completed(target, manifest, plans, state, allow_pending=True)
    sources = inspect_sources(pm, manifest, plans)
    if state is None:
        state = {'schema_version': 1, 'manifest_sha256': digest(manifest), 'batch_id': manifest['batch_id'],
                 'editor': manifest['editor'], 'project': manifest['project'], 'project_uid': None,
                 'status': 'preparing', 'sources': {}, 'completed': {}, 'pending': None}
        write_json(state_path, state)
    state['quality_findings']=legacy_quality_findings(manifest,plans)
    write_json(state_path,state)
    try:
        prepare_sources(resolve, manifest, plans, sources, state, state_path)
        if target is None:
            state['creation_started'] = True
            write_json(state_path, state)
            target = require(pm.CreateProject(manifest['project']), 'Cannot create new batch target')
            state['project_uid'] = uid(target)
            write_json(state_path, state)
            first = next(iter(plans.values()))
            for key, value in {'timelineFrameRate': first['fps'], 'timelineResolutionWidth': first['width'],
                               'timelineResolutionHeight': first['height']}.items():
                require(target.SetSetting(key, str(value)), 'Cannot set target format: ' + key)
            require(pm.SaveProject(), 'Cannot persist new target')
        else:
            target = require(pm.LoadProject(manifest['project']), 'Cannot reload owned target')
        finished_this_run = 0
        if state.get('pending'):
            finish_pending(target, manifest, plans, state, state_path, pm)
            finished_this_run += 1
        for entry in manifest['episodes']:
            if entry['episode'] in state['completed']:
                continue
            if stop_after is not None and finished_this_run >= stop_after:
                break
            pool = check_completed(target, manifest, plans, state)
            mp = target.GetMediaPool()
            folder = require(mp.AddSubFolder(mp.GetRootFolder(), entry['bin']), 'Cannot create episode bin')
            state['pending'] = {'episode': entry['episode'], 'bin_uid': uid(folder),
                                'before_media_ids': sorted(pool),
                                'before_timeline_ids': sorted(uid(t) for t in timelines(target))}
            state['status'] = 'importing'
            # Persist native empty bin and intent before the potentially long import.
            require(pm.SaveProject(), 'Cannot persist pending bin')
            write_json(state_path, state)
            require(mp.SetCurrentFolder(folder), 'Cannot select episode bin')
            # DRT options cannot force source-clips duplication; don't pretend otherwise.
            require(mp.ImportTimelineFromFile(state['sources'][entry['episode']]['drt']), 'Official DRT import failed')
            finish_pending(target, manifest, plans, state, state_path, pm)
            finished_this_run += 1
        target = verify_saved_target(pm, target, manifest, plans, state, state_path)
        flush_legacy_quality_markers(target,pm,state,state_path)
        check_completed(target,manifest,plans,state)
        state['status'] = 'complete' if len(state['completed']) == len(manifest['episodes']) else 'paused_at_episode_boundary'
        record_short_episodes(manifest, plans, state)
        if state['status'] == 'complete':
            state['batch_warnings'] = list(state['short_episode_records'].values())+[
                {'episode':episode,'code':'legacy_quality_pending','severity':'warning','findings':rows}
                for episode,rows in state.get('quality_findings',{}).items()]
        else:
            # --stop-after is an internal checkpoint, not the end-of-batch alarm.
            state.pop('batch_warnings', None)
        write_json(state_path, state)
        report = {'status': state['status'], 'editor': manifest['editor'], 'project': manifest['project'],
                  'completed_episodes':[e for e in state['completed'] if e not in state.get('quality_findings',{})],
                  'saved_episodes':list(state['completed']),'completed_this_run': finished_this_run,
                  'pending_review_episodes':[e for e in state.get('quality_findings',{}) if e in state['completed']],
                  'pending_markers':[e for e,row in state.get('quality_markers',{}).items() if row.get('status')!='verified'],
                  'handoff_ready_episodes':[e for e in state['completed'] if e not in state.get('quality_findings',{}) or
                      (state.get('quality_markers',{}).get(e,{}).get('status')=='verified' and
                       state['quality_markers'][e].get('saved_readback') is True)],
                  'state': str(state_path), 'saved_reopened_verified': True,
                  'qa_scope': 'Saved/reopened native timeline structure and independent bin ownership; rendered equivalence is separate'}
        if state['status'] == 'complete':
            report['batch_warnings'] = state['batch_warnings']
        return report
    except Exception as exc:
        state.update(status='reconcile_required', error=str(exc))
        write_json(state_path, state)
        raise


def validate_run_manifest(manifest):
    """Only shape-check the batch; each episode receives its own plan result."""
    require(isinstance(manifest,dict) and manifest.get('schema_version')==1,
            'Run manifest schema_version must be 1')
    require(isinstance(manifest.get('script_title'),str) and manifest['script_title'].strip(),
            'Run manifest requires script_title')
    require(isinstance(manifest.get('batch_id'),str) and manifest['batch_id'].strip(),
            'Run manifest requires batch_id')
    quality_delivery(manifest)
    episodes=manifest.get('episodes')
    require(isinstance(episodes,list) and episodes,'Run manifest needs episodes')
    seen=set();canonical_entries=[]
    for entry in episodes:
        require(isinstance(entry,dict),'Run episode must be an object')
        if 'marker_repair_only' in entry:
            require(type(entry['marker_repair_only']) is bool,'marker_repair_only must be boolean')
        for key in ('episode','plan_path','checkpoint_path'):
            require(isinstance(entry.get(key),str) and entry[key].strip(),
                    'Run episode needs '+key)
        number=canonical_episode(entry['episode'])
        require(number not in seen,'Duplicate run episode')
        seen.add(number)
        canonical_entries.append(dict(entry,episode=number))
        require(Path(entry['plan_path']).is_absolute() and
                Path(entry['checkpoint_path']).is_absolute(),
                'Run paths must be absolute')
    return canonical_entries


def _last_json_line(output):
    for line in reversed((output or '').splitlines()):
        try:
            value=json.loads(line)
            if isinstance(value,dict):
                return value
        except json.JSONDecodeError:
            pass
    return {}


def marker_repair_checkpoint(entry, plan, registry, previous=None):
    """Require saved, modern identity receipts before a marker-only reuse attempt."""
    require(quality_delivery(plan) != REPORT_ONLY, 'Report-only delivery cannot start a native marker repair')
    checkpoint = read_json(entry['checkpoint_path'])
    require(isinstance(checkpoint, dict), 'Marker repair checkpoint must be an object')
    binding = script_binding(registry, plan['script_title'])
    require(isinstance(binding, dict) and binding.get('project_uid'), 'Marker repair requires registered project UID')
    require(checkpoint.get('status') in ('built', 'built_with_pending') and
            checkpoint.get('plan_sha256') == plan_digest(plan) and
            checkpoint.get('project') == plan.get('project') == binding.get('project') and
            checkpoint.get('script_title') == plan['script_title'] and
            checkpoint.get('project_uid') == binding['project_uid'] and
            checkpoint.get('timeline') == plan.get('timeline') and checkpoint.get('timeline_uid'),
            'Marker repair has no matching completed checkpoint')
    require(not checkpoint.get('issues') and not checkpoint.get('native_reconciliation_required') and
            checkpoint.get('marker_flush', {}).get('saved') is True,
            'Marker repair requires a successful project save without native failures')
    saved = checkpoint.get('snapshot', {})
    require(isinstance(saved, dict) and checkpoint.get('snapshot_schema_version') == 2 and
            saved.get('project') == binding['project'] and saved.get('project_uid') == binding['project_uid'],
            'Marker repair saved project snapshot is unverified')
    require(isinstance(saved.get('timelines'), list) and
            all(isinstance(row,dict) for row in saved['timelines']), 'Marker repair timeline snapshot is unreadable')
    timelines = [row for row in saved.get('timelines', []) if row.get('name') == plan['timeline']]
    require(len(timelines) == 1 and timelines[0].get('uid') == checkpoint['timeline_uid'],
            'Marker repair saved timeline snapshot is unverified')
    if previous is not None:
        from resolve_edit import timeline_content
        prior = [row for row in previous['snapshot']['timelines'] if row.get('name') == plan['timeline']]
        require(checkpoint['project_uid'] == previous['project_uid'] and
                checkpoint['timeline_uid'] == previous['timeline_uid'] and
                len(prior) == 1 and timeline_content(timelines[0]) == timeline_content(prior[0]),
                'Marker repair changed saved timeline content; reconcile before further writes')
    return checkpoint


def batch_pending_key(row):
    """Native reports number findings after per-episode filtering, not globally."""
    import math
    import re
    payload = {key:value for key,value in row.items() if key not in ('source','marker','code')}
    payload['code'] = re.sub(r':\d+$', '', str(row.get('code', 'pending')))
    payload['message'] = str(row.get('message', ''))
    position = row.get('at', row.get('where', 0))
    payload['at'] = int(position) if type(position) in (int,float) and math.isfinite(position) else 0
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def verified_batch_pending(checkpoint, requested):
    rows = checkpoint.get('pending_checks', [])
    require(isinstance(rows,list) and all(isinstance(row,dict) for row in rows),
            'Native pending review report is unreadable')
    actual = {batch_pending_key(row): row for row in rows if row.get('source') == 'emotion_sfx_batch'}
    require(all(batch_pending_key(row) in actual for row in requested),
            'Native recheck did not retain the batch findings')
    require(checkpoint.get('marker_flush', {}).get('status') == 'verified' and
            checkpoint.get('marker_flush', {}).get('saved') is True and
            all(row.get('marker', {}).get('status') == 'verified' and row['marker'].get('saved') is True
                for row in rows + checkpoint.get('warning_checks', [])),
            'Native recheck still has unsaved review markers')


def review_handoff_ready(record):
    if record.get('status') not in ('built', 'pending_review'):
        return False
    if quality_delivery(record) == REPORT_ONLY:
        try:
            checkpoint = read_json(record['checkpoint_path'])
            verify_review_report(checkpoint, record['checkpoint_path'])
            verify_batch_review_report(record, checkpoint)
            saved = checkpoint.get('project_save', {})
            return (saved.get('status') == 'verified' and saved.get('saved') is True and
                    saved.get('project_uid') == checkpoint.get('project_uid') and
                    saved.get('timeline_uid') == checkpoint.get('timeline_uid') and
                    not checkpoint.get('issues') and not checkpoint.get('native_reconciliation_required'))
        except (OSError, ValueError, KeyError, TypeError):
            return False
    return (record['status'] == 'built' or
            (record.get('quality_marker_flush', {}).get('status') == 'verified' and
             record.get('quality_marker_flush', {}).get('saved') is True and
             all(item.get('marker', {}).get('status') == 'verified' and item['marker'].get('saved') is True
                 for item in record.get('pending_checks', []))))


def run_batch(manifest,resolve_python,state_path,timeout=900,project_registry=None,
              resume_after_reconciliation=False):
    """Launch one bounded ResolvePython process per episode and retain failures."""
    from run_resolve import run_process, atomic_log, utc_now
    import math
    import uuid
    episodes=validate_run_manifest(manifest)
    require(type(timeout) in (int,float) and math.isfinite(timeout) and timeout>0,
            'Episode timeout must be positive and finite')
    state_path=Path(state_path).resolve()
    registry_path=Path(project_registry) if project_registry else default_project_registry()
    manifest_hash=digest(manifest)
    if state_path.is_file():
        state=read_json(state_path)
        require(isinstance(state,dict),'Run state JSON must be an object')
        require(state.get('manifest_sha256')==manifest_hash,'Run state belongs to another manifest')
        barrier=(bool(state.get('native_reconciliation_required')) or
                 any(row.get('status')=='running' for row in state.get('episodes',{}).values())) and not resume_after_reconciliation
    else:
        state={'schema_version':1,'batch_id':manifest['batch_id'],
               'script_title':manifest['script_title'],'manifest_sha256':manifest_hash,
               'episodes':{},'native_reconciliation_required':False}
        barrier=False
    # Only ASCII hashes/IDs enter filenames. Different state files, manifests,
    # plans and repeated attempts cannot share a watchdog or marker log.
    run_root=state_path.parent/'runs'/hashlib.sha256(path_key(state_path).encode('utf-8')).hexdigest()[:8]
    run_root.mkdir(parents=True,exist_ok=True)
    while True:
        run_id=uuid.uuid4().hex[:12]
        run_dir=run_root/run_id
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            continue
    history=state.setdefault('run_history',[])
    require(isinstance(history,list),'Run history must be a list')
    if state.get('episodes') and not history:
        # Preserve pre-upgrade state before it is replaced by the latest attempt.
        legacy_path=run_dir/'legacy.json'
        atomic_log(legacy_path,{key:value for key,value in state.items() if key!='run_history'})
        history.append({'run_id':'legacy','state':str(legacy_path),'status':state.get('status','unknown')})
    previous_run=state.get('run_id')
    state.update(run_id=run_id,previous_run_id=previous_run,run_state=str(run_dir/'state.json'),
                 run_result=str(run_dir/'result.json'),manifest_snapshot=str(run_dir/'manifest.json'),
                 status='running',started_at_utc=utc_now())
    if 'quality_delivery' in manifest:
        state['quality_delivery'] = quality_delivery(manifest)
    atomic_log(Path(state['manifest_snapshot']),manifest)
    state.pop('reconciliation_confirmed_for_run',None)
    history.append({'run_id':run_id,'state':state['run_state'],'result':state['run_result'],
                    'status':'running','started_at_utc':state['started_at_utc']})

    def save_state():
        state['updated_at_utc']=utc_now()
        history[-1].update(status=state['status'],updated_at_utc=state['updated_at_utc'])
        # Immutable across later runs, atomically refreshed only within this run.
        snapshot={key:value for key,value in state.items() if key!='run_history'}
        atomic_log(Path(state['run_state']),snapshot)
        atomic_log(state_path,state)

    if resume_after_reconciliation:
        state['native_reconciliation_required']=False
        state['reconciliation_confirmed_for_run']=True
    script_path=Path(__file__).resolve().with_name('resolve_edit.py')
    title=normalized_script_title(manifest['script_title'])

    # Compare the entire proposed batch before any native edit. Reservations
    # stay in memory; only verified builds commit actual music usage later.
    from music_reuse import audit_batch
    proposed=[]
    emotion_plan_bindings={}
    preflight_errors=[]
    context_entries = episodes
    if 'context_episodes' in manifest:
        # A repair sub-batch must keep the exact original whole-batch audit
        # context; recomputing only one episode could erase cross-episode cues.
        context_entries = validate_run_manifest(dict(manifest, episodes=manifest['context_episodes']))
        by_episode = {entry['episode']: entry for entry in context_entries}
        for entry in context_entries:
            candidate = read_json(entry['plan_path'])
            require(entry.get('plan_sha256') == plan_digest(candidate) and
                    candidate.get('script_title') == manifest['script_title'],
                    'Marker repair batch context plan changed')
        for entry in episodes:
            expected = by_episode.get(entry['episode'])
            require(expected is not None and path_key(expected['plan_path']) == path_key(entry['plan_path']) and
                    path_key(expected['checkpoint_path']) == path_key(entry['checkpoint_path']),
                    'Executed episode differs from marker repair batch context')
    for entry in context_entries:
        try:
            candidate=read_json(entry['plan_path'])
            require(isinstance(candidate,dict),'Music preflight plan is not an object')
            emotion_plan_bindings[entry['episode']]=plan_digest(candidate)
            proposed.append(dict(candidate,episode=entry['episode']))
        except Exception as error:
            preflight_errors.append({'episode':entry['episode'],'error':str(error)})
    state['music_preflight']=audit_batch(proposed)
    state['music_preflight']['unreadable_plans']=preflight_errors
    from emotion_sfx import audit_batch as audit_emotion_batch
    state['emotion_sfx_preflight']=audit_emotion_batch(proposed)
    state['emotion_sfx_preflight']['unreadable_plans']=preflight_errors
    state['emotion_sfx_preflight']['plan_bindings']=emotion_plan_bindings
    save_state()
    print(json.dumps({'stage':'batch_music_preflight',
        'status':state['music_preflight']['status'],
        'warnings':len(state['music_preflight']['warnings']),
        'errors':len(state['music_preflight']['errors'])+len(preflight_errors),
        'recorded':False},ensure_ascii=True),flush=True)
    print(json.dumps({'stage':'batch_emotion_sfx_preflight',
        'status':state['emotion_sfx_preflight']['status'],
        'warnings':len(state['emotion_sfx_preflight'].get('warnings',[])),
        'errors':len(state['emotion_sfx_preflight'].get('errors',[]))+len(preflight_errors),
        'pending':len(state['emotion_sfx_preflight'].get('pending',[])),
        'report_path':str(state_path),'recorded':False},ensure_ascii=True),flush=True)

    def run_child(arguments,log_path):
        return run_process([str(resolve_python),str(script_path),*arguments],log_path,float(timeout))

    def try_mark(entry,plan,reason,token):
        nonlocal barrier
        if isinstance(plan, dict):
            try:
                if quality_delivery(plan) == REPORT_ONLY:
                    return not_applicable_marker()
            except ValueError as error:
                return {'status': 'pending', 'reason': str(error)}
        if barrier or not isinstance(plan,dict):
            return {'status':'pending','reason':'native_reconciliation_required' if barrier else 'plan_unavailable'}
        if plan.get('script_title')!=manifest['script_title'] or not plan.get('project') or not plan.get('timeline'):
            return {'status':'pending','reason':'plan_identity_unavailable'}
        registry=load_project_registry(registry_path)
        if not script_binding(registry,manifest['script_title']):
            return {'status':'pending','reason':'script_project_not_registered'}
        key=hashlib.sha256(entry['episode'].encode('utf-8')).hexdigest()[:12]
        mark_args=['mark-failure','--project',plan['project'],'--timeline',plan['timeline'],
                   '--script-title',manifest['script_title'],'--project-registry',str(registry_path),
                   '--reason',reason[:500],'--token',token]
        mark_log=run_dir/(key+'_mark.json')
        # If execution is interrupted, recovery sees the exact pending log and
        # a reconciliation barrier before any additional native write.
        record=state['episodes'][entry['episode']]
        record['failure_marker']={'status':'running','run_log':str(mark_log),'run_id':run_id}
        state['native_reconciliation_required']=True
        save_state()
        report=run_child(mark_args,mark_log)
        if report.get('status')=='unknown' or report.get('reconcile_required'):
            barrier=True
            state['native_reconciliation_required']=True
        else:
            state['native_reconciliation_required']=barrier
        result=_last_json_line(report.get('stdout_tail'))
        if report.get('wrapper_exit_code')==0 and result.get('status')=='verified':
            return {'status':'verified','native':result,'run_log':report.get('log_path',str(mark_log)),
                    'run_id':run_id}
        return {'status':'pending','reason':result.get('reason') or report.get('outcome'),
                'run_log':report.get('log_path',str(mark_log)),'run_id':run_id}

    for entry in episodes:
        episode=entry['episode']
        key=hashlib.sha256(episode.encode('utf-8')).hexdigest()[:12]
        prior_record=state['episodes'].get(episode,{})
        record={'episode':episode,'plan_path':entry['plan_path'],
                'checkpoint_path':entry['checkpoint_path'],'run_id':run_id}
        if 'quality_delivery' in manifest:
            record['quality_delivery'] = quality_delivery(manifest)
        if prior_record.get('quality_marker_repair_attempts'):
            record['quality_marker_repair_attempts']=prior_record['quality_marker_repair_attempts']
        plan=None
        marker_before=None
        offline_error=None
        try:
            plan=read_json(entry['plan_path'])
            require(isinstance(plan,dict),'Episode plan JSON must be an object')
            if 'quality_delivery' in manifest:
                require(quality_delivery(plan) == quality_delivery(manifest), 'Plan quality delivery differs from batch')
            if 'quality_delivery' in plan:
                record['quality_delivery'] = quality_delivery(plan)
            record['plan_sha256']=plan_digest(plan)
            record['plan_snapshot']=str(run_dir/(key+'_plan.json'))
            atomic_log(Path(record['plan_snapshot']),plan)
            require(plan.get('script_title')==manifest['script_title'],
                    'Episode script_title differs from batch title')
            validate_plan(plan,allow_missing_media=True)
            validate_naming_contract(plan,load_project_registry(registry_path),episode=episode)
            if 'episode' in plan:
                require(canonical_episode(plan['episode'])==episode,'Plan episode differs from batch episode')
            from sound_story import validate_sound_story
            validate_sound_story(plan,required=True)
            if entry.get('marker_repair_only'):
                require(not record.get('quality_marker_repair_attempts'), 'Marker repair was already attempted once')
                marker_before=marker_repair_checkpoint(entry,plan,load_project_registry(registry_path))
                record['quality_marker_repair_attempts']=1
                record['quality_marker_repair']={'status':'running','scope':'existing_saved_timeline_recheck'}
        except Exception as error:
            offline_error=str(error)
        if offline_error:
            record.update(status='failed_offline',error=offline_error,
                          failure_marker={'status':'pending','reason':'batch_end_marker_flush'})
        elif barrier:
            record.update(status='deferred',reason='native_reconciliation_required',
                          failure_marker={'status':'pending','reason':'native_reconciliation_required'})
        elif not Path(resolve_python).is_file():
            record.update(status='deferred',reason='ResolvePython executable missing',
                          failure_marker={'status':'pending','reason':'native_host_unavailable'})
        else:
            args=['build','--plan',entry['plan_path'],'--output',entry['checkpoint_path'],
                  '--project-registry',str(registry_path),
                  '--emotion-sfx-batch-report',str(state_path),'--batch-episode',episode]
            build_log=run_dir/(key+'_build.json')
            record.update(status='running',run_log=str(build_log))
            state['episodes'][episode]=record
            state['native_reconciliation_required']=True
            save_state()
            report=run_child(args,build_log)
            record['run_log']=report.get('log_path',str(build_log))
            engine_result=_last_json_line(report.get('stdout_tail'))
            checkpoint={}
            checkpoint_error=None
            if Path(entry['checkpoint_path']).is_file():
                try:
                    checkpoint=read_json(entry['checkpoint_path'])
                    if not isinstance(checkpoint,dict):
                        checkpoint_error='Checkpoint JSON must be an object'
                        checkpoint={}
                    else:
                        require(quality_delivery(checkpoint) == quality_delivery(plan),
                                'Checkpoint quality delivery differs from accepted plan')
                        record['checkpoint_snapshot']=str(run_dir/(key+'_checkpoint.json'))
                        atomic_log(Path(record['checkpoint_snapshot']),checkpoint)
                except (OSError,ValueError,RuntimeError) as error: checkpoint_error=str(error)
            if (report.get('wrapper_exit_code')==0 and engine_result.get('status')=='episode_conflict' and
                    engine_result.get('no_edit_mutation_performed') is True):
                record.update(status='episode_conflict',error=engine_result.get('error','Episode needs reconciliation'),
                              code=engine_result.get('code'),details=engine_result.get('details',{}),
                              failure_marker={'status':'pending','reason':'batch_end_marker_flush'})
            elif (report.get('wrapper_exit_code')==0 and checkpoint_error is None and
                    checkpoint.get('status') in ('built','built_with_pending') and
                    checkpoint.get('plan_sha256')==plan_digest(plan) and
                    checkpoint.get('timeline')==plan['timeline']):
                record.update(status='built' if checkpoint['status']=='built' else 'pending_review',
                              project=checkpoint.get('project'),timeline=plan['timeline'],
                              pending_checks=checkpoint.get('pending_checks',[]),
                              warning_checks=checkpoint.get('warning_checks',[]),
                              quality_marker_flush=checkpoint.get('marker_flush',{}))
            elif (report.get('wrapper_exit_code')==0 and checkpoint_error is None and
                    checkpoint.get('status')=='incomplete' and
                    checkpoint.get('plan_sha256')==plan_digest(plan) and
                    checkpoint.get('timeline')==plan['timeline'] and
                    checkpoint.get('project_saved_after_error') is True):
                record.update(status='incomplete',error=checkpoint.get('error','Unknown edit error'),
                              project=checkpoint.get('project'),issues=checkpoint.get('issues',[]))
                record['pending_checks']=checkpoint.get('pending_checks',[])
                record['failure_marker']=checkpoint.get('failure_marker',{'status':'pending'})
            else:
                barrier=True
                state['native_reconciliation_required']=True
                record.update(status='reconcile_required',
                              error=checkpoint_error or checkpoint.get('error') or report.get('outcome') or 'Native state unknown',
                              failure_marker={'status':'pending','reason':'native_state_unknown'})
        # A native per-episode audit cannot see a later provisional episode.
        # Retain whole-batch decisions independently instead of losing them
        # when the child reports a locally clear, saved timeline.
        batch_emotion=state['emotion_sfx_preflight']
        from resolve_edit import emotion_sfx_pending_report
        batch_pending=emotion_sfx_pending_report(batch_emotion)['pending']
        rows=[]
        for index,row in enumerate(batch_pending):
            row=row if isinstance(row,dict) else {'message':str(row)}
            if row.get('episode') is not None and str(row['episode'])!=str(episode):
                continue
            rows.append({**row,'source':'emotion_sfx_batch',
                         'code':str(row.get('code','pending'))+':'+str(index),
                         'marker':not_applicable_marker() if quality_delivery(record) == REPORT_ONLY else
                                  {'status':'pending','reason':'native_batch_context_not_confirmed'}})
        if rows and not any(row.get('source')=='emotion_sfx_batch' for row in record.get('pending_checks',[])):
            record.setdefault('pending_checks',[]).extend(rows)
            if record['status']=='built':
                record['status']='pending_review'
        if entry.get('marker_repair_only') and marker_before is not None:
            if record['status'] in ('built','pending_review'):
                try:
                    repaired=marker_repair_checkpoint(entry,plan,load_project_registry(registry_path),marker_before)
                    verified_batch_pending(repaired,rows)
                    record['quality_marker_repair'].update(status='verified',saved_readback=True,
                        checkpoint_sha256=file_digest(entry['checkpoint_path']))
                except (OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
                    barrier=True
                    record.update(status='reconcile_required',error=str(error))
                    record['quality_marker_repair'].update(status='pending',reason=str(error))
            elif record['status']=='episode_conflict':
                record['quality_marker_repair'].update(status='conflict',no_edit_mutation_performed=True)
            else:
                record['quality_marker_repair'].update(status='pending',reason=record.get('error',record['status']))
        if quality_delivery(record) == REPORT_ONLY:
            if 'failure_marker' in record:
                record['failure_marker'] = not_applicable_marker()
            try:
                report_path = run_dir / (key + '_review.json')
                if record.get('status') in ('built', 'pending_review'):
                    saved_checkpoint = read_json(entry['checkpoint_path'])
                    persist_batch_review_report(record, saved_checkpoint, report_path)
                else:
                    persist_failure_report(record, report_path)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                # Filesystem/report problems do not authorize new native edits
                # or hide successful content. Keep delivery incomplete and
                # continue every other executable episode.
                record['quality_report'] = {'status': 'pending', 'quality_delivery': REPORT_ONLY, 'error': str(error)}
        state['episodes'][episode]=record
        state['status']='running'
        state['native_reconciliation_required']=barrier
        save_state()
    # One bounded retry can fill findings added after the child's saved report.
    # Reuse the engine's completed-checkpoint path: it checks fresh native UID
    # and content before touching review metadata, and cannot append story clips.
    for entry in episodes:
        record=state['episodes'][entry['episode']]
        if quality_delivery(record) == REPORT_ONLY:
            continue
        requested=[row for row in record.get('pending_checks',[]) if row.get('source')=='emotion_sfx_batch' and
                   row.get('marker',{}).get('reason')=='native_batch_context_not_confirmed']
        if (not requested or barrier or record.get('status') not in ('built','pending_review') or
                record.get('quality_marker_repair_attempts')):
            continue
        try:
            plan=read_json(entry['plan_path'])
            before=marker_repair_checkpoint(entry,plan,load_project_registry(registry_path))
            require(record.get('plan_sha256')==plan_digest(plan),'Marker repair plan changed since execution')
        except (OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
            record['quality_marker_repair']={'status':'not_attempted','reason':str(error)}
            save_state()
            continue
        key=hashlib.sha256(entry['episode'].encode('utf-8')).hexdigest()[:12]
        repair_log=run_dir/(key+'_quality.json')
        record['quality_marker_repair_attempts']=1
        record['quality_marker_repair']={'status':'running','run_log':str(repair_log),'run_id':run_id,
                                         'scope':'existing_saved_timeline_recheck'}
        state['native_reconciliation_required']=True
        save_state()
        report=run_child(['build','--plan',entry['plan_path'],'--output',entry['checkpoint_path'],
                          '--project-registry',str(registry_path),'--emotion-sfx-batch-report',str(state_path),
                          '--batch-episode',entry['episode']],repair_log)
        native=_last_json_line(report.get('stdout_tail'))
        if (report.get('wrapper_exit_code')==0 and native.get('status')=='episode_conflict' and
                native.get('no_edit_mutation_performed') is True):
            record.update(status='episode_conflict',error=native.get('error','Saved timeline requires reconciliation'),
                          code=native.get('code'),details=native.get('details',{}))
            record['quality_marker_repair'].update(status='conflict',no_edit_mutation_performed=True)
            state['native_reconciliation_required']=barrier
        else:
            try:
                require(report.get('wrapper_exit_code')==0 and report.get('status')!='unknown' and
                        not report.get('reconcile_required'),'Marker repair native state is unknown')
                repaired=marker_repair_checkpoint(entry,plan,load_project_registry(registry_path),before)
                verified_batch_pending(repaired,requested)
                record.update(status='pending_review' if repaired['status']=='built_with_pending' else 'built',
                              pending_checks=repaired.get('pending_checks',[]),
                              quality_marker_flush=repaired.get('marker_flush',{}))
                repaired_snapshot=run_dir/(key+'_quality_checkpoint.json')
                atomic_log(repaired_snapshot,repaired)
                record['quality_marker_repair'].update(status='verified',saved_readback=True,
                    checkpoint_sha256=file_digest(entry['checkpoint_path']),checkpoint_snapshot=str(repaired_snapshot))
                state['native_reconciliation_required']=barrier
            except (OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
                # An attempted native recheck may have saved changes even when
                # its final receipt is unreadable. Reconcile, never blind-retry.
                barrier=True
                record.update(status='reconcile_required',error=str(error))
                record['quality_marker_repair'].update(status='pending',reason=str(error))
                state['native_reconciliation_required']=True
        save_state()
    # Flush failure markers after all edits: earlier offline failures can now
    # use the project registered by a later successful episode.
    for entry in episodes:
        record=state['episodes'][entry['episode']]
        if quality_delivery(record) == REPORT_ONLY:
            continue
        marker=record.get('failure_marker')
        if (entry.get('marker_repair_only') or not marker or marker.get('status')!='pending' or
                record['status']=='deferred'):
            continue
        plan=None
        try: plan=read_json(entry['plan_path'])
        except (OSError,ValueError): pass
        token=hashlib.sha256((manifest_hash+':'+entry['episode']+':batch_failure').encode('utf-8')).hexdigest()[:16]
        record['failure_marker']=try_mark(entry,plan,record.get('error','Episode requires review'),token)
        save_state()
    records=state['episodes']
    state['status']='reconcile_required' if barrier else (
        'complete' if all(row['status']=='built' for row in records.values()) else
        'complete_with_pending' if all(row['status'] in ('built','pending_review') for row in records.values()) else
        'complete_with_errors')
    state['native_reconciliation_required']=barrier
    save_state()
    result={'status':state['status'],'state':str(state_path),'script_title':manifest['script_title'],
            'run_id':run_id,'run_state':state['run_state'],'run_result':state['run_result'],
            'completed_episodes':[e for e,row in records.items() if row['status']=='built'],
            'handoff_ready_episodes':[e for e,row in records.items() if review_handoff_ready(row)],
            'failed_episodes':[e for e,row in records.items() if row['status'] in ('failed_offline','incomplete','reconcile_required','episode_conflict')],
            'pending_review_episodes':[e for e,row in records.items() if row['status']=='pending_review'],
            'unresolved_checks':{e:row['pending_checks'] for e,row in records.items() if row.get('pending_checks')},
            'deferred_episodes':[e for e,row in records.items() if row['status']=='deferred'],
            'pending_markers':[e for e,row in records.items()
                               if quality_delivery(row) != REPORT_ONLY and (row.get('failure_marker',{}).get('status')=='pending' or
                               any(item.get('marker',{}).get('status')=='pending'
                                   for item in row.get('issues',[])+row.get('pending_checks',[])))],
            'pending_reports':[e for e,row in records.items() if quality_delivery(row) == REPORT_ONLY and
                               row.get('status') in ('built', 'pending_review') and not review_handoff_ready(row)],
            'native_reconciliation_required':barrier,'final_output_created':False}
    atomic_log(Path(state['run_result']),result)
    return result


def compact_batch_result(result,report_path=None):
    keys=('status','project','script_title','editor','state','run_id','run_state','run_result','completed_episodes','saved_episodes','handoff_ready_episodes','failed_episodes',
          'deferred_episodes','pending_review_episodes','pending_markers','pending_reports','native_reconciliation_required',
          'final_output_created','saved_reopened_verified')
    summary={key:result[key] for key in keys if key in result}
    unresolved=result.get('unresolved_checks',{})
    summary['unresolved_check_count']=sum(len(rows) for rows in unresolved.values())
    summary['pending_summary']=compact_pending_checks(row for rows in unresolved.values() for row in rows)
    summary['warning_count']=len(result.get('batch_warnings',[]))
    if report_path:
        summary['report_path']=str(Path(report_path).resolve())
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('schema', help='Print an example manifest; no Resolve connection')
    validate = sub.add_parser('validate', help='Validate source plans/checkpoints/files offline')
    validate.add_argument('--manifest', required=True)
    preflight = sub.add_parser('preflight', help='Check sources and target ownership using official read APIs; never imports')
    preflight.add_argument('--manifest', required=True)
    preflight.add_argument('--state', required=True)
    preflight.add_argument('--output', required=True)
    inspect = sub.add_parser('inspect', help='Check current native completed/pending structure without importing')
    inspect.add_argument('--manifest', required=True)
    inspect.add_argument('--state', required=True)
    inspect.add_argument('--output', required=True)
    grouped = sub.add_parser('group', help='Legacy DRT grouping, explicit split/output only')
    grouped.add_argument('--manifest', required=True)
    grouped.add_argument('--state', required=True)
    grouped.add_argument('--stop-after', type=int, help='Stop cleanly after N additional complete episodes; rerun same manifest to continue')
    grouped.add_argument('--user-requested-output',action='store_true')
    grouped.add_argument('--user-requested-split',action='store_true')
    running=sub.add_parser('run',help='Build independent episode timelines in one registered script project')
    running.add_argument('--manifest',required=True)
    running.add_argument('--resolve-python',required=True)
    running.add_argument('--state',required=True)
    running.add_argument('--timeout',type=float,default=900)
    running.add_argument('--project-registry')
    running.add_argument('--resume-after-reconciliation',action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'schema':
        result = schema_example()
    elif args.command == 'run':
        result=run_batch(read_json(args.manifest),args.resolve_python,args.state,args.timeout,
                         args.project_registry,args.resume_after_reconciliation)
    else:
        if args.command=='group':
            require(args.user_requested_output and args.user_requested_split,
                    'Legacy group needs explicit --user-requested-output and --user-requested-split')
        manifest = read_json(args.manifest)
        plans = validate_manifest(manifest)
        if args.command == 'validate':
            result = {'status': 'offline_validated', 'manifest_sha256': digest(manifest),
                      'editor': manifest['editor'], 'episodes': list(plans), 'native_state_checked': False}
        elif args.command == 'group':
            require(args.stop_after is None or args.stop_after > 0, '--stop-after must be positive')
            result = group(connect(), manifest, args.state, args.stop_after)
        else:
            state = read_json(args.state) if Path(args.state).exists() else None
            if state:
                validate_state(state, manifest)
            pm = connect().GetProjectManager()
            safe_current(pm)
            target = load_target(pm, manifest, state)
            if target:
                check_completed(target, manifest, plans, state, allow_pending=True)
            require(args.command != 'inspect' or target, 'No owned target to inspect')
            sources = inspect_sources(pm, manifest, plans) if args.command == 'preflight' else None
            result = {'status': 'preflight_passed' if sources else 'structure_checked',
                      'project': manifest['project'], 'editor': manifest['editor'],
                      'sources': sources, 'completed': state.get('completed', {}) if state else {},
                      'pending': state.get('pending') if state else None,
                      'pending_requires_reconciliation': bool(state and state.get('pending'))}
            write_json(args.output, result)
    if args.command=='schema':
        visible=result
    elif args.command in ('run','group'):
        report_path=Path(result['run_result']) if result.get('run_result') else Path(args.state).with_name(Path(args.state).stem+'_result.json')
        write_json(report_path,result)
        visible=compact_batch_result(result,report_path)
    else:
        visible=compact_batch_result(result,getattr(args,'output',None))
    print(json.dumps(visible,ensure_ascii=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
