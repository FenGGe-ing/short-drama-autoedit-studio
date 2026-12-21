"""Explicit Resolve normalization policy and bound native postprocess receipts.

Targets are API normalization targets, never clip fader values. This module does
not measure the final sum or claim isolated dialogue/listening approval.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import ntpath
import re


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_policy(plan):
    policy = plan.get('audio_normalization')
    if policy is None:
        return None
    if not isinstance(policy, dict) or set(policy) != {'schema_version', 'roles'} or policy['schema_version'] != 1:
        raise ValueError('audio_normalization requires schema_version=1 and roles')
    roles = policy['roles']
    if not isinstance(roles, dict) or set(roles) != {'original', 'music'}:
        raise ValueError('Normalize only original and music; SFX/tail retain their planned gains')
    for role, mode, grouping in [('original', 'Sample Peak Program', 'relative'), ('music', 'True Peak', 'independent')]:
        row = roles[role]
        if not isinstance(row, dict) or set(row) != {'normalization_mode', 'target_level', 'set_level_mode'}:
            raise ValueError('Normalization role requires mode, target and grouping')
        if row['normalization_mode'] != mode or row['set_level_mode'] != grouping:
            raise ValueError(role + ': unsupported normalization mode/grouping')
        if not _number(row['target_level']) or not -100 <= row['target_level'] <= 0:
            raise ValueError('Normalization target must be a finite level in -100..0')
    for row in plan.get('audio', []):
        if row.get('role') in roles:
            if row.get('gain_db') != 0 or row.get('properties', {}).get('AudioVolume', 0) != 0:
                raise ValueError('Normalized roles require explicit gain_db=0 before native processing')
            if row.get('enabled') is False or row.get('mute') is True:
                raise ValueError('Normalized selected audio must remain enabled and audible')
    return copy.deepcopy(policy)


def _path(value):
    return ntpath.normcase(ntpath.normpath(value))


def _sha256(path):
    from source_hash_cache import sha256
    return sha256(path)


def _content_hashes(rows):
    result={}
    for _,row in rows:
        path=row['path']
        if _path(path) not in result:result[_path(path)]=_sha256(path)
    return result


def _uid(obj):
    value = obj.GetUniqueId()
    if not isinstance(value, str) or not value:
        raise ValueError('Native identity missing')
    return value


def _gain(item):
    value = item.GetProperties().get('AudioVolume')
    if not _number(value) or not -100 <= value <= 30:
        raise ValueError('Native AudioVolume is unavailable or outside supported range')
    return value


def native_items(timeline, plan):
    """Exact one-to-one audio mapping; capture physical anchors for persistence."""
    result = []
    seen = set()
    origin = timeline.GetStartFrame()
    for index, row in enumerate(plan.get('audio', [])):
        span = row.get('duration')
        if type(span) is not int:
            span = math.floor((row['out']-row['in'])*plan['fps']/row['source_fps']+1e-7)
        candidates = []
        getter=getattr(timeline,'GetItemListInTrack',None)
        raw=getter('audio',row.get('track',1)) if callable(getter) else timeline.GetItemsInTrack('audio',row.get('track',1))
        for item in (raw.values() if isinstance(raw,dict) else raw or []):
            pool = item.GetMediaPoolItem()
            path = pool.GetClipProperty('File Path') if pool else None
            if (path and _path(path) == _path(row['path']) and item.GetStart() == origin+row['at']
                    and item.GetEnd()-item.GetStart() == span):
                candidates.append((item, pool, path))
        if len(candidates) != 1:
            raise ValueError('Audio normalization needs one exact native item for audio index '+str(index))
        item, pool, path = candidates[0]
        from native_media_preflight import _source_facts, match_native_range_duration
        from resolve_edit import checked_physical_source_bounds
        facts=_source_facts(pool.GetClipProperty())
        if facts['start'] is None or facts['out'] is None or facts['conflicting_bounds']:
            raise ValueError('Native physical source bounds are unavailable or conflicting')
        measured=match_native_range_duration(row,plan['fps'],plan.get('native_range_duration_evidence',[]))
        try:
            physical=checked_physical_source_bounds(item,facts,segment=None if measured else row,
                                                    timeline_fps=plan['fps'])
        except RuntimeError as error:
            raise ValueError('Native physical source differs from planned range or safe source bounds: '+str(error)) from error
        # Keep the exact native anchors for the saved receipt. A mixed-rate
        # boundary tick is already exclusive, including on embedded sound.
        begin=physical.get('raw_start',physical['start'])
        end=physical.get('raw_end',physical.get('end_exclusive',physical['end_inclusive']))
        physical_out=physical.get('end_exclusive',physical['end_inclusive']+1)
        if abs(physical['start']-row['in'])>1 or abs(physical_out-row['out'])>1:
            raise ValueError('Native physical source differs from planned range or safe source bounds')
        speed=item.GetSpeed()
        if not isinstance(speed,dict) or speed.get('Percentage')!=100:
            raise ValueError('Normalization requires the unchanged 100% source playback')
        if measured and (begin!=row['in'] or physical_out!=row['out'] or span!=measured['duration']):
            raise ValueError('Exact measured native source range/duration differs')
        uid = _uid(item)
        if uid in seen:
            raise ValueError('Native audio item is bound to more than one planned segment')
        seen.add(uid)
        result.append((item, {'audio_index': index, 'role': row.get('role'), 'item_uid': uid,
            'media_uid': _uid(pool), 'path': path, 'track': row.get('track', 1),
            'source_start': begin, 'source_end': end,
            'source_endpoint_convention':physical['endpoint_convention'],
            'native_source_start':facts['start'],'native_source_out':facts['out'],
            'timeline_start': item.GetStart(), 'timeline_end': item.GetEnd(),
            'plan_audio_digest': plan_digest(row), 'gain_enabled':item.GetProperties().get('AudioVolumeEnabled'), 'gain_db': _gain(item)}))
    return result


def apply_native_normalization(resolve, project, timeline, plan):
    policy = validate_policy(plan)
    if policy is None:
        return {'status': 'not_required'}
    receipt = {'schema_version': 1, 'status': 'pending', 'plan_digest': plan_digest(plan),
        'policy': policy, 'project_uid': _uid(project), 'timeline_uid': _uid(timeline),
        'groups': [], 'items': [], 'after_reopen_verified': False,
        'actual_mix_verified': False, 'isolated_dialogue_verified': False, 'listening_approval': False}
    try:
        modes = timeline.GetNormalizeAudioModes()
        if not callable(getattr(timeline, 'NormalizeAudioLevel', None)):
            raise ValueError('NormalizeAudioLevel API unavailable')
        constants = {name: getattr(resolve, 'NORMALIZE_AUDIO_SET_LEVEL_'+name.upper()) for name in ('relative', 'independent')}
        if any(not _number(value) for value in constants.values()):
            raise ValueError('Native normalization grouping constants unavailable')
        receipt['runtime_set_level_constants'] = constants
        selected = native_items(timeline, plan)
        identities=_content_hashes(selected)
        receipt['items'] = [dict(row, before_gain_db=row['gain_db'],source_sha256=identities[_path(row['path'])]) for _, row in selected]
        for _,row in selected:
            from native_media_preflight import match_native_range_duration
            segment=plan['audio'][row['audio_index']]
            measured=match_native_range_duration(segment,plan['fps'],plan.get('native_range_duration_evidence',[]))
            if measured and identities[_path(row['path'])]!=measured['sha256']:
                raise ValueError('Exact measured source content identity changed before normalization')
        for role, options in policy['roles'].items():
            if options['normalization_mode'] not in modes:
                raise ValueError('Requested native normalization mode unavailable')
            members = [(item, row) for item, row in selected if row['role'] == role]
            if not members:
                continue
            if any(abs(row['gain_db']) > 0.01 for _, row in members):
                raise ValueError('Normalization baseline is not the planned zero fader')
            if any(row['gain_enabled'] is not True for _,row in members):
                raise ValueError('Normalized AudioVolume must be enabled')
            native_options = {'normalizationMode': options['normalization_mode'],
                'targetLevel': options['target_level'], 'setLevelMode': constants[options['set_level_mode']]}
            group = {'role': role, 'audio_indices': [r['audio_index'] for _, r in members],
                'options': native_options, 'api_returned': False}
            receipt['groups'].append(group)
            group['api_returned'] = timeline.NormalizeAudioLevel([i for i, _ in members], native_options) is True
            if not group['api_returned']:
                raise ValueError('Native normalization returned failure for '+role)
        for (item, _), row in zip(selected, receipt['items']):
            row['after_gain_db'] = _gain(item)
            if row['role'] in policy['roles'] and item.GetProperties().get('AudioVolumeEnabled') is not True:
                raise ValueError('Normalization AudioVolume disabled after API call')
            row.pop('gain_db')
            if row['role'] not in policy['roles'] and abs(row['before_gain_db']-row['after_gain_db']) > 0.01:
                raise ValueError('Native normalization changed a preserved SFX/tail gain')
        voice = [r['after_gain_db']-r['before_gain_db'] for r in receipt['items'] if r['role']=='original']
        if voice and max(voice)-min(voice) > 0.11:
            raise ValueError('Relative Program did not preserve one common original-audio gain delta')
        receipt['status'] = 'applied'
    except Exception as error:
        receipt['status'] = 'incomplete' if any(g['api_returned'] for g in receipt['groups']) else 'pending'
        receipt['reason'] = str(error)
        for item,row in zip(locals().get('selected', []),receipt['items']):
            try:
                row['after_gain_db']=_gain(item[0]);row.pop('gain_db',None)
            except Exception:pass
    return receipt


def inspect_audio_normalization(plan, receipt=None, project_uid=None, timeline_uid=None, require_reopen=True):
    try:
        policy = validate_policy(plan)
        if policy is None:
            return {'status': 'not_required', 'issues': []}
        if not isinstance(receipt, dict) or receipt.get('status') != 'applied':
            return {'status': 'pending', 'issues': [{'severity':'pending','code':'audio_normalization_unverified',
                'message':'Explicit policy needs a successfully applied and reopened native receipt'}]}
        if (receipt.get('schema_version') != 1 or receipt.get('plan_digest') != plan_digest(plan)
                or receipt.get('policy') != policy or not receipt.get('project_uid') or not receipt.get('timeline_uid')):
            raise ValueError('Normalization receipt plan/policy/identity binding changed')
        if project_uid is not None and project_uid != receipt['project_uid']:
            raise ValueError('Normalization project identity changed')
        if timeline_uid is not None and timeline_uid != receipt['timeline_uid']:
            raise ValueError('Normalization timeline identity changed')
        rows=receipt.get('items', [])
        if len(rows)!=len(plan.get('audio', [])) or [r.get('audio_index') for r in rows]!=list(range(len(rows))):
            raise ValueError('Normalization receipt lacks exact audio segment coverage')
        for row,audio in zip(rows,plan.get('audio', [])):
            if (row.get('plan_audio_digest')!=plan_digest(audio) or row.get('role')!=audio.get('role')
                    or not row.get('item_uid') or not row.get('media_uid')
                    or not isinstance(row.get('source_sha256'),str) or not re.fullmatch('[0-9a-f]{64}',row['source_sha256'])
                    or not _number(row.get('before_gain_db')) or not _number(row.get('after_gain_db'))
                    or not -100 <= row['after_gain_db'] <= 30):
                raise ValueError('Normalization item proof is malformed or changed')
            expected=audio.get('properties',{}).get('AudioVolume',audio.get('gain_db',0))
            if abs(row['before_gain_db']-expected)>0.01:
                raise ValueError('Normalization receipt baseline differs from planned gain')
            if audio.get('role') not in policy['roles'] and abs(row['after_gain_db']-expected)>0.01:
                raise ValueError('Preserved SFX/tail gain changed')
        groups=receipt.get('groups', [])
        if len({g.get('role') for g in groups})!=len(groups) or any(g.get('role') not in policy['roles'] for g in groups):
            raise ValueError('Unexpected/duplicate normalization groups')
        for role,options in policy['roles'].items():
            indices=[i for i,a in enumerate(plan.get('audio',[])) if a.get('role')==role]
            actual=[g for g in groups if g.get('role')==role]
            if not indices:
                if actual:raise ValueError('Unexpected normalization group')
                continue
            if len(actual)!=1 or actual[0].get('audio_indices')!=indices or actual[0].get('api_returned') is not True:
                raise ValueError('Normalization API call proof/whole-role coverage missing')
            native_options=actual[0].get('options',{})
            native_constant=receipt.get('runtime_set_level_constants',{}).get(options['set_level_mode'])
            if native_options.get('normalizationMode')!=options['normalization_mode'] or native_options.get('targetLevel')!=options['target_level'] or not _number(native_constant) or native_options.get('setLevelMode')!=native_constant:
                raise ValueError('Normalization options changed')
        voice=[r['after_gain_db']-r['before_gain_db'] for r in rows if r['role']=='original']
        if voice and max(voice)-min(voice)>0.11:
            raise ValueError('Program relative level preservation changed')
        if require_reopen and receipt.get('after_reopen_verified') is not True:
            return {'status':'pending','issues':[{'severity':'pending','code':'audio_normalization_reopen_pending',
                'message':'Normalize API success still needs saved project reopen readback'}]}
        return {'status':'verified','issues':[]}
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        return {'status':'invalid','issues':[{'severity':'error','code':'audio_normalization_invalid','message':str(error)}]}


def verify_native_normalization(project, timeline, plan, receipt, source_hashes=None):
    report=inspect_audio_normalization(plan,receipt,_uid(project),_uid(timeline),require_reopen=False)
    if report['status']!='verified':return report
    try:
        actual=native_items(timeline,plan)
        hashes=_content_hashes(actual) if source_hashes is None else {_path(p):v for p,v in source_hashes.items()}
        for (_, current), saved in zip(actual,receipt['items']):
            expected={k:v for k,v in saved.items() if k not in ('before_gain_db','after_gain_db','source_sha256')}
            gain=current.pop('gain_db')
            if current!=expected or abs(gain-saved['after_gain_db'])>0.01 or hashes.get(_path(current['path']))!=saved['source_sha256']:
                raise ValueError('Saved normalization item identity/range/gain changed')
        return {'status':'verified','issues':[]}
    except Exception as error:
        return {'status':'invalid','issues':[{'severity':'error','code':'audio_normalization_native_changed','message':str(error)}]}
