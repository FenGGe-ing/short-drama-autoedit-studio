"""Pre-append recovery for optional editorial effects, shared by both Resolve writers."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import clips
from .state import check, check_cancel, write

APP_DIR = Path(__file__).resolve().parents[2]
RECEIPT = '音效导入核对.json'


def _same_recording(spec, path):
    from local_evidence import file_state
    name = str(path)
    result = dict(spec, path=name, library_source=name,
                  sfx_source_version=dict(spec['sfx_source_version'], path=name, state=list(file_state(path))))
    if 'library_provenance' in spec:
        result['library_provenance'] = dict(spec['library_provenance'], path=name)
    return result


def _alternatives(job, spec, assets):
    """Never reinterpret a filename, a manual selection or an unrecognized older plan."""
    from sfx_favorites import collection
    digest = spec.get('library_sha256')
    if not digest or (spec.get('sfx_source_version') or {}).get('sha256') != digest:
        return
    original = next((a for a in collection()['favorites'] if a['sha256'] == digest), None)
    if not original:
        return
    for asset in assets:
        if asset['sha256'] == digest and clips.file_key(asset['path']) != clips.file_key(spec['path']):
            yield 'bundled', asset
    if (job.get('sfx_file') or job.get('_library_sources', {}).get('sfx') == 'manual'
            or not spec.get('sfx_editorial') or spec.get('effect_family') != original['family']
            or type(spec.get('attack_frame')) is not int or spec.get('strength') not in (1, 2, 3)):
        return
    # Keep the editorial purpose, including semantic distinctions such as joy vs threat.
    similar = [a for a in assets if a['sha256'] != digest and a['family'] == original['family']
               and a['intent'] == original['intent'] and a['strength'] <= max(2, original['strength'])
               and spec.get('event_type') in a['uses'] and a['id'] != 'hit_title']
    for asset in sorted(similar, key=lambda a: (abs(a['strength']-original['strength']),
                                               abs(a['peak_ms']-original['peak_ms'])))[:2]:
        yield 'similar', asset


def _candidate(job, work, spec, mode, asset, others, context):
    from sfx_favorites import verify_output
    if mode == 'bundled':
        candidate = _same_recording(spec, asset['path'])
    else:
        if not context.get('dialogue_segments') or not context.get('timeline_frames'):
            return None
        from editorial_audio import import_replacement
        from isolation_sound import source_effects
        candidate = import_replacement(job, spec, asset)
        if not candidate:
            return None
        # Recheck dialogue, other attacks, mix headroom and gain at the original
        # frame. Keep the initial source-check receipt intact for failed attempts.
        with TemporaryDirectory(dir=work) as scratch:
            plan = dict(context, audio=[candidate, *others])
            candidate = source_effects(job, Path(scratch), plan).get(0)
        if not candidate:
            return None
    verify_output({'sfx_candidates':[asset]}, [candidate])
    clips.check_original_effect(candidate)
    return candidate


def _too_short(spec, source):
    # The two-frame allowance for whole-file duration never authorizes a trim
    # beyond the actual last addressable frame. Check each use independently.
    if source.get('file_duration_s') is None:
        return False
    return (spec['source_out_s'] > source['file_duration_s'] + 1e-6
            or clips.source_frame(spec['source_out_s'], source['fps']) > source['out'])


def prepare(job, work, specs, library, load, context):
    """Return one slot per input spec. None is an explicit, logged omission."""
    optional = {clips.file_key(s['path']): None for s in specs
                if s.get('role') == 'sfx' and s.get('sfx_reference') == 'original'}
    for spec in specs:
        if spec.get('sfx_reference') != 'original':
            optional.pop(clips.file_key(spec['path']), None)
    sources, facts = load(specs, library, optional)
    failed = {k:reason for k,reason in optional.items() if reason}
    issues = {}
    for index, row in enumerate(specs):
        key = clips.file_key(row['path'])
        if key in failed:
            issues[index] = failed[key]
        elif key in optional and _too_short(row, facts[key]):
            issues[index] = '音效选段末帧超出达芬奇可读范围'
    if not issues:
        return sources, facts, specs, []

    from sfx_favorites import assets, bundled
    check_cancel(job, work)
    catalog = list(assets({'sfx_candidates':bundled(APP_DIR)}))
    accepted = [s if i not in issues else None for i,s in enumerate(specs)]
    events = []
    for index, reason in issues.items():
        original = specs[index]
        key = clips.file_key(original['path'])
        check_cancel(job, work)
        frame = original.get('attack_frame', round(original['record_start_s']*25))
        event = dict(frame=frame, original=str(original['path']), reason=reason, attempts=[], action='skip')
        for mode, asset in _alternatives(job, original, catalog):
            replacement = clips.file_key(asset['path'])
            if replacement in failed:
                continue
            check_cancel(job, work)
            attempt = dict(mode=mode, number=asset['number'])
            event['attempts'].append(attempt)
            try:
                candidate = _candidate(job, work, original, mode, asset,
                                       [row for row in accepted if row is not None], context)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                attempt['reason'] = str(error)[:180]
                continue
            if candidate is None:
                attempt['reason'] = '原落点、对白或混音核对未通过'
                continue
            proof = library[key]
            verified = clips.library_identities([candidate], proof['project_uid'], proof['timeline_uid'])
            if replacement not in sources:
                rejected = {replacement:None}
                extra, details = load([candidate], verified, rejected)
                if rejected[replacement]:
                    failed[replacement] = attempt['reason'] = rejected[replacement]
                    continue
                uid = extra[replacement].GetUniqueId()
                check(uid and all(item.GetUniqueId() != uid for item in sources.values()),
                      '替补音效的媒体池身份与已核对素材冲突')
                sources.update(extra)
                facts.update(details)
            identity = facts[replacement].get('library_identity')
            check(identity and identity['sha256'] == candidate['library_sha256'], '替补音效原件身份不符')
            if _too_short(candidate, facts[replacement]):
                attempt['reason'] = '替补选段超出达芬奇可读范围'
                continue
            accepted[index] = candidate
            event.update(action=mode, selected=candidate['path'], number=asset['number'])
            break
        if event['action'] == 'skip':
            result = '没有可安全使用的替补，已跳过该音效'
        else:
            label = '随包同款' if event['action'] == 'bundled' else '同类精选'
            result = f"已改用{label} {Path(event['selected']).name}"
        event['message'] = f"{frame/25:.2f} 秒  {Path(original['path']).name}  {result}"
        print(f"音效导入核对 · {event['reason']} · {event['message']}", flush=True)
        events.append(event)
    write(Path(work)/RECEIPT, dict(events=events))
    return sources, facts, accepted, events
