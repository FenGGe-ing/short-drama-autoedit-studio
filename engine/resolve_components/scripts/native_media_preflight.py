"""Read-only checks of imported source anchors before any timeline is created.

Callers capture complete GetClipProperty() dictionaries, including reused items.
This module performs no Resolve calls, filename inference, clamping or retiming.
Plan source ranges are half-open; native Start/End are inclusive frame anchors.
"""
from __future__ import annotations

from fractions import Fraction
import math
import ntpath
import re


def _path(value):
    return ntpath.normcase(ntpath.normpath(value)).casefold()


def _integer(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value)
    return None


def _rate(value):
    if isinstance(value, bool):
        return None
    try:
        result = Fraction(str(value).strip())
        return result if result > 0 else None
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def normalize_native_range_durations(value):
    """Validate optional exact measured ranges without extrapolating FPS rules."""
    if not isinstance(value, list):
        raise ValueError('native_range_durations must be an array')
    result, seen = [], set()
    for raw in value:
        if not isinstance(raw, dict):
            raise ValueError('Native range duration fact must be an object')
        row = dict(raw)
        if row.get('origin') != 'native' or row.get('api_end_convention') != 'exclusive':
            raise ValueError('Native range requires independent native exclusive-end observations')
        for field in ('path', 'evidence_path', 'source_verification_path'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError('Native range fact needs '+field)
        for field in ('sha256', 'evidence_sha256', 'source_verification_sha256'):
            if not isinstance(row.get(field), str) or not re.fullmatch(r'[0-9a-f]{64}', row[field]):
                raise ValueError('Native range fact needs exact '+field)
        if (any(type(row.get(field)) is not int for field in ('in','out','duration','record_at')) or
                not 0 <= row['in'] < row['out'] or row['duration'] <= 0 or row['record_at'] < 0):
            raise ValueError('Native range needs positive integer source/duration and explicit record_at')
        if not _rate(row.get('source_fps')) or not _rate(row.get('timeline_fps')):
            raise ValueError('Native range needs independently bound positive frame rates')
        if row.get('media_types') not in (['video','audio'], ['audio','video']):
            raise ValueError('Native range needs matching video and source-audio observations')
        identity = native_range_key(row)
        if identity in seen:
            raise ValueError('Duplicate exact native range duration fact')
        seen.add(identity);result.append(row)
    return result


def native_range_key(row, timeline_fps=None):
    return (_path(row.get('path','')), _rate(row.get('source_fps')),
            _rate(row.get('timeline_fps') if timeline_fps is None else timeline_fps),
            row.get('in'), row.get('out'), row.get('record_at') if timeline_fps is None else row.get('at'))


def match_native_range_duration(row, timeline_fps, records):
    identity = native_range_key(row, timeline_fps)
    return next((record for record in records if native_range_key(record)==identity), None)


def _tc_frames(value, fps):
    if not isinstance(value, str) or fps is None:
        return None
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2})([:;])(\d{2,3})", value.strip())
    if not match:
        return None
    h,m,s,separator,f=match.groups()
    hour,minute,second,frame=map(int,(h,m,s,f))
    nominal=round(fps)
    if minute >= 60 or second >= 60 or frame >= nominal:
        return None
    minutes=hour*60+minute
    count=(minutes*60+second)*nominal+frame
    if separator==';':
        if nominal not in (30,60,120) or abs(fps-Fraction(nominal*1000,1001))>Fraction(1,100):
            return None
        drop=nominal//15
        if minute%10 and second==0 and frame<drop:
            return None
        count-=drop*(minutes-minutes//10)
    return count


def _media_kind(properties):
    format_name = str(properties.get('Format', '')).strip().casefold()
    media_type = str(properties.get('Type', '')).strip().casefold()
    if format_name in {'png', 'jpeg', 'jpg', 'bmp', 'tiff', 'tif', 'exr', 'dpx'}:
        # An image sequence is ordinary multi-frame media, not a single still.
        count = _integer(properties.get('Frames'))
        start, end = _integer(properties.get('Start')), _integer(properties.get('End'))
        if count == 1 or (start is not None and end == start):
            return 'still'
        if count is not None and count > 1:
            return 'video'
    if media_type in {'still', 'image', 'still image', '静帧', '图像', '图片'}:
        return 'still'
    if media_type in {'audio', '音频'} or format_name in {'wave', 'wav', 'mp3', 'aiff', 'flac'}:
        return 'audio'
    if properties.get('Audio Codec') and not properties.get('Video Codec'):
        return 'audio'
    return 'video'


def _source_facts(properties):
    fps = _rate(properties.get('FPS'))
    start, end, frames = (_integer(properties.get(field)) for field in ('Start', 'End', 'Frames'))
    kind = _media_kind(properties)
    duration = _tc_frames(properties.get('Duration'), fps)
    # Audio source-frame coordinates are relative to the media, not its timecode
    # label. Resolve exposes no Start/End/Frames for many WAV/MP3 items; its native
    # Duration at native FPS is still an addressable half-open range from zero.
    # Never use Start TC as a numeric source offset (video may label TC=01h too).
    if start is None and kind == 'audio' and duration is not None:
        start = 0
    counts = []
    if start is not None and end is not None and end >= start:
        counts.append(('Start/End', end - start + 1))
    if frames is not None and frames > 0:
        counts.append(('Frames', frames))
    if duration is not None and duration > 0:
        counts.append(('Duration', duration))
    # Native audio Duration is authoritative when no frame count is exposed;
    # whole addressable frames must not be rounded up from ffprobe seconds.
    conflict = len({count for _, count in counts}) > 1
    count = counts[0][1] if counts and not conflict else None
    return {'media_kind': kind, 'fps': float(fps) if fps else None,
            'start': start, 'out': start + count if start is not None and count else None,
            'bounds_evidence': [name for name, _ in counts], 'conflicting_bounds': conflict}


def inspect_native_media_plan(plan, properties_by_path=None, *, source_hashes=None):
    """Return ready/pending/invalid and located issues, without changing inputs.

    properties_by_path is {actual_path: full_native_properties}, or values wrapped
    as {'properties': full_native_properties}. No plan-authored source metadata is
    accepted as a replacement. Omission is an offline check with pending bounds.
    Every non-ready result prevents new timeline construction; pending facts may
    be recaptured without revising valid source ranges. This generic executor has
    no still-hold/retime adapter: explicit long holds must be normalized first.
    """
    issues, checked, indexed = [], [], {}
    if not isinstance(plan, dict):
        return {'status': 'invalid', 'issues': [{'severity': 'error', 'code': 'native_media_plan_invalid',
                                               'message': 'Plan must be an object'}], 'sources': []}
    if properties_by_path is not None and not isinstance(properties_by_path, dict):
        return {'status': 'invalid', 'issues': [{'severity': 'error', 'code': 'native_media_properties_invalid',
                                               'message': 'Native properties must be a mapping by actual path'}], 'sources': []}
    for path, properties in (properties_by_path or {}).items():
        if isinstance(path, str):
            indexed.setdefault(_path(path), []).append(properties)
    timeline_fps = _rate(plan.get('fps'))
    try:
        range_records=normalize_native_range_durations(plan.get('native_range_duration_evidence',[]))
    except ValueError as error:
        issues.append({'severity':'error','code':'native_range_duration_evidence_invalid','message':str(error)})
        range_records=[]
    if source_hashes is not None and not isinstance(source_hashes,dict):
        issues.append({'severity':'error','code':'native_range_duration_hashes_invalid','message':'Current source hashes must be a mapping'})
        source_hashes={}
    hashes={_path(path):value for path,value in (source_hashes or {}).items() if isinstance(path,str)}
    used_ranges={}
    for kind in ('video', 'audio'):
        rows = plan.get(kind, [])
        if not isinstance(rows, list):
            issues.append({'severity': 'error', 'code': 'native_media_plan_invalid',
                           'kind': kind, 'message': 'Segments must be a list'})
            continue
        for index, row in enumerate(rows):
            located = {'kind': kind, 'index': index, 'path': row.get('path') if isinstance(row, dict) else None,
                       'at': row.get('at', 0) if isinstance(row, dict) else 0}

            def issue(code, message, severity='pending'):
                issues.append({**located, 'severity': severity, 'code': code, 'message': message})

            if not isinstance(row, dict) or not isinstance(row.get('path'), str) or not row['path'].strip():
                issue('native_media_plan_invalid', 'Segment requires an actual source path', 'error')
                continue
            begin, out, rate = row.get('in'), row.get('out'), _rate(row.get('source_fps'))
            if type(begin) is not int or type(out) is not int or not 0 <= begin < out:
                issue('native_media_range_invalid', 'Source range must be nonnegative integer half-open frames', 'error')
                continue
            converted = math.floor((out - begin) * timeline_fps / rate) if rate and timeline_fps else None
            expected = row.get('duration', converted)
            measured=match_native_range_duration(row,plan.get('fps'),range_records)
            if measured:
                used_ranges.setdefault(native_range_key(measured),set()).add(kind)
                if expected!=measured['duration']:
                    issue('native_range_duration_mismatch',
                          f"Requested {expected} timeline frames differs from measured exact-range {measured['duration']}; recompile the complete plan",'error')
                current_hash=hashes.get(_path(row['path']))
                if current_hash is None:
                    issue('native_range_duration_source_hash_unverified','Capture the current source SHA256 for the exact measured range')
                elif current_hash!=measured['sha256']:
                    issue('native_range_duration_source_changed','Current source bytes differ from independent range-duration evidence','error')
            if expected is not None and (type(expected) is not int or expected <= 0):
                issue('native_media_duration_invalid', 'Timeline duration must be positive integer frames', 'error')
            elif converted is not None and expected is not None and abs(expected - converted) > 2:
                issue('native_media_duration_unsupported', 'Requested duration requires a hold/retime adapter; generic append cannot execute it', 'error')
            if not rate or not timeline_fps:
                issue('native_media_fps_unverified', 'Source or timeline frame rate is unknown')
            candidates = indexed.get(_path(row['path']), [])
            if not candidates:
                issue('native_media_bounds_unverified', 'Capture imported/reused source properties before timeline creation')
                continue
            if len(candidates) != 1:
                issue('native_media_path_ambiguous', 'More than one native source property record matches the actual path', 'error')
                continue
            properties = candidates[0]
            if isinstance(properties, dict) and 'properties' in properties:
                properties = properties['properties']
            if not isinstance(properties, dict):
                issue('native_media_bounds_unverified', 'Complete native source properties are unavailable')
                continue
            actual_path = properties.get('File Path')
            if actual_path and (not isinstance(actual_path, str) or _path(actual_path) != _path(row['path'])):
                issue('native_media_path_mismatch', 'Imported/reused item File Path differs from the planned source', 'error')
                continue
            facts = _source_facts(properties)
            checked.append({**located, **facts,**({'native_range_duration':measured} if measured else {})})
            if facts['fps'] is not None and rate and abs(Fraction(str(facts['fps'])) - rate) >= Fraction(1, 1000):
                issue('native_media_fps_mismatch', 'Native FPS differs from the planned source FPS', 'error')
            elif facts['fps'] is None:
                issue('native_media_fps_unverified', 'Native FPS is unavailable; do not guess a timecode rate')
            if facts['conflicting_bounds']:
                issue('native_media_bounds_conflicting', 'Native Start/End, Frames and Duration disagree; recapture the source facts')
            elif facts['start'] is None or facts['out'] is None:
                issue('native_media_bounds_unverified', 'Native source start and complete addressable frame range are unknown')
            elif begin < facts['start'] or out > facts['out']:
                issue('native_media_source_out_of_bounds',
                      f"Requested [{begin}, {out}) is outside native [{facts['start']}, {facts['out']}); revise with explicit source evidence", 'error')
            if facts['media_kind'] == 'still' and converted is not None and expected is not None and expected != converted:
                # Even a one/two-frame hold is not mixed-FPS endpoint rounding.
                issue('native_media_still_hold_unsupported', 'Still hold duration lacks a verified native hold adapter; normalize to verified video first', 'error')
    for measured in range_records:
        if used_ranges.get(native_range_key(measured)) != set(measured['media_types']):
            issues.append({'severity':'error','code':'native_range_duration_binding_mismatch',
                           'path':measured['path'],'message':'Exact measured path/FPS/source range/record_at no longer matches this plan'})
    status = 'invalid' if any(row['severity'] == 'error' for row in issues) else 'pending' if issues else 'ready'
    return {'schema_version': 1, 'status': status, 'issues': issues, 'sources': checked,
            'meaning': 'Native source executability only; no creative or listening verdict.'}
