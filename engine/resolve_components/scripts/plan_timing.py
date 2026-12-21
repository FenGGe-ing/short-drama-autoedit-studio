"""Compile a whole plan once; execution verifies the local receipt without AI.

Timeline positions are seconds by default in the input plan; source in/out are
native source frames. Explicit input_units.timeline='frames' supports verified
native anchors. Facts are separately captured from native/explicit settings.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path
import sys

# The isolated portable runtime does not add the script directory.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing import number, seconds_to_frame
from native_media_preflight import (normalize_native_range_durations, native_range_key,
                                    match_native_range_duration, _source_facts)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def key(path):
    return os.path.normcase(str(Path(path).resolve())).casefold()


def _rate(fact, origins, label):
    if not isinstance(fact, dict) or fact.get('origin') not in origins:
        raise ValueError(label + ': requires independently captured origin')
    fps = fact.get('fps')
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(label + ': frame rate is unknown; keep this plan as a draft')
    if not isinstance(fact.get('evidence'), str) or not fact['evidence'].strip():
        raise ValueError(label + ': evidence of the setting is missing')
    return fps


def validate_native_range_documents(record):
    """Check local independently captured observations, never read source media."""
    documents = {}
    for name in ('evidence', 'source_verification'):
        path = Path(record[name+'_path'])
        if not path.is_absolute() or str(path).startswith(('\\\\', '//')):
            raise ValueError('Native range evidence documents must be local absolute paths')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record[name+'_sha256']:
            raise ValueError('Native range '+name+' document changed')
        documents[name] = json.loads(data.decode('utf-8-sig'))
    evidence, verification = documents['evidence'], documents['source_verification']
    if key(evidence.get('source','')) != key(record['path']):
        raise ValueError('Native range observation source differs')
    native = _source_facts(evidence.get('source_properties', {}))
    if (native['fps'] != record['source_fps'] or native['conflicting_bounds'] or
            native['start'] is None or native['out'] is None or
            record['in'] < native['start'] or record['out'] > native['out']):
        raise ValueError('Native range observation FPS or physical source bounds differ')
    if evidence.get('timeline_fps', record['timeline_fps']) != record['timeline_fps']:
        raise ValueError('Native range observation timeline FPS differs')
    for kind in record['media_types']:
        rows = [row for row in evidence.get('rows', []) if row.get('kind') == kind and
                row.get('input_in') == record['in'] and row.get('input_out') == record['out'] and
                row.get('record_at') == record['record_at'] and row.get('api_end_convention') == 'exclusive']
        if not rows or any(row.get('duration') != record['duration'] or
                row.get('source_start') != record['in'] or row.get('source_end') != record['out']-1 or
                row.get('speed', {}).get('Percentage') != 100 for row in rows):
            raise ValueError('Native range needs exact duration, physical range and 100% speed for '+kind)
    if not any(key(row.get('path','')) == key(record['path']) and
               row.get('current_sha256') == record['sha256'] for row in verification.get('files', [])):
        raise ValueError('Native range current source SHA differs from independent verification')


def _time_input(value, default_unit, label):
    unit = default_unit
    if isinstance(value, dict):
        if set(value) != {'value', 'unit'}:
            raise ValueError(label + ': a unit override needs only value/unit')
        unit, value = value['unit'], value['value']
    if unit == 'seconds':
        return unit, number(value, label)
    if unit == 'frames' and type(value) is int and value >= 0:
        return unit, value
    raise ValueError(label + ': requires nonnegative explicit time units')


def _same_seconds(left, right):
    # Only representation noise, never a tolerance of one video frame.
    return abs(left - right) <= Fraction(1, 10_000_000)


class _SegmentClock:
    """Keep explicitly adjacent second-authored cuts on native frame boundaries.

    A 1.5 s source cut at 24 fps occupies 37 whole frames at 25 fps. Two such
    cuts occupy 74 frames; independently rounding their positions creates a
    gap. Only same-track, explicitly adjacent cuts form a chain. Unrelated
    absolute positions, gaps, overlaps and explicit frame anchors are retained.
    """
    def __init__(self, plan, fps, unit, native_ranges, report):
        self.fps, self.rows, self.boundaries = fps, [], []
        self.report = report
        groups = {}
        for kind in ('video', 'audio'):
            for index, row in enumerate(plan.get(kind, [])):
                label = kind + '[' + str(index) + ']'
                at_unit, at = _time_input(row.get('at', 0), unit, label + '.at')
                source_seconds = Fraction(row['out'] - row['in']) / Fraction(str(row['source_fps']))
                exact_length = source_seconds * Fraction(str(fps))
                source_length = math.floor(float(exact_length) + 1e-7)
                duration_input = row.get('duration')
                duration_unit, requested = (None, None) if duration_input is None else _time_input(
                    duration_input, unit, label + '.duration')
                source_duration = duration_unit is None or (
                    duration_unit == 'seconds' and _same_seconds(requested, source_seconds))
                length = source_length if source_duration else (requested if duration_unit == 'frames' else
                    seconds_to_frame(float(requested), fps)['frame'])
                nominal_length = (source_seconds if duration_unit is None else
                    requested if duration_unit == 'seconds' else Fraction(requested, 1) / Fraction(str(fps)))
                nominal_at = at if at_unit == 'seconds' else Fraction(at, 1) / Fraction(str(fps))
                entry = dict(row=row, kind=kind, index=index, label=label, unit=at_unit,
                    nominal_at=nominal_at, nominal_end=nominal_at + nominal_length,
                    nominal_length=nominal_length, source_duration=source_duration,
                    explicit_duration=duration_input is not None,
                    source_exact_frames=exact_length, length=length,
                    initial_at=seconds_to_frame(float(at), fps)['frame'] if at_unit == 'seconds' else at)
                groups.setdefault((kind, row.get('track', 1)), []).append(entry)
                self.rows.append(entry)
        for entries in groups.values():
            previous = None
            for entry in sorted(entries, key=lambda item: (item['nominal_at'], item['index'])):
                row = entry['row']
                adjacent = (previous is not None and entry['unit'] == previous['unit'] == 'seconds' and
                            _same_seconds(entry['nominal_at'], previous['nominal_end']))
                at = previous['end'] if adjacent else entry['initial_at']
                if 'at' in row or entry['unit'] == 'seconds':
                    row['at'] = at
                measured = match_native_range_duration(row, fps, native_ranges)
                if measured:
                    if not entry['source_duration'] and entry['length'] != measured['duration']:
                        raise ValueError('Requested duration differs from measured exact-range duration; revise and recompile the complete plan')
                    entry['length'] = measured['duration']
                if entry['explicit_duration'] or entry['unit'] == 'seconds' or measured:
                    row['duration'] = entry['length']
                entry.update(at=at, end=at + entry['length'], measured=measured)
                if entry['length'] <= 0:
                    raise ValueError(entry['label'] + ': source interval collapses after native frame quantization')
                if entry['unit'] == 'seconds':
                    self.boundaries.extend([(entry['nominal_at'], at, entry['label'] + '.at'),
                                            (entry['nominal_end'], entry['end'], entry['label'] + '.end')])
                report['segments'].append({
                    'segment': entry['label'], 'track': row.get('track', 1),
                    'source_fps': row['source_fps'], 'timeline_fps': fps,
                    'source_in': row['in'], 'source_out': row['out'],
                    'original_at_seconds': float(entry['nominal_at']) if entry['unit'] == 'seconds' else None,
                    'expected_at_frames': float(entry['nominal_at'] * Fraction(str(fps))),
                    'compiled_at': at, 'start_delta_frames': at - float(entry['nominal_at'] * Fraction(str(fps))),
                    'cumulative_start_adjustment_frames': at - entry['initial_at'],
                    'continued_from': previous['label'] if adjacent else None,
                    'source_span_exact_frames': float(entry['source_exact_frames']),
                    'compiled_duration': entry['length'],
                    'span_quantization_error_frames': entry['length'] - float(entry['source_exact_frames']),
                    'duration_origin': 'native_exact_range' if measured else 'source_floor' if entry['source_duration'] else 'explicit_duration'})
                previous = entry
        # Different track partitioning can otherwise silently desynchronise A/V.
        ordered = sorted(self.boundaries)
        for (left, left_frame, left_owner), (right, right_frame, right_owner) in zip(ordered, ordered[1:]):
            if _same_seconds(left, right) and left_frame != right_frame:
                raise ValueError('Conflicting native frame boundaries across tracks: ' + left_owner + '=' +
                    str(left_frame) + ', ' + right_owner + '=' + str(right_frame) + ' at ' + str(float(left)) +
                    ' seconds; align source cuts or explicitly review music/SFX/tail trims or verified frame anchors')

    def position(self, seconds, label, subtitle=False):
        boundary = {frame for value, frame, _ in self.boundaries if _same_seconds(value, seconds)}
        owner = None
        if boundary:
            if len(boundary) != 1:
                raise ValueError(label + ': ambiguous native frame boundary')
            result = boundary.pop()
        elif subtitle:
            # A subtitle follows its actual dialogue segment, not a global
            # timeline compression. Music/SFX/tail overlays cannot own words.
            candidates = [entry for entry in self.rows if entry['unit'] == 'seconds' and
                          entry['kind'] == 'audio' and entry['row'].get('role') not in ('music', 'sfx', 'tail') and
                          entry['nominal_at'] <= seconds < entry['nominal_end']]
            values = set()
            for entry in candidates:
                value = entry['at'] + seconds_to_frame(float(seconds - entry['nominal_at']), self.fps)['frame']
                if label.endswith('.start') and value >= entry['end']:
                    raise ValueError(label + ': subtitle begins outside the quantized dialogue segment; review the source cut')
                # The fractional source tail is not a playable timeline frame.
                # A cue end may use the real half-open end, never a phantom frame.
                values.add(min(value, entry['end']))
            if len(values) > 1:
                raise ValueError(label + ': ambiguous dialogue segment clock; use verified explicit frame anchors')
            result = values.pop() if values else seconds_to_frame(float(seconds), self.fps)['frame']
            owner = [entry['label'] for entry in candidates] or None
        else:
            result = seconds_to_frame(float(seconds), self.fps)['frame']
        nearest = seconds_to_frame(float(seconds), self.fps)['frame']
        self.report['positions'].append({'field': label, 'original_seconds': float(seconds),
            'expected_frames': float(seconds * Fraction(str(self.fps))), 'nearest_frame': nearest,
            'compiled_frame': result, 'adjustment_frames': result - nearest, 'dialogue_owners': owner})
        return result


def compile_plan(source, facts, *, quantization_report=None):
    if not isinstance(source, dict) or not isinstance(facts, dict) or facts.get('schema_version') != 1:
        raise ValueError('Plan and schema_version=1 time facts are required')
    if 'timing_receipt_path' in source or 'native_range_duration_evidence' in source:
        raise ValueError('Compile the original unit-labelled input, not an already compiled output')
    fps = _rate(facts.get('timeline'), {'native', 'explicit'}, 'timeline')
    if fps not in (24, 25, 30):
        raise ValueError('New edit plans currently support integer 24/25/30 fps')
    if source.get('fps') is not None and source['fps'] != fps:
        raise ValueError('Plan fps contradicts separately captured timeline facts')
    units = source.get('input_units', {'timeline': 'seconds', 'source': 'frames'})
    if not isinstance(units, dict) or units.get('timeline') not in ('seconds', 'frames') or units.get('source', 'frames') != 'frames':
        raise ValueError('input_units needs timeline=seconds|frames and source=frames')
    sources = {}
    source_facts = {}
    for fact in facts.get('sources', []):
        if not isinstance(fact, dict) or not isinstance(fact.get('path'), str):
            raise ValueError('Source fact requires path')
        identity = key(fact['path'])
        if identity in sources:
            raise ValueError('Duplicate source fps fact: ' + fact['path'])
        sources[identity] = _rate(fact, {'native', 'ffprobe', 'asset_metadata'}, fact['path'])
        source_facts[identity] = fact
    native_ranges = normalize_native_range_durations(facts.get('native_range_durations', []))
    for record in native_ranges:
        fact = source_facts.get(key(record['path']), {})
        if fact.get('fps') != record['source_fps'] or fact.get('sha256') != record['sha256'] or fps != record['timeline_fps']:
            raise ValueError('Native range FPS/SHA must match separately captured source and timeline facts')
        validate_native_range_documents(record)
    used_ranges = {}
    plan = copy.deepcopy(source)
    plan.pop('input_units', None)
    plan['fps'] = fps

    report = {'policy': 'native_source_floor_and_explicit_adjacent_seconds_chains', 'segments': [], 'positions': []}
    for kind in ('video', 'audio'):
        for row in plan.get(kind, []):
            identity = key(row['path'])
            if identity not in sources:
                raise ValueError('Missing source fps fact: ' + row['path'])
            rate = sources[identity]
            if row.get('source_fps') is not None and row['source_fps'] != rate:
                raise ValueError('Source fps contradicts captured facts: ' + row['path'])
            row['source_fps'] = rate
            for field in ('in', 'out', 'source_hit_frame'):
                if field in row and (type(row[field]) is not int or row[field] < 0):
                    raise ValueError(field + ' must remain an integer native source-frame anchor')
            if not row['in'] < row['out']:
                raise ValueError('Source in/out must form a positive half-open interval')
    clock = _SegmentClock(plan, fps, units['timeline'], native_ranges, report)

    def convert(parent, fields, *, positions=False, subtitle=False, label='plan'):
        if not isinstance(parent, dict):
            raise ValueError('Timed records must be objects')
        for field in fields:
            if field not in parent:
                continue
            unit, value = _time_input(parent[field], units['timeline'], field)
            if unit == 'seconds':
                parent[field] = clock.position(value, label + '.' + field, subtitle) if positions else seconds_to_frame(float(value), fps)['frame']
            else:
                parent[field] = value

    convert(plan, ('duration',), positions=True)
    for kind in ('video', 'audio'):
        for row in plan.get(kind, []):
            convert(row, ('fade_in', 'fade_out'))
            measured = match_native_range_duration(row, fps, native_ranges)
            if measured:
                if row.get('duration') != measured['duration']:
                    raise ValueError('Requested duration differs from measured exact-range duration; revise and recompile the complete plan')
                used_ranges.setdefault(native_range_key(measured), set()).add(kind)
    for index, row in enumerate(plan.get('subtitles', [])):
        convert(row, ('start', 'end'), positions=True, subtitle=True, label='subtitles[' + str(index) + ']')
    story = plan.get('sound_story')
    if story is not None:
        convert(story, ('story_end',), positions=True, label='sound_story')
        for group, fields in (('beats', ('start', 'end')), ('transitions', ('at',)), ('events', ('at',))):
            for row in story.get(group, []):
                convert(row, fields, positions=True, label='sound_story.' + group)
    for row in plan.get('sound_review_triggers', []):
        convert(row, ('at',), positions=True, label='sound_review_triggers')
    for row in plan.get('markers', []):
        convert(row, ('at',), positions=True, label='markers')
        convert(row, ('duration',))
    for record in native_ranges:
        if used_ranges.get(native_range_key(record)) != set(record['media_types']):
            raise ValueError('Native range path/FPS/source range/record_at must match both planned video and audio')
    if native_ranges:
        plan['native_range_duration_evidence'] = copy.deepcopy(native_ranges)
    if quantization_report is not None:
        quantization_report.update(report)
    return plan


def write_compiled_plan(input_path, facts_path, output_path):
    input_path, facts_path, output_path = map(lambda p: Path(p).resolve(), (input_path, facts_path, output_path))
    receipt_path = output_path.with_name(output_path.stem + '.timing.json')
    if output_path.exists() or receipt_path.exists():
        raise ValueError('Output/receipt already exists; use a new revision path')
    source, facts = read(input_path), read(facts_path)
    quantization = {}
    compiled = compile_plan(source, facts, quantization_report=quantization)
    receipt = {'schema_version': 1, 'compiler': 'plan_timing:2', 'quantization': quantization,
               'input_path': str(input_path), 'facts_path': str(facts_path),
               'input_digest': digest(source), 'facts_digest': digest(facts),
               'compiled_digest': digest(compiled)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # These are new outputs, never replacements for a user's plan.
    with receipt_path.open('x', encoding='utf-8') as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
    compiled['timing_receipt_path'] = str(receipt_path)
    with output_path.open('x', encoding='utf-8') as handle:
        json.dump(compiled, handle, ensure_ascii=False, indent=2)
    return compiled


def inspect_execution_timing(plan, required=None, native_fps=None):
    if not isinstance(plan, dict):
        return {'status': 'issues', 'issues': [{'code': 'timing_unverified', 'message': 'Plan must be an object', 'at': 0}]}
    required = (bool(plan.get('script_title')) if required is None else required) or bool(plan.get('native_range_duration_evidence'))
    path = plan.get('timing_receipt_path')
    if not path and not required:
        return {'status': 'not_required', 'issues': []}
    try:
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError('Missing timing receipt; compile the input once with plan_timing.py')
        receipt = read(path)
        if receipt.get('schema_version') != 1 or receipt.get('compiler') not in ('plan_timing:1', 'plan_timing:2'):
            raise ValueError('Unsupported timing receipt')
        for name in ('input_path', 'facts_path'):
            if not isinstance(receipt.get(name), str) or not Path(receipt[name]).is_absolute():
                raise ValueError('Timing receipt input paths must be absolute')
        source, facts = read(receipt['input_path']), read(receipt['facts_path'])
        if digest(source) != receipt['input_digest'] or digest(facts) != receipt['facts_digest']:
            raise ValueError('Timing input or fps facts changed; compile this revision once')
        quantization = {}
        compiled = compile_plan(source, facts, quantization_report=quantization)
        if receipt['compiler'] == 'plan_timing:2' and receipt.get('quantization') != quantization:
            raise ValueError('Timing quantization receipt differs from the independently recompiled clocks')
        current = {k: v for k, v in plan.items() if k != 'timing_receipt_path'}
        if digest(compiled) != receipt['compiled_digest'] or digest(current) != receipt['compiled_digest']:
            raise ValueError('Execution plan differs from the compiled plan; compile this revision once')
        if native_fps is not None and float(native_fps) != compiled['fps']:
            raise ValueError('Actual timeline fps disagrees with the compiled plan')
        return {'status': 'verified', 'issues': [], 'plan_digest': receipt['compiled_digest'],
                'timeline_fps': compiled['fps']}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        return {'status': 'issues', 'issues': [{'code': 'timing_unverified', 'message': str(exc), 'at': 0}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--facts', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = write_compiled_plan(args.input, args.facts, args.output)
        print(json.dumps({'status': 'compiled', 'output': str(args.output.resolve()),
                          'receipt': result['timing_receipt_path']}, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({'status': 'draft_or_invalid', 'error': str(exc)}, ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
