"""Explicit planning time bases. Half-open source ranges follow executor floor.
Seconds and cue placement use nearest frame, ties upward. Error is explicit.
"""
from fractions import Fraction
import argparse
import json
import math
from pathlib import Path


def number(value, name, positive=False):
    if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
        raise ValueError(name + ' must be an explicit finite number')
    if value < 0 or (positive and value == 0):
        raise ValueError(name + ' must be ' + ('positive' if positive else 'nonnegative'))
    return Fraction(str(value))


def quantize(value):
    frame = math.floor(value + Fraction(1, 2))
    return dict(frame=frame, exact_frame=str(value),
                quantization_error_frames=float(Fraction(frame)-value))


def seconds_to_frame(seconds, timeline_fps):
    rate = number(timeline_fps, 'timeline_fps', positive=True)
    return dict(quantize(number(seconds, 'seconds')*rate), seconds=seconds,
                timeline_fps=timeline_fps, time_unit='timeline_frames')


def compile_time_points(points, timeline_fps=None):
    """Compile seconds using caller-supplied facts, never a point's claimed fps.

    An unknown caller rate produces an explicitly non-executable draft. Claimed
    model frames/rates are assertions to check, not alternate input time bases.
    The input records are not changed.
    """
    if not isinstance(points, list) or not points:
        raise ValueError('points must be a nonempty list')
    rate = None if timeline_fps is None else number(
        timeline_fps, 'timeline_fps', positive=True)
    allowed = {'id', 'at_seconds', 'timeline_frame', 'timeline_fps'}
    compiled = []
    seen = set()
    for index, point in enumerate(points):
        label = 'points[' + str(index) + ']'
        if not isinstance(point, dict):
            raise ValueError(label + ' must be an object')
        unknown = set(point) - allowed
        if unknown:
            raise ValueError(label + ' has unknown fields: ' + repr(unknown))
        if 'id' not in point or 'at_seconds' not in point:
            raise ValueError(label + ' requires id and at_seconds')
        identity = point['id']
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError(label + '.id must be a nonempty string')
        if identity in seen:
            raise ValueError('Duplicate point id: ' + identity)
        seen.add(identity)
        number(point['at_seconds'], label + '.at_seconds')
        claimed_frame = point.get('timeline_frame')
        claimed_fps = point.get('timeline_fps')
        result = dict(id=identity, at_seconds=point['at_seconds'],
                      timeline_frame=None, timeline_fps=None)
        if rate is None:
            if claimed_frame is not None or claimed_fps is not None:
                raise ValueError(label + ': caller timeline_fps is unknown; '
                                 'model frame/fps claims must be null')
        else:
            if claimed_fps is not None and number(
                    claimed_fps, label + '.timeline_fps', positive=True) != rate:
                raise ValueError(label + '.timeline_fps disagrees with caller')
            converted = seconds_to_frame(point['at_seconds'], timeline_fps)
            if claimed_frame is not None:
                frame = number(claimed_frame, label + '.timeline_frame')
                if frame.denominator != 1:
                    raise ValueError(label + '.timeline_frame must be an integer frame')
                if frame != converted['frame']:
                    raise ValueError(label + '.timeline_frame disagrees with compiled seconds')
            result.update(timeline_frame=converted['frame'], timeline_fps=timeline_fps,
                          exact_frame=converted['exact_frame'],
                          quantization_error_frames=converted['quantization_error_frames'])
        compiled.append(result)
    return dict(status='draft' if rate is None else 'compiled',
                executable=rate is not None,
                pending=['timeline_fps'] if rate is None else [],
                timebase=dict(timeline_fps=timeline_fps,
                              fps_source=None if rate is None else 'caller',
                              input_unit='seconds', output_unit='timeline_frames',
                              quantization='nearest_ties_up'),
                points=compiled)


def source_point_to_timeline(source_frame, *, source_in, source_out,
                             source_fps, timeline_at, timeline_fps):
    point = number(source_frame, 'source_frame')
    begin, end = number(source_in, 'source_in'), number(source_out, 'source_out')
    if not begin < end or not begin <= point <= end:
        raise ValueError('Point outside selected source range (end boundary allowed)')
    rate = number(source_fps, 'source_fps', positive=True)
    timeline_rate = number(timeline_fps, 'timeline_fps', positive=True)
    at = number(timeline_at, 'timeline_at')
    exact=at+(point-begin)*timeline_rate/rate
    frame=math.floor(float(exact)+1e-7)
    return dict(frame=frame,exact_frame=str(exact),quantization_error_frames=float(Fraction(frame)-exact),
                source_frame=source_frame,source_fps=source_fps,timeline_fps=timeline_fps,
                time_unit='timeline_frames',quantization='floor_like_executor')


def source_interval_to_timeline(start, end, **mapping):
    if number(start, 'start') >= number(end, 'end'):
        raise ValueError('Source interval must have positive length')
    left=source_point_to_timeline(start, **mapping)
    right=source_point_to_timeline(end, **mapping)
    if left['frame'] >= right['frame']:
        raise ValueError('Interval collapses after quantization; inspect source window')
    return dict(start=left['frame'],end=right['frame'],start_mapping=left,
                end_mapping=right,time_unit='timeline_frames')


def cue_start_for_hit(event_frame, source_hit_frame, *, source_in, source_out,
                       source_fps, timeline_fps):
    event=number(event_frame,'event_frame')
    offset=source_point_to_timeline(source_hit_frame,source_in=source_in,
        source_out=source_out,source_fps=source_fps,timeline_at=0,timeline_fps=timeline_fps)
    if source_hit_frame >= source_out:
        raise ValueError('Principal hit must be inside half-open interval')
    rendered_length=math.floor(float((number(source_out,'source_out')-number(source_in,'source_in'))*
        number(timeline_fps,'timeline_fps',positive=True)/number(source_fps,'source_fps',positive=True))+1e-7)
    if rendered_length <= 0 or Fraction(offset['exact_frame']) >= rendered_length:
        raise ValueError('Principal hit falls outside the executor-trimmed cue; extend selected source tail')
    exact_at=event-Fraction(offset['exact_frame'])
    if exact_at < 0:
        raise ValueError('Cue preroll precedes timeline zero; revise source selection')
    return dict(quantize(exact_at),event_frame=event_frame,source_hit_frame=source_hit_frame,
                source_fps=source_fps,timeline_fps=timeline_fps,time_unit='timeline_frames')


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON field: ' + key)
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ValueError('Non-finite JSON number: ' + value)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seconds', type=float)
    mode.add_argument('--request', type=Path,
                      help='JSON object with points and optional caller timeline_fps')
    p.add_argument('--fps',type=float)
    p.add_argument('--output', type=Path,
                   help='New JSON output file for --request; existing files are refused')
    a=p.parse_args()
    try:
        if a.request is None:
            if a.fps is None or a.output is not None:
                p.error('--seconds requires --fps and cannot use --output')
            print(json.dumps(seconds_to_frame(a.seconds,a.fps), allow_nan=False))
        else:
            if a.fps is not None or a.output is None:
                p.error('--request requires --output and cannot use --fps')
            if a.request.resolve() == a.output.resolve():
                raise ValueError('Output must not overwrite the input request')
            request = json.loads(a.request.read_text(encoding='utf-8-sig'),
                                 object_pairs_hook=_unique_json_object,
                                 parse_constant=_reject_json_constant)
            if not isinstance(request, dict) or set(request) - {'points', 'timeline_fps'}:
                raise ValueError('Request must contain only points and optional timeline_fps')
            if 'points' not in request:
                raise ValueError('Request requires points')
            result = compile_time_points(request['points'], request.get('timeline_fps'))
            payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
            # Exclusive creation also protects aliases/hardlinks to the input.
            with a.output.open('x', encoding='utf-8') as stream:
                stream.write(payload)
        return 0
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':raise SystemExit(main())
