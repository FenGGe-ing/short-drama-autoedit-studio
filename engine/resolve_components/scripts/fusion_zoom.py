"""Editable Fusion zoom with exhaustive frame readback; no implicit connection.

The caller supplies an owned TimelineItem and saves its project/checkpoint.
This module neither imports Resolve nor connects, renders, bakes media, changes
retiming, or saves projects. Linear Flags were verified locally on Resolve 21.1.
Fusion's returned LH/RH coordinates are relative; do not write absolute handles.
"""
from __future__ import annotations

import math
from fractions import Fraction
import hashlib
import ntpath
from pathlib import Path
import tempfile
import uuid


TOLERANCE = 1e-5


class FusionZoomError(RuntimeError):
    """A rejected operation; report may contain the full failed readback."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report or {}


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise FusionZoomError(label + " must be a finite number")
    return float(value)


def _duration(item):
    value = _finite_number(item.GetDuration(), "Timeline item duration")
    frames = round(value)
    if frames < 2 or abs(frames - value) > 1e-6:
        raise FusionZoomError("Timeline item must have an integer duration of at least 2 frames")
    return frames


def _native_rate(value, label):
    if isinstance(value, bool):
        raise FusionZoomError(label + ' is unknown')
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise FusionZoomError(label + ' is unknown') from None
    if not math.isfinite(number) or number <= 0:
        raise FusionZoomError(label + ' must be positive and finite')
    return number


def _native_timebase(item, timeline_fps, expected_source_fps=None, expected_source_range=None):
    """Read independent native rates and unchanged source endpoints, not a span ratio."""
    target = _native_rate(timeline_fps, 'Timeline fps')
    media = item.GetMediaPoolItem()
    if not media:
        raise FusionZoomError('Native source media is unavailable')
    source = _native_rate(media.GetClipProperty('FPS'), 'Native source fps')
    if expected_source_fps is not None and source != _native_rate(expected_source_fps, 'Expected source fps'):
        raise FusionZoomError('Native source fps differs from the independently captured plan')
    speed = item.GetSpeed()
    percent = speed.get('Percentage') if isinstance(speed, dict) else None
    if _finite_number(percent, 'Native speed Percentage') != 100:
        raise FusionZoomError('Fusion source-clock mapping requires native 100% speed')
    first = _finite_number(item.GetSourceStartFrame(), 'Native source start')
    last = _finite_number(item.GetSourceEndFrame(), 'Native source end')
    first_seconds = _finite_number(item.GetSourceStartTime(), 'Native source start seconds')
    last_seconds = _finite_number(item.GetSourceEndTime(), 'Native source end seconds')
    if first < 0 or last < first or first_seconds < 0 or last_seconds <= first_seconds:
        raise FusionZoomError('Native source window is invalid')
    expected = None
    if expected_source_range is not None:
        if (not isinstance(expected_source_range, (list, tuple)) or len(expected_source_range) != 2 or
                any(type(x) is not int or x < 0 for x in expected_source_range) or
                expected_source_range[1] - expected_source_range[0] < 2):
            raise FusionZoomError('Expected source range requires two integer half-open anchors')
        expected = list(expected_source_range)
        # Resolve reports out-1 on some cuts and out on mixed-rate interior
        # cuts. Do not derive the Render span or alter source metadata from it.
        if not expected[1] - 1 - 1e-6 <= last <= expected[1] + 1e-6:
            raise FusionZoomError('Native source end differs from the planned source window')
    seconds_start = first_seconds * source
    verified_start = expected[0] if expected is not None else round(seconds_start)
    # Resolve 21.1 can expose raw SourceStartFrame=0 for an actual 1/24s
    # source-in. Only independently read source seconds may support that
    # one-frame readback discrepancy. Keep both values; never write either.
    if abs(seconds_start - verified_start) > 1e-6 or abs(first - verified_start) > 1 + 1e-6:
        raise FusionZoomError('Native source start is not supported by source seconds and the planned frame anchor')
    return {'source_fps': source, 'timeline_fps': target, 'speed_percent': percent,
            'timeline_duration_frames': _duration(item), 'expected_source_range': expected,
            'source_path': _source_path(item), 'source_start_frame': first, 'source_end_frame': last,
            'verified_source_start_frame': verified_start,
            'source_start_basis': 'independent_native_seconds_times_source_fps; raw_frame_difference_at_most_one',
            'source_start_seconds': first_seconds, 'source_end_seconds': last_seconds,
            'source_endpoint_note': 'Native readbacks retained exactly; inclusive/half-open end is not used to infer frame rate or Render length'}


def _clock_mapping(start, end, duration, timebase, include_positions=True):
    count = int(end - start + 1)
    source = Fraction(str(timebase['source_fps']))
    target = Fraction(str(timebase['timeline_fps']))
    source_range = timebase.get('expected_source_range')
    planned_count = source_range[1] - source_range[0] if source_range is not None else None
    exact = planned_count * target / source if planned_count is not None else None
    if exact is not None and exact.numerator // exact.denominator != duration:
        raise FusionZoomError('Planned source window does not floor-convert to the native timeline duration')
    # Local native discriminator: source25@24 -> timeline26@25 exposes
    # Render0..24 (25), disproving floor(D*S/T). Fusion's inclusive endpoint
    # follows the projected last timeline frame, not the requested source out.
    last_position = (duration - 1) * source / target
    expected_render_count = last_position.numerator // last_position.denominator + 1
    if count < 2 or count != expected_render_count:
        raise FusionZoomError('Render visible span differs from the projected inclusive last timeline frame')
    return {'basis': 'native_source_fps_and_explicit_timeline_fps_at_100_percent_speed',
            'fusion_frame_count': count, 'timeline_frame_count': duration,
            'source_fps': float(source), 'timeline_fps': float(target),
            'planned_source_frames': planned_count,
            'source_interval_plan_binding': 'verified' if source_range is not None else 'not_available_in_snapshot',
            'unquantized_timeline_frames': float(exact) if exact is not None else None,
            'quantization': 'floor_planned_source_duration_then_inclusive_last_timeline_frame_projection',
            'quantization_difference_frames': float(exact - duration) if exact is not None else None,
            'last_timeline_frame_source_position': float(last_position),
            'expected_render_frame_count': expected_render_count,
            'timeline_to_render_positions': [float(Fraction(str(start)) + i * source / target) for i in range(duration)] if include_positions else None,
            'support_scope': 'Locally observed Resolve 21.1 floor plan duration and inclusive Render endpoint projection; snapshots without a plan verify only timeline-to-Render mapping, not a planned source window',
            'timeline_mapping_scope': 'Derived coordinates for audit, not decoded pixel sampling; fractional coordinates may extend beyond the last integer Render center. The editable curve is validated at every actual Render frame'}


def _frame_range(attrs, duration, timebase=None):
    """Use the visible inclusive Render span, bounded by the Global source span.

    Resolve 21.1 keeps source handles in Global on trimmed timeline items:
    a 100-frame head trim can expose Global 0..149, Render 0..99; a 50-frame
    tail trim exposes Global -100..49, Render 0..49. Neither source frame 100
    nor Global start is the animation origin. Do not rewrite either range.
    """
    ranges = []
    for prefix in ("Global", "Render"):
        start = _finite_number(attrs.get("COMPN_" + prefix + "Start"), prefix + " start")
        end = _finite_number(attrs.get("COMPN_" + prefix + "End"), prefix + " end")
        if any(abs(value - round(value)) > 1e-6 for value in (start, end)):
            raise FusionZoomError(prefix + " range must use whole frame boundaries")
        if end < start:
            raise FusionZoomError(prefix + " range is reversed")
        ranges.append((start, end))
    (global_start, global_end), (start, end) = ranges
    if start < global_start - 1e-6 or end > global_end + 1e-6:
        raise FusionZoomError("Fusion Render range lies outside the Global source bounds")
    if timebase is not None:
        _clock_mapping(start, end, duration, timebase, include_positions=False)
    elif abs(end - start + 1 - duration) > 1e-6:
        raise FusionZoomError("Render inclusive range does not match timeline item duration")
    return start, end


def validate_linear_values(values, start_size=1.0, end_size=1.1, tolerance=TOLERANCE):
    """Validate every provided frame, including bounds, direction and linearity.

    Pure offline function. Callers must pass the complete ordered frame range,
    not sparse samples. Returns compact metrics, raises with details on failure.
    """
    start_size = _finite_number(start_size, "start_size")
    end_size = _finite_number(end_size, "end_size")
    tolerance = _finite_number(tolerance, "tolerance")
    if start_size <= 0 or end_size <= 0 or tolerance <= 0:
        raise FusionZoomError("Sizes and tolerance must be positive")
    if len(values) < 2:
        raise FusionZoomError("Full readback requires at least 2 frames")
    low, high = min(start_size, end_size), max(start_size, end_size)
    direction = 1 if end_size >= start_size else -1
    errors, numeric = [], []
    for frame, raw in enumerate(values):
        try:
            value = _finite_number(raw, "Size at local frame " + str(frame))
        except FusionZoomError as exc:
            raise FusionZoomError(str(exc), {"frame": frame, "size_values": values}) from exc
        expected = start_size + (end_size - start_size) * frame / (len(values) - 1)
        checks = {
            "bounded": low - tolerance <= value <= high + tolerance,
            "monotonic": not numeric or direction * (value - numeric[-1]) >= -tolerance,
            "linear": abs(value - expected) <= tolerance,
        }
        if not all(checks.values()):
            raise FusionZoomError("Fusion Size failed full-frame validation at local frame " + str(frame), {
                "frame": frame, "actual": value, "expected": expected,
                "checks": checks, "size_values": values, "tolerance": tolerance,
            })
        numeric.append(value)
        errors.append(abs(value - expected))
    return {"checked_frames": len(values), "every_frame": True, "finite": True,
            "bounded": True, "monotonic": True, "linear": True,
            "maximum_linear_error": max(errors), "tolerance": tolerance}


def _tools(comp):
    table = comp.GetToolList(False) or {}
    return list(table.values()) if isinstance(table, dict) else list(table)


def _names(item):
    names = item.GetFusionCompNameList() or []
    names = list(names.values()) if isinstance(names, dict) else list(names)
    if len(names) != item.GetFusionCompCount() or len(set(names)) != len(names):
        raise FusionZoomError("Fusion composition names/count are inconsistent")
    return names


def _path_equal(first, second):
    """Windows path identity only; not proof that source file bytes match."""
    if not isinstance(first, str) or not first or not isinstance(second, str) or not second:
        return None
    return ntpath.normcase(ntpath.normpath(first)) == ntpath.normcase(ntpath.normpath(second))


def validate_source_binding(media_in_path, media_pool_path, expected_media_in_path=None):
    """Pure check for stale relinks or source replacement during comp import."""
    if any(not isinstance(path, str) or not path or not ntpath.isabs(path)
           for path in (media_in_path, media_pool_path)):
        raise FusionZoomError("MediaIn and media pool must expose absolute source paths")
    if _path_equal(media_in_path, media_pool_path) is not True:
        raise FusionZoomError("MediaIn path differs from media pool path; relink did not update Fusion binding")
    if expected_media_in_path is not None and _path_equal(media_in_path, expected_media_in_path) is not True:
        raise FusionZoomError("Import changed the MediaIn source binding")
    return {"matches_media_pool": True, "preserved_expected_source":
            True if expected_media_in_path is not None else None}


def _source_path(item):
    media = item.GetMediaPoolItem()
    return media.GetClipProperty("File Path") if media else None


def _node_identity(attrs):
    return {key: attrs.get(key) for key in ("TOOLS_Name", "TOOLS_RegID")}


def _connected_node(tool, input_name):
    socket = getattr(tool, input_name)
    output = socket.GetConnectedOutput() if socket else None
    node = output.GetTool() if output else None
    return _node_identity(node.GetAttrs()) if node else None


def validate_endpoint_keys(keyframes, start, end, start_size, end_size):
    """Pure validation of two editable endpoint keys from native/JSON tables."""
    if not isinstance(keyframes, dict) or len(keyframes) != 2:
        raise FusionZoomError("Spline must contain exactly two endpoint keys")
    parsed = []
    for time, data in keyframes.items():
        try:
            numeric_time = float(time)
        except (TypeError, ValueError) as exc:
            raise FusionZoomError("Spline returned an invalid key time") from exc
        if isinstance(time, bool) or not math.isfinite(numeric_time) or not isinstance(data, dict):
            raise FusionZoomError("Spline returned invalid keyframe data")
        value = _finite_number(data.get(1, data.get("1")), "Spline endpoint value")
        parsed.append((numeric_time, value))
    parsed.sort()
    for actual, expected in zip(parsed, ((start, start_size), (end, end_size))):
        if abs(actual[0] - expected[0]) > 1e-6 or abs(actual[1] - expected[1]) > TOLERANCE:
            raise FusionZoomError("Spline key time/value does not match the requested endpoints")
    return [{"time": time, "value": value} for time, value in parsed]


def _read_comp_evidence(comp, name, duration, media_pool_path, expected_sizes=None, timebase=None):
    """Read this module's four-node graph; never select/load or mutate a comp."""
    report = {"name": name, "status": "unverified", "duration_frames": duration,
              "media_pool_path": media_pool_path, "errors": []}
    try:
        attrs = comp.GetAttrs()
        report["comp_attributes"] = {key: attrs.get(key) for key in (
            "COMPN_GlobalStart", "COMPN_GlobalEnd", "COMPN_RenderStart", "COMPN_RenderEnd")}
        start, end = _frame_range(attrs, duration, timebase)
        fusion_frames = int(end - start + 1)
        report.update(comp_range=[start, end], local_range=[0, duration - 1],
                      fusion_frame_count=fusion_frames, render_local_range=[0, fusion_frames - 1],
                      range_basis="visible_Render_inclusive_within_Global")
        if timebase is not None:
            report['native_timebase'] = timebase
            report['clock_mapping'] = _clock_mapping(start, end, duration, timebase)
        tools = _tools(comp)
        nodes = [(tool, tool.GetAttrs()) for tool in tools]
        report["nodes"] = [dict(_node_identity(a), bypass=a.get("TOOLB_PassThrough"),
                                hold_output=a.get("TOOLB_HoldOutput")) for _, a in nodes]
        if sorted(a.get("TOOLS_RegID", "") for _, a in nodes) != ["BezierSpline", "MediaIn", "MediaOut", "Transform"]:
            raise FusionZoomError("Expected exactly native MediaIn, Transform, BezierSpline, MediaOut")
        by_kind = {attrs["TOOLS_RegID"]: (tool, attrs) for tool, attrs in nodes}
        media_in, in_attrs = by_kind["MediaIn"]
        transform, transform_attrs = by_kind["Transform"]
        media_out, out_attrs = by_kind["MediaOut"]
        spline, spline_attrs = by_kind["BezierSpline"]
        report["media_in"] = {"name": in_attrs.get("TOOLS_Name"), "path": in_attrs.get("TOOLS_Clip_Path"),
                              "media_id": in_attrs.get("TOOLS_Clip_MediaID"),
                              "trim_in": in_attrs.get("TOOLI_Clip_TrimIn"),
                              "trim_out": in_attrs.get("TOOLI_Clip_TrimOut"),
                              "length": in_attrs.get("TOOLI_Clip_Length")}
        report["media_in_matches_media_pool"] = _path_equal(report["media_in"]["path"], media_pool_path)
        edges = []
        for target, input_name, source_attrs in ((transform, "Input", in_attrs),
                                                (transform, "Size", spline_attrs),
                                                (media_out, "Input", transform_attrs)):
            actual = _connected_node(target, input_name)
            expected = _node_identity(source_attrs)
            edges.append({"target": target.GetAttrs().get("TOOLS_Name"), "input": input_name,
                          "source": actual, "expected_source": expected, "verified": actual == expected})
        report["connections"] = edges
        values = [transform.GetInput("Size", start + frame) for frame in range(fusion_frames)]
        report["size_values"] = values
        first, last = expected_sizes if expected_sizes is not None else (values[0], values[-1])
        report["start_size"], report["end_size"] = first, last
        report["validation"] = validate_linear_values(values, first, last)
        report["keyframes"] = spline.GetKeyFrames()
        report["endpoint_keys"] = validate_endpoint_keys(report["keyframes"], start, end, first, last)
        if not all(edge["verified"] for edge in edges):
            raise FusionZoomError("Graph inputs do not connect MediaIn -> Transform -> MediaOut and Size spline")
        if any(a.get("TOOLB_PassThrough") is True or a.get("TOOLB_HoldOutput") is True for _, a in nodes):
            raise FusionZoomError("Graph contains a bypassed or held-output node")
        report["source_binding_validation"] = validate_source_binding(report["media_in"]["path"], media_pool_path)
        report["status"] = "verified_zoom_graph"
    except Exception as exc:
        report["status"] = "invalid_or_unsupported_graph"
        report["errors"].append(str(exc))
        if isinstance(exc, FusionZoomError) and exc.report:
            report["failure_details"] = exc.report
    return report


def read_zoom_evidence(item, *, timeline_fps=None, expected_source_fps=None, expected_source_range=None):
    """Read-only private snapshot of our AUTOEDIT graph, including source paths.

    Does not Load a comp, save, relink or connect Resolve. Multiple comps are
    reported but their active selection cannot be proven by the item API.
    Comparing media_in.path with media_pool_path detects a stale Fusion source
    after RelinkClips. Keep absolute paths in local engineering records only.
    A live graph readback cannot by itself establish project persistence.
    """
    report = {"schema_version": 1, "read_only": True, "private_source_paths": True,
              "persistence_verified": False, "compositions": [], "errors": []}
    try:
        names = _names(item)
        report["comp_count"] = len(names)
        report["comp_names"] = names
        if not names:
            report["status"] = "no_fusion"
            return report
        duration = _duration(item)
        timebase = _native_timebase(item, timeline_fps, expected_source_fps, expected_source_range)
        media_pool_path = _source_path(item)
        for name in names:
            comp = item.GetFusionCompByName(name)
            if not comp:
                raise FusionZoomError("Cannot read composition by name: " + name)
            report["compositions"].append(_read_comp_evidence(comp, name, duration, media_pool_path, timebase=timebase))
        report["active_selection_unambiguous"] = len(names) == 1
        report["status"] = ("verified_zoom_graph" if len(names) == 1 and
                            report["compositions"][0]["status"] == "verified_zoom_graph" else "requires_reconciliation")
    except Exception as exc:
        report["status"] = "read_error"
        report["errors"].append(str(exc))
    return report


def _require_graph(report, stage):
    if report.get("status") != "verified_zoom_graph":
        raise FusionZoomError(stage + ": " + "; ".join(report.get("errors", [])), report)


def validate_persistence_binding(before, after):
    """Reject imported/reopened changes to the independent clock or source window."""
    if after['comp_range'] != before['comp_range']:
        raise FusionZoomError('Import changed the visible Render frame range', {'before': before, 'after': after})
    for field in ('comp_attributes', 'native_timebase', 'clock_mapping'):
        if not before.get(field) or before[field] != after.get(field):
            raise FusionZoomError('Fusion persistence changed or lost ' + field, {'before': before, 'after': after})
    validate_source_binding(after['media_in']['path'], after['media_pool_path'], before['media_in']['path'])


def _make_scratch_directory(scratch_dir=None):
    """Use inherited ACLs so sandbox Python and elevated Resolve can both read.

    Python 3.12's Windows mkdtemp/mkdir(mode=0o700) can create a protected ACL;
    files Resolve writes there may then be unreadable to the sandbox process.
    Ordinary mkdir defaults to 0o777 and inherits the supplied parent's ACL.
    """
    base = Path(scratch_dir if scratch_dir is not None else tempfile.gettempdir()).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    for _ in range(4):
        work = base / ("fusion_zoom_" + uuid.uuid4().hex)
        try:
            work.mkdir(exist_ok=False)
            return work
        except FileExistsError:
            continue
    raise FusionZoomError("Could not allocate a unique Fusion scratch directory")


def apply_linear_zoom(item, start_size=1.0, end_size=1.1, scratch_dir=None, *,
                      timeline_fps=None, expected_source_fps=None, expected_source_range=None):
    """Add MediaIn -> Transform.Size linear spline -> MediaOut and return evidence.

    Only zero Fusion comps (create one) or one clean MediaIn/MediaOut comp is
    accepted. Render uses the independently read source fps; the caller must
    provide the timeline fps and independently captured planned source range
    and fps. At native 100% speed the planned source span floor-converts to the
    timeline duration; the visible Render endpoint separately projects its
    last timeline frame onto the source clock. These frame counts may differ.
    Source handles may extend Global beyond Render. Neither range is modified.
    No existing effects, extra comps, or source retiming are overwritten.

    MediaOut is rewired only after every local frame passes readback. On a
    failure an unconnected Transform/modifier or newly created comp can remain;
    caller must inspect its owned copy before retrying. Do not blindly retry.
    The verified graph is exported to a unique scratch subfolder, imported and
    loaded again, then fully reread. This is required for local Resolve 21.1 to
    persist CompositionTable; constructing the graph alone is insufficient.
    Caller MUST SaveProject and reopen/reread before claiming durable success.
    A successful curve readback still needs timeline image/render verification.
    """
    start_size = _finite_number(start_size, "start_size")
    end_size = _finite_number(end_size, "end_size")
    if start_size <= 0 or end_size <= 0:
        raise FusionZoomError("Zoom sizes must be positive")
    if expected_source_range is None or expected_source_fps is None:
        raise FusionZoomError('Applying Fusion zoom requires independently captured planned source fps and range; snapshot-only clock evidence cannot authorize an edit')
    duration = _duration(item)
    timebase = _native_timebase(item, timeline_fps, expected_source_fps, expected_source_range)
    count = item.GetFusionCompCount()
    if count not in (0, 1):
        raise FusionZoomError("Expected at most one Fusion comp; refusing extra comps")
    comp = item.AddFusionComp() if count == 0 else item.GetFusionCompByIndex(1)
    if not comp or item.GetFusionCompCount() != 1:
        raise FusionZoomError("Could not obtain exactly one Fusion comp")
    attrs = comp.GetAttrs()
    start, end = _frame_range(attrs, duration, timebase)
    fusion_frames = int(end - start + 1)
    tools = _tools(comp)
    media_in = [tool for tool in tools if tool.GetAttrs().get("TOOLS_RegID") == "MediaIn"]
    media_out = [tool for tool in tools if tool.GetAttrs().get("TOOLS_RegID") == "MediaOut"]
    if len(tools) != 2 or len(media_in) != 1 or len(media_out) != 1:
        raise FusionZoomError("Requires a clean graph with exactly one MediaIn and one MediaOut")
    comp.Lock()
    try:
        transform = comp.AddTool("Transform")
        if not transform:
            raise FusionZoomError("Could not create Transform")
        if transform.ConnectInput("Input", media_in[0]) is False:
            raise FusionZoomError("Could not connect MediaIn to Transform")
        if not transform.AddModifier("Size", "BezierSpline"):
            raise FusionZoomError("Could not add Size BezierSpline")
        # Establish the endpoint keys using the same path as the local probe.
        if transform.SetInput("Size", start_size, start) is False:
            raise FusionZoomError("Could not establish the start Size key")
        if transform.SetInput("Size", end_size, end) is False:
            raise FusionZoomError("Could not establish the end Size key")
        output = transform.Size.GetConnectedOutput()
        spline = output.GetTool() if output else None
        if not spline:
            raise FusionZoomError("Size has no accessible spline modifier")
        # Flags.Linear is the locally verified 21.1 route. Do not supply LH/RH.
        result = spline.SetKeyFrames({
            start: {1: start_size, "Flags": {"Linear": True}},
            end: {1: end_size, "Flags": {"Linear": True}},
        }, True)
        if result is False:
            raise FusionZoomError("SetKeyFrames explicitly returned false")
        values = [transform.GetInput("Size", start + frame) for frame in range(fusion_frames)]
        validate_linear_values(values, start_size, end_size)
        keyframes = spline.GetKeyFrames()
        validate_endpoint_keys(keyframes, start, end, start_size, end_size)
        if media_out[0].ConnectInput("Input", transform) is False:
            raise FusionZoomError("Could not connect verified Transform to MediaOut")
    finally:
        comp.Unlock()

    # Export/import must happen unlocked, and with the exact original native
    # source metadata. Never rewrite Loader/Saver or source paths in the .comp:
    # Resolve's own ImportFusionComp converts the exported nodes back to native.
    before_names = _names(item)
    if len(before_names) != 1:
        raise FusionZoomError("Expected one composition before persistence roundtrip")
    media_pool_path = _source_path(item)
    before = _read_comp_evidence(comp, before_names[0], duration, media_pool_path, (start_size, end_size), timebase)
    _require_graph(before, "Pre-export graph verification failed")
    work = _make_scratch_directory(scratch_dir)
    export_path = work / "linear_zoom.comp"
    if export_path.exists() or not item.ExportFusionComp(str(export_path), 1):
        raise FusionZoomError("ExportFusionComp failed; no durable success is claimed", {"export_path": str(export_path)})
    if not export_path.is_file() or export_path.stat().st_size == 0:
        raise FusionZoomError("ExportFusionComp did not create a nonempty .comp file")
    export_hash = hashlib.sha256(export_path.read_bytes()).hexdigest()
    imported = item.ImportFusionComp(str(export_path))
    if not imported:
        raise FusionZoomError("ImportFusionComp failed; inspect owned item before retrying", {"export_path": str(export_path)})
    after_names = _names(item)
    # Local 21.1 materializes the previously in-memory Composition 1 in place.
    # Do not guess the active comp or delete another comp if a build behaves
    # differently: stop with the exported recovery artifact available.
    if len(after_names) != 1:
        raise FusionZoomError("Import left multiple/no compositions; explicit reconciliation required", {
            "before_names": before_names, "after_names": after_names, "export_path": str(export_path)})
    imported_name = after_names[0]
    if not item.LoadFusionCompByName(imported_name):
        raise FusionZoomError("Could not load imported composition; project must not be reported complete")
    reread = item.GetFusionCompByName(imported_name)
    if not reread:
        raise FusionZoomError("Cannot reread the loaded imported composition by name")
    after_timebase = _native_timebase(item, timeline_fps, expected_source_fps, expected_source_range)
    after = _read_comp_evidence(reread, imported_name, _duration(item), _source_path(item), (start_size, end_size), after_timebase)
    _require_graph(after, "Imported graph verification failed")
    try:
        validate_persistence_binding(before, after)
    except FusionZoomError as exc:
        raise FusionZoomError(str(exc), {"before": before, "after": after}) from exc
    return {
        "schema_version": 3, "status": "imported_verified_pending_project_save",
        "method": "Fusion.Transform.Size.BezierSpline.Flags.Linear.ExportImportLoad",
        "duration_frames": duration, "local_range": [0, duration - 1],
        "comp_range": after["comp_range"], "comp_attributes": after["comp_attributes"],
        "native_timebase": after["native_timebase"], "clock_mapping": after["clock_mapping"],
        "fusion_frame_count": fusion_frames,
        "created_comp": count == 0, "start_size": start_size, "end_size": end_size,
        "size_values": after["size_values"], "keyframes": after["keyframes"], "validation": after["validation"],
        "linear_readback": True, "export_path": str(export_path), "export_sha256": export_hash,
        "imported_comp_name": imported_name, "imported_graph": after,
        "source_binding_preserved": True, "requires_project_save": True,
        "requires_reopen_verification": True, "persistence_verified": False,
        "private_source_paths": True, "requires_visual_validation": True,
        "visual_validation_note": "SaveProject, reopen and reread the graph, then verify actual first/middle/last timeline frames; live numeric readback alone is insufficient.",
    }
