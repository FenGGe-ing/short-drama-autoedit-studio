"""Offline guard for explicit subtitle, tail sound and freeze-zoom choices.

Only reads the selected timeline template and font files. Does not connect to
Resolve or infer dialogue, inspect media content, or certify font recognition.
Plans without a style_contract remain compatible with the previous executor.
"""
from __future__ import annotations

import hashlib
import math
import ntpath
from pathlib import Path
import re
import unicodedata


PROFILE_TEMPLATES = {
    name: Path(__file__).resolve().parents[1] / "assets" / "subtitle_profiles" / (name + "_native_v002.drt")
    for name in ("domestic", "overseas")
}
# User-approved hard limits, never overridable by fields in the edit plan.
PROFILE_MAX_LINES = {"domestic": 1, "overseas": 2}
# All boundaries recognized by str.splitlines(), with CRLF treated as one.
# re.split also retains a trailing empty line, so "text\n" cannot evade a
# domestic single-line check the way len(text.splitlines()) could.
LINE_BOUNDARY = re.compile(r"\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")
REQUIRED_FIELDS = frozenset({
    "subtitle_profile", "template_sha256", "font_path", "font_sha256",
    "tail_video_index", "tail_audio_index", "freeze_video_index",
    "freeze_start_size", "freeze_end_size", "subtitle_corrections",
})


class StyleContractError(RuntimeError):
    """The reviewed style contract is incomplete or the plan violates it."""


def _require(condition, message):
    if not condition:
        raise StyleContractError(message)


def _number(value, label):
    _require(type(value) in (int, float) and math.isfinite(value), label + " must be a finite number, not bool")
    return value


def _integer(value, label, minimum=0):
    _require(type(value) is int and value >= minimum, label + " must be an integer >= " + str(minimum))
    return value


def _text(value, label):
    _require(isinstance(value, str) and bool(value.strip()), label + " must be a nonempty string")
    return value


def _digest(value, label):
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None,
             label + " must be a 64-character SHA-256 hex string")
    return value.lower()


def _file_hash(path_value, label):
    path = Path(_text(path_value, label)).expanduser()
    _require(path.is_file(), label + " must identify an existing file")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise StyleContractError(label + " could not be read: " + str(exc)) from exc
    return path.resolve(), digest.hexdigest()


def _segment(plan, kind, index, fps, timeline_duration):
    entries = plan.get(kind)
    _require(isinstance(entries, list), kind + " must be an array")
    _integer(index, kind + " index")
    _require(index < len(entries), kind + " index is outside the array")
    segment = entries[index]
    _require(isinstance(segment, dict), kind + " segment must be an object")
    label = kind + "[" + str(index) + "]"
    path = _text(segment.get("path"), label + ".path")
    start = _integer(segment.get("in"), label + ".in")
    end = _integer(segment.get("out"), label + ".out", 1)
    _require(end > start, label + " source interval must be nonempty")
    at = _integer(segment.get("at"), label + ".at")
    source_fps = _number(segment.get("source_fps"), label + ".source_fps")
    _require(source_fps > 0, label + ".source_fps must be positive")
    if "duration" in segment:
        duration = _integer(segment["duration"], label + ".duration", 1)
    else:
        try:
            converted = (end - start) * fps / source_fps
            _require(math.isfinite(converted), label + " converted duration must be finite")
            duration = math.floor(converted)
        except (OverflowError, ValueError) as exc:
            raise StyleContractError(label + " duration conversion is invalid") from exc
        _require(duration > 0, label + " effective duration must be positive")
    _require(at + duration <= timeline_duration, label + " extends past timeline end")
    return segment, {"index": index, "path": path, "in": start, "out": end,
                     "at": at, "source_fps": source_fps, "effective_duration": duration,
                     "timeline_end": at + duration}


def _subtitle(entry, label, timeline_duration):
    _require(isinstance(entry, dict), label + " must be an object")
    start = _integer(entry.get("start"), label + ".start")
    end = _integer(entry.get("end"), label + ".end", 1)
    _require(start < end <= timeline_duration, label + " interval is invalid")
    return {"start": start, "end": end, "text": _text(entry.get("text"), label + ".text")}


def validate_style_contract(plan):
    """Return verified plan/file evidence or None when no contract is supplied.

    Array indices are zero-based. All listed contract fields are mandatory.
    template_sha256 pins bytes; the bundled profile template independently binds
    those bytes to domestic/overseas. Font hashes prove a local dependency file,
    never that the running Resolve process has recognized/used that font.
    """
    _require(isinstance(plan, dict), "plan must be an object")
    if "style_contract" not in plan:
        return None
    contract = plan["style_contract"]
    _require(isinstance(contract, dict), "style_contract must be an object when present")
    missing = sorted(REQUIRED_FIELDS.difference(contract))
    _require(not missing, "style_contract is missing fields: " + ", ".join(missing))
    profile = contract["subtitle_profile"]
    _require(isinstance(profile, str) and profile in PROFILE_TEMPLATES,
             "subtitle_profile must be domestic or overseas")
    expected_template = _digest(contract["template_sha256"], "template_sha256")
    template_path, template_hash = _file_hash(plan.get("timeline_template"), "timeline_template")
    _require(template_path.suffix.lower() == ".drt", "timeline_template must be a DRT file")
    _require(template_hash == expected_template, "timeline_template SHA-256 differs from the style contract")
    _, profile_hash = _file_hash(str(PROFILE_TEMPLATES[profile]), "bundled " + profile + " profile template")
    _require(template_hash == profile_hash, "timeline_template bytes do not match the selected subtitle_profile")
    expected_font = _digest(contract["font_sha256"], "font_sha256")
    font_path, font_hash = _file_hash(contract["font_path"], "font_path")
    _require(font_hash == expected_font, "Font SHA-256 differs from the style contract")

    fps = _number(plan.get("fps"), "plan.fps")
    _require(fps > 0, "plan.fps must be positive")
    timeline_duration = _integer(plan.get("duration"), "plan.duration", 1)
    _, tail_video = _segment(plan, "video", contract["tail_video_index"], fps, timeline_duration)
    _, tail_audio = _segment(plan, "audio", contract["tail_audio_index"], fps, timeline_duration)
    _require(ntpath.splitext(tail_video["path"])[1].lower() == ".mov",
             "Tail video must be a MOV file for the Screen composite mode")
    video_path = ntpath.normcase(ntpath.normpath(tail_video["path"]))
    audio_path = ntpath.normcase(ntpath.normpath(tail_audio["path"]))
    _require(video_path == audio_path, "Tail video and native tail audio must use the same source path")
    for field in ("in", "out", "at", "source_fps", "effective_duration"):
        _require(tail_video[field] == tail_audio[field], "Tail video/audio differ in " + field)
    _require(tail_video["timeline_end"] == timeline_duration, "Tail video/audio must end at timeline end")

    freeze, freeze_evidence = _segment(plan, "video", contract["freeze_video_index"], fps, timeline_duration)
    first = _number(contract["freeze_start_size"], "freeze_start_size")
    last = _number(contract["freeze_end_size"], "freeze_end_size")
    _require(first == 1.0 and last == 1.1, "Freeze style requires exactly 100% -> 110% zoom")
    zoom = freeze.get("linear_zoom")
    _require(isinstance(zoom, dict), "Freeze segment is missing editable linear_zoom")
    zoom_first = _number(zoom.get("start"), "freeze.linear_zoom.start")
    zoom_last = _number(zoom.get("end"), "freeze.linear_zoom.end")
    _require(zoom_first == first and zoom_last == last, "Freeze linear_zoom endpoints differ from the style contract")
    _require(freeze_evidence["effective_duration"] >= 2, "Freeze zoom requires at least two frames")
    _require(freeze_evidence["timeline_end"] == timeline_duration, "Freeze segment must end at timeline end")
    freeze_evidence.update(start_size=first, end_size=last, editable_zoom_requested=True)

    corrections = contract["subtitle_corrections"]
    _require(isinstance(corrections, list), "subtitle_corrections must be an array")
    subtitles = plan.get("subtitles")
    _require(isinstance(subtitles, list), "plan.subtitles must be an array")
    entries = [_subtitle(subtitle, "subtitle[" + str(index) + "]", timeline_duration)
               for index, subtitle in enumerate(subtitles)]
    max_lines = PROFILE_MAX_LINES[profile]
    observed_lines = []
    for index, entry in enumerate(entries):
        # Inspect the untouched source text; do not strip, normalize or join it.
        if profile == "domestic":
            _require(not any(unicodedata.category(char).startswith("P") for char in entry["text"]),
                     "subtitle[" + str(index) + "] contains punctuation forbidden for domestic subtitles")
        line_count = len(LINE_BOUNDARY.split(entry["text"]))
        _require(line_count <= max_lines,
                 "subtitle[" + str(index) + "] exceeds " + profile + " hard limit of " + str(max_lines) + " line(s)")
        observed_lines.append(line_count)
    correction_evidence, intervals = [], set()
    for index, value in enumerate(corrections):
        expected = _subtitle(value, "subtitle_corrections[" + str(index) + "]", timeline_duration)
        interval = (expected["start"], expected["end"])
        _require(interval not in intervals, "Duplicate correction interval is ambiguous")
        intervals.add(interval)
        overlaps = [(number, entry) for number, entry in enumerate(entries)
                    if entry["start"] < expected["end"] and entry["end"] > expected["start"]]
        _require(len(overlaps) == 1 and overlaps[0][1] == expected,
                 "Subtitle correction must exactly match one planned interval and text: " + str(interval))
        correction_evidence.append(dict(expected, subtitle_index=overlaps[0][0], exact_match=True))

    from subtitle_layout import inspect_subtitle_layout
    layout=inspect_subtitle_layout(plan)
    # Width is an editorial quality finding, not an unsafe render interval.
    # Keep the measured failure intact while allowing editable human handoff.
    # Syntax/line-count checks and real font/template resource checks above
    # remain mandatory. Other malformed layout errors are not exempted.
    errors = [row for row in layout.get('issues', []) if row.get('severity') == 'error']
    _require(not any(row.get('code') != 'subtitle_layout_overwidth' for row in errors)
             and (layout.get('status') != 'invalid' or
                  bool(errors) and all(row.get('code') == 'subtitle_layout_overwidth' for row in errors)),
             'Subtitle layout structure failed at unchanged template style: '+
             '; '.join(row['message'] for row in layout.get('issues', [])[:3]))
    pending = [{**row, 'severity': 'pending', 'quality_finding': True}
               for row in layout.get('issues', [])]
    return {"schema_version": 1, "status": "validated_offline", "subtitle_profile": profile,
            "template": {"path": str(template_path), "sha256": template_hash, "matches_profile": True},
            "font_dependency": {"path": str(font_path), "sha256": font_hash, "file_verified": True,
                                "resolve_runtime_recognition_verified": False},
            "tail_video": tail_video, "tail_audio": tail_audio, "tail_native_audio_aligned": True,
            "tail_composite": {"required_mode": "resolve.COMPOSITE_SCREEN", "runtime_verified": False},
            "freeze": freeze_evidence, "subtitle_corrections": correction_evidence,
            "subtitle_layout": {**layout,"max_lines": max_lines, "checked_subtitles": len(entries),
                                "maximum_observed_lines": max(observed_lines, default=0)},
            "pending": pending, "quality_pending": bool(pending), "completion_ready": not pending,
            "resolve_render_verified": False, "media_content_verified": False}
