#!/usr/bin/env python3
"""Bind exception-only picture-and-sound reviews to a plan and preview.

This module checks review-record completeness, not creative quality. Extracted
clips, ASR, waveform measurements, and a filled JSON file are not proof of actual
listening. A reviewer must watch and hear the indicated rendered intervals.
Only the Python standard library is required; optional extraction uses an
explicitly supplied local ffmpeg executable. Never connects to Resolve.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


SCHEMA_VERSION = 1
DECLARATION_NOTICE = (
    "Completeness is checked automatically; creative verdicts are declared by "
    "the reviewer. Extraction, ASR and measurements never constitute listening."
)
NO_REVIEW_NOTICE = (
    "No exception triggers were declared; no additional picture-and-audio "
    "review is required. Creative quality has not been assessed."
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read JSON {path}: {exc}") from exc


def file_sha256(path):
    path = Path(path)
    try:
        require(path.is_file(), f"Missing review media: {path}")
        require(path.stat().st_size > 0, f"Review media is empty: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError as exc:
        raise RuntimeError(f"Cannot hash review media {path}: {exc}") from exc


def plan_sha256(plan):
    # Keep this serialization identical to resolve_edit.build's state binding.
    try:
        return hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Plan cannot be hashed as JSON: {exc}") from exc


def _absolute_path(value, label):
    require(isinstance(value, (str, os.PathLike)) and str(value).strip(), f"{label} is required")
    path = Path(value)
    require(path.is_absolute(), f"{label} must be an absolute path")
    return path.resolve()


def _frame(value, label, duration, allow_end=False):
    limit = duration if allow_end else duration - 1
    require(type(value) is int and 0 <= value <= limit,
            f"{label} must be an integer frame within the episode")
    return value


def _review_mode(plan):
    mode = plan.get("sound_review_mode", "exceptions")
    require(mode in ("exceptions", "full"), "sound_review_mode must be exceptions or full")
    return mode


def _exception_checks(plan):
    triggers = plan.get("sound_review_triggers", [])
    require(isinstance(triggers, list), "sound_review_triggers must be a list")
    contexts, identities = [], set()
    for trigger in triggers:
        require(isinstance(trigger, dict), "Each sound review trigger must be an object")
        identity, reason = trigger.get("id"), trigger.get("reason")
        require(isinstance(identity, str) and identity.strip() and identity not in identities,
                "Sound review triggers require unique nonempty string ids")
        identities.add(identity)
        require(isinstance(reason, str) and reason.strip(), f"Trigger {identity} requires a reason")
        at = _frame(trigger.get("at"), f"Trigger {identity} at", plan["duration"])
        contexts.append({"start": max(0, at - 2 * plan["fps"]),
                         "end": min(plan["duration"], at + 3 * plan["fps"]),
                         "triggers": [{"id": identity, "at": at, "reason": reason}]})
    contexts.sort(key=lambda row: (row["start"], row["end"], row["triggers"][0]["id"]))
    merged = []
    for context in contexts:
        if merged and context["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], context["end"])
            merged[-1]["triggers"].extend(context["triggers"])
        else:
            merged.append(context)
    return [{**row, "id": f"exception:{row['start']}-{row['end']}", "kind": "exception",
             "review_scope": "whole_interval_picture_and_audio"} for row in merged]


def expected_checks(plan, *, _legacy_full=False):
    """Default to only merged exception windows; full coverage is opt-in."""
    require(isinstance(plan, dict), "Plan must be an object")
    _absolute_path(plan.get("sound_review_path"), "plan.sound_review_path")
    fps, duration = plan.get("fps"), plan.get("duration")
    require(type(fps) is int and fps in (24, 25, 30), "Review requires integer 24/25/30 fps")
    require(type(duration) is int and duration > 0, "Plan duration must be positive integer frames")
    mode = _review_mode(plan)
    if mode == "exceptions" and not _legacy_full:
        return _exception_checks(plan)
    story = plan.get("sound_story")
    require(isinstance(story, dict), "Plan requires sound_story")
    require(isinstance(story.get("beats"), list) and story["beats"], "sound_story.beats must be nonempty")
    for key in ("transitions", "events"):
        require(isinstance(story.get(key), list), f"sound_story.{key} must be a list")

    checks = [{"id": "full_episode", "kind": "full_episode", "start": 0, "end": duration,
               "review_scope": "whole_interval_picture_and_audio"}]
    beat_ids = set()
    for beat in story["beats"]:
        require(isinstance(beat, dict), "Every sound beat must be an object")
        identity = beat.get("id")
        require(isinstance(identity, str) and identity.strip() and identity not in beat_ids,
                "Sound beats require unique nonempty string ids")
        beat_ids.add(identity)
        start = _frame(beat.get("start"), f"Beat {identity} start", duration)
        end = _frame(beat.get("end"), f"Beat {identity} end", duration, allow_end=True)
        require(start < end, f"Beat {identity} must have start < end")
        checks.append({"id": "beat:" + identity, "kind": "beat", "beat_id": identity,
                       "start": start, "end": end,
                       "sample_frames": sorted({start, (start + end - 1) // 2, end - 1}),
                       "review_scope": "whole_interval_picture_and_audio"})

    for transition in story["transitions"]:
        require(isinstance(transition, dict), "Every transition must be an object")
        previous, following = transition.get("from_beat"), transition.get("to_beat")
        require(isinstance(previous, str) and isinstance(following, str) and
                previous in beat_ids and following in beat_ids and previous != following,
                "Transition must reference two different existing beat ids")
        at = _frame(transition.get("at"), "Transition at", duration)
        checks.append({"id": f"transition:{previous}->{following}@{at}", "kind": "transition",
                       "from_beat": previous, "to_beat": following, "at": at,
                       "start": max(0, at - 3 * fps), "end": min(duration, at + 5 * fps),
                       "review_scope": "whole_interval_picture_and_audio"})

    event_ids = set()
    for event in story["events"]:
        require(isinstance(event, dict), "Every sound event must be an object")
        identity = event.get("id")
        require(isinstance(identity, str) and identity.strip() and identity not in event_ids,
                "Sound events require unique nonempty string ids")
        event_ids.add(identity)
        at = _frame(event.get("at"), f"Event {identity} at", duration)
        checks.append({"id": "event:" + identity, "kind": "event", "event_id": identity, "at": at,
                       "start": max(0, at - 3 * fps), "end": min(duration, at + 5 * fps),
                       "review_scope": "whole_interval_picture_and_audio"})
    require(len({row["id"] for row in checks}) == len(checks), "Duplicate planned review check identity")
    return checks


def prepare_review(plan, preview_path):
    """Return pending checks, or a bound no-additional-review record."""
    checks = expected_checks(plan)
    preview = _absolute_path(preview_path, "preview_path")
    result = {
        "schema_version": SCHEMA_VERSION,
        "plan_sha256": plan_sha256(plan),
        "preview_path": str(preview),
        "preview_sha256": file_sha256(preview),
        "fps": plan["fps"], "duration": plan["duration"],
        "sound_review_mode": _review_mode(plan),
        "automated_semantic_validation": False,
        "checks": [],
    }
    if checks:
        result.update(status="review_pending", reviewer={"id": "", "method": "actual_picture_and_audio"},
                      creative_verdict_source="declared_by_reviewer", notice=DECLARATION_NOTICE)
    else:
        result.update(status="no_additional_review_required", creative_verdict="not_assessed",
                      creative_verdict_source="not_assessed", notice=NO_REVIEW_NOTICE)
    for row in checks:
        result["checks"].append({**row, "verdict": "unverified", "picture_review": "pending",
                                 "audio_review": "pending", "observation": ""})
    return result


def _merged_contexts(checks):
    """Whole episodes and beats use the original preview, avoiding duplicate video."""
    contexts = sorted((row for row in checks if row["kind"] in ("transition", "event", "exception")),
                      key=lambda row: (row["start"], row["end"], row["id"]))
    merged = []
    for row in contexts:
        if merged and row["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], row["end"])
            merged[-1]["check_ids"].append(row["id"])
        else:
            merged.append({"start": row["start"], "end": row["end"], "check_ids": [row["id"]]})
    return merged


def _run_ffmpeg(command):
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, timeout=1800, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Could not extract review material: {exc}") from exc
    if result.returncode:
        error = result.stderr.decode("utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"ffmpeg extraction failed ({result.returncode}): {error}")


def extract_review_materials(review, ffmpeg, clips_dir):
    """Extract merged transition/event contexts; this never changes review status."""
    contexts = _merged_contexts(review["checks"])
    if not contexts:
        return []
    executable = _absolute_path(ffmpeg, "ffmpeg")
    require(executable.is_file(), f"ffmpeg not found: {executable}")
    folder = _absolute_path(clips_dir, "clips_dir")
    require(not folder.exists(), f"Refusing to overwrite existing clips directory: {folder}")
    preview = _absolute_path(review.get("preview_path"), "preview_path")
    require(file_sha256(preview) == review.get("preview_sha256"), "Preview changed before extraction")
    folder.mkdir(parents=True)
    materials = []
    for index, context in enumerate(contexts, 1):
        stem = f"context_{index:03d}_{context['start']}_{context['end']}"
        video, audio = folder / (stem + ".mp4"), folder / (stem + ".wav")
        seek = f"{context['start'] / review['fps']:.9f}"
        length = f"{(context['end'] - context['start']) / review['fps']:.9f}"
        prefix = [str(executable), "-hide_banner", "-nostdin", "-n", "-i", str(preview),
                  "-ss", seek, "-t", length]
        reused = context["start"] == 0 and context["end"] == review["duration"]
        if reused:
            video = preview
        else:
            _run_ffmpeg(prefix + ["-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264",
                                  "-preset", "veryfast", "-crf", "18", "-c:a", "aac",
                                  "-movflags", "+faststart", str(video)])
        _run_ffmpeg(prefix + ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                              "-c:a", "pcm_s16le", str(audio)])
        materials.append({**context, "video_path": str(video), "video_sha256": file_sha256(video),
                          "audio_path": str(audio), "audio_sha256": file_sha256(audio),
                          "video_reuses_full_preview": reused, "is_listening_evidence": False})
    require(file_sha256(preview) == review["preview_sha256"], "Preview changed during extraction")
    return materials


def validate_sound_review(plan, path=None):
    """Validate declarations against exact plan, render and mandatory checks.

    Success means only that all required review declarations are present. This
    function cannot establish that a reviewer listened or judged correctly.
    """
    expected = expected_checks(plan)
    destination = _absolute_path(path if path is not None else plan["sound_review_path"], "review path")
    review = read_json(destination)
    require(isinstance(review, dict), "Sound review must be an object")
    require(type(review.get("schema_version")) is int and review["schema_version"] == SCHEMA_VERSION,
            "Sound review schema_version must be 1")
    require(review.get("plan_sha256") == plan_sha256(plan), "Sound review plan SHA does not match the current plan")
    if "sound_review_mode" not in review:
        # Only genuinely mode-less old plans can use the old complete record.
        # Removing mode from a new exceptions record cannot turn it into a waiver.
        require("sound_review_mode" not in plan and "sound_review_triggers" not in plan,
                "Review mode is missing for a plan with an explicit review contract")
        expected = expected_checks(plan, _legacy_full=True)
        mode = "full"
    else:
        mode = _review_mode(plan)
        require(review["sound_review_mode"] == mode, "Review mode differs from plan")
    require(type(review.get("fps")) is int and review["fps"] == plan["fps"] and
            type(review.get("duration")) is int and review["duration"] == plan["duration"],
            "Sound review timebase differs from plan")
    preview = _absolute_path(review.get("preview_path"), "review.preview_path")
    require(review.get("preview_sha256") == file_sha256(preview), "Sound review preview SHA does not match rendered media")
    rows = review.get("checks")
    require(isinstance(rows, list) and all(isinstance(row, dict) for row in rows), "Sound review checks must be objects")
    ids = [row.get("id") for row in rows]
    require(all(isinstance(identity, str) for identity in ids) and len(set(ids)) == len(ids),
            "Sound review has missing or duplicate check identities")
    by_id = {row["id"]: row for row in rows}
    required_ids = {row["id"] for row in expected}
    require(set(by_id) == required_ids,
            f"Sound review check set differs: missing={sorted(required_ids - set(by_id))}; extra={sorted(set(by_id) - required_ids)}")
    if expected:
        require(review.get("automated_semantic_validation") is False and
                review.get("creative_verdict_source") == "declared_by_reviewer",
                "Review must identify its creative verdict as declared by reviewer, not automatic validation")
        reviewer = review.get("reviewer")
        require(isinstance(reviewer, dict) and isinstance(reviewer.get("id"), str) and reviewer["id"].strip(),
                "Sound review needs an identified reviewer")
        require(reviewer.get("method") == "actual_picture_and_audio",
                "Sound review requires actual picture and audio review; ASR-only is insufficient")
    else:
        require(mode == "exceptions" and review.get("status") == "no_additional_review_required" and
                review.get("creative_verdict") == "not_assessed" and
                review.get("creative_verdict_source") == "not_assessed" and
                review.get("automated_semantic_validation") is False and "reviewer" not in review,
                "No-review record must say not_assessed and cannot claim reviewer or creative approval")
    for required in expected:
        row = by_id[required["id"]]
        for key, value in required.items():
            require(type(row.get(key)) is type(value) and row.get(key) == value,
                    f"Review {row['id']} has incorrect {key}; regenerate after plan changes")
        require(row.get("verdict") == "pass", f"Review {row['id']} is not passed")
        require(row.get("picture_review") == "seen", f"Review {row['id']} picture has not been seen")
        require(row.get("audio_review") == "listened", f"Review {row['id']} audio has not been listened to")
        require(isinstance(row.get("observation"), str) and row["observation"].strip(),
                f"Review {row['id']} requires a concrete observation")
    if "review_materials" in review:
        materials = review["review_materials"]
        require(isinstance(materials, list), "review_materials must be a list")
        contexts = _merged_contexts(expected)
        require(len(materials) == len(contexts), "Extracted review material context count differs")
        for material, context in zip(materials, contexts):
            require(isinstance(material, dict) and all(material.get(k) == v for k, v in context.items()),
                    "Extracted review material context differs from planned checks")
            require(material.get("is_listening_evidence") is False, "Extracted clips cannot be declared automatic listening evidence")
            for kind in ("video", "audio"):
                media = _absolute_path(material.get(kind + "_path"), kind + " review material")
                require(material.get(kind + "_sha256") == file_sha256(media), f"Extracted {kind} review material changed")
    result = {"review_path": str(destination), "sound_review_mode": mode,
              "plan_sha256": review["plan_sha256"], "preview_sha256": review["preview_sha256"],
              "check_count": len(expected), "automated_semantic_validation": False}
    if expected:
        result.update(status="review_record_complete", reviewer=reviewer, creative_verdict="declared_pass",
                      creative_verdict_source="declared_by_reviewer", notice=DECLARATION_NOTICE)
    else:
        result.update(status="no_additional_review_required", creative_verdict="not_assessed",
                      creative_verdict_source="not_assessed", notice=NO_REVIEW_NOTICE)
    return result


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except FileExistsError as exc:
        raise RuntimeError(f"Refusing to overwrite review: {path}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Create unverified picture-and-audio review checks")
    prepare.add_argument("--plan", required=True)
    prepare.add_argument("--preview", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--ffmpeg")
    prepare.add_argument("--clips-dir")
    validate = commands.add_parser("validate", help="Check review declarations, not automatic creative quality")
    validate.add_argument("--plan", required=True)
    validate.add_argument("--review")
    args = parser.parse_args(argv)
    try:
        plan = read_json(args.plan)
        if args.command == "prepare":
            output = _absolute_path(args.output, "output")
            require(not output.exists(), f"Refusing to overwrite review: {output}")
            designated = _absolute_path(plan.get("sound_review_path"), "plan.sound_review_path")
            require(output == designated, "Output must equal the plan's predeclared sound_review_path")
            require(bool(args.ffmpeg) == bool(args.clips_dir), "Supply both --ffmpeg and --clips-dir for extraction")
            review = prepare_review(plan, args.preview)
            if args.ffmpeg and review["checks"]:
                review["review_materials"] = extract_review_materials(review, args.ffmpeg, args.clips_dir)
            write_new_json(output, review)
            result = {"status": review["status"], "review_path": str(output), "check_count": len(review["checks"]),
                      "sound_review_mode": review["sound_review_mode"],
                      "automated_semantic_validation": False, "notice": review["notice"]}
            if not review["checks"]:
                result["creative_verdict"] = "not_assessed"
        else:
            result = validate_sound_review(plan, args.review)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
