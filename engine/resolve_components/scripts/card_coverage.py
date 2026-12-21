"""Check multi-file card decisions against the live inventory and used video.

This module does not select takes, infer content from names, or stop a batch.
It returns unresolved issues for the existing timeline-marker workflow. Sparse
frame/audio artifacts bind a supplied content judgment to a real source; their
existence alone never proves semantic understanding.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import hashlib

from inspect_inputs import scan_media


def path_key(path):
    return os.path.normcase(os.path.normpath(str(Path(path).resolve()))).casefold()


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _segments(rows):
    """Only timeline video source ranges count, not imported media paths."""
    result = {}
    if not isinstance(rows, list):
        return result
    for row in rows:
        if not isinstance(row, dict) or not _nonempty(row.get("path")) or row.get("enabled") is False:
            continue
        start, end = row.get("in"), row.get("out")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end):
            continue
        result.setdefault(path_key(row["path"]), []).append(row)
    return result


def _evidence_issue(row, source):
    evidence = row.get("evidence")
    if not isinstance(evidence, dict) or not _nonempty(evidence.get("observation")):
        return "Content observation is missing; filename or take order cannot establish coverage."
    metadata_path = evidence.get("metadata_path")
    if not _nonempty(metadata_path) or not Path(metadata_path).is_absolute():
        return "Per-file media evidence metadata_path must be an absolute path."
    try:
        metadata = _load(metadata_path)
        fingerprint = metadata.get("fingerprint", {}).get("source", {})
        if (path_key(metadata.get("source", "")) != path_key(source["path"])
                or path_key(fingerprint.get("path", "")) != path_key(source["path"])
                or any(fingerprint.get(field) != source.get(field) for field in ("size_bytes", "mtime_ns"))):
            return "Content evidence belongs to another file or an older source revision."
        with Path(source['path']).open('rb') as handle:
            current_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
        if fingerprint.get('sha256') != current_hash:
            return "Source content hash is missing or changed; refresh only this file's evidence."
        if metadata.get("status") != "ok":
            return "Content evidence is incomplete; review this file instead of silently dropping it."
        frames = metadata.get("frames")
        if not isinstance(frames, list) or not frames:
            return "Content evidence has no sampled source frames."
        for frame in frames:
            frame_path = Path(frame["path"])
            if not frame_path.is_file() or frame_path.stat().st_size <= 0:
                return "A source-frame evidence artifact is missing or empty."
        # Old capped samples cannot establish review of an unseen source tail.
        if ((metadata.get('frame_limit_reached') or 'visual_sampling' in metadata)
                and metadata.get('visual_sampling', {}).get('status') != 'full_span_sparse'):
            return "Frame cap left source coverage unverified; sample its unseen range before deciding use/exclude."
        audio = metadata.get("audio", {})
        if audio.get("status") not in ("ok", "no_audio_stream"):
            return "Source audio evidence is incomplete."
        if audio.get("status") == "ok":
            wav = Path(audio.get("wav_path") or "")
            if not wav.is_file() or wav.stat().st_size <= 0:
                return "Source audio evidence artifact is missing or empty."
        artifacts = metadata.get('artifacts')
        if not isinstance(artifacts, list) or not artifacts:
            return 'Evidence artifact hashes are missing; refresh only this evidence set.'
        required_artifacts = {path_key(frame['path']) for frame in frames}
        if audio.get('status') == 'ok':
            required_artifacts.add(path_key(audio['wav_path']))
        indexed_artifacts = {path_key(item['path']): item for item in artifacts}
        if not required_artifacts <= set(indexed_artifacts):
            return 'Frame/audio evidence is absent from its artifact hash manifest.'
        for identity in required_artifacts:
            item = indexed_artifacts[identity]
            with Path(item['path']).open('rb') as handle:
                content_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
            if item.get('sha256') != content_hash:
                return 'Source-frame/audio evidence content changed; refresh only this evidence set.'
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return "Cannot read per-file content evidence: " + str(error)
    return None


def _window_issues(row, used, problem):
    """Check supplied observed source windows, never infer a story from prose."""
    if row.get('decision') != 'use':
        return
    windows = row.get('required_source_windows')
    if not isinstance(windows, list) or not windows:
        problem('card_required_windows_missing', 'Used source needs observed required_source_windows in source frames.')
        return
    spans = sorted((s['in'], s['out']) for s in used)
    for window in windows:
        if (not isinstance(window, list) or len(window) != 2 or
                any(type(v) is not int for v in window) or not 0 <= window[0] < window[1]):
            problem('card_required_window_invalid', 'Required source windows must be positive integer half-open frame pairs.')
            continue
        cursor = window[0]
        for start, end in spans:
            if start > cursor:
                break
            if end > cursor:
                cursor = end
        if cursor < window[1]:
            problem('card_required_window_omitted', 'Observed required source window is not covered: ' + str(window))
    # Optional machine-extracted word bounds: zero-length ASR words stay unknown.
    words = row.get('evidence', {}).get('word_intervals_source_frames', [])
    if not isinstance(words, list):
        problem('card_word_bounds_invalid', 'Word intervals must be an array.')
        return
    for word in words:
        if not isinstance(word, dict) or any(type(word.get(k)) not in (int, float) or not math.isfinite(word[k]) for k in ('start', 'end')):
            problem('card_word_bounds_invalid', 'Word bounds require finite source-frame start/end.')
            continue
        if word['end'] <= word['start']:
            continue
        if any(word['start'] < cut < word['end'] for span in spans for cut in span):
            problem('card_cut_inside_word', 'Review only the source cut inside word ' + str(word.get('text', '')) + ': ' + str([word['start'], word['end']]))


def _inspect_card_coverage(plan, actual_video=None, required=None):
    """Return issues without raising; callers keep editing and mark at batch end.

    `source_inventory_path` is the original inspect_inputs JSON. The media root
    is scanned again, so deleting a supplemental row from that JSON does not
    hide it. All target/unknown sources require `card_coverage.files` decisions. Each row
    has path, decision (use/exclude), relationship, reason, and evidence with
    metadata_path + observation. Excluded alternatives/duplicates identify the
    same-card sources that cover them in covered_by. Complementary sources must
    actually be used; unusable or out_of_scope footage may have a reasoned
    exclusion. No filename suffix establishes any relationship.

    An inventoried unnamed source can join an existing named card using an
    explicit card_key and content-based binding_reason in its decision. The
    source's own evidence must be valid, and an existing numeric identity may
    not be reassigned. Unbound unnamed files acquire no inferred membership.

    actual_video, when supplied, is read back from the target timeline as
    [{path, in, out, at}], with nonempty half-open SOURCE ranges. Do not pass
    media-pool imports. Legacy plans without a script_title or inventory retain
    compatibility unless required=True was requested explicitly.
    """
    report = {"schema_version": 1, "status": "verified", "issues": [], "groups": [],
              "checked_against": "actual_video" if actual_video is not None else "planned_video",
              "inventory_file_count": 0, "review_required_file_count": 0,
              "reviewed_file_count": 0, "review_scope": "all_current_episode_and_unassigned_sources"}

    def issue(code, message, group=None, path=None, at=0):
        report["issues"].append({"code": code, "message": message, "group": group,
                                 "path": path, "at": at})

    def finish():
        if report["issues"]:
            report["status"] = "issues"
        return report

    if not isinstance(plan, dict):
        issue("invalid_card_plan", "Card coverage needs a plan object.")
        return finish()
    required = bool(plan.get("script_title")) if required is None else required
    source_inventory = plan.get("source_inventory_path")
    if not _nonempty(source_inventory):
        if required or "card_coverage" in plan:
            issue("source_inventory_missing", "Full source inventory is missing; supplemental-card coverage is unverified.")
        else:
            report["status"] = "not_required"
        return finish()
    if not Path(source_inventory).is_absolute():
        issue("source_inventory_invalid", "source_inventory_path must be absolute.")
        return finish()
    try:
        inventory = _load(source_inventory)
        media = inventory["media"]
        if inventory.get("schema_version") != 1 or not isinstance(media.get("files"), list):
            raise ValueError("Expected a complete inspect_inputs manifest")
        root = Path(media["root"])
        if not root.is_absolute():
            raise ValueError("Inventory media root must be absolute")
        target = inventory.get("requested_episode")
        if target is not None and (type(target) is not int or target < 0):
            raise ValueError("Inventory requested_episode must be an integer or null")
        fresh, warnings = scan_media(root, target)
        for warning in warnings:
            if warning["code"] in ("media_directory_unreadable", "media_stat_failed"):
                issue("source_inventory_unreadable", warning["message"], path=warning.get("path"))
        scope = media.get('inventory_scope')
        if scope is not None:
            contract = plan.get('planning_contract', {})
            if (scope != 'requested_episode_and_unassigned' or target is None or
                    not isinstance(contract, dict) or contract.get('schema_version') != 1 or
                    contract.get('workflow') != 'task-v1' or str(plan.get('episode')) != str(target)):
                raise ValueError('Scoped inventory requires task-v1 and the matching requested episode')
            # task_pipeline stores only this episode and unassigned files.
            # Reapply that exact scope to the live scan; never trust the saved
            # file list to decide which current/unknown additions need review.
            fresh['files'] = [entry for entry in fresh['files']
                              if entry.get('parsed_card') is None or entry['parsed_card']['episode'] == target]
            report['inventory_scope'] = scope
        current = {path_key(entry["path"]): entry for entry in fresh["files"]}
        indexed = {path_key(entry["path"]): entry for entry in media["files"]}
        report["source_inventory_path"] = str(Path(source_inventory).resolve())
        report["inventory_file_count"] = len(current)
        if len(indexed) != len(media["files"]) or set(indexed) != set(current):
            issue("source_inventory_changed", "Full inventory no longer matches the media root; refresh inventory and review added or removed files.")
        for key in set(indexed) & set(current):
            if any(indexed[key].get(field) != current[key].get(field) for field in ("size_bytes", "mtime_ns")):
                issue("source_inventory_stale", "Source changed since inventory; refresh its content evidence.", path=current[key]["path"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        issue("source_inventory_invalid", "Cannot verify the complete source inventory: " + str(error))
        return finish()

    used = _segments(plan.get("video", []) if actual_video is None else actual_video)
    coverage = plan.get("card_coverage", {})
    if not isinstance(coverage, dict):
        coverage = {}
        issue("card_coverage_invalid", "card_coverage must be an object.")
    rows = coverage.get("files", [])
    if not isinstance(rows, list):
        rows = []
        issue("card_coverage_invalid", "card_coverage.files must contain per-file decisions.")
    if coverage and coverage.get("schema_version") != 1:
        issue("card_coverage_invalid", "card_coverage schema_version must be 1.")
    decisions = {}
    for row in rows:
        if not isinstance(row, dict) or not _nonempty(row.get("path")) or not Path(row["path"]).is_absolute():
            issue("card_decision_invalid", "A card decision has no absolute source path.")
            continue
        key = path_key(row["path"])
        if key not in current:
            issue("card_decision_unknown_source", "Card decision is not in the complete source inventory.", path=row["path"])
        if key in decisions:
            issue("card_decision_duplicate", "One file has conflicting or repeated card decisions.", path=row["path"])
        decisions[key] = row

    groups = {group["key"]: {**group, "candidate_paths": list(group["candidate_paths"])}
              for group in fresh["candidate_groups"]}
    evidence_cache = {}
    for key, row in decisions.items():
        if "card_key" not in row or key not in current:
            continue
        assigned = row["card_key"]
        if not isinstance(assigned, str) or not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", assigned):
            issue("card_binding_invalid", "Explicit card_key must be an episode-scene-card key.", path=row["path"])
            continue
        assigned = "-".join(str(int(part)) for part in assigned.split("-"))
        parsed = current[key].get("parsed_card")
        if parsed and parsed["key"] != assigned:
            issue("card_binding_conflict", "Semantic binding cannot override an existing numeric card identity.", group=assigned, path=row["path"])
            continue
        if target is not None and int(assigned.split("-")[0]) != target:
            issue("card_binding_episode_mismatch", "Semantic card binding belongs to another episode.", group=assigned, path=row["path"])
            continue
        if assigned not in groups:
            issue("card_binding_anchor_missing", "Semantic card binding needs an inventoried named card as its anchor.", group=assigned, path=row["path"])
            continue
        if not _nonempty(row.get("binding_reason")):
            issue("card_binding_reason_missing", "Semantic card binding needs a content-based binding_reason.", group=assigned, path=row["path"])
            continue
        evidence_cache[key] = _evidence_issue(row, current[key])
        if evidence_cache[key]:
            issue("card_binding_evidence_invalid", evidence_cache[key], group=assigned, path=row["path"])
            continue
        if key not in {path_key(path) for path in groups[assigned]["candidate_paths"]}:
            groups[assigned]["candidate_paths"].append(current[key]["path"])

    grouped = {path_key(path) for group in groups.values() for path in group['candidate_paths']}
    for key, source in current.items():
        if key not in grouped and source.get('target_relation') != 'other_episode':
            groups['unassigned:' + key] = {'key': 'unassigned', 'candidate_paths': [source['path']]}
    for group in groups.values():
        keys = {path_key(path) for path in group["candidate_paths"]}
        report["review_required_file_count"] += len(keys)
        summary = {"key": group["key"], "source_count": len(keys), "files": []}
        report["groups"].append(summary)
        starts = [row.get("at", 0) for key in keys for row in used.get(key, [])
                  if type(row.get("at", 0)) is int and row.get("at", 0) >= 0]
        group_at = min(starts, default=0)
        for path in group["candidate_paths"]:
            key = path_key(path)
            row = decisions.get(key)
            item_starts = [segment.get('at', 0) for segment in used.get(key, [])
                           if type(segment.get('at', 0)) is int and segment.get('at', 0) >= 0]
            at = min(item_starts, default=group_at)
            result = {"path": path, "used_video_segments": len(used.get(key, [])),
                      "decision": row.get("decision") if row else "unreviewed",
                      "relationship": row.get("relationship") if row else None,
                      "reason": row.get("reason") if row else None}
            summary["files"].append(result)

            def problem(code, message):
                issue(code, message, group=group["key"], path=path, at=at)

            if not row:
                problem("card_file_unreviewed", "Source has no content review or use/exclude decision; reuse valid evidence, inspect only this missing source.")
                continue
            report['reviewed_file_count'] += 1
            if row.get("decision") not in ("use", "exclude"):
                problem("card_decision_invalid", "Each same-card file needs a use or exclude decision.")
            if row.get("relationship") not in ("standalone", "complementary", "alternative", "duplicate", "unusable", "out_of_scope"):
                problem("card_relationship_missing", "Classify this file from actual content, not its name or suffix.")
            if not _nonempty(row.get("reason")):
                problem("card_reason_missing", "Per-file use/exclusion reason is missing.")
            if key not in evidence_cache:
                evidence_cache[key] = _evidence_issue(row, current[key])
            evidence_issue = evidence_cache[key]
            if evidence_issue:
                problem("card_content_evidence_invalid", evidence_issue)
            if row.get("decision") == "use" and key not in used:
                problem("card_used_source_missing", "Reviewed source marked use has no nonempty video source segment in the target timeline/plan.")
            _window_issues(row, used.get(key, []), problem)
            if row.get("decision") == "exclude":
                if key in used:
                    problem("card_excluded_source_used", "Excluded source is present in video; reconcile the per-file decision.")
                if row.get("relationship") == "complementary":
                    problem("card_complement_omitted", "Complementary story content was excluded; include its needed source interval or reassess it using actual content evidence.")
                if row.get("relationship") in ("alternative", "duplicate"):
                    covered = row.get("covered_by")
                    valid = (isinstance(covered, list) and bool(covered)
                             and all(_nonempty(p) and Path(p).is_absolute() for p in covered))
                    covered_keys = {path_key(p) for p in covered} if valid else set()
                    if (not covered_keys or key in covered_keys or not covered_keys <= keys
                            or not covered_keys <= set(used)
                            or any(decisions.get(k, {}).get("decision") != "use" for k in covered_keys)):
                        problem("card_alternative_uncovered", "Excluded alternative/duplicate must identify reviewed, actually used same-card sources that cover its content.")
    return finish()


def inspect_card_coverage(plan, actual_video=None, required=None):
    """Non-blocking public adapter; see _inspect_card_coverage for the contract."""
    try:
        return _inspect_card_coverage(plan, actual_video=actual_video, required=required)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
        return {"schema_version": 1, "status": "issues", "groups": [],
                "checked_against": "actual_video" if actual_video is not None else "planned_video",
                "inventory_file_count": 0, "review_required_file_count": 0,
                "issues": [{"code": "card_coverage_unreadable", "group": None, "path": None, "at": 0,
                            "message": "Card coverage could not be verified: " + str(error)}]}
