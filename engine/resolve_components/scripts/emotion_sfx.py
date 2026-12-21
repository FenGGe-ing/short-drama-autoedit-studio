#!/usr/bin/env python3
"""Deterministic emotional-SFX bindings, diversity audit, and saved-use ledger.

This checks supplied listening observations; it never listens or approves an
asset itself. The original audio, music, tails and explicitly diegetic SFX are
outside the emotional diversity policy. Unknown SFX scopes remain unresolved.
"""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys

# The isolated portable runtime does not add the script directory.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import re

from music_reuse import (_atomic_write, _episode_key, _ledger_lock,
                         normalized_script_title)


SCHEMA_VERSION = 1
INTENSITIES = ("low", "medium", "high")
KINDS = ("emotional", "diegetic")
EXCEPTIONS = ("motif", "recall", "limited_library")
SELECTION_PRIORITY = ["emotion_and_intensity_fit", "unused_suitable_sound",
                      "repeat_requires_replacement_or_manual_warning"]
OBSERVATION_FIELDS = ("id", "sha256", "start_seconds", "end_seconds", "principal_hit_seconds", "emotions", "intensities", "timbre", "rhythm", "tail", "review_status", "reviewer", "observation", "forbidden_emotions", "family_id", "family_review_status", "family_reviewer", "family_observation")
SOURCE_PENDING_STATUS = "verified_source_identity_quality_pending"
ACTUAL_PENDING_STATUS = "verified_actual_usage_quality_pending"


def _snapshot(row):
    return {key: row[key] for key in OBSERVATION_FIELDS if key in row}


def default_sfx_ledger():
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / "AppData" / "Local") / "DramaAutoEditPlugin" / "state" / "emotion-sfx-usage.json"


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _catalog_reference(value, *, allow_missing=False):
    # An unreviewed source can have a verified byte/native identity without
    # belonging to a listening catalogue. Empty textual references mean absent;
    # non-text values remain malformed, not proof of a catalogue identity.
    return _text(value) or (allow_missing and (value is None or isinstance(value, str)))


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _path_key(value):
    return os.path.normcase(os.path.abspath(os.path.normpath(str(value)))).casefold()


def _issue(code, message, cue=None, episode=None, **details):
    cue = cue or {}
    return {"code": code, "message": message, "where": cue.get("at", 0),
            "cue_id": cue.get("cue_id"), "episode": episode,
            "details": details}


def _hash(path, cache=None):
    cache = cache if cache is not None else {}
    try:
        source = Path(path)
        if not _text(str(path)) or not source.is_file():
            raise OSError("Source file is missing")
        stat = source.stat()
        key = (_path_key(path), stat.st_size, stat.st_mtime_ns)
        if key not in cache:
            with source.open("rb") as handle:
                cache[key] = hashlib.file_digest(handle, "sha256").hexdigest()
        return cache[key], None
    except (OSError, ValueError, TypeError) as exc:
        return None, str(exc)


def _catalog_rows(plan):
    if not isinstance(plan, dict):
        raise ValueError("Plan must be an object")
    external = plan.get("emotion_sfx_catalog_path")
    inline = plan.get("emotion_sfx_catalog")
    if external is not None and inline is not None:
        raise ValueError("Choose one emotion_sfx_catalog source; two sources are ambiguous")
    parent = None
    if external is not None:
        if not _text(external):
            raise ValueError("Catalog path must be a nonempty string")
        source = Path(external)
        parent = source.parent
        rows = json.loads(source.read_text(encoding="utf-8-sig"))
        if isinstance(rows, dict):
            if rows.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("Unsupported emotional SFX catalog schema")
            rows = rows.get("assets")
    else:
        rows = inline if inline is not None else []
    if not isinstance(rows, list):
        raise ValueError("Emotional SFX catalog must be an asset list")
    result = []
    for row in rows:
        if isinstance(row, dict):
            row = dict(row)
            if parent is not None and _text(row.get("path")) and not Path(row["path"]).is_absolute():
                row["path"] = str(parent / row["path"])
        result.append(row)
    return result


def _catalog_valid(row, cache):
    if not isinstance(row, dict) or not _text(row.get("id")):
        return "Catalog row needs an id"
    for key in ("path", "reviewer", "observation", "timbre", "rhythm", "tail"):
        if not _text(row.get(key)):
            return "Catalog observation missing " + key
    if row.get("review_status") != "observed":
        return "The selected asset has no observed listening review"
    digest = row.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return "Catalog sha256 is invalid"
    for key in ("emotions", "intensities"):
        if not isinstance(row.get(key), list) or not row[key] or not all(_text(x) for x in row[key]):
            return "Catalog needs nonempty " + key
    if any(x not in INTENSITIES for x in row["intensities"]):
        return "Catalog intensity is not low, medium or high"
    forbidden = row.get("forbidden_emotions", [])
    if not isinstance(forbidden, list) or not all(_text(x) for x in forbidden):
        return "Catalog forbidden_emotions is invalid"
    start, end, hit = (row.get(key) for key in ("start_seconds", "end_seconds", "principal_hit_seconds"))
    if not all(_number(x) for x in (start, end, hit)) or not 0 <= start <= hit < end:
        return "Catalog observed range or principal hit is invalid"
    if "family_id" in row:
        if (not _text(row["family_id"]) or row.get("family_review_status") != "observed" or
                not _text(row.get("family_reviewer")) or not _text(row.get("family_observation"))):
            return "A shared sound identity needs an observed family mapping"
    actual, failure = _hash(row["path"], cache)
    if failure or actual != digest:
        return "Observed file bytes are missing or changed: " + (failure or "sha256 mismatch")
    return None


def reviewed_catalog(plan, hash_cache=None):
    """Return ({id: observed, byte-verified row}, diagnostics).

    The selector may pass a prefiltered inline list to avoid hashing a whole
    library. Audit uses only referenced ids, so unused unreviewed inventory does
    not block an otherwise verified edit. Conflicting duplicate ids fail closed.
    """
    cache = hash_cache if hash_cache is not None else {}
    try:
        rows = _catalog_rows(plan)
    except (OSError, ValueError, TypeError) as exc:
        return {}, [_issue("emotion_sfx_catalog_unreadable", str(exc))]
    result, issues, seen, conflicts = {}, [], {}, set()
    for row in rows:
        identifier = row.get("id") if isinstance(row, dict) else None
        if _text(identifier) and identifier in seen:
            if row != seen[identifier]:
                conflicts.add(identifier)
            continue
        if _text(identifier):
            seen[identifier] = row
        failure = _catalog_valid(row, cache)
        if failure:
            issues.append(_issue("emotion_sfx_catalog_unverified", failure, catalog_id=identifier))
            continue
        # Derived identity links are computed from reviewed rows, never accepted
        # as an arbitrary caller-supplied equivalence or ledger shortcut.
        result[identifier] = {**{key: value for key, value in row.items() if key not in
                                ("identity", "equivalent_identities", "alias_observations")},
                              "identity": "sha256:" + row["sha256"]}
    for identifier in sorted(conflicts):
        result.pop(identifier, None)
        issues.append(_issue("emotion_sfx_catalog_id_conflict", "Catalog id has conflicting rows", catalog_id=identifier))
    # A byte-identical file cannot acquire incompatible reviewed family labels.
    by_identity = {}
    for identifier, row in result.items():
        by_identity.setdefault(row["identity"], []).append((identifier, row.get("family_id")))
    for matches in by_identity.values():
        families = {family for _, family in matches if family is not None}
        if len(families) > 1:
            for identifier, _ in matches:
                result.pop(identifier, None)
                issues.append(_issue("emotion_sfx_catalog_family_conflict", "Identical bytes have conflicting family identities", catalog_id=identifier))
        elif families:
            # A reviewed alias of these exact bytes also identifies an unlabelled
            # duplicate of those bytes; retain the observed mapping provenance.
            mapped = next(result[identifier] for identifier, family in matches if family is not None)
            for identifier, family in matches:
                if family is None and identifier in result:
                    for key in ("family_id", "family_review_status", "family_reviewer", "family_observation"):
                        result[identifier][key] = mapped[key]
    for row in result.values():
        if row.get("family_id"):
            aliases = [other for other in result.values() if other.get("family_id") == row["family_id"]]
            row["equivalent_identities"] = sorted({other["identity"] for other in aliases})
            row["alias_observations"] = [_snapshot(other) for other in aliases if other["identity"] != row["identity"]]
    return result, issues


def same_sound(first, second):
    """A gain/trim/name change is not a new sound; families are reviewed IDs."""
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    def identities(row):
        values = row.get("equivalent_identities", [])
        values = values if isinstance(values, list) else []
        return {value for value in [row.get("identity"), *values] if isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value)}
    return bool(identities(first) & identities(second) or
                (first.get("family_id") and first.get("family_id") == second.get("family_id")))


def _path(plan, override=None):
    value = override or (plan.get("emotion_sfx_usage_ledger") if isinstance(plan, dict) else None) or default_sfx_ledger()
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError("Emotional SFX ledger path is invalid")
    return Path(value)


def _empty():
    return {"schema_version": SCHEMA_VERSION, "scripts": {}}


def _read_ledger(path):
    if not path.exists():
        return _empty()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("scripts"), dict):
        raise ValueError("Malformed emotional SFX ledger; preserve existing file")
    for title, script in data["scripts"].items():
        if (not _text(title) or normalized_script_title(title) != title or not isinstance(script, dict) or
                not isinstance(script.get("episodes"), dict)):
            raise ValueError("Malformed emotional SFX script history")
        for episode, entry in script["episodes"].items():
            if not _text(episode) or not isinstance(entry, dict) or entry.get("episode") != episode or not isinstance(entry.get("cues"), list):
                raise ValueError("Malformed emotional SFX episode history")
            ids = set()
            for cue in entry["cues"]:
                if not isinstance(cue, dict) or not _text(cue.get("cue_id")) or cue["cue_id"] in ids:
                    raise ValueError("Malformed or duplicate emotional SFX history cue")
                ids.add(cue["cue_id"])
                if (cue.get("sfx_kind") != "emotional" or cue.get("status") not in ("verified_observed_asset", ACTUAL_PENDING_STATUS) or
                        cue.get("episode") != episode or not _text(cue.get("emotion")) or
                        cue.get("intensity") not in INTENSITIES or
                        not _catalog_reference(cue.get("catalog_id"), allow_missing=cue.get("status") == ACTUAL_PENDING_STATUS) or
                        not isinstance(cue.get("identity"), str) or
                        not re.fullmatch(r"sha256:[0-9a-f]{64}", cue["identity"])):
                    raise ValueError("Unverified emotional SFX history identity")
                start, end = cue.get("source_start_seconds"), cue.get("source_end_seconds")
                if not _number(start) or not _number(end) or not 0 <= start < end or not _number(cue.get("at")) or cue["at"] < 0:
                    raise ValueError("Malformed emotional SFX history source range")
                if cue.get("status") == ACTUAL_PENDING_STATUS:
                    native = entry.get("native_evidence")
                    if (cue.get("actual_usage_verified") is not True or cue.get("quality_pending") is not True or
                            not isinstance(cue.get("quality_pending_codes"), list) or not cue["quality_pending_codes"] or
                            not all(_text(code) for code in cue["quality_pending_codes"]) or
                            any(field in cue for field in ("family_id", "equivalent_identities", "alias_observations", "catalog_observation")) or
                            not _number(cue.get("source_fps")) or cue["source_fps"] <= 0 or
                            cue.get("role") != "sfx" or type(cue.get("audio_index")) is not int or
                            not isinstance(native, dict) or not _native_identity_saved(native)):
                        raise ValueError("Unproved actual emotional SFX usage history")
                    audio = {"in": cue.get("source_in"), "out": cue.get("source_out"), "at": cue["at"],
                             "source_fps": cue["source_fps"], "duration": cue.get("duration")}
                    if (not _number(audio["in"]) or not _number(audio["out"]) or not 0 <= audio["in"] < audio["out"] or
                            abs(start-audio["in"]/cue["source_fps"]) > 1e-8 or abs(end-audio["out"]/cue["source_fps"]) > 1e-8 or
                            not _number(native.get("timeline_start")) or not isinstance(native.get("cues"),list) or
                            type(native.get("audio_count")) is not int or native["audio_count"] < len(entry["cues"]) or
                            native.get("verified_audio_count") != native["audio_count"]):
                        raise ValueError("Invalid actual emotional SFX source/native count binding")
                    if native.get("project") != entry.get("project") or native.get("timeline") != entry.get("timeline"):
                        raise ValueError("Actual emotional SFX native project/timeline history differs")
                    matches = [row for row in native["cues"] if isinstance(row,dict) and
                               row.get("audio_index") == cue["audio_index"] and row.get("cue_id") == cue["cue_id"] and
                               row.get("source_identity") == cue["identity"] and
                               _text(row.get("path")) and _path_key(row["path"]) == _path_key(cue.get("path","")) and
                               _native_range_matches(audio,row,native["timeline_start"])]
                    if len(matches) != 1:
                        raise ValueError("Actual emotional SFX native range history differs")
                    continue
                observation = cue.get("catalog_observation")
                if (not isinstance(observation, dict) or observation.get("sha256") != cue["identity"][7:] or
                        observation.get("review_status") != "observed" or not _text(observation.get("reviewer")) or
                        not _text(observation.get("observation"))):
                    raise ValueError("Missing observed emotional SFX history binding")
                observed_start, observed_end, observed_hit = (observation.get(key) for key in ("start_seconds", "end_seconds", "principal_hit_seconds"))
                if (not all(_number(value) for value in (observed_start, observed_end, observed_hit)) or
                        not 0 <= observed_start <= observed_hit < observed_end or
                        start < observed_start - 1e-8 or end > observed_end + 1e-8 or
                        not isinstance(observation.get("emotions"), list) or cue["emotion"] not in observation["emotions"] or
                        not isinstance(observation.get("intensities"), list) or cue["intensity"] not in observation["intensities"] or
                        not _number(cue.get("principal_hit_seconds")) or not start <= cue["principal_hit_seconds"] < end or
                        not _number(cue.get("source_fps")) or cue["source_fps"] <= 0 or
                        abs(cue["principal_hit_seconds"] - observed_hit) > 1 / cue["source_fps"] + 1e-8):
                    raise ValueError("Invalid observed emotional SFX history source binding")
                forbidden = observation.get("forbidden_emotions", [])
                if not isinstance(forbidden, list) or cue["emotion"] in forbidden:
                    raise ValueError("Invalid emotional SFX history allowed emotions")
                if cue.get("family_id") and (observation.get("family_id") != cue["family_id"] or
                        observation.get("family_review_status") != "observed" or not _text(observation.get("family_reviewer")) or
                        not _text(observation.get("family_observation"))):
                    raise ValueError("Unreviewed emotional SFX family in history")
                aliases = cue.get("alias_observations", [])
                equivalent = cue.get("equivalent_identities", [])
                if not isinstance(aliases, list) or not isinstance(equivalent, list):
                    raise ValueError("Invalid emotional SFX alias history")
                alias_ids = {cue["identity"]}
                for alias in aliases:
                    if (not isinstance(alias, dict) or not isinstance(alias.get("sha256"), str) or
                            not re.fullmatch(r"[0-9a-f]{64}", alias["sha256"]) or not cue.get("family_id") or
                            alias.get("family_id") != cue["family_id"] or alias.get("family_review_status") != "observed" or
                            not _text(alias.get("family_reviewer")) or not _text(alias.get("family_observation")) or
                            alias.get("review_status") != "observed" or not _text(alias.get("reviewer")) or not _text(alias.get("observation"))):
                        raise ValueError("Unreviewed emotional SFX alias history")
                    alias_ids.add("sha256:" + alias["sha256"])
                if any(not isinstance(value, str) or value not in alias_ids for value in equivalent):
                    raise ValueError("Emotional SFX equivalent identities lack observed mapping")
    return data


def _report(plan, path, episode):
    title = normalized_script_title(plan.get("script_title")) if isinstance(plan, dict) else ""
    number = _episode_key(plan, episode) if isinstance(plan, dict) else None
    return {"schema_version": SCHEMA_VERSION, "status": "clear", "script_title": title,
            "episode": number, "ledger_path": str(path), "cues": [], "warnings": [],
            "errors": [], "pending": [], "completion_ready": False, "recorded": False,
            "usage_complete": True, "checked_episodes": [], "listening_approval": False,
            "actual_usage_verified": False, "quality_pending": False,
            "selection_priority": SELECTION_PRIORITY[:]}


def _add_pending(report, code, message, cue=None, usage_incomplete=False, **details):
    row = _issue(code, message, cue, report["episode"], **details)
    if not any(x["code"] == code and x.get("cue_id") == row.get("cue_id") and x.get("details") == row["details"] for x in report["pending"]):
        report["pending"].append(row)
    if usage_incomplete:
        report["usage_complete"] = False


def _extract(plan, report, cache):
    if not isinstance(plan, dict) or not isinstance(plan.get("audio"), list):
        _add_pending(report, "emotion_sfx_audio_unreadable", "音频集合不可读，不能确认情绪音效是否完整。", usage_incomplete=True)
        return
    contract = plan.get("sound_story")
    metadata = contract.get("cues", []) if isinstance(contract, dict) else []
    events = contract.get("events", []) if isinstance(contract, dict) else []
    metadata = metadata if isinstance(metadata, list) else []
    events = events if isinstance(events, list) else []
    used_ids = set()
    for audio in plan["audio"]:
        if isinstance(audio, dict) and audio.get("role") == "sfx":
            for cue in metadata:
                if isinstance(cue, dict) and cue.get("cue_id") == audio.get("cue_id") and _text(cue.get("catalog_id")):
                    used_ids.add(cue["catalog_id"])
    try:
        all_rows = _catalog_rows(plan) if used_ids else []
        rows = [row for row in all_rows if isinstance(row, dict) and row.get("id") in used_ids]
        catalog, catalog_issues = reviewed_catalog({"emotion_sfx_catalog": rows}, cache)
    except (OSError, ValueError, TypeError) as exc:
        catalog, catalog_issues = {}, [_issue("emotion_sfx_catalog_unreadable", str(exc))]
    seen = set()
    for index, audio in enumerate(plan["audio"]):
        if not isinstance(audio, dict) or audio.get("role") not in ("original", "music", "sfx", "tail"):
            _add_pending(report, "emotion_sfx_audio_role_unknown", "音频项声部不明，不能跳过情绪音效审查。", usage_incomplete=True, audio_index=index)
            continue
        if audio["role"] != "sfx":
            continue
        cue_id = audio.get("cue_id")
        cue = {"cue_id": cue_id if _text(cue_id) else "audio[" + str(index) + "]",
               "audio_index": index, "episode": report["episode"], "path": audio.get("path"),
               "at": audio.get("at") if _number(audio.get("at")) else 0,
               "sfx_kind": "unknown", "status": "unverified"}
        matches = [row for row in metadata if isinstance(row, dict) and row.get("cue_id") == cue_id and row.get("role") == "sfx"]
        if not _text(cue_id) or cue_id in seen or len(matches) != 1:
            _add_pending(report, "emotion_sfx_cue_binding_unverified", "音效需要唯一 cue_id 与声音设计条目。", cue, True)
            report["cues"].append(cue)
            continue
        seen.add(cue_id)
        info = matches[0]
        kind = info.get("sfx_kind")
        if kind not in KINDS:
            _add_pending(report, "emotion_sfx_scope_unclassified", "请明确该后加音效属于 emotional 情绪强调还是 diegetic 剧情声音；不能自动猜测。", cue, True)
            report["cues"].append(cue)
            continue
        cue["sfx_kind"] = kind
        before = len(report["pending"])
        owners = [event for event in events if isinstance(event, dict) and event.get("decision") == "add" and
                  isinstance(event.get("cue_ids"), list) and cue_id in event["cue_ids"]]
        if (len(owners) != 1 or not _text(owners[0].get("id")) or owners[0]["cue_ids"].count(cue_id) != 1 or
                sum(isinstance(event, dict) and event.get("id") == owners[0].get("id") for event in events) != 1):
            _add_pending(report, "emotion_sfx_event_binding_unverified", "情绪音效必须绑定一个明确的加音事件。", cue, True)
        else:
            cue["event_id"] = owners[0]["id"]
            cue["event_reason"] = owners[0].get("reason")
        if kind == "diegetic":
            refs = info.get("diegetic_evidence_refs")
            evidence = contract.get("evidence", []) if isinstance(contract, dict) else []
            evidence = evidence if isinstance(evidence, list) else []
            digest, _ = _hash(audio.get("path"), cache) if _text(audio.get("path")) else (None, None)
            start, end, fps = (audio.get(key) for key in ("in", "out", "source_fps"))
            valid_range = all(_number(value) for value in (start, end, fps)) and 0 <= start < end and fps > 0
            observed = {row["id"] for row in evidence if isinstance(row, dict) and _text(row.get("id")) and
                        row.get("type") == "listening" and row.get("review_status") == "observed" and
                        _text(row.get("observation")) and row.get("function") == "diegetic_sfx" and
                        _text(row.get("physical_source")) and digest and
                        row.get("media_sha256", row.get("sha256")) == digest and valid_range and
                        _number(row.get("source_start_seconds")) and _number(row.get("source_end_seconds")) and
                        0 <= row["source_start_seconds"] <= start / fps and end / fps <= row["source_end_seconds"]}
            if (not _text(info.get("diegetic_reason")) or not isinstance(refs, list) or not refs or
                    not all(_text(ref) and ref in observed for ref in refs)):
                _add_pending(report, "emotion_sfx_diegetic_scope_unverified", "剧情声音分类需说明物理声源功能，并引用与当前文件内容及源区间绑定的 diegetic_sfx 已听证据；不能仅改分类绕过检查。", cue, True)
            continue
        report["cues"].append(cue)
        cue.update({key: info.get(key) for key in ("emotion", "intensity", "selection_reason", "catalog_id", "repeat_exception")})
        if not _catalog_reference(cue["catalog_id"], allow_missing=True):
            _add_pending(report, "emotion_sfx_catalog_reference_invalid", "音效目录引用必须是文本或未提供；不能把其他数据类型写成历史目录身份。", cue, True)
        if not _text(cue["emotion"]) or cue["intensity"] not in INTENSITIES or not _text(cue["selection_reason"]):
            _add_pending(report, "emotion_sfx_intent_missing", "情绪音效需填写情绪用途、强度和此事件的选音理由。", cue, True)
        entry = catalog.get(cue["catalog_id"]) if _text(cue["catalog_id"]) else None
        if entry is None:
            relevant = [row for row in catalog_issues if row.get("details", {}).get("catalog_id") in (None, cue["catalog_id"])]
            _add_pending(report, "emotion_sfx_asset_unreviewed", "所选情绪音效缺少有效试听标签或文件已改变，需要复核。", cue, catalog_issues=relevant)
        path = audio.get("path")
        digest, failure = _hash(path, cache) if _text(path) else (None, "Missing source path")
        if failure:
            _add_pending(report, "emotion_sfx_source_unreadable", "情绪音效源文件不可读，不能验证声音身份。", cue, True, error=failure)
        else:
            cue["identity"] = "sha256:" + digest
        start, end, fps = (audio.get(key) for key in ("in", "out", "source_fps"))
        valid_range = all(_number(x) for x in (start, end, fps)) and 0 <= start < end and fps > 0
        if not valid_range:
            _add_pending(report, "emotion_sfx_range_unverified", "情绪音效缺少有效源范围和源帧率。", cue, True)
        else:
            cue["source_start_seconds"], cue["source_end_seconds"] = start / fps, end / fps
            cue["source_fps"] = fps
            cue.update(source_in=start, source_out=end, role="sfx")
            cue["duration"] = audio.get("duration", math.floor((end-start)*plan.get("fps",0)/fps+1e-7))
        hit = audio.get("source_hit_frame")
        if not valid_range or not _number(hit) or not start <= hit < end:
            _add_pending(report, "emotion_sfx_hit_unverified", "情绪音效主击点没有绑定到实际使用的源片段。", cue, True)
        else:
            cue["principal_hit_seconds"] = hit / fps
        if entry:
            if digest != entry["sha256"]:
                _add_pending(report, "emotion_sfx_catalog_bytes_mismatch", "选音标签与时间线实际声音不是同一文件内容。", cue, True)
            if cue["emotion"] not in entry["emotions"] or cue["emotion"] in entry.get("forbidden_emotions", []):
                _add_pending(report, "emotion_sfx_emotion_mismatch", "所选声音的已听用途不支持当前情绪，需换音或补核。", cue, True)
            if cue["intensity"] not in entry["intensities"]:
                _add_pending(report, "emotion_sfx_intensity_mismatch", "所选声音的已听强度不支持当前事件强度。", cue, True)
            if valid_range and (start / fps < entry["start_seconds"] - 1e-8 or end / fps > entry["end_seconds"] + 1e-8):
                _add_pending(report, "emotion_sfx_listening_range_mismatch", "实际音效范围超出已试听范围。", cue, True)
            if valid_range and _number(hit) and abs(hit / fps - entry["principal_hit_seconds"]) > 1 / fps + 1e-8:
                _add_pending(report, "emotion_sfx_listening_hit_mismatch", "当前主击点与试听确认的主击点不符。", cue, True)
            cue["catalog_observation"] = _snapshot(entry)
            for key in ("family_id", "equivalent_identities", "alias_observations"):
                if key in entry:
                    cue[key] = entry[key]
        if len(report["pending"]) == before:
            cue["status"] = "verified_observed_asset"
        elif all(row["code"] == "emotion_sfx_asset_unreviewed" for row in report["pending"][before:]):
            cue.update(status=SOURCE_PENDING_STATUS, quality_pending=True,
                       quality_pending_codes=["emotion_sfx_asset_unreviewed"])


def collect_plan(plan, episode=None, hash_cache=None):
    """Collect only planned used assets, without reading or updating history."""
    report = _report(plan if isinstance(plan, dict) else {}, "", episode)
    try:
        _extract(plan, report, hash_cache if hash_cache is not None else {})
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        _add_pending(report, "emotion_sfx_plan_unreadable", str(exc), usage_incomplete=True)
    return report["cues"], report["errors"] + report["pending"]


def _exception_reason(cue):
    value = cue.get("repeat_exception")
    if not isinstance(value, dict) or value.get("kind") not in EXCEPTIONS or not _text(value.get("reference")) or not _text(value.get("reason")):
        return None
    reason = normalized_script_title(value["reason"]).casefold()
    if len(reason) < 8 or reason in {"necessaryrepeat", "需要重复使用", "素材不足所以重复", "为了增强情绪", "情绪需要所以重复"}:
        return None
    return reason


def _repeat_audit(report, ledger):
    title, episode = report["script_title"], report["episode"]
    if not title or episode is None:
        return
    episodes = ledger["scripts"].get(title, {}).get("episodes", {})
    others = {key: value for key, value in episodes.items() if key != episode}
    report["checked_episodes"] = sorted(others, key=lambda key: (not key.isdecimal(), int(key) if key.isdecimal() else key))
    cues = sorted([cue for cue in report["cues"] if cue.get("sfx_kind") == "emotional" and cue.get("identity")], key=lambda cue: (cue["at"], cue["audio_index"]))
    reasons = {}
    for cue in cues:
        reason = _exception_reason(cue)
        if reason:
            reasons.setdefault(reason, set()).add(cue.get("event_id"))
    for value in others.values():
        for cue in value["cues"]:
            reason = _exception_reason(cue)
            if reason:
                reasons.setdefault(reason, set()).add(str(cue.get("episode")) + ":" + str(cue.get("event_id")))
    repeated = set()
    def flag(code, message, cue, matches, needs_context=True):
        if needs_context:
            repeated.add(cue["cue_id"])
        report["warnings"].append(_issue(code, message, cue, episode, matches=matches,
                                         repeat_exception=cue.get("repeat_exception")))
    for index, cue in enumerate(cues):
        if index and same_sound(cue, cues[index - 1]):
            flag("emotion_sfx_consecutive_repeat", "相邻情绪强调重复同一声音；优先选择适合当前情绪的其他音色。", cue,
                 [{"episode": episode, "cue_id": cues[index - 1]["cue_id"], "usage_state": "current_plan"}])
        earlier = [{"episode": episode, "cue_id": prior["cue_id"], "usage_state": "current_plan"}
                   for prior in cues[:index] if same_sound(cue, prior)]
        if earlier:
            flag("emotion_sfx_episode_repeat", "本集不同事件再次使用同一情绪音效；切段、改名和改增益不能去重，优先换音。", cue, earlier)
        historical = []
        for number, saved in others.items():
            for prior in saved["cues"]:
                if same_sound(cue, prior):
                    historical.append({"episode": number, "cue_id": prior["cue_id"], "event_id": prior.get("event_id"),
                                       "usage_state": saved.get("usage_state", "saved")})
        if historical:
            adjacent = episode.isdecimal() and any(x["episode"].isdecimal() and abs(int(x["episode"]) - int(episode)) == 1 for x in historical)
            flag("emotion_sfx_adjacent_episode_repeat" if adjacent else "emotion_sfx_cross_episode_repeat",
                 "本剧其他集已使用同一情绪音效；优先更换适合当前事件的声音。同一文件内容或已审变体的改名、调音量或裁头尾不视为换音。", cue, historical)
            if not adjacent:
                cue["reuse_status"] = "historically_used_sound"
    if len(cues) >= 3:
        # Groups use reviewed sound identity, not file path or an arbitrary cue id.
        groups = []
        for cue in cues:
            matching = [group for group in groups if any(same_sound(cue, member) for member in group)]
            if not matching:
                groups.append([cue])
            else:
                first = matching[0]
                first.append(cue)
                for group in matching[1:]:
                    first.extend(group)
                    groups.remove(group)
        for group in groups:
            if len(group) / len(cues) > 0.5:
                for cue in group[1:]:
                    flag("emotion_sfx_episode_concentration", "本集过半情绪强调使用同一声音，需要按事件检查多样性；不是机械换音配额。", cue,
                         [{"episode": episode, "cue_ids": [row["cue_id"] for row in group], "uses": len(group), "total": len(cues)}])
    for cue in cues:
        if cue["cue_id"] not in repeated:
            cue.setdefault("reuse_status", "source_identity_not_previously_used_family_unknown" if cue.get("quality_pending") else "new_sound")
            continue
        reason = _exception_reason(cue)
        valid = reason and len(reasons.get(reason, set())) == 1
        cue["reuse_status"] = "contextual_repeat" if valid else "repeat_needs_review"
        _add_pending(report, "emotion_sfx_repeat_requires_replacement", "重复情绪音效不能通过质量检查；优先换音，库内不足时保留已有声音并交付人工警告，例外理由不清除待处理状态。", cue)
        if not valid:
            _add_pending(report, "emotion_sfx_repeat_context_required", "重复情绪音效需要本事件专属的主题回扣、回忆或曲库不足说明及引用；不同事件不能复制同一句理由。", cue)


def _enrich_family_aliases(plan, report, ledger, cache):
    """Bind newly reviewed re-encodes to earlier saved bytes without rehashing a library."""
    cues = [cue for cue in report["cues"] if cue.get("family_id")]
    if not cues or not report["script_title"]:
        return
    current_ids = {cue.get("identity") for cue in report["cues"] if cue.get("identity")}
    historical_ids = {cue.get("identity") for entry in ledger["scripts"].get(report["script_title"], {}).get("episodes", {}).values() for cue in entry["cues"]}
    families = {cue["family_id"] for cue in cues}
    used_ids = {cue.get("catalog_id") for cue in report["cues"]}
    try:
        rows = _catalog_rows(plan)
        relevant = {row["id"] for row in rows if isinstance(row, dict) and _text(row.get("id")) and
                    (row["id"] in used_ids or (isinstance(row.get("sha256"), str) and
                     ((row.get("family_id") in families and "sha256:" + row["sha256"] in historical_ids) or
                      (row.get("family_id") and "sha256:" + row["sha256"] in current_ids))))}
        selected = [row for row in rows if isinstance(row, dict) and _text(row.get("id")) and row["id"] in relevant]
        catalog, issues = reviewed_catalog({"emotion_sfx_catalog": selected}, cache)
        if issues:
            _add_pending(report, "emotion_sfx_family_mapping_unverified", "关联历史声音的已声明映射未通过内容核对，不能据此认定未重复。", usage_incomplete=True, catalog_issues=issues)
        for cue in report["cues"]:
            entry = catalog.get(cue.get("catalog_id"))
            if entry:
                cue["catalog_observation"] = _snapshot(entry)
                for key in ("family_id", "equivalent_identities", "alias_observations"):
                    if key in entry:
                        cue[key] = entry[key]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _add_pending(report, "emotion_sfx_family_mapping_unverified", "关联历史声音的映射不可读取。", usage_incomplete=True, error=str(exc))


def _finish(report):
    report["quality_pending"] = bool(report["pending"])
    report["completion_ready"] = not report["errors"] and not report["pending"] and report["usage_complete"]
    report["status"] = "needs_review" if report["errors"] or report["warnings"] or report["pending"] else "clear"
    return report


def _audit(plan, path, episode=None, ledger=None, hash_cache=None):
    report = _report(plan, path, episode)
    _extract(plan, report, hash_cache if hash_cache is not None else {})
    if not any(cue.get("sfx_kind") == "emotional" for cue in report["cues"]):
        _add_pending(report, "emotion_sfx_required_missing", "每集必须有实际后加情绪音效；尾音、原声和剧情声不能代替。继续交付可编辑工程并标记人工补音，不能删音效通过去重。")
    has_sfx = (not isinstance(plan, dict) or not isinstance(plan.get("audio"), list) or
               any(not isinstance(row, dict) or row.get("role") == "sfx" or row.get("role") not in ("original", "music", "tail") for row in plan["audio"]))
    requires_identity = has_sfx or bool(report["script_title"])
    if requires_identity and not report["script_title"]:
        _add_pending(report, "emotion_sfx_script_unidentified", "缺少本剧标识，不能关联跨批次情绪音效记录。", usage_incomplete=True)
    if requires_identity and report["episode"] is None:
        _add_pending(report, "emotion_sfx_episode_unidentified", "缺少明确集数，不能更新当前集记录。", usage_incomplete=True)
    try:
        ledger = _read_ledger(path) if ledger is None else ledger
    except (OSError, ValueError, TypeError) as exc:
        report["errors"].append(_issue("emotion_sfx_history_unavailable", "情绪音效账本不可读，保留原文件。", episode=report["episode"], error=str(exc)))
        report["usage_complete"] = False
        return _finish(report)
    _enrich_family_aliases(plan, report, ledger, hash_cache if hash_cache is not None else {})
    _repeat_audit(report, ledger)
    return _finish(report)


def audit_plan(plan, ledger_path=None, episode=None):
    """Read-only audit; diversity flags require a contextual, visible exception."""
    try:
        path = _path(plan, ledger_path)
        return _audit(plan, path, episode)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        report = _report(plan if isinstance(plan, dict) else {}, str(ledger_path or ""), episode)
        report["errors"].append(_issue("emotion_sfx_plan_unreadable", str(exc)))
        report["usage_complete"] = False
        return _finish(report)


def audit_batch(plans, ledger_path=None):
    """Audits ordered plans with in-memory reservations; never writes history."""
    if not isinstance(plans, list):
        plans = [None]
    ledgers, reports, cache = {}, [], {}
    for plan in plans:
        try:
            path = _path(plan, ledger_path)
            key = _path_key(path)
            if key not in ledgers:
                ledgers[key] = _read_ledger(path)
            report = _audit(plan, path, ledger=ledgers[key], hash_cache=cache)
            if report["script_title"] and report["episode"] is not None and not report["errors"]:
                script = ledgers[key]["scripts"].setdefault(report["script_title"], {"script_title": plan["script_title"], "episodes": {}})
                reserved = [cue for cue in report["cues"] if cue.get("identity") and cue.get("sfx_kind") == "emotional"]
                # Known content still consumes a sound while editorial intent is
                # pending. An incomplete revision must not erase saved history.
                if not report["usage_complete"]:
                    reserved = script["episodes"].get(report["episode"], {}).get("cues", []) + reserved
                script["episodes"][report["episode"]] = {"episode": report["episode"], "cues": reserved, "usage_state": "planned"}
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            report = audit_plan(plan, ledger_path)
        report["comparison_scope"] = "history_and_prior_batch_plans"
        reports.append(report)
    warnings = [row for report in reports for row in report["warnings"]]
    errors = [row for report in reports for row in report["errors"]]
    pending = [row for report in reports for row in report["pending"]]
    return {"schema_version": SCHEMA_VERSION, "status": "needs_review" if warnings or errors or pending else "clear",
            "reports": reports, "warnings": warnings, "errors": errors, "pending": pending,
            "completion_ready": all(report["completion_ready"] for report in reports), "recorded": False,
            "listening_approval": False, "selection_priority": SELECTION_PRIORITY[:]}


def _native_identity_saved(evidence):
    return (isinstance(evidence,dict) and evidence.get("saved") is True and evidence.get("verified") is True and
            _text(evidence.get("project_uid")) and _text(evidence.get("timeline_uid")))


def _native_range_matches(audio,row,origin):
    values = [row.get(key) for key in ("source_start", "source_end", "start", "end")]
    duration = audio.get("duration")
    return (all(_number(value) for value in values) and
            all(_number(audio.get(key)) for key in ("in","out","at")) and
            _number(duration) and duration > 0 and
            abs(row["source_start"]-audio["in"]) <= 1 and abs(row["source_end"]-audio["out"]) <= 1 and
            row["start"]-origin == audio["at"] and row["end"]-row["start"] == duration)


def _native_matches(plan, evidence):
    if not _native_identity_saved(evidence):
        return False
    if ((plan.get("project") and evidence.get("project") != plan["project"]) or
            (plan.get("timeline") and evidence.get("timeline") != plan["timeline"])):
        return False
    actual, origin = evidence.get("cues"), evidence.get("timeline_start")
    if not isinstance(actual, list) or not _number(origin):
        return False
    if (not isinstance(plan.get("audio"), list) or not all(isinstance(row, dict) for row in plan["audio"]) or
            type(evidence.get("audio_count")) is not int or type(evidence.get("verified_audio_count")) is not int or
            evidence["audio_count"] != len(plan["audio"]) or evidence["verified_audio_count"] != len(plan["audio"])):
        return False
    expected = [(index, row) for index, row in enumerate(plan["audio"]) if row.get("role") == "sfx"]
    if len(actual) != len(expected):
        return False
    used = set()
    for index, audio in expected:
        matches = []
        for number, row in enumerate(actual):
            if not isinstance(row, dict) or number in used or row.get("cue_id") != audio.get("cue_id"):
                continue
            if "audio_index" in row and row["audio_index"] != index:
                continue
            if not _text(row.get("path")) or _path_key(row["path"]) != _path_key(audio.get("path", "")):
                continue
            values = [row.get(key) for key in ("source_start", "source_end", "start", "end")]
            if not all(_number(value) for value in values):
                continue
            if not all(_number(audio.get(key)) for key in ("in", "out", "at", "source_fps")) or audio["source_fps"] <= 0:
                continue
            duration = audio.get("duration")
            if duration is None:
                fps = plan.get("fps")
                if not _number(fps) or fps <= 0:
                    continue
                duration = math.floor(float(Fraction(str(audio["out"] - audio["in"])) * Fraction(str(fps)) / Fraction(str(audio["source_fps"]))) + 1e-7)
            if not _number(duration) or duration <= 0:
                continue
            if (abs(row["source_start"] - audio["in"]) <= 1 and abs(row["source_end"] - audio["out"]) <= 1 and
                    row["start"] - origin == audio["at"] and row["end"] - row["start"] == duration):
                matches.append(number)
        if len(matches) != 1:
            return False
        used.add(matches[0])
    return True


def record_plan(plan, ledger_path=None, episode=None, native_evidence=None):
    """Replace an episode after source bindings and identified native save proof.

    Contextually unresolved *repeats* may be recorded as actual saved usage.
    An unreviewed quality label does not erase a proved actual source use.
    Unknown source/scope or incomplete native evidence preserves old history.
    """
    report = audit_plan(plan, ledger_path, episode)
    if not report["usage_complete"] or report["errors"] or not report["script_title"] or report["episode"] is None:
        report["errors"].append(_issue("emotion_sfx_usage_incomplete", "情绪音效范围或证据不完整，保留当前集旧账本。", episode=report["episode"]))
    if not report["errors"] and (not isinstance(plan, dict) or not isinstance(plan.get("audio"), list) or not _native_matches(plan, native_evidence)):
        report["errors"].append(_issue("emotion_sfx_native_save_unverified", "缺少已保存且与计划逐条一致的原生音效证据，未写账本。", episode=report["episode"]))
    if report["errors"]:
        report.update(status="record_failed", completion_ready=False)
        return report
    report["actual_usage_verified"] = True
    try:
        path = _path(plan, ledger_path)
        json.dumps(native_evidence, allow_nan=False)
        with _ledger_lock(path):
            ledger = _read_ledger(path)
            report = _audit(plan, path, episode, ledger)
            if not report["usage_complete"] or report["errors"]:
                report.update(status="record_failed", completion_ready=False)
                return report
            report["actual_usage_verified"] = True
            for cue in report["cues"]:
                cue["actual_usage_verified"] = True
                if cue.get("status") == SOURCE_PENDING_STATUS:
                    cue["status"] = ACTUAL_PENDING_STATUS
            saved_native = json.loads(json.dumps(native_evidence, allow_nan=False))
            for cue in report["cues"]:
                for row in saved_native["cues"]:
                    if row.get("cue_id") == cue["cue_id"]:
                        row["source_identity"] = cue["identity"]
            script = ledger["scripts"].setdefault(report["script_title"], {"script_title": plan["script_title"], "episodes": {}})
            report["replaced_existing"] = report["episode"] in script["episodes"]
            signature = hashlib.sha256(json.dumps(report["cues"], ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
            script["episodes"][report["episode"]] = {"episode": report["episode"], "timeline": plan.get("timeline"),
                "project": plan.get("project"), "usage_state": "saved", "cues": report["cues"],
                "actual_usage_verified": True, "quality_pending": report["quality_pending"],
                "cue_signature": signature, "native_evidence": saved_native,
                "updated_at": datetime.now(timezone.utc).isoformat()}
            _atomic_write(path, ledger)
        report["recorded"] = True
        report["status"] = "recorded_with_warnings" if report["warnings"] or report["pending"] else "recorded"
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        report["errors"].append(_issue("emotion_sfx_record_failed", "情绪音效账本写入未完成，保留已有文件。", episode=report["episode"], error=str(exc)))
        report.update(status="record_failed", completion_ready=False)
    return report


def history(script_title=None, ledger_path=None):
    try:
        path = _path({}, ledger_path)
        ledger = _read_ledger(path)
        if script_title is not None:
            title = normalized_script_title(script_title)
            ledger["scripts"] = {title: ledger["scripts"][title]} if title in ledger["scripts"] else {}
        return {**ledger, "status": "clear", "ledger_path": str(path), "errors": [], "recorded": False}
    except (OSError, ValueError, TypeError) as exc:
        return {"schema_version": SCHEMA_VERSION, "status": "needs_review", "scripts": {}, "recorded": False,
                "errors": [_issue("emotion_sfx_history_unavailable", str(exc))]}


def compact(report, limit=8):
    """Group machine diagnostics; never send asset lists or history to the model."""
    limit = max(0, min(8, limit)) if type(limit) is int else 8
    groups = {}
    for severity, field in (("error", "errors"), ("pending", "pending"), ("warning", "warnings")):
        for row in report.get(field, []) if isinstance(report.get(field, []), list) else []:
            row = row if isinstance(row, dict) else {"code": "unstructured_issue", "message": str(row)}
            code = row.get("code") if _text(row.get("code")) else "unstructured_issue"
            key = severity + ":" + code
            if key not in groups:
                groups[key] = {"code": code, "severity": severity, "count": 0,
                    "sample": {"at": row.get("where", row.get("at", 0)), "cue_id": str(row.get("cue_id") or "")[:100],
                               "message": str(row.get("message", ""))[:240]}}
            groups[key]["count"] += 1
    return {"status": report.get("status"), "completion_ready": report.get("completion_ready", False),
            "actual_usage_verified": report.get("actual_usage_verified", False),
            "quality_pending": report.get("quality_pending", False),
            "recorded": report.get("recorded", False), "cue_count": len(report.get("cues", [])),
            "issue_count": sum(row["count"] for row in groups.values()), "group_count": len(groups),
            "groups": list(groups.values())[:limit]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "audit-batch", "record", "history"])
    parser.add_argument("--plan")
    parser.add_argument("--manifest", help="Batch manifest with episodes[].plan_path")
    parser.add_argument("--ledger")
    parser.add_argument("--episode")
    parser.add_argument("--script-title")
    parser.add_argument("--native-evidence")
    parser.add_argument("--output", help="Full report; stdout stays bounded")
    args = parser.parse_args()
    protected = {_path_key(args.ledger or default_sfx_ledger())}
    try:
        if args.command == "history":
            result = history(args.script_title, args.ledger)
        elif args.command == "audit-batch":
            if not args.manifest:
                parser.error("--manifest is required")
            source = Path(args.manifest)
            protected.add(_path_key(source))
            manifest = json.loads(source.read_text(encoding="utf-8-sig"))
            plans = []
            for entry in manifest["episodes"]:
                path = Path(entry["plan_path"])
                path = path if path.is_absolute() else source.parent / path
                protected.add(_path_key(path))
                plan = json.loads(path.read_text(encoding="utf-8-sig"))
                if "episode" not in plan and "episode" in entry:
                    plan["episode"] = entry["episode"]
                plans.append(plan)
                protected.add(_path_key(_path(plan, args.ledger)))
            result = audit_batch(plans, args.ledger)
        else:
            if not args.plan:
                parser.error("--plan is required")
            protected.add(_path_key(args.plan))
            plan = json.loads(Path(args.plan).read_text(encoding="utf-8-sig"))
            protected.add(_path_key(_path(plan, args.ledger)))
            if args.command == "record":
                if args.native_evidence:
                    protected.add(_path_key(args.native_evidence))
                evidence = json.loads(Path(args.native_evidence).read_text(encoding="utf-8-sig")) if args.native_evidence else None
                result = record_plan(plan, args.ledger, args.episode, evidence)
            else:
                result = audit_plan(plan, args.ledger, args.episode)
        if args.output:
            if _path_key(args.output) in protected:
                parser.error("--output cannot overwrite an input or usage ledger")
            with Path(args.output).open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result = {"status": "failed", "recorded": False, "errors": [_issue("emotion_sfx_command_failed", str(exc))]}
    print(json.dumps({**compact(result), "episodes": len(result.get("reports", [])), "full_report": args.output}, ensure_ascii=False, allow_nan=False))
    return 1 if result.get("errors") or result.get("pending") else 0


if __name__ == "__main__":
    raise SystemExit(main())
