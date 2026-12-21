#!/usr/bin/env python3
"""Small, deterministic emotional-SFX shortlists from cached listening reviews.

Metadata filtering precedes byte verification. No filename supplies emotional
tags, no audition is asserted, and recommendation never writes the usage ledger.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

# The isolated portable runtime does not add the script directory.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import emotion_sfx as core
from music_reuse import _episode_key, normalized_script_title


MAX_CANDIDATES = 5
MAX_VERIFY = 24
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".aif", ".aiff"}


def _issue(code, message, **details):
    return {"code": code, "message": message, "details": details}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _metadata_identity(row):
    result = {"identity": "sha256:" + row["sha256"]} if _text(row.get("sha256")) else {}
    if (row.get("family_review_status") == "observed" and _text(row.get("family_id"))
            and _text(row.get("family_reviewer")) and _text(row.get("family_observation"))):
        result["family_id"] = row["family_id"]
    return result


def _adjacent(first, second):
    try:
        return abs(int(first) - int(second)) == 1
    except (ValueError, TypeError):
        return False


def _usage(candidate, uses, episode):
    matching = [row for row in uses if core.same_sound(candidate, row)]
    current = [row for row in matching if row.get("episode") == episode]
    previous = [row for row in matching if row.get("episode") != episode]
    numeric_distances = []
    for row in previous:
        try:
            numeric_distances.append(abs(int(row["episode"]) - int(episode)))
        except (ValueError, TypeError, KeyError):
            pass
    return {"total": len(matching), "current_episode": len(current),
            "adjacent_episodes": sum(_adjacent(row.get("episode"), episode) for row in matching),
            "provisional_batch": sum(row.get("usage_state") == "planned" for row in matching),
            "saved": sum(row.get("usage_state") == "saved" for row in matching),
            "nearest_other_episode_distance": min(numeric_distances) if numeric_distances else None}


def _rank(row, uses, episode, verified=False):
    stats = _usage(row if verified else _metadata_identity(row), uses, episode)
    nearest = stats["nearest_other_episode_distance"]
    # All rows already fit the requested emotion AND intensity. Only then does
    # recurrence influence order; a mismatching sound never wins for variety.
    return (stats["total"] > 0, stats["current_episode"], stats["adjacent_episodes"],
            stats["provisional_batch"], stats["total"],
            -(nearest if nearest is not None else 10**9), str(row.get("id", "")), str(row.get("path", "")))


def _verification_window(eligible, rows, uses, conflicts=None):
    """Spend the same 24-file budget on candidates AND necessary byte aliases.

    A reviewed alias can live under a different emotion tag. Include only alias
    rows that can connect a candidate to known usage or connect an unlabelled
    duplicate to its family; never hash an entire family/library.
    """
    conflicts = conflicts or set()
    known_ids = {row.get("identity") for row in uses if row.get("identity")}
    for row in uses:
        known_ids.update(row.get("equivalent_identities", []))
    observed = [row for row in rows if row.get("review_status") == "observed"]
    selected, included, candidate_ids, required_aliases, limited = [], set(), [], set(), False
    for candidate in eligible:
        identifier = candidate["id"]
        if identifier not in included and len(selected) >= MAX_VERIFY:
            limited = True
            break
        if identifier not in included:
            selected.append(candidate)
            included.add(identifier)
        candidate_ids.append(identifier)
        digest = candidate.get("sha256")
        bridge = [row for row in observed if row.get("sha256") == digest and _metadata_identity(row).get("family_id")]
        families = {_metadata_identity(row).get("family_id") for row in [candidate, *bridge]}
        families.discard(None)
        aliases = [row for row in observed if row in bridge or
                   (_metadata_identity(row).get("family_id") in families and
                    _metadata_identity(row).get("identity") in known_ids)]
        for alias in sorted(aliases, key=lambda row: row["id"]):
            required_aliases.add(alias["id"])
            if alias["id"] in conflicts:
                continue
            if alias["id"] in included:
                continue
            if len(selected) == MAX_VERIFY:
                limited = True
                continue
            selected.append(alias)
            included.add(alias["id"])
    return selected, candidate_ids, required_aliases, limited


def _usage_context(plan, plans, ledger_path, cache):
    title = normalized_script_title(plan.get("script_title"))
    episode = _episode_key(plan)
    issues, usages = [], []
    if not title or episode is None:
        issues.append(_issue("emotion_sfx_selection_scope_missing", "选音需要同剧名称与明确集数，才能统计使用历史。"))
    provisional = {}
    if plans is not None and not isinstance(plans, list):
        issues.append(_issue("emotion_sfx_batch_unreadable", "批次计划必须为列表；不能假定本批次尚未用过候选音。"))
        plans = []
    for item in plans or []:
        if not isinstance(item, dict):
            issues.append(_issue("emotion_sfx_batch_plan_unreadable", "批次中有不可读计划，重复统计不完整。"))
            continue
        other_title = normalized_script_title(item.get("script_title"))
        if not other_title:
            issues.append(_issue("emotion_sfx_batch_scope_missing", "批次中有未注明剧名的计划，无法排除其与本剧重复。"))
            continue
        if other_title != title:
            continue
        key = _episode_key(item)
        if key is None:
            issues.append(_issue("emotion_sfx_batch_episode_missing", "同剧批次中有无法识别集数的计划。"))
        elif key in provisional and provisional[key] != item and key != episode:
            issues.append(_issue("emotion_sfx_batch_episode_conflict", "同一集有多个不同计划，需明确本批次使用的版本。", episode=key))
        else:
            provisional[key] = item
    # Current plan replaces its old saved/batch revision, never double-count it.
    provisional[episode] = plan
    path = ledger_path if ledger_path is not None else plan.get("emotion_sfx_usage_ledger")
    history = core.history(title, path)
    if history.get("status") != "clear":
        issues.extend(history.get("errors") or [_issue("emotion_sfx_history_unavailable", "情绪音效历史不可读，不能认定候选尚未使用。")])
    for key, entry in history.get("scripts", {}).get(title, {}).get("episodes", {}).items():
        if key not in provisional:
            usages.extend({**row, "usage_state": "saved"} for row in entry["cues"])
    for item in provisional.values():
        cues, diagnostics = core.collect_plan(item, hash_cache=cache)
        issues.extend(diagnostics)
        for row in cues:
            if row.get("status") in ("verified_observed_asset", core.SOURCE_PENDING_STATUS):
                usages.append({**row, "usage_state": "planned"})
            else:
                issues.append(_issue("emotion_sfx_usage_incomplete", "本批次存在身份或分类未核实的音效，重复统计不完整。", cue_id=row.get("cue_id")))
    return usages, issues


def recommend(plan, emotion, intensity, plans=None, ledger_path=None, limit=3):
    """Recommend at most five reviewed, fitting, distinct sounds; read-only.

    The full report distinguishes limited catalog coverage, rejected candidates,
    and incomplete usage history. A shortlist is not a listening approval or a
    claim that the whole external library contains only these alternatives.
    """
    report = {"schema_version": 1, "status": "needs_review", "candidates": [], "diagnostics": [],
              "catalog_diagnostics": [], "usage_complete": False, "listening_approval": False,
              "quality_pending": False, "sound_family_complete": True,
              "recorded": False, "selection_priority": core.SELECTION_PRIORITY[:],
              "coverage": {"catalog_rows": 0, "unreviewed_rows": 0, "metadata_matches": 0,
                           "verification_attempted": 0, "verification_budget": MAX_VERIFY,
                           "bounded_scan": False, "whole_library_audited": False},
              "next_action": "复用有效试听缓存，结合当前事件记录选音理由；仅对新素材或证据不足的片段定点试听。本结果不自动批准或插入音效。"}
    if not isinstance(plan, dict) or not _text(emotion) or intensity not in core.INTENSITIES:
        report["diagnostics"].append(_issue("emotion_sfx_selection_request_invalid", "需要有效计划、明确情绪用途与 low/medium/high 强度。"))
        return report
    if type(limit) is not int or limit < 1:
        report["diagnostics"].append(_issue("emotion_sfx_selection_limit_invalid", "候选数量必须为正整数。"))
        return report
    limit = min(limit, MAX_CANDIDATES)
    try:
        rows = core._catalog_rows(plan)
    except (OSError, ValueError, TypeError) as exc:
        report["diagnostics"].append(_issue("emotion_sfx_catalog_unreadable", str(exc)))
        return report
    report["coverage"]["catalog_rows"] = len(rows)
    report["coverage"]["unreviewed_rows"] = sum(not isinstance(row, dict) or row.get("review_status") != "observed" for row in rows)
    ids, conflicts, eligible = {}, set(), []
    # Detect conflicting IDs across metadata, even outside the selected window.
    for row in rows:
        if not isinstance(row, dict) or not _text(row.get("id")):
            continue
        identifier = row["id"]
        if identifier in ids and ids[identifier] != row:
            conflicts.add(identifier)
        ids[identifier] = row
    for identifier in sorted(conflicts):
        report["catalog_diagnostics"].append(_issue("emotion_sfx_catalog_id_conflict", "缓存中同一音效编号存在冲突，已排除。", catalog_id=identifier))
    for identifier, row in ids.items():
        if identifier in conflicts or row.get("review_status") != "observed":
            continue
        emotions, levels, forbidden = row.get("emotions"), row.get("intensities"), row.get("forbidden_emotions", [])
        if (isinstance(emotions, list) and isinstance(levels, list) and isinstance(forbidden, list)
                and emotion in emotions and intensity in levels and emotion not in forbidden):
            eligible.append(row)
    report["coverage"]["metadata_matches"] = len(eligible)
    cache = {}
    uses, issues = _usage_context(plan, plans, ledger_path, cache)
    report["quality_pending"] = any(row.get("quality_pending") for row in uses)
    report["sound_family_complete"] = not any(row.get("quality_pending") and not row.get("family_id") for row in uses)
    report["diagnostics"].extend(issues)
    report["usage_complete"] = not issues
    eligible.sort(key=lambda row: _rank(row, uses, _episode_key(plan)))
    mapping_rows = [row for row in rows if isinstance(row, dict) and _text(row.get("id"))]
    subset, candidate_ids, required_aliases, limited = _verification_window(eligible, mapping_rows, uses, conflicts)
    report["coverage"]["verification_attempted"] = len(subset)
    report["coverage"]["bounded_scan"] = limited or len(eligible) > len(candidate_ids)
    valid, diagnostics = core.reviewed_catalog({"emotion_sfx_catalog": subset}, cache)
    report["catalog_diagnostics"].extend(diagnostics)
    missing_aliases = required_aliases - valid.keys()
    if missing_aliases:
        issues.append(_issue("emotion_sfx_alias_mapping_incomplete", "关联已用声音的部分映射未通过核对或超出本次预算，不能认定候选尚未使用。",
                             missing_catalog_ids=sorted(missing_aliases)))
        report["diagnostics"].append(issues[-1])
        report["usage_complete"] = False
    report["coverage"]["alias_mapping_complete"] = not missing_aliases
    verified = [valid[identifier] for identifier in candidate_ids if identifier in valid]
    verified.sort(key=lambda row: _rank(row, uses, _episode_key(plan), verified=True))
    selected = []
    for row in verified:
        if any(core.same_sound(row, item) for item in selected):
            continue
        selected.append(row)
        stats = _usage(row, uses, _episode_key(plan))
        if not report["usage_complete"]:
            reason = "用途与强度符合已核标签；使用历史不完整，重复风险尚待核对。"
        elif stats["total"] == 0 and not report["sound_family_complete"]:
            reason = "用途与强度符合已核标签；按已确认文件内容统计暂未匹配，历史声音家族仍有待核项，不能据此认定换了新音效。"
        elif stats["total"] == 0:
            reason = "用途与强度符合已核标签；在已读取的本剧历史和本批次计划中尚未使用。"
        else:
            reason = "用途与强度符合已核标签；按当前集、相邻集及本剧使用次数排序，仍需事件级选音判断。"
        report["candidates"].append({key: row[key] for key in
            ("id", "path", "identity", "family_id", "start_seconds", "end_seconds", "principal_hit_seconds", "timbre", "rhythm", "tail") if key in row})
        report["candidates"][-1].update({"emotion": emotion, "intensity": intensity, "usage": stats,
                                       "usage_verified": report["usage_complete"], "suggested_reason": reason,
                                       "requires_replacement": stats["total"] > 0,
                                       "quality_pending": stats["total"] > 0 or not report["usage_complete"]})
        if len(selected) == limit:
            break
    if not report["candidates"]:
        report["status"] = "no_suitable_candidates"
        report["quality_pending"] = True
        report["next_action"] = "在本地针对该情绪和强度补充少量候选试听并更新缓存；不要回退到通用重击。保留已有音效并记录缺适用替换源的时间线警告，继续可编辑交付。"
    elif not issues and not report["quality_pending"]:
        report["status"] = "candidates_ready"
    report["unused_candidate_count"] = sum(row["usage"]["total"] == 0 for row in report["candidates"])
    if report["candidates"] and not report["unused_candidate_count"] and report["usage_complete"]:
        report["status"] = "replacements_exhausted"
        report["quality_pending"] = True
        report["next_action"] = "已核适用候选均已使用；继续保留实际音效并记录时间线人工警告，不能改名、切段、调增益或删音效冒充通过。"
    report["coverage"]["distinct_shortlist_count"] = len(report["candidates"])
    return report


def inventory(root, output, max_files=50000):
    """Write a separate unreviewed inventory, never overwrite a curated cache."""
    source, target = Path(root), Path(output)
    if not source.is_dir() or type(max_files) is not int or max_files < 1:
        raise ValueError("Inventory needs a directory and a positive file limit")
    rows, truncated = [], False
    for folder, dirs, files in os.walk(source, followlinks=False):
        dirs.sort()
        for filename in sorted(files):
            path = Path(folder) / filename
            if path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            if len(rows) == max_files:
                truncated = True
                break
            rows.append({"id": "unreviewed-" + str(len(rows) + 1), "path": str(path.resolve()), "review_status": "unreviewed"})
        if truncated:
            break
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation is deliberate: inventory never replaces listening work.
    with target.open("x", encoding="utf-8") as handle:
        json.dump({"schema_version": 1, "assets": rows, "inventory_only": True,
                   "truncated": truncated, "listening_approval": False}, handle, ensure_ascii=False, indent=2)
    return {"status": "inventory_created", "files": len(rows), "truncated": truncated,
            "reviewed_files": 0, "listening_approval": False, "output": str(target.resolve())}


def _load_plan(path):
    source = Path(path)
    value = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Plan must be an object")
    for key in ("emotion_sfx_catalog_path", "emotion_sfx_usage_ledger"):
        if _text(value.get(key)) and not Path(value[key]).is_absolute():
            value[key] = str(source.parent / value[key])
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("recommend")
    select.add_argument("--plan", required=True)
    select.add_argument("--emotion", required=True)
    select.add_argument("--intensity", required=True, choices=core.INTENSITIES)
    select.add_argument("--manifest", help="Optional batch manifest with episodes[].plan_path")
    select.add_argument("--ledger")
    select.add_argument("--limit", type=int, default=3)
    select.add_argument("--output", required=True, help="Full local report; stdout stays compact")
    scan = sub.add_parser("inventory")
    scan.add_argument("--root", required=True)
    scan.add_argument("--output", required=True, help="New unreviewed inventory file; existing files are protected")
    scan.add_argument("--max-files", type=int, default=50000)
    args = parser.parse_args()
    try:
        if args.command == "inventory":
            result = inventory(args.root, args.output, args.max_files)
        else:
            plan, plans = _load_plan(args.plan), None
            protected = {str(Path(args.plan).resolve()).casefold()}
            for value in (args.manifest, args.ledger, plan.get("emotion_sfx_catalog_path"), plan.get("emotion_sfx_usage_ledger"), core.default_sfx_ledger()):
                if value:
                    protected.add(str(Path(value).resolve()).casefold())
            if args.manifest:
                manifest_path = Path(args.manifest)
                manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
                entries = manifest.get("episodes") if isinstance(manifest, dict) else None
                if not isinstance(entries, list):
                    raise ValueError("Batch manifest needs episodes[].plan_path")
                plans = []
                for entry in entries:
                    if not isinstance(entry, dict) or not _text(entry.get("plan_path")):
                        raise ValueError("Batch entry needs plan_path")
                    item_path = Path(entry["plan_path"])
                    if not item_path.is_absolute():
                        item_path = manifest_path.parent / item_path
                    protected.add(str(item_path.resolve()).casefold())
                    item_plan = _load_plan(item_path)
                    if "episode" in entry:
                        item_plan["episode"] = entry["episode"]
                    plans.append(item_plan)
            if str(Path(args.output).resolve()).casefold() in protected:
                raise ValueError("Report output must not overwrite any plan, catalog, manifest or usage ledger")
            report = recommend(plan, args.emotion, args.intensity, plans, args.ledger, args.limit)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            result = {"status": report["status"], "candidate_ids": [row["id"] for row in report["candidates"]],
                      "usage_complete": report["usage_complete"], "coverage": report["coverage"],
                      "diagnostic_counts": dict(Counter(row["code"] for row in report["diagnostics"] + report["catalog_diagnostics"])),
                      "output": str(output.resolve()), "listening_approval": False}
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"status": "needs_review", "error": str(exc)}, ensure_ascii=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
