#!/usr/bin/env python3
"""Cross-episode music usage, based on real file bytes and source time ranges.

This module never changes an edit or claims listening approval. Only native
verified, saved timelines may be recorded; planned cues are audited beforehand.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata


SCHEMA_VERSION = 1
SELECTION_PRIORITY = ["unused_song", "repeat_requires_replacement_or_manual_warning"]


def default_music_ledger():
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "DramaAutoEditPlugin" / "state" / "music-usage.json" if base else (
        Path.home() / "AppData" / "Local" / "DramaAutoEditPlugin" / "state" / "music-usage.json")


def normalized_script_title(value):
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def _chinese_number(value):
    digits = dict(zip("零一二三四五六七八九", range(10)))
    digits.update({"〇": 0, "两": 2})
    if value and all(x in digits for x in value):
        return int("".join(str(digits[x]) for x in value))
    units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    total, section, digit = 0, 0, 0
    for char in value:
        if char in digits:
            digit = digits[char]
        elif char in units:
            unit = units[char]
            if unit == 10000:
                total += (section + digit) * unit
                section, digit = 0, 0
            else:
                section += (digit or 1) * unit
                digit = 0
        else:
            return None
    return total + section + digit if value else None


def _episode_key(plan, episode=None):
    explicit = episode if episode is not None else plan.get("episode")
    candidate = explicit if explicit is not None else plan.get("timeline", "")
    if isinstance(candidate, bool) or not isinstance(candidate, (str, int)):
        return None
    text = normalized_script_title(str(candidate))
    if text.isdecimal():
        return str(int(text))
    match = re.search(r"第([0-9零〇一二两三四五六七八九十百千万]+)集", text)
    if not match:
        match = re.search(r"(?:^|[_\- ])(?:EP|Episode)[_\- ]*([0-9]+)(?![0-9])", text, re.I)
    if match:
        value = match.group(1)
        number = int(value) if value.isdecimal() else _chinese_number(value)
        return str(number) if number is not None else None
    return text or None if explicit is not None else None


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def reviewed_catalog(plan):
    """Explicit reviewed byte-to-song mapping, never an acoustic identification.

    Reuse this small catalogue across batches. Canonical offsets are required
    before differently encoded/trimmed files can claim nonoverlapping passages.
    """
    rows = plan.get("music_catalog", [])
    if not isinstance(rows, list):
        return {}
    result = {}
    conflicts = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        digest, song = row.get("sha256"), row.get("song_id")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or not isinstance(song, str) or not song.strip() or row.get("review_status") != "observed" or not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip():
            continue
        value = {"song_id": song.strip()}
        if _number(row.get("canonical_offset_seconds")):
            value["canonical_offset_seconds"] = row["canonical_offset_seconds"]
        if digest in result and result[digest] != value:
            conflicts.add(digest)
        result[digest] = value
    return {digest: value for digest, value in result.items() if digest not in conflicts}


def song_match(first, second, catalog=None):
    """Return same-song and comparable source intervals (None if unaligned)."""
    if first.get("identity") and first.get("identity") == second.get("identity"):
        return True, _source_interval(first), _source_interval(second)
    catalog = catalog or {}
    def mapped(row):
        return {**row, **catalog.get(str(row.get("identity", "")).removeprefix("sha256:"), {})}
    first, second = mapped(first), mapped(second)
    if not first.get("song_id") or first["song_id"] != second.get("song_id"):
        return False, None, None
    def canonical(row):
        span, offset = _source_interval(row), row.get("canonical_offset_seconds")
        return tuple(x + Fraction(str(offset)) for x in span) if span and _number(offset) else None
    return True, canonical(first), canonical(second)


def _source_interval(row):
    start, end, fps = row.get("source_in"), row.get("source_out"), row.get("source_fps")
    if not all(_number(x) for x in (start, end, fps)) or not 0 <= start < end or fps <= 0:
        return None
    return Fraction(str(start)) / Fraction(str(fps)), Fraction(str(end)) / Fraction(str(fps))


def _warning(code, message, cue=None, episode=None, related=None, details=None):
    cue = cue or {}
    return {"code": code, "where": cue.get("at", 0), "message": message,
            "cue_id": cue.get("cue_id"), "episode": episode,
            "related_episodes": related or [],
            "details": {"audio_index": cue.get("audio_index"), **(details or {})}}


def _ledger_path(plan, override):
    return Path(override or plan.get("music_usage_ledger") or default_music_ledger())


def _empty_ledger():
    return {"schema_version": SCHEMA_VERSION, "scripts": {}}


def _read_ledger(path):
    if not path.exists():
        return _empty_ledger()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("scripts"), dict):
        raise ValueError("Unsupported or malformed music ledger; existing file is preserved")
    for title, script in data["scripts"].items():
        if not title or title != normalized_script_title(title) or not isinstance(script, dict) or not isinstance(script.get("episodes"), dict):
            raise ValueError("Malformed script entry in music ledger; existing file is preserved")
        for episode, entry in script["episodes"].items():
            if not episode or not isinstance(entry, dict) or entry.get("episode") != episode or not isinstance(entry.get("cues"), list):
                raise ValueError("Malformed episode entry in music ledger; existing file is preserved")
            for cue in entry["cues"]:
                if not isinstance(cue, dict) or not isinstance(cue.get("cue_id"), str):
                    raise ValueError("Malformed music cue in ledger; existing file is preserved")
                identity = cue.get("identity")
                if identity is not None and (not isinstance(identity, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", identity)):
                    raise ValueError("Unsupported music identity in ledger; existing file is preserved")
                if cue.get("status") == "verified_bytes_and_range" and (identity is None or _source_interval(cue) is None):
                    raise ValueError("Invalid verified source interval in ledger; existing file is preserved")
                if "song_id" in cue and (not isinstance(cue["song_id"], str) or not cue["song_id"].strip()):
                    raise ValueError("Invalid reviewed song identity in ledger")
                if "canonical_offset_seconds" in cue and not _number(cue["canonical_offset_seconds"]):
                    raise ValueError("Invalid canonical song offset in ledger")
    return data


def _music_cues(plan, episode, hash_cache=None):
    cues, warnings, errors = [], [], []
    hashes = hash_cache if hash_cache is not None else {}
    catalog = reviewed_catalog(plan)
    audio = plan.get("audio")
    if not isinstance(audio, list):
        error = _warning("music_audio_unreadable", "缺少完整音频列表，不能确认是否已移除配乐；保留旧使用记录。", episode=episode)
        return [], [error], [error]
    reasons = {}
    contract = plan.get("sound_story", {})
    if isinstance(contract, dict) and isinstance(contract.get("cues"), list):
        reasons = {x.get("cue_id"): x.get("reuse_reason") for x in contract["cues"] if isinstance(x, dict)}
    for index, row in enumerate(audio):
        if not isinstance(row, dict):
            error = _warning("music_audio_entry_unreadable", "音频列表含不可读取项，无法确认完整配乐集合；保留旧使用记录。", episode=episode, details={"audio_index": index})
            warnings.append(error)
            errors.append(error)
            continue
        if row.get("role") not in ("original", "music", "sfx", "tail"):
            error = _warning("music_audio_role_unverified", "音频项缺少明确声部，无法确认完整配乐集合；保留旧使用记录。", episode=episode, details={"audio_index": index})
            warnings.append(error)
            errors.append(error)
            continue
        if row["role"] != "music":
            continue
        cue = {"cue_id": str(row.get("cue_id") or "audio[" + str(index) + "]"),
               "audio_index": index, "path": str(row.get("path") or ""),
               "at": row.get("at") if type(row.get("at")) is int and row["at"] >= 0 else 0,
               "source_in": row.get("in") if _number(row.get("in")) else None,
               "source_out": row.get("out") if _number(row.get("out")) else None,
               "source_fps": row.get("source_fps") if _number(row.get("source_fps")) else None, "identity": None,
               "status": "unverified", "reuse_reason": row.get("reuse_reason") or reasons.get(row.get("cue_id"))}
        cue["track"] = row.get("track", 1)
        cue["timeline_duration"] = row.get("duration")
        if (not _number(cue["timeline_duration"]) and _source_interval(cue)
                and _number(plan.get("fps")) and plan["fps"] > 0):
            span = _source_interval(cue)
            cue["timeline_duration"] = math.floor(float(span[1] - span[0]) * plan["fps"] + 1e-7)
        path = Path(cue["path"])
        key = os.path.normcase(str(path.absolute()))
        try:
            stat = path.stat()
            key = (key, stat.st_size, stat.st_mtime_ns)
        except OSError:
            key = (key, None, None)
        if key not in hashes:
            try:
                if not cue["path"] or not path.is_file():
                    raise OSError("Music source file is missing")
                with path.open("rb") as handle:
                    hashes[key] = ("sha256:" + hashlib.file_digest(handle, "sha256").hexdigest(), None)
            except (OSError, ValueError) as exc:
                hashes[key] = (None, str(exc))
        cue["identity"], failure = hashes[key]
        cue.update(catalog.get(str(cue["identity"]).removeprefix("sha256:"), {}))
        if failure:
            warnings.append(_warning("music_identity_unverified", "音乐文件不可读，不能确认曲目身份；需补核。", cue, episode, details={"error": failure}))
        interval = _source_interval(cue)
        if interval is None:
            warnings.append(_warning("music_source_range_unverified", "缺少可靠源区间或源帧率，不能确认是否重复乐段。", cue, episode))
        else:
            cue["source_start_seconds"], cue["source_end_seconds"] = map(float, interval)
        if cue["identity"] and interval:
            cue["status"] = "verified_bytes_and_range"
        cues.append(cue)
    return cues, warnings, errors


def _continuous_playback(previous, cue, catalog=None):
    """One playback only when both timeline and actual source join exactly.

    A gap, source restart, overlapping cue, missing duration or gain adjustment
    cannot turn two plays into one. One source-frame tolerance is intentionally
    not used: it could conceal a real one-frame gap or restart.
    """
    same, current_span, previous_span = song_match(cue, previous, catalog)
    duration = previous.get("timeline_duration")
    return bool(same and current_span and previous_span
                and previous_span[1] == current_span[0]
                and _number(duration) and duration > 0
                and previous.get("at", 0) + duration == cue.get("at")
                and previous.get("track") == cue.get("track"))


def _audit(plan, path, episode, ledger=None, hash_cache=None):
    title = normalized_script_title(plan.get("script_title"))
    episode = _episode_key(plan, episode)
    cues, warnings, errors = _music_cues(plan, episode, hash_cache)
    report = {"schema_version": SCHEMA_VERSION, "status": "clear", "script_title": title,
              "episode": episode, "ledger_path": str(path), "selection_priority": SELECTION_PRIORITY[:],
              "cues": cues, "warnings": warnings, "errors": errors, "recorded": False,
              "listening_approval": False, "checked_episodes": [], "pending": [], "completion_ready": False,
              "quality_pending": False}
    if not cues:
        missing = _warning("music_required_missing", "每集必须保留实际配乐；本集缺失，继续交付可编辑工程并标记待人工补配，不能以删掉配乐通过去重。", episode=episode)
        warnings.append(missing)
        report["pending"].append(missing.copy())
    catalog = reviewed_catalog(plan)
    declared_catalog = plan.get("music_catalog", [])
    if not isinstance(declared_catalog, list) or any(not isinstance(r, dict) or r.get("sha256") not in catalog for r in declared_catalog):
        report["pending"].append(_warning("music_catalog_unverified", "曲库映射含缺少审核、冲突或无效条目；只采用有效的已审内容映射。", episode=episode))
    if not title:
        warnings.append(_warning("music_script_unidentified", "缺少剧本名称，暂不能关联本剧跨批次配乐记录。", episode=episode))
    if episode is None:
        warnings.append(_warning("music_episode_unidentified", "集数无法确认，暂不能排除同集旧修订或写入记录。"))
    try:
        ledger = _read_ledger(path) if ledger is None else ledger
    except (OSError, ValueError) as exc:
        error = _warning("music_history_unavailable", "配乐账本不可读取，保留原文件并等待修复。", episode=episode, details={"error": str(exc)})
        report["errors"].append(error)
        warnings.append(error.copy())
        report["status"] = "needs_review"
        report["quality_pending"] = True
        return report
    if title and episode is not None:
        episodes = ledger["scripts"].get(title, {}).get("episodes", {})
        others = {key: value for key, value in episodes.items() if key != episode}
        report["checked_episodes"] = sorted(others, key=lambda x: (not x.isdecimal(), int(x) if x.isdecimal() else x))
        incomplete = [key for key, value in others.items() if any(c.get("status") != "verified_bytes_and_range" for c in value["cues"])]
        if incomplete:
            warnings.append(_warning("music_history_incomplete", "部分历史集配乐身份或源区间待核，不能据此认定完全无重复。", episode=episode, related=incomplete))
        prior_current = []
        for cue in sorted(cues, key=lambda row: (row["at"], row["audio_index"])):
            interval = _source_interval(cue)
            if not cue["identity"]:
                continue
            continuation = next((previous for previous in reversed(prior_current)
                                 if _continuous_playback(previous, cue, catalog)), None)
            cue["playback_id"] = continuation.get("playback_id", continuation["cue_id"]) if continuation else cue["cue_id"]
            matches, overlaps, uncertain = [], [], []
            comparisons = list(others.items()) + [(episode, {"cues": prior_current, "usage_state": "current_plan"})]
            for key, value in comparisons:
                for previous in value["cues"]:
                    if key == episode and previous.get("playback_id") == cue["playback_id"]:
                        continue
                    same_song, compared_interval, prior_interval = song_match(cue, previous, catalog)
                    if not same_song:
                        continue
                    match = {"episode": key, "cue_id": previous["cue_id"], "path": previous.get("path"),
                             "usage_state": value.get("usage_state", "saved"),
                             "source_start_seconds": float(prior_interval[0]) if prior_interval else None,
                             "source_end_seconds": float(prior_interval[1]) if prior_interval else None}
                    matches.append(match)
                    if compared_interval is None or prior_interval is None:
                        uncertain.append(match)
                    elif max(compared_interval[0], prior_interval[0]) < min(compared_interval[1], prior_interval[1]):
                        overlap = min(compared_interval[1], prior_interval[1]) - max(compared_interval[0], prior_interval[0])
                        overlaps.append({**match, "overlap_seconds": float(overlap)})
            prior_current.append(cue)
            if not matches:
                cue["reuse_status"] = "continuous_playback" if continuation else "new_song"
                continue
            if overlaps:
                code, message, records = "music_reuse_passage", "本剧历史或本集独立播放已使用同曲；优先换曲，切段、改增益或改名不算换曲。保留声音并标记人工处理。", overlaps
                reason_ok = isinstance(cue["reuse_reason"], str) and bool(cue["reuse_reason"].strip())
                cue["reuse_status"] = "necessary_repeat" if reason_ok else "overlapping_passage"
                if not reason_ok:
                    report["pending"].append(_warning("music_repeat_reason_required", "同曲重叠源段需要明确重复理由；有意循环或主题回扣可保留并说明，不自动改动剪辑。", cue, episode, list(dict.fromkeys(x["episode"] for x in overlaps))))
            elif uncertain:
                code, message, records = "music_reuse_range_unknown", "本剧已使用同曲，但源段待核；不能确认乐段是否重复。", uncertain
                cue["reuse_status"] = "same_song_range_unverified"
                if not isinstance(cue["reuse_reason"], str) or not cue["reuse_reason"].strip():
                    report["pending"].append(_warning("music_canonical_range_unverified", "已审映射确认同曲，但不同文件的源段缺少共同时间轴；补核偏移或声明必要重复，不能据此称新乐段。", cue, episode))
            else:
                code, message, records = "music_reuse_song", "本剧历史或本集独立播放已使用同曲；不同源段仍是重复曲目，需要换曲或保留人工警告。", matches
                cue["reuse_status"] = "same_song_new_passage"
            related = list(dict.fromkeys(x["episode"] for x in records))
            report["pending"].append(_warning("music_repeat_requires_replacement", "重复曲目不能通过质量检查；换用适合剧情的其他曲目，素材不足时继续保留已放配乐并交付时间线警告。重复理由不能代替换曲。", cue, episode, related,
                                              {"matches": records, "reuse_reason": cue["reuse_reason"]}))
            warnings.append(_warning(code, message, cue, episode, related,
                                     {"matches": records, "reuse_reason": cue["reuse_reason"]}))
    for warning in warnings:
        if warning["code"] in ("music_identity_unverified", "music_source_range_unverified", "music_history_incomplete", "music_script_unidentified", "music_episode_unidentified"):
            report["pending"].append(warning.copy())
    if warnings or report["pending"]:
        report["status"] = "needs_review"
    report["completion_ready"] = not report["errors"] and not report["pending"] and bool(title) and episode is not None
    report["quality_pending"] = bool(report["errors"] or report["pending"])
    return report


def audit_plan(plan, ledger_path=None, episode=None):
    """Read-only audit. Missing/corrupt history is reported, never overwritten."""
    return _audit(plan, _ledger_path(plan, ledger_path), episode)


def audit_batch(plans, ledger_path=None):
    """Audit ordered plans against history and earlier plans without recording.

    Planned reservations exist in memory only. Each report distinguishes saved
    usage from planned matches, and a repeated episode replaces its old cues.
    """
    if not isinstance(plans, list) or any(not isinstance(plan, dict) for plan in plans):
        raise ValueError("plans must be a list of plan objects")
    ledgers, reports, hashes = {}, [], {}
    for plan in plans:
        path = _ledger_path(plan, ledger_path)
        key = os.path.normcase(str(path.absolute()))
        if key not in ledgers:
            try:
                ledgers[key] = _read_ledger(path)
            except (OSError, ValueError):
                # Let the normal audit produce the stable, non-destructive error.
                report = _audit(plan, path, None)
                report["comparison_scope"] = "history_and_prior_batch_plans"
                reports.append(report)
                continue
        report = _audit(plan, path, None, ledgers[key], hashes)
        report["comparison_scope"] = "history_and_prior_batch_plans"
        reports.append(report)
        if report["script_title"] and report["episode"] is not None and not report["errors"]:
            script = ledgers[key]["scripts"].setdefault(report["script_title"], {"script_title": plan["script_title"], "episodes": {}})
            script["episodes"][report["episode"]] = {"episode": report["episode"], "cues": report["cues"], "usage_state": "planned"}
    warnings = [row for report in reports for row in report["warnings"]]
    errors = [row for report in reports for row in report["errors"]]
    pending = [row for report in reports for row in report["pending"]]
    return {"schema_version": SCHEMA_VERSION, "status": "needs_review" if warnings or errors or pending else "clear",
            "reports": reports, "warnings": warnings, "errors": errors, "pending": pending, "completion_ready": not errors and not pending, "recorded": False,
            "selection_priority": SELECTION_PRIORITY[:], "listening_approval": False}


@contextmanager
def _ledger_lock(path):
    """Exclusive sibling lock prevents concurrent records from losing episodes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + 3.0
    descriptor = None
    while descriptor is None:
        try:
            descriptor = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise OSError("Music ledger is locked; retry after the writer completes. A stale lock requires review")
            time.sleep(0.05)
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        yield
    finally:
        os.close(descriptor)
        lock.unlink()


def _atomic_write(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def record_plan(plan, ledger_path=None, episode=None, native_evidence=None):
    """Replace only this episode after caller verifies native cues and saves.

    native_evidence requires saved=True and verified=True; callers should also
    supply project/timeline and actual native cue ranges. This is provenance,
    not an independent Resolve inspection or a claim of listening approval.
    """
    path = _ledger_path(plan, ledger_path)
    report = audit_plan(plan, path, episode)
    if not isinstance(native_evidence, dict) or native_evidence.get("saved") is not True or native_evidence.get("verified") is not True:
        report["errors"].append(_warning("music_native_save_unverified", "配乐尚未完成原生核对与保存，未写入使用账本。", episode=report["episode"]))
    if report["errors"] or not report["script_title"] or report["episode"] is None:
        report["status"] = "record_failed"
        report["completion_ready"] = False
        return report
    try:
        # Validate provenance before acquiring the lock or touching history.
        json.dumps(native_evidence, ensure_ascii=False, allow_nan=False)
        with _ledger_lock(path):
            ledger = _read_ledger(path)
            report = _audit(plan, path, episode, ledger)
            if report["errors"] or not report["script_title"] or report["episode"] is None:
                report["status"] = "record_failed"
                report["completion_ready"] = False
                return report
            script = ledger["scripts"].setdefault(report["script_title"], {"script_title": plan["script_title"], "episodes": {}})
            report["replaced_existing"] = report["episode"] in script["episodes"]
            signature = hashlib.sha256(json.dumps(report["cues"], ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
            script["episodes"][report["episode"]] = {
                "episode": report["episode"], "timeline": plan.get("timeline"), "project": plan.get("project"),
                "usage_state": "saved",
                "quality_pending": report["quality_pending"],
                "quality_pending_codes": sorted({row["code"] for row in report["pending"]}),
                "cues": report["cues"], "cue_signature": signature,
                "native_evidence": native_evidence,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_write(path, ledger)
        report["recorded"] = True
        report["status"] = "recorded_with_warnings" if report["warnings"] or report["pending"] else "recorded"
    except (OSError, ValueError, TypeError) as exc:
        report["errors"].append(_warning("music_record_failed", "配乐记录写入未完成，保留现有账本并复核文件状态。", episode=report["episode"], details={"error": str(exc)}))
        report["status"] = "record_failed"
        report["completion_ready"] = False
    return report


def history(script_title=None, ledger_path=None):
    path = Path(ledger_path or default_music_ledger())
    ledger = _read_ledger(path)
    if script_title is not None:
        title = normalized_script_title(script_title)
        ledger["scripts"] = {title: ledger["scripts"][title]} if title in ledger["scripts"] else {}
    return {**ledger, "ledger_path": str(path), "selection_priority": SELECTION_PRIORITY[:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "audit-batch", "record", "history"])
    parser.add_argument("--plan")
    parser.add_argument("--manifest", help="Existing batch manifest containing episodes[].plan_path")
    parser.add_argument("--ledger")
    parser.add_argument("--episode")
    parser.add_argument("--script-title")
    parser.add_argument("--native-evidence", help="JSON evidence from actual native verification and save")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.command in ("audit", "record") and not args.plan:
        parser.error("--plan is required for audit and record")
    if args.command == "audit-batch" and not args.manifest:
        parser.error("--manifest is required for audit-batch")
    plan = {}
    protected_ledgers = [Path(args.ledger or default_music_ledger()).resolve()]
    try:
        if args.command == "history":
            result = history(args.script_title, args.ledger)
        elif args.command == "audit-batch":
            manifest_path = Path(args.manifest)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            plans = []
            for entry in manifest["episodes"]:
                source = Path(entry["plan_path"])
                if not source.is_absolute():
                    source = manifest_path.parent / source
                plan = json.loads(source.read_text(encoding="utf-8"))
                if "episode" not in plan and "episode" in entry:
                    plan["episode"] = entry["episode"]
                plans.append(plan)
                protected_ledgers.append(_ledger_path(plan, args.ledger).resolve())
            result = audit_batch(plans, args.ledger)
        else:
            plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            protected_ledgers.append(_ledger_path(plan, args.ledger).resolve())
            if args.command == "record":
                evidence = json.loads(Path(args.native_evidence).read_text(encoding="utf-8")) if args.native_evidence else None
                result = record_plan(plan, args.ledger, args.episode, evidence)
            else:
                result = audit_plan(plan, args.ledger, args.episode)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result = {"status": "failed", "recorded": False, "errors": [{"code": "music_command_failed", "message": str(exc)}]}
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        destination = Path(args.output)
        if destination.resolve() in protected_ledgers:
            parser.error("--output must not overwrite the music ledger")
        destination.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 1 if result.get("errors") or result.get("status") == "record_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
