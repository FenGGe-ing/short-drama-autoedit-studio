"""Export current Resolve timelines as delivery variants without rebuilding edits.

The inspection and planning commands do not mutate Resolve. Run explicitly binds
the open project and serializes render jobs; a recovery journal protects temporary
track/clip changes. No API keys, network requests, or old subtitle plans are used.

Polling budgets only apply when synchronous native calls return. An outer
process watchdog is still required for blocked Start/status/page/queue calls;
queue hygiene does not claim to repair a vendor hang.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import uuid
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_audio_validation import validate_render_audio, delivery_audio_status, write_audio_qa_marker


SCHEMA_VERSION = 2
VARIANTS = {"final", "no_subtitles", "no_music", "no_music_no_subtitles", "source_srt"}
TITLE_ROLES = {"person_title", "location_title", "subtitle", "title"}
ROLES = TITLE_ROLES | {"music", "original", "sfx", "tail", "picture", "graphic", "preserve", "unknown"}


class ExportCancelled(RuntimeError):
    """A cooperative request; restoration must still finish before returning."""


def check_cancel_file(directory):
    if (Path(directory) / 'cancel.requested').is_file():
        raise ExportCancelled('已取消物料导出；已完成的文件会保留。')


def _notify(callback, warnings, *args):
    # UI/file notifications are diagnostic, never a reason to retract a file
    # or skip restoration. Cancellation has its own separate checkpoints.
    if callback:
        try:
            callback(*args)
        except Exception as exc:
            warning = str(exc)
            if warning not in warnings:
                warnings.append(warning)


def _save_result_report(path, report):
    """After restoration, a receipt failure must not retract a published file."""
    try:
        write_json(path, report)
    except OSError as error:
        warning = '物料核对记录写入失败，请保留输出文件并检查磁盘空间和目录权限：' + str(error)
        warnings = report.setdefault('persistence_warnings', [])
        if warning not in warnings:
            warnings.append(warning)
FOLDER_VARIANTS = {
    "无字幕": "no_subtitles", "无音乐": "no_music",
    "无音乐无字幕": "no_music_no_subtitles", "无字幕无音乐": "no_music_no_subtitles",
    "源srt": "source_srt", "源str": "source_srt", "srt": "source_srt",
    "成片": "final", "完整版": "final", "完整": "final",
}


def require(value, message):
    if not value:
        raise RuntimeError(message)
    return value


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _state_root():
    """Per-user persistent index; output/report names never determine ownership."""
    base = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME") or
                (Path.home() / ".local" / "state"))
    return base / "DramaAutoEdit" / "material-export"


def recovery_pending(journal):
    """Environment restoration and queue retirement are separate checkpoints."""
    if journal.get('status') != 'restored':
        return True
    if journal.get('render_job'):
        return journal.get('render_queue_cleanup', {}).get('status') not in ('verified_removed', 'already_absent')
    return bool(journal.get('queue_add_uncertain'))


@contextmanager
def _project_guard(project_uid, recovery_journal=None):
    """OS-held, non-reentrant process lock; crashes release it, not the journal index."""
    directory = _state_root() / hashlib.sha256(str(project_uid).encode("utf-8")).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / "project.lock").open("a+b")
    locked = False
    try:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as exc:
            raise RuntimeError("Another material operation owns this project; no state was read or changed") from exc
        index_path = directory / "recovery-index.json"
        if index_path.exists():
            index = read_json(index_path)
            require(index.get("project_uid") == str(project_uid), "Recovery index project identity differs")
            journal_path = Path(index["journal"]).resolve()
            require(journal_path.is_file(), "Indexed recovery journal is missing; review before exporting: " + str(journal_path))
            previous = read_json(journal_path)
            require(previous.get("kind") == "material_export_recovery" and
                    str(previous.get("project", {}).get("uid")) == str(project_uid), "Indexed recovery journal is invalid")
            if not recovery_pending(previous):
                index_path.unlink()
            else:
                require(recovery_journal is not None and Path(recovery_journal).resolve() == journal_path,
                        "此工程有未完成的导出，请点击“检查并恢复上次导出”。原日志：" + str(journal_path))
        try:
            yield directory
        finally:
            # Only retire a proved-restored index while holding its lock. The
            # immutable journal remains useful even if the action folder moves.
            try:
                if index_path.is_file():
                    index = read_json(index_path)
                    restored = read_json(index['journal'])
                    if (index.get('project_uid') == str(project_uid)
                            and restored.get('kind') == 'material_export_recovery'
                            and str(restored.get('project', {}).get('uid')) == str(project_uid)
                            and not recovery_pending(restored)):
                        index_path.unlink()
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Keep any unreadable/pending index; never erase its evidence.
    finally:
        if locked:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _register_recovery(directory, project_uid, journal_path):
    write_json(directory / "recovery-index.json", {
        "project_uid": str(project_uid), "journal": str(Path(journal_path).resolve()), "registered_at": now(),
    })


def connect():
    import DaVinciResolveScript
    return require(DaVinciResolveScript.scriptapp("Resolve"), "Resolve is unavailable; open the intended project first")


def current_project(resolve, name, expected_uid=None, *, allow_renamed=False):
    project = require(resolve.GetProjectManager().GetCurrentProject(), "No Resolve project is open")
    require((allow_renamed and expected_uid) or project.GetName() == name,
            "Current project differs; no project was switched or changed")
    if expected_uid is not None:
        require(project.GetUniqueId() == expected_uid, "Project identity differs from the reviewed export plan")
    return project


def _uid(item):
    return str(require(item.GetUniqueId(), "Resolve did not provide a stable object ID"))


def _fps(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:DF|NDF)?\s*", str(value), re.I)
    require(match, "Unreadable timeline frame rate: " + str(value))
    fps = float(match.group(1))
    require(math.isfinite(fps) and fps > 0, "Timeline frame rate must be positive")
    return fps


def _setting(timeline, name):
    # Resolve 21 documents GetSettings; older versions also expose GetSetting.
    settings = timeline.GetSettings() or {}
    value = settings.get(name)
    if value is None and callable(getattr(timeline, "GetSetting", None)):
        value = timeline.GetSetting(name)
    return value


def _project_fps(project):
    # Missing project settings must block video, but not standalone source SRT.
    try:
        return _fps(project.GetSetting("timelineFrameRate"))
    except Exception:
        return None


def _uses_custom_settings(timeline):
    try:
        return str(_setting(timeline, "useCustomSettings")).strip().lower() in ("1", "true")
    except Exception:
        return False


def _video_fps_issues(project_fps, timeline_fps, independent=False):
    issues = []
    for scope, value in (("project", project_fps), ("timeline", timeline_fps)):
        try:
            rate = _fps(value)
            valid = rate == 25 or (scope == "project" and independent)
        except Exception:
            valid = False
        if not valid:
            issues.append({"code": "video_requires_25_fps", "scope": scope,
                           "expected_fps": 25, "observed_fps": value,
                           "reason": scope + " must already be 25 fps before video export; existing edits are never retimed automatically"})
    return issues


def _require_video_fps(project, timeline):
    issues = _video_fps_issues(_project_fps(project), _setting(timeline, "timelineFrameRate"), _uses_custom_settings(timeline))
    require(not issues, "; ".join(row["reason"] for row in issues))


def _frame(value):
    number = float(value)
    require(math.isfinite(number), "Invalid native timeline boundary")
    return int(number) if number.is_integer() else number


def _text(value):
    return str(value or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n")


def inspect_timeline(timeline):
    row = {
        "uid": _uid(timeline), "name": timeline.GetName(),
        "start": _frame(timeline.GetStartFrame()), "end": _frame(timeline.GetEndFrame()),
        "fps": _fps(_setting(timeline, "timelineFrameRate")),
        "width": int(_setting(timeline, "timelineResolutionWidth")),
        "height": int(_setting(timeline, "timelineResolutionHeight")), "tracks": [],
    }
    require(row["end"] > row["start"] and row["width"] > 0 and row["height"] > 0, "Timeline is empty or has invalid dimensions")
    for kind in ("video", "audio", "subtitle"):
        for index in range(1, timeline.GetTrackCount(kind) + 1):
            enabled = timeline.GetIsTrackEnabled(kind, index)
            require(type(enabled) is bool, "Cannot read track enabled state")
            track = {"kind": kind, "index": index, "name": timeline.GetTrackName(kind, index),
                     "enabled": enabled, "items": []}
            for item in timeline.GetItemListInTrack(kind, index) or []:
                clip_enabled = item.GetClipEnabled()
                require(type(clip_enabled) is bool, "Cannot read clip enabled state")
                native = {"uid": _uid(item), "name": _text(item.GetName()),
                          "start": _frame(item.GetStart()), "end": _frame(item.GetEnd()),
                          "enabled": clip_enabled}
                media = item.GetMediaPoolItem()
                if media:
                    native["path"] = media.GetClipProperty("File Path") or ""
                    try:
                        media_type = media.GetClipProperty("Type")
                    except Exception:
                        media_type = None  # Optional diagnostics cannot invent a type or break an ordinary source.
                    native["media_type"] = media_type if isinstance(media_type, str) else ""
                    native["embedded_container"] = bool(re.search(
                        r"compound|multicam|nested|timeline|fusion\s*composition|复合|多机位|嵌套|时间线",
                        native["media_type"], re.I))
                if kind != "subtitle":
                    # Fusion titles/generators have a timeline interval but no
                    # media source frames. Their UID and native interval still
                    # provide an exact target for reversible clip disabling.
                    source_start, source_end = item.GetSourceStartFrame(), item.GetSourceEndFrame()
                    native["source_start"] = _frame(source_start) if source_start is not None else None
                    native["source_end"] = _frame(source_end) if source_end is not None else None
                track["items"].append(native)
            row["tracks"].append(track)
    row["fingerprint"] = fingerprint(row)
    return row


def fingerprint(row, include_enabled=True):
    value = {key: val for key, val in row.items() if key != "fingerprint"}
    value = json.loads(json.dumps(value))
    if not include_enabled:
        for track in value.get("tracks", []):
            track.pop("enabled", None)
            for item in track.get("items", []):
                item.pop("enabled", None)
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def inspect_project(resolve, project_name):
    project = current_project(resolve, project_name)
    with _project_guard(_uid(project)):
        return _inspect_project_unlocked(resolve, project_name, _uid(project))


def _inspect_project_unlocked(resolve, project_name, expected_uid=None):
    project = current_project(resolve, project_name, expected_uid)
    require(not project.IsRenderingInProgress(), "Cannot inspect timeline track states during an active render")
    timelines, issues, independent = [], [], []
    current = project.GetCurrentTimeline()
    try:
        for index in range(1, project.GetTimelineCount() + 1):
            timeline = project.GetTimelineByIndex(index)
            try:
                # Resolve 21 reports every track disabled on inactive timelines.
                # Selection is transient; no edit or project save is performed.
                _select_timeline(project, timeline)
                timelines.append(inspect_timeline(timeline))
                if _uses_custom_settings(timeline):
                    independent.append(_uid(timeline))
            except Exception as exc:
                issues.append({"timeline": timeline.GetName(), "reason": str(exc)})
    finally:
        if current:
            _select_timeline(project, current)
    return {"schema_version": SCHEMA_VERSION, "inspected_at": now(),
            "project": {"name": project.GetName(), "uid": _uid(project), "fps": _project_fps(project)},
            "current_timeline_uid": _uid(current) if current else None,
            "timelines": timelines, "inspection_issues": issues, "independent_timelines": independent}


def folder_variant(name):
    name = re.sub(r"[\s_\-]+", "", str(name)).casefold()
    name = re.sub(r"^\d+[.、．]", "", name)
    if name.endswith("版") and name not in FOLDER_VARIANTS:
        name = name[:-1]
    return FOLDER_VARIANTS.get(name)


def episode_number(name):
    name = str(name).strip()
    for pattern in (r"^(\d+)$", r"^第\s*(\d+)\s*集", r"^EP[\s._-]*(\d+)(?=$|\D)"):
        match = re.search(pattern, name, re.I)
        if match and int(match.group(1)) > 0:
            return int(match.group(1))
    return None


def semantic_role(kind, name, index=None):
    name = str(name).strip().casefold()
    if kind == "subtitle":
        return "subtitle"
    if kind == "audio":
        music = bool(re.search(r"音乐|配乐|\bbgm\b|\bmusic\b", name))
        sfx = bool(re.search(r"音效|\bsfx\b|sound\s*(?:effects?|fx)", name))
        tail = bool(re.search(r"尾帧|尾屏|片尾|\btail\b", name))
        original = bool(re.search(r"同期|原声|对白|人声|对话|旁白|环境声|\bdialog(?:ue)?\b|\boriginal\b|\bvoice\b|\bnarration\b|\bambience\b", name))
        if music and (sfx or tail or original):
            return "unknown"
        if music:
            return "music"
        if sfx:
            return "sfx"
        if tail:
            return "tail"
        if original:
            return "original"
    if kind == "video":
        title = bool(re.search(r"人名条|人物条|角色条|姓名条|人物介绍|地名条|地点条|场景条|地点介绍|字幕|person.?title|character.?title|name.?bar|location.?title|location.?bar|\bsubtitles?\b|\bcaptions?\b", name))
        picture = bool(re.search(r"剧情|主画面|主视频|\bpicture\b|\bstory\b|main.?video", name))
        tail = bool(re.search(r"尾帧|尾屏|片尾|\btail\b", name))
        if title and (picture or tail):
            return "unknown"
        if re.search(r"人名条|人物条|角色条|姓名条|人物介绍|person.?title|character.?title|name.?bar", name):
            return "person_title"
        if re.search(r"地名条|地点条|场景条|地点介绍|location.?title|location.?bar", name):
            return "location_title"
        if re.search(r"字幕|\bsubtitles?\b|\bcaptions?\b", name):
            return "subtitle"
        if re.search(r"尾帧|尾屏|片尾|\btail\b", name):
            return "tail"
        if re.search(r"剧情|主画面|主视频|\bpicture\b|\bstory\b|main.?video", name):
            return "picture"
        if index == 1 and re.fullmatch(r"(?:video|视频)\s*1", name):
            return "picture"
    return "unknown"


def _override_for(overrides, timeline):
    maps = overrides.get("timelines", {})
    return maps.get(timeline["uid"], maps.get(timeline["name"], {}))


def _role_maps(timeline, override):
    track_roles, item_roles = {}, {}
    for track in timeline["tracks"]:
        key = f"{track['kind']}:{track['index']}"
        role = override.get("tracks", {}).get(key, semantic_role(track["kind"], track["name"], track["index"]))
        require(role in ROLES, "Unknown reviewed track role: " + str(role))
        track_roles[key] = role
        for item in track["items"]:
            # Source filenames describe processing/history, not editorial roles:
            # e.g. a story clip named "擦除字幕.mp4" must never be hidden.
            # Real media inherit their reviewed/semantic track role unless an
            # explicit item mapping distinguishes a mixed track's contents.
            inferred = "unknown" if item.get("path") else semantic_role(track["kind"], item["name"])
            item_role = override.get("items", {}).get(item["uid"], inferred)
            require(item_role in ROLES, "Unknown reviewed item role: " + str(item_role))
            item_roles[item["uid"]] = item_role
    known_tracks = set(track_roles)
    known_items = set(item_roles)
    require(set(override.get("tracks", {})) <= known_tracks, "Reviewed track override refers to a missing track")
    require(set(override.get("items", {})) <= known_items, "Reviewed item override refers to a missing clip")
    require(set(override.get("content_review", {})) <= known_items, "Content review refers to a missing clip")
    return track_roles, item_roles


def variant_changes(timeline, variant, override):
    """Return precise disable targets; unknown active mixed tracks need review."""
    track_roles, item_roles = _role_maps(timeline, override)
    no_subtitles = variant in ("no_subtitles", "no_music_no_subtitles")
    no_music = variant in ("no_music", "no_music_no_subtitles")
    disable_tracks, disable_items, issues = [], [], []
    for track in timeline["tracks"]:
        kind, index = track["kind"], track["index"]
        key = f"{kind}:{index}"
        role = track_roles[key]
        active = track["enabled"] and any(item["enabled"] for item in track["items"])
        relevant = (no_subtitles and kind in ("video", "subtitle")) or (no_music and kind == "audio")
        if not relevant:
            continue
        target_roles = TITLE_ROLES if kind != "audio" else {"music"}
        explicit_unknown = {item["uid"] for item in track["items"]
                            if item["enabled"] and override.get("items", {}).get(item["uid"]) == "unknown"}
        if kind == "subtitle" or (role in target_roles and not any(
                item_roles[item["uid"]] not in target_roles | {"unknown"} for item in track["items"])
                and not explicit_unknown):
            disable_tracks.append({"kind": kind, "index": index})
            continue
        unknown = []
        for item in track["items"]:
            item_role = item_roles[item["uid"]]
            # A specific clip role overrides a broad track role on mixed tracks.
            effective = item_role if item_role != "unknown" or item["uid"] in explicit_unknown else role
            if effective in target_roles:
                disable_items.append(item["uid"])
            elif effective == "unknown" and active and item["enabled"]:
                unknown.append({"uid": item["uid"], "name": item["name"]})
        if unknown:
            issues.append({"code": "unresolved_track_roles", "track": key, "name": track["name"], "items": unknown})
    return {"disable_tracks": disable_tracks, "disable_items": disable_items, "issues": issues}


def content_assessment(timeline, variant, override, changes):
    """Honest content scope: native switches cannot inspect burned-in pixels or mixed audio."""
    dimensions = {}
    if variant in ("no_subtitles", "no_music_no_subtitles"):
        dimensions["video"] = "subtitles"
    if variant in ("no_music", "no_music_no_subtitles"):
        dimensions["audio"] = "music"
    disabled_tracks = {(row["kind"], row["index"]) for row in changes["disable_tracks"]}
    disabled_items = set(changes["disable_items"])
    rows, issues = [], []
    for track in timeline["tracks"]:
        dimension = dimensions.get(track["kind"])
        if not dimension or not track["enabled"] or (track["kind"], track["index"]) in disabled_tracks:
            continue
        for item in track["items"]:
            if not item["enabled"] or item["uid"] in disabled_items:
                continue
            review = override.get("content_review", {}).get(item["uid"], {})
            require(isinstance(review, dict), "Content review must map clip IDs to objects")
            status = review.get(dimension, "unknown")
            require(status in ("absent", "present", "unknown"), "Content status must be absent, present, or unknown")
            evidence = review.get("evidence", "")
            require(status == "unknown" or (isinstance(evidence, str) and evidence.strip()),
                    "Known embedded content status needs reviewed evidence")
            rows.append({"clip_uid": item["uid"], "kind": dimension, "status": status,
                         "at": max(0, item["start"] - timeline["start"]),
                         "native_container": item.get("embedded_container", False), "evidence": evidence})
            if item.get("embedded_container") and status == "unknown":
                issues.append({"code": "nested_content_unreviewed", "clip_uid": item["uid"],
                               "kind": dimension, "media_type": item.get("media_type", "")})
    return {"scope": "top_level_switches_only" if dimensions else "current_timeline",
            "clean_content_verified": bool(dimensions) and all(row["status"] == "absent" for row in rows),
            "known_residual": any(row["status"] == "present" for row in rows),
            "unknown_content": any(row["status"] == "unknown" for row in rows), "items": rows}, issues


def _mark_target_conflicts(jobs):
    targets = {}
    for job in jobs:
        targets.setdefault(os.path.normcase(str(Path(job["target"]).resolve())), []).append(job)
    issues = []
    for target, candidates in targets.items():
        if len(candidates) < 2:
            continue
        issue = {"code": "output_target_conflict", "target": target,
                 "variants": [job["variant"] for job in candidates]}
        issues.append(issue)
        for job in candidates:
            job["changes"]["issues"].append(issue)
            job["status"] = "needs_review"
    return issues


def select_subtitle_track(timeline, override):
    tracks = [track for track in timeline["tracks"] if track["kind"] == "subtitle" and track["items"]]
    chosen = override.get("subtitle_track")
    if chosen is not None:
        require(type(chosen) is int and chosen > 0, "subtitle_track must be a positive native track index")
        return require(next((track for track in tracks if track["index"] == chosen), None), "Selected subtitle track is empty or missing")
    if len(tracks) == 1:
        return tracks[0]
    enabled = [track for track in tracks if track["enabled"]]
    if len(enabled) == 1:
        return enabled[0]
    raise RuntimeError("No nonempty subtitle track" if not tracks else "Multiple subtitle tracks; select the delivery subtitle_track once")


def create_plan(inventory, materials_root=None, final_output=None, episodes=None, overrides=None, variants=None):
    require(inventory.get("schema_version") == SCHEMA_VERSION, "Unsupported inventory schema")
    require(materials_root or final_output, "Specify a material root or a final-video output directory")
    overrides = overrides or {}
    require(not overrides or overrides.get("reviewed") is True, "Role/episode overrides must be explicitly reviewed")
    known_timelines = {key for row in inventory["timelines"] for key in (row["uid"], row["name"])}
    require(set(overrides.get("timelines", {})) <= known_timelines, "Reviewed override refers to a missing timeline")
    selected_variants = set(variants) if variants is not None else None
    require(selected_variants is None or (selected_variants and selected_variants <= VARIANTS), "Unknown requested material variant")
    destinations, ignored = [], []
    if materials_root:
        root = Path(materials_root).resolve()
        require(root.is_dir(), "Material folder does not exist: " + str(root))
        for folder in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
            if not folder.is_dir():
                continue
            variant = folder_variant(folder.name)
            if variant:
                if selected_variants is None or variant in selected_variants:
                    destinations.append({"variant": variant, "directory": str(folder)})
            elif not folder.name.startswith(".drama-auto-edit-"):
                ignored.append({"folder": str(folder), "reason": "unrecognized_material_folder"})
    if final_output:
        destination = {"variant": "final", "directory": str(Path(final_output).resolve())}
        if destination not in destinations:
            destinations.append(destination)
    require(destinations, "No recognized material subfolders; no folders or exports were invented")
    requested = set(episodes) if episodes is not None else None
    require(requested is None or all(type(number) is int and number > 0 for number in requested), "Episode numbers must be positive integers")
    grouped, skipped, issues = {}, [], list(inventory.get("inspection_issues", []))
    for timeline in inventory["timelines"]:
        override = _override_for(overrides, timeline)
        if override.get("include") is False:
            skipped.append({"timeline": timeline["name"], "reason": "reviewed_exclusion"})
            continue
        number = override.get("episode", episode_number(timeline["name"]))
        if number is None:
            skipped.append({"timeline": timeline["name"], "reason": "episode_number_unresolved"})
            issues.append({"code": "episode_number_unresolved", "timeline": timeline["name"], "timeline_uid": timeline["uid"]})
            continue
        require(type(number) is int and number > 0, "Reviewed episode number must be positive")
        if requested is None or number in requested:
            grouped.setdefault(number, []).append((timeline, override))
    if requested is not None:
        for missing in sorted(requested - set(grouped)):
            issues.append({"episode": missing, "code": "episode_not_found"})
    jobs = []
    for number, candidates in sorted(grouped.items()):
        if len(candidates) != 1:
            issues.append({"episode": number, "code": "duplicate_episode_timelines", "timelines": [t[0]["name"] for t in candidates]})
            continue
        timeline, override = candidates[0]
        for destination in destinations:
            variant = destination["variant"]
            changes = variant_changes(timeline, variant, override)
            if variant != "source_srt":
                changes["issues"].extend(_video_fps_issues(inventory["project"].get("fps"), timeline.get("fps"),
                                                          timeline["uid"] in inventory.get("independent_timelines", ())))
            track_index = None
            if variant == "source_srt":
                try:
                    track = select_subtitle_track(timeline, override)
                    track_index = track["index"]
                    srt_text(timeline, track_index)  # Fail empty/bad native boundaries at planning time.
                except Exception as exc:
                    changes["issues"].append({"code": "subtitle_selection_or_content", "reason": str(exc)})
            elif variant in ("final", "no_music"):
                native_subtitles = [row for row in timeline["tracks"] if row["kind"] == "subtitle" and row["items"]]
                active_subtitles = [row for row in timeline["tracks"] if row["kind"] == "subtitle"
                                    and row["enabled"] and any(item["enabled"] for item in row["items"])]
                if native_subtitles or override.get("subtitle_track") is not None:
                    try:
                        track = (active_subtitles[0] if len(active_subtitles) == 1 and override.get("subtitle_track") is None
                                 else select_subtitle_track(timeline, override))
                        require(track["enabled"], "Chosen video subtitle track is disabled; baseline tracks are never enabled automatically")
                        track_index = track["index"]
                        require(all(item["enabled"] for item in track["items"]), "Chosen video subtitle track contains disabled cues; review intentional exclusions before delivery")
                        changes["disable_tracks"].extend({"kind": "subtitle", "index": row["index"]}
                            for row in timeline["tracks"] if row["kind"] == "subtitle" and row["index"] != track_index)
                    except Exception as exc:
                        changes["issues"].append({"code": "subtitle_selection_or_content", "reason": str(exc)})
            assessment, content_issues = content_assessment(timeline, variant, override, changes)
            suffix = ".srt" if variant == "source_srt" else ".mp4"
            target = Path(destination["directory"]) / (str(number) + suffix)
            jobs.append({"id": uuid.uuid4().hex, "episode": number, "variant": variant,
                         "directory": destination["directory"], "target": str(target),
                         "timeline_uid": timeline["uid"], "timeline_name": timeline["name"],
                          "baseline": timeline, "changes": changes, "subtitle_track": track_index,
                          "content_assessment": assessment,
                         "quality_warnings": content_issues,
                         "status": "needs_review" if changes["issues"] else "ready"})
    issues.extend(_mark_target_conflicts(jobs))
    return {"schema_version": SCHEMA_VERSION, "kind": "material_export_plan", "created_at": now(),
            "project": inventory["project"], "output_defaults": {"format": "mp4", "codec": "H264", "dimensions_and_fps": "timeline", "video_fps": 25},
            "existing_file_policy": "skip_and_report", "jobs": jobs, "issues": issues,
            "destinations": destinations, "recognized_directory_count": len(destinations),
            "ignored_folders": ignored, "skipped_timelines": skipped,
            "status": "needs_review" if issues or any(job["status"] == "needs_review" for job in jobs) else "ready"}


def _srt_time(milliseconds):
    hours, rest = divmod(milliseconds, 3600000)
    minutes, rest = divmod(rest, 60000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


def validate_srt(text, expected_cues=None):
    """Parse serialized SRT independently of its writer and validate block boundaries."""
    require(isinstance(text, str) and text.endswith("\n") and "\r" not in text and "\x00" not in text,
            "Invalid SRT encoding or line endings")
    timecode = r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})"
    cues = []
    for number, block in enumerate(text[:-1].split("\n\n"), 1):
        lines = block.split("\n")
        require(len(lines) >= 3 and lines[0] == str(number), "Invalid SRT cue structure or numbering")
        match = re.fullmatch(timecode + r" --> " + timecode, lines[1])
        require(match, "Invalid SRT timestamp")
        values = [int(value) for value in match.groups()]
        def milliseconds(parts):
            hours, minutes, seconds, millis = parts
            return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis
        start, end = milliseconds(values[:4]), milliseconds(values[4:])
        require(start < end, "Invalid SRT cue duration")
        require(all(line.strip() for line in lines[2:]), "SRT subtitle contains a leading, trailing, or blank text line")
        cues.append((start, end, "\n".join(lines[2:])))
    require(cues, "SRT has no cues")
    if expected_cues is not None:
        require(cues == expected_cues, "SRT structure differs from current native subtitle cues")
    return cues


def srt_text(timeline, subtitle_track):
    track = require(next((track for track in timeline["tracks"] if track["kind"] == "subtitle" and track["index"] == subtitle_track), None), "Subtitle track disappeared")
    cues, expected_cues = [], []
    for item in sorted(track["items"], key=lambda item: (item["start"], item["end"], item["uid"])):
        if not item["enabled"]:
            continue
        text = _text(item["name"])
        require(text.strip(), "Native subtitle has empty text")
        require("\x00" not in text and not re.search(r"\n[ \t]*\n", text), "Native subtitle contains a blank cue separator or NUL; review before SRT export")
        start, end = item["start"] - timeline["start"], item["end"] - timeline["start"]
        require(0 <= start < end <= timeline["end"] - timeline["start"], "Native subtitle boundary is outside the episode")
        fps = timeline["fps"]
        # Resolve displays the conventional NTSC decimal, while time is rational.
        fps = {23.976: 24000 / 1001, 29.97: 30000 / 1001, 59.94: 60000 / 1001,
               119.88: 120000 / 1001}.get(fps, fps)
        first, last = (int(math.floor(value * 1000 / fps + 0.5)) for value in (start, end))
        require(last > first, "Subtitle is shorter than SRT millisecond precision")
        # Keep actual Unicode/text/line breaks; no script substitution or resegmentation.
        cues.append(f"{len(cues)+1}\n{_srt_time(first)} --> {_srt_time(last)}\n{text}")
        expected_cues.append((first, last, text))
    require(cues, "Selected subtitle track has no enabled subtitle cues")
    result = "\n\n".join(cues) + "\n"
    require(result.encode("utf-8").decode("utf-8") == result, "SRT UTF-8 validation failed")
    validate_srt(result, expected_cues)
    return result


def _find_timeline(project, uid):
    matches = [project.GetTimelineByIndex(index) for index in range(1, project.GetTimelineCount() + 1)
               if _uid(project.GetTimelineByIndex(index)) == uid]
    return require(matches[0] if len(matches) == 1 else None, "Timeline identity missing or duplicated")


def _native_items(timeline):
    result = {}
    for kind in ("video", "audio", "subtitle"):
        for index in range(1, timeline.GetTrackCount(kind) + 1):
            for item in timeline.GetItemListInTrack(kind, index) or []:
                identity = _uid(item)
                require(identity not in result, "Duplicate clip identity in native timeline")
                result[identity] = item
    return result


def _readback(read, expected, message, timeout=2.0):
    """Wait for an accepted native change to settle; never repeat the setter."""
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if value == expected:
            return value
        if time.monotonic() >= deadline:
            raise RuntimeError(message + "; observed=" + repr(value))
        time.sleep(min(0.05, max(0.001, deadline - time.monotonic())))


def _select_timeline(project, timeline):
    require(project.SetCurrentTimeline(timeline), "Cannot select episode timeline")
    expected = _uid(timeline)
    _readback(lambda: _uid(project.GetCurrentTimeline()) if project.GetCurrentTimeline() else None,
              expected, "Current timeline selection readback failed")


def _apply_changes(timeline, changes):
    items = _native_items(timeline)
    compatibility = []
    for track in changes["disable_tracks"]:
        kind, index = track["kind"], track["index"]
        if timeline.GetIsTrackEnabled(kind, index) is False:
            continue  # Preserve a user's already-disabled track without another setter.
        accepted = timeline.SetTrackEnable(kind, index, False)
        try:
            if accepted:
                _readback(lambda: timeline.GetIsTrackEnabled(kind, index), False, "Track disable readback failed")
            else:
                require(timeline.GetIsTrackEnabled(kind, index) is False, "Track disable setter refused")
        except RuntimeError:
            # Some Resolve 21 builds return True from SetTrackEnable(False)
            # while leaving the track enabled. Only an already-reviewed target
            # track may fall back to disabling each of its native clips.
            disabled = []
            for item in timeline.GetItemListInTrack(kind, index) or []:
                if item.GetClipEnabled() is not False:
                    require(item.SetClipEnabled(False), "Target-track clip fallback setter refused")
                _readback(item.GetClipEnabled, False, "Target-track clip fallback readback failed")
                disabled.append(_uid(item))
            compatibility.append({"code": "track_disable_via_native_clips", "kind": kind, "index": index,
                                  "clip_uids": disabled, "reason": "native_track_disable_not_applied"})
    for identity in changes["disable_items"]:
        item = require(items.get(identity), "Target title/music clip disappeared")
        if item.GetClipEnabled() is not False:
            require(item.SetClipEnabled(False), "Could not disable target clip")
        _readback(item.GetClipEnabled, False, "Clip disable readback failed")
    return compatibility


def _restore_timeline(timeline, baseline):
    actual = inspect_timeline(timeline)
    # Older recovery journals did not collect these diagnostic metadata fields.
    # Compare every original structural field; do not make old recovery fail only
    # because this version learned an additional native media property.
    old_items = {item["uid"]: item for track in baseline["tracks"] for item in track["items"]}
    for track in actual["tracks"]:
        for item in track["items"]:
            for field in ("media_type", "embedded_container"):
                if field not in old_items.get(item["uid"], {}):
                    item.pop(field, None)
    require(fingerprint(actual, False) == fingerprint(baseline, False), "Timeline structure changed; automatic restoration needs review")
    items = _native_items(timeline)
    errors = []
    for track in baseline["tracks"]:
        for item in track["items"]:
            try:
                native = items[item["uid"]]
                if native.GetClipEnabled() != item["enabled"]:
                    require(native.SetClipEnabled(item["enabled"]), "Clip restore setter refused")
                _readback(native.GetClipEnabled, item["enabled"], "Clip restore readback failed")
            except Exception as exc:
                errors.append(str(exc))
        try:
            if timeline.GetIsTrackEnabled(track["kind"], track["index"]) != track["enabled"]:
                require(timeline.SetTrackEnable(track["kind"], track["index"], track["enabled"]), "Track restore setter refused")
            _readback(lambda: timeline.GetIsTrackEnabled(track["kind"], track["index"]), track["enabled"], "Track restore readback failed")
        except Exception as exc:
            errors.append(str(exc))
    require(not errors, "; ".join(errors))


def _stop_owned_render(project, job_id, grace=5, *, provenance=None):
    if not project.IsRenderingInProgress():
        return
    require(job_id, "An unknown render is active; no render was stopped and no temporary states restored")
    if provenance is not None:
        require(provenance.get('source') == 'AddRenderJob' and provenance.get('job_uid') == job_id
                and provenance.get('project_uid') == _uid(project),
                '本次渲染身份无法核实，未停止渲染；请在交付页核对后检查并恢复上次导出。')
        require(job_id in _render_queue_ids(project), '本次渲染不在队列中，未停止其他渲染。')
        row = _render_queue_snapshot(project)[job_id]
        require(provenance.get('job_signature') and _render_job_signature(row) == provenance['job_signature'],
                '本次渲染配置已变化或没有可靠签名，未停止渲染；请在交付页核对后恢复。')
    status = project.GetRenderJobStatus(job_id) or {}
    require(status.get("JobStatus") == "Rendering", "Another or unidentifiable render is active; batch stopped without altering its state")
    require(not any((project.GetRenderJobStatus(other) or {}).get('JobStatus') == 'Rendering'
                    for other in _render_queue_ids(project) if other != job_id),
            '发现其他正在渲染的队列任务，未执行停止；请在交付页核对后恢复。')
    project.StopRendering()
    deadline = time.monotonic() + grace
    while project.IsRenderingInProgress() and time.monotonic() < deadline:
        time.sleep(0.1)
    require(not project.IsRenderingInProgress(), "Owned render did not stop; recovery journal retained and states not restored")


def _catalog_id(value, catalog):
    """Resolve getters may use a menu label where the setter takes its ID."""
    if value and isinstance(catalog, dict):
        if value in catalog.values():
            return value
        matches = {code for label, code in catalog.items()
                   if isinstance(label, str) and isinstance(code, str)
                   and value.casefold() in (label.casefold(), code.casefold())}
        if len(matches) == 1:
            return matches.pop()
    return value


def _render_pair(state):
    require(isinstance(state, dict) and all(isinstance(state.get(key), str) for key in ('format', 'codec')),
            '达芬奇未返回可核对的渲染格式和编码：' + repr(state))
    return state['format'], state['codec']


def _restore_render_configuration(project, journal, *, before_write=None):
    # Preset switches are separate writes. The score renderer owns only the
    # page and project it entered, even halfway through this restore.
    def guarded(setter, *args):
        if before_write is not None:
            before_write()
        return setter(*args)

    expected = _render_pair(journal['render_format'])
    mode = journal['render_mode']
    require(type(mode) is int and mode in (0, 1), '恢复日志中的渲染模式无法识别：' + repr(mode))
    preset = journal['render_preset']
    require(guarded(project.LoadRenderPreset, preset), '达芬奇无法载入本次导出前保存的交付预设')
    # Resolve can report success while ignoring a reload of the selected
    # preset, including when its settings have been edited since selection.
    # Transition via the same built-in preset used by the exporter, then
    # reload the saved preset. This reapplies settings beyond format/codec.
    switched = preset != 'H.264 Master' and guarded(project.LoadRenderPreset, 'H.264 Master')
    if not switched:
        alternatives = project.GetRenderPresetList() or []
        switched = any(guarded(project.LoadRenderPreset, name) for name in alternatives
                       if isinstance(name, str) and name not in (preset, 'H.264 Master'))
    require(switched, '无法切换交付预设以重新应用原设置，已保留恢复预设和日志')
    require(guarded(project.LoadRenderPreset, preset), '达芬奇无法重新应用导出前保存的交付预设')
    # In Individual Clips mode the list of valid codecs can differ. Changing
    # mode can also reset the codec, so restore and verify mode first.
    # This getter can open Deliver. Verify ownership before it as well.
    if before_write is not None:
        before_write()
    if project.GetCurrentRenderMode() != mode:
        guarded(project.SetCurrentRenderMode, mode)
        _readback(lambda: guarded(project.GetCurrentRenderMode), mode, '达芬奇未恢复原渲染模式')
    def read_pair():
        return _render_pair(project.GetCurrentRenderFormatAndCodec())
    observed = read_pair()
    if observed != expected:
        formats = project.GetRenderFormats() or {}
        format_id = _catalog_id(expected[0], formats)
        codecs = project.GetRenderCodecs(format_id) or {}
        target = (format_id, _catalog_id(expected[1], codecs))

        def current():
            fmt, codec = read_pair()
            return _catalog_id(fmt, formats), _catalog_id(codec, codecs)

        if current() != target:
            # Empty IDs are returned for an uninitialized/default codec. An
            # explicit setter cannot restore that value. Allow preset loading
            # to settle and require native readback on both paths.
            if all(target):
                guarded(project.SetCurrentRenderFormatAndCodec, *target)
            _readback(current, target, '达芬奇未能恢复导出前的格式和编码，已保留恢复预设和日志。原值='
                      + repr(expected))
    _readback(project.GetCurrentRenderMode, mode, '达芬奇原渲染模式读回不符')


def _restore_environment(project, journal, journal_path=None):
    errors = []
    if journal.get("baseline"):
        try:
            timeline = _find_timeline(project, journal["baseline"]["uid"])
            _select_timeline(project, timeline)
            _restore_timeline(timeline, journal["baseline"])
        except Exception as exc:
            errors.append(str(exc))
    preset = journal.get("render_preset")
    if preset and not errors:
        try:
            _restore_render_configuration(project, journal)
            journal["render_preset"] = None
            journal["render_restoration"] = "saved_preset_reloaded_and_format_mode_verified"
            journal['render_preset_cleanup'] = {'status':'pending', 'name':preset}
            # Checkpoint restoration before removing its last recovery source.
            # A crash after deletion must not leave a journal that requires the
            # now-absent preset. Failed persistence keeps that preset available.
            if journal_path is not None:
                try:
                    write_json(journal_path, journal)
                except BaseException:
                    journal['render_preset'] = preset
                    raise
                try:
                    require(project.DeleteRenderPreset(preset), 'Temporary recovery render preset could not be removed')
                    journal['render_preset_cleanup'] = {'status':'removed', 'name':preset}
                except Exception as error:
                    journal['render_preset_cleanup'] = {'status':'warning', 'name':preset, 'reason':str(error)}
        except Exception as exc:
            errors.append(str(exc))
    # The preset was saved on the exported timeline. Return to the user's
    # original timeline only after that timeline's settings have been restored.
    if journal.get("previous_timeline_uid"):
        try:
            _select_timeline(project, _find_timeline(project, journal["previous_timeline_uid"]))
        except Exception as exc:
            errors.append(str(exc))
    require(not errors, "; ".join(errors))


def _restore_navigation(resolve, project, journal):
    """Restore durable navigation after an interrupted worker, including page."""
    current_project(resolve, journal['project']['name'], journal['project']['uid'], allow_renamed=True)
    previous_uid, timecode = journal.get('previous_timeline_uid'), journal.get('previous_timecode')
    if previous_uid and timecode:
        timeline = _find_timeline(project, previous_uid)
        _select_timeline(project, timeline)
        if timeline.GetCurrentTimecode() != timecode:
            require(timeline.SetCurrentTimecode(timecode), '原时间线的播放位置无法恢复，请保留恢复日志')
        require(timeline.GetCurrentTimecode() == timecode, '原时间线播放位置读回不符')
    page = journal.get('previous_page')
    if page:
        if resolve.GetCurrentPage() != page:
            resolve.OpenPage(page)
        _readback(resolve.GetCurrentPage, page, '达芬奇无法返回原页面，请保留恢复日志')


def _open_deliver(resolve, journal):
    if journal.get('previous_page') and resolve.GetCurrentPage() != 'deliver':
        resolve.OpenPage('deliver')
        _readback(resolve.GetCurrentPage, 'deliver', '达芬奇无法打开交付页核对渲染设置')


def _restore_export(resolve, project, journal, journal_path):
    errors = []
    try:
        if journal.get('render_preset'):
            _open_deliver(resolve, journal)
        _restore_environment(project, journal, journal_path)
    except Exception as exc:
        errors.append(str(exc))
    try:
        _restore_navigation(resolve, project, journal)
    except Exception as exc:
        errors.append(str(exc))
    require(not errors, '；'.join(errors))


def recover(resolve, journal_path):
    journal = read_json(journal_path)
    require(journal.get("kind") == "material_export_recovery", "Not a material export recovery journal")
    project = current_project(resolve, journal["project"]["name"], journal["project"]["uid"], allow_renamed=True)
    with _project_guard(_uid(project), recovery_journal=journal_path):
        return _recover_unlocked(resolve, journal_path)


def _recover_unlocked(resolve, journal_path):
    journal = read_json(journal_path)
    project = current_project(resolve, journal["project"]["name"], journal["project"]["uid"], allow_renamed=True)
    if not recovery_pending(journal):
        return {"status": "already_restored", "journal": str(journal_path)}
    try:
        if journal.get('status') != 'restored':
            _stop_owned_render(project, journal.get("render_job"), provenance=journal.get('render_job_provenance', {}))
            _restore_export(resolve, project, journal, journal_path)
            journal.update(status="restored", restored_at=now())
            write_json(journal_path, journal)
        if journal.get('render_job') or journal.get('queue_add_uncertain'):
            _cleanup_render_queue(resolve, project, journal, journal_path)
    except Exception as exc:
        journal.update(status="recovery_required", recovery_error=str(exc))
        write_json(journal_path, journal)
        raise
    return {"status": "restored", "journal": str(journal_path),
            "pending": recovery_pending(journal), "render_queue_cleanup": journal.get('render_queue_cleanup')}


def _publish_without_overwrite(source, destination):
    """Publish a complete staged file atomically; an existing target always wins."""
    source, destination = Path(source), Path(destination)
    require(source.is_file() and source.stat().st_size > 0, "Staged output is missing or empty")
    try:
        os.link(source, destination)
    except FileExistsError:
        return False
    except OSError:
        if os.name != "nt":
            raise
        try:
            # Windows rename is non-replacing, including SMB destinations.
            os.rename(source, destination)
        except FileExistsError:
            return False
        return True
    source.unlink()
    return True


def _blocking_job_issues(job):
    # Older plans stored this content-quality finding alongside switch ambiguity.
    return [row for row in job['changes'].get('issues', [])
            if row.get('code') != 'nested_content_unreviewed']


def _job_ready(job):
    if _blocking_job_issues(job):
        return False
    return job.get('status') == 'ready' or (job.get('status') == 'needs_review'
        and bool(job['changes'].get('issues')))


def _content_warnings(job):
    warnings = list(job.get('quality_warnings', []))
    warnings.extend(row for row in job['changes'].get('issues', [])
                    if row.get('code') == 'nested_content_unreviewed')
    for row in job.get('content_assessment', {}).get('items', []):
        if row.get('status') == 'present' or (row.get('native_container') and row.get('status') == 'unknown'):
            warnings.append(dict(row, code=('embedded_content_residual' if row['status'] == 'present'
                                           else 'nested_content_unreviewed')))
    unique = {}
    for row in warnings:
        key = (row.get('code'), row.get('clip_uid'), row.get('kind'))
        unique.setdefault(key, {}).update(row)
    return [dict(row, severity='pending', quality_finding=True) for row in unique.values()]


def _write_content_qa_marker(timeline, project_manager, receipt, checkpoint, *, timeline_uid, episode, variant):
    """Keep unknown/residual content facts; persist native marker intent before mutation."""
    from safe_markers import token_for, write_marker, read_markers, marker_payload
    code = 'final_material_content_pending'
    token = token_for('delivery-content', f'{timeline_uid}:{episode}:{variant}:{code}')
    ledger = read_json(checkpoint) if Path(checkpoint).is_file() else {'schema_version': 1, 'records': {}}
    previous = ledger['records'].get(token, {}).get('marker')
    note = (f'UID={timeline_uid}; episode={episode}; code={code}; variant={variant}\n'
            '嵌套内容未核或已知字幕/音乐残留，请人工复核；不声称内容干净。\n'
            + '\n'.join(f"{row.get('code')}: {row.get('clip_uid')} ({row.get('kind')})"
                        for row in receipt['quality_warnings']))
    row = {'timeline_uid': str(timeline_uid), 'episode': episode, 'variant': variant, 'code': code,
           'content_validation': receipt, 'marker': {'status': 'pending', 'token': token}}
    ledger['records'][token] = row
    write_json(checkpoint, ledger)
    try:
        at = min((entry.get('at', 0) for entry in receipt['quality_warnings']), default=0)
        marker = write_marker(timeline, at, 'Orange', f'EP{episode} 物料内容待核', note, 1, token, previous)
        row['marker'] = marker
        if marker['status'] == 'verified':
            marker['saved'] = bool(project_manager.SaveProject())
            if not marker['saved']:
                marker.update(status='pending', reason='project_save_failed_after_marker')
            elif marker_payload(read_markers(timeline).get(marker['at'], {})) != marker['payload']:
                marker.update(status='pending', reason='saved_marker_readback_failed')
            else:
                marker['saved_readback'] = True
    except Exception as error:
        row['marker'].update(status='pending', reason=str(error))
    write_json(checkpoint, ledger)
    return dict(row['marker'], checkpoint=str(checkpoint))


def _audio_qa_marker(resolve, project, timeline, validation, checkpoint, job, marker_writer=write_audio_qa_marker):
    """Select the actual UID-bound timeline, then restore selection even if QA is pending."""
    previous = project.GetCurrentTimeline()
    try:
        _select_timeline(project, timeline)
        content_before = inspect_timeline(timeline)['fingerprint']
        try:
            marker = marker_writer(timeline, resolve.GetProjectManager(), validation, checkpoint,
                timeline_uid=job['timeline_uid'], episode=job['episode'], variant=job['variant'])
        except Exception as error:
            # The report itself also retains this intent if the sidecar is not
            # writable. Marker bookkeeping failure does not hide a usable file.
            marker = {'status': 'pending', 'reason': str(error), 'checkpoint': str(checkpoint),
                    'timeline_uid': job['timeline_uid'], 'episode': job['episode'], 'variant': job['variant']}
        require(inspect_timeline(timeline)['fingerprint'] == content_before,
                'Timeline content/track state changed during QA marker persistence; recovery required')
        return marker
    finally:
        if previous:
            _select_timeline(project, previous)


def _retry_audio_qa_markers(resolve, project, checkpoint, *, receipt_key='audio_validation', marker_writer=write_audio_qa_marker):
    if not Path(checkpoint).is_file():
        return []
    results = []
    try:
        records = read_json(checkpoint).get('records', {})
    except Exception as error:
        return [{'marker': {'status': 'pending', 'reason': 'Unreadable delivery QA ledger: ' + str(error),
                            'checkpoint': str(checkpoint)}}]
    for row in records.values():
        if row.get('marker', {}).get('status') == 'verified':
            continue
        try:
            timeline = _find_timeline(project, row['timeline_uid'])
            # Old QA receipts must not write markers/save an incompatible
            # project before the current video job reaches its frame-rate gate.
            _require_video_fps(project, timeline)
            marker = _audio_qa_marker(resolve, project, timeline, row[receipt_key], checkpoint,
                {'timeline_uid': row['timeline_uid'], 'episode': row['episode'], 'variant': row['variant']}, marker_writer)
        except Exception as error:
            marker = {'status': 'pending', 'reason': str(error), 'checkpoint': str(checkpoint)}
        results.append({'timeline_uid': row['timeline_uid'], 'code': row['code'], 'marker': marker})
    return results


def _render_phase(journal, journal_path, phase, **details):
    """Persist boundaries once, not each polling iteration."""
    event = {"phase": phase, "at": now(), "render_job": journal.get("render_job"), **details}
    journal.setdefault("render_events", []).append(event)
    journal["render_phase"] = phase
    write_json(journal_path, journal)


def _render_queue_snapshot(project):
    rows = project.GetRenderJobList()
    require(isinstance(rows, list) and all(isinstance(row, dict) and isinstance(row.get("JobId"), str)
            and row["JobId"] for row in rows), "Render queue UID readback is unavailable")
    ids = [row["JobId"] for row in rows]
    require(len(ids) == len(set(ids)), "Render queue UID readback is ambiguous")
    return {row['JobId']: json.loads(json.dumps(row)) for row in rows}


def _render_queue_ids(project):
    return set(_render_queue_snapshot(project))


def _queue_configuration(rows):
    dynamic = {'JobStatus', 'CompletionPercentage', 'TimeTakenToRenderInMs', 'EstimatedTimeRemainingInMs', 'FramesRendered'}
    return {uid:{key:value for key,value in row.items() if key not in dynamic} for uid,row in rows.items()}


def _render_job_signature(row):
    required = {'JobId','TimelineName','TargetDir','OutputFilename','MarkIn','MarkOut','FormatWidth','FormatHeight',
                'FrameRate','RenderMode','VideoFormat','VideoCodec','IsExportVideo','IsExportAudio'}
    require(isinstance(row, dict) and required <= set(row), '渲染任务关键配置不可读，无法确认所有权')
    value = _queue_configuration({row['JobId']:row})
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf8')).hexdigest()


def _cleanup_owned_completed_render(resolve, project, journal, journal_path, output=None):
    """Retire only a stopped, signed AddRenderJob UID after state restoration.

    DeleteRenderJob is a documented native API. A guarded native Deliver page
    switch is needed on this host; no UI input is used. Failure is diagnostic
    only and never retracts a delivered file. Synchronous calls still need the
    outer watchdog; this routine cannot interrupt or repair a blocked API.
    """
    job_uid = journal.get("render_job")
    result = {"status": "warning", "render_job_uid": job_uid, "removal_verified": False,
              "page_restoration": {"status": "not_changed"}}
    original_page = None
    native_pages_available = False
    try:
        provenance = journal.get("render_job_provenance", {})
        current_project(resolve, journal['project']['name'], journal['project']['uid'], allow_renamed=True)
        require(isinstance(job_uid, str) and job_uid and provenance.get("job_uid") == job_uid
                and provenance.get("source") == "AddRenderJob"
                and provenance.get("project_uid") == _uid(project) == journal["project"]["uid"]
                and provenance.get("export_job_id") == journal.get("job_id"),
                "Render job is not proved owned; no queue operation attempted")
        require(journal.get("status") == "restored" and journal.get("render_preset") is None
                and journal.get("render_restoration") == "saved_preset_reloaded_and_format_mode_verified",
                "Original timeline/preset restoration is not verified; render job retained")
        require(callable(getattr(project, "DeleteRenderJob", None)) and callable(getattr(project, "GetRenderJobList", None)),
                "Native DeleteRenderJob/GetRenderJobList unavailable; completed file retained")
        require(callable(getattr(resolve, "GetCurrentPage", None)) and callable(getattr(resolve, "OpenPage", None)),
                "Native page capture/restoration unavailable; no queue deletion attempted")
        native_pages_available = True
        _render_phase(journal, journal_path, "queue_cleanup_check_requested")
        require(not project.IsRenderingInProgress(), "A render is active; no queue deletion attempted")
        observed_page = resolve.GetCurrentPage()
        require(isinstance(observed_page, str) and observed_page, "Original native page is unknown; no queue deletion attempted")
        original_page = observed_page
        result["original_page"] = original_page
        journal["queue_cleanup_original_page"] = original_page
        before = _queue_configuration(_render_queue_snapshot(project))
        initial = journal.get('render_queue_before')
        deletion_baseline = journal.get('queue_delete_external')
        if job_uid not in before:
            if deletion_baseline is not None:
                require(before == deletion_baseline, '本次任务已不在队列，但外部队列已变化，请人工核对')
            result.update(status="already_absent", removal_verified=True)
        else:
            require(isinstance(initial, dict) and job_uid not in initial,
                    '缺少添加任务前的队列证据，保留此任务供人工核对')
            require(provenance.get('job_signature') and _render_job_signature(before[job_uid]) == provenance['job_signature'],
                    '本次任务配置被修改或缺少原始签名，保留此任务供人工核对')
            require(all(uid in before and before[uid] == row for uid,row in initial.items()),
                    '既有渲染队列已变化，暂停自动清理以便人工核对')
            result['render_job_name'] = before[job_uid].get('RenderJobName')
            result['output_filename'] = before[job_uid].get('OutputFilename')
            result['target_directory'] = before[job_uid].get('TargetDir')
            status = project.GetRenderJobStatus(job_uid) or {}
            result["observed_terminal_status"] = status
            require(status.get('JobStatus') in ('Complete','Cancelled','Canceled','Failed','Ready','Queued','Stopped'),
                    '本次渲染任务的停止状态无法确认，未删除队列项')
            _render_phase(journal, journal_path, "queue_cleanup_deliver_requested", original_page=original_page)
            if original_page != "deliver":
                require(resolve.OpenPage("deliver"), "Native Deliver page switch refused; no deletion attempted")
            require(resolve.GetCurrentPage() == "deliver", "Native Deliver page readback failed; no deletion attempted")
            require(not project.IsRenderingInProgress(), "A render started during cleanup; no deletion attempted")
            current_project(resolve, journal['project']['name'], journal['project']['uid'], allow_renamed=True)
            # The page switch is an external call: repeat both ownership and
            # the full queue comparison before deletion, not just the UID test.
            observed = _queue_configuration(_render_queue_snapshot(project))
            require(observed == before and _render_job_signature(observed[job_uid]) == provenance['job_signature'],
                    '切换页面期间渲染队列配置已变化，未删除任何任务')
            external = {uid:row for uid,row in before.items() if uid != job_uid}
            journal['queue_delete_external'] = external
            journal['queue_delete_signature'] = provenance['job_signature']
            _render_phase(journal, journal_path, "queue_cleanup_delete_requested", render_job_uid=job_uid)
            removed = project.DeleteRenderJob(job_uid)
            result["delete_api_returned"] = removed
            _render_phase(journal, journal_path, "queue_cleanup_readback_requested", delete_api_returned=removed)
            after = _queue_configuration(_render_queue_snapshot(project))
            result["job_absent_after_call"] = job_uid not in after
            require(job_uid not in after, "Owned job deletion refused or UID still present; completed file retained")
            require(external == after, "Other queue IDs or configurations changed during cleanup; review native queue")
            result.update(status="verified_removed", removal_verified=True, external_queue_unchanged=True,
                          external_job_ids=sorted(after))
    except Exception as error:
        result.update(status="warning", reason=str(error), manual_instruction=(
            f'请在达芬奇交付页核对本次任务 {job_uid}，停止后移除该任务，再点击“检查并恢复上次导出”。不要点击“渲染所有任务”。'))
    finally:
        if original_page is not None and native_pages_available:
            try:
                current_project(resolve, journal['project']['name'], journal['project']['uid'], allow_renamed=True)
                _render_phase(journal, journal_path, "queue_cleanup_page_restore_requested", original_page=original_page)
                current_page = resolve.GetCurrentPage()
                if current_page != original_page:
                    require(resolve.OpenPage(original_page), "Original native page restore refused")
                observed = resolve.GetCurrentPage()
                require(observed == original_page, "Original native page restore readback failed")
                result["page_restoration"] = {"status": "verified", "expected": original_page, "observed": observed}
            except Exception as error:
                result["page_restoration"] = {"status": "warning", "expected": original_page, "reason": str(error)}
                result.update(status="warning", page_restore_warning=str(error))
        journal["render_queue_cleanup"] = result
        try:
            _render_phase(journal, journal_path, "queue_cleanup_finished", cleanup_status=result["status"])
        except Exception as error:
            result.update(status="warning", journal_warning=str(error))
    return result


def _cleanup_render_queue(resolve, project, journal, journal_path):
    if journal.get('render_job'):
        return _cleanup_owned_completed_render(resolve, project, journal, journal_path)
    # AddRenderJob may have created a row before its UID could be persisted.
    # A queue difference alone is never sufficient evidence to delete it.
    current_project(resolve, journal['project']['name'], journal['project']['uid'], allow_renamed=True)
    current = _queue_configuration(_render_queue_snapshot(project))
    baseline = journal.get('render_queue_before', {})
    added = sorted(set(current)-set(baseline))
    if not added and current == baseline:
        journal['queue_add_uncertain'] = False
        result = {'status':'already_absent','removal_verified':True,'external_queue_unchanged':True}
    else:
        result = {'status':'warning','removal_verified':False,'unconfirmed_job_ids':added,
                  'reason':'添加渲染任务时中断，未取得可验证的任务身份；没有自动删除任何队列项。',
                  'manual_instruction':'请在交付页核对新增任务编号 '+', '.join(added)+'，人工移除本次任务后再检查恢复；保留其他任务，不要点击“渲染所有任务”。'}
    journal['render_queue_cleanup'] = result
    write_json(journal_path, journal)
    return result


def _render_one(project, timeline, job, stage, journal, journal_path, timeout, on_render=None, check_cancel=None):
    if check_cancel:
        check_cancel()
    require(not project.IsRenderingInProgress(), "Resolve is already rendering; existing render was not interrupted")
    _require_video_fps(project, timeline)
    preset = "DramaAutoEdit_recovery_" + uuid.uuid4().hex
    settings_before = project.GetCurrentRenderFormatAndCodec()
    _render_pair(settings_before)
    mode_before = project.GetCurrentRenderMode()
    require(type(mode_before) is int and mode_before in (0, 1), '未能读取导出前的渲染模式')
    journal.update(render_format=settings_before, render_mode=mode_before,
                   render_preset=preset, status="saving_render_preset")
    write_json(journal_path, journal)
    if not project.SaveAsNewRenderPreset(preset):
        # No output setting or timeline state has changed yet.
        journal["render_preset"] = None
        write_json(journal_path, journal)
        raise RuntimeError("Cannot save current Deliver settings for restoration; export not started")
    journal["status"] = "render_preset_saved"
    write_json(journal_path, journal)
    _select_timeline(project, timeline)
    journal["compatibility"] = _apply_changes(timeline, job["changes"])
    journal["status"] = "variant_applied"
    write_json(journal_path, journal)
    require(project.LoadRenderPreset("H.264 Master"), "H.264 Master preset is unavailable")
    require(project.SetCurrentRenderMode(1), "Cannot set single-clip render mode")
    require(project.SetCurrentRenderFormatAndCodec("mp4", "H264"), "H.264 MP4 is unavailable")
    baseline = job["baseline"]
    burn_subtitles = job["variant"] in ("final", "no_music")
    settings = {"SelectAllFrames": True,
                "TargetDir": str(stage), "CustomName": str(job["episode"]), "UseUniqueFilenames": False,
                "ExportVideo": True, "ExportAudio": True,
                "FormatWidth": baseline["width"], "FormatHeight": baseline["height"], "FrameRate": 25,
                "ExportSubtitle": burn_subtitles, "SubtitleFormat": "BurnIn", "AudioCodec": "aac", "AudioSampleRate": 48000}
    # Hardware encoder choices vary between Resolve installations. Some reject
    # the optional bitrate field even when all required render settings work.
    # The toolbox verifies the actual video bitrate before publishing either way.
    journal["native_bitrate_request_accepted"] = bool(project.SetRenderSettings({"VideoQuality": 12000}))
    require(project.SetRenderSettings(settings), "Cannot apply H.264 MP4 episode render settings")
    journal['render_queue_before'] = _queue_configuration(_render_queue_snapshot(project))
    journal['queue_add_uncertain'] = True
    _render_phase(journal, journal_path, 'add_requested')
    native_job = require(project.AddRenderJob(), "Cannot add render job")
    journal.update(render_job=native_job, status="render_job_added", render_job_provenance={
        "job_uid": native_job, "project_uid": _uid(project), "export_job_id": job["id"], "source": "AddRenderJob"})
    journal['queue_add_uncertain'] = False
    write_json(journal_path, journal)
    queue = _render_queue_snapshot(project)
    require(native_job in queue and native_job not in journal['render_queue_before'], '添加渲染任务的身份与原队列冲突，未开始渲染')
    row = queue[native_job]
    require(Path(row.get('TargetDir','')).resolve() == stage.resolve()
            and row.get('OutputFilename') == str(job['episode'])+'.mp4'
            and row.get('TimelineName') == timeline.GetName(), '添加任务的目标与本次物料不符，未开始渲染')
    journal['render_job_provenance'].update(job_signature=_render_job_signature(row), job_record=row)
    _render_phase(journal, journal_path, 'ownership_verified')
    # Establish the budget BEFORE StartRendering. It can detect expiry after a
    # call returns; it cannot interrupt synchronous native calls. The external
    # process watchdog owns that boundary, including cleanup/page API calls.
    deadline = time.monotonic() + timeout
    journal["render_budget"] = {"seconds": timeout, "started_at": now(), "monotonic_deadline": deadline,
        "scope": "same_process_returning_calls_and_polling; synchronous_native_blocking_requires_outer_watchdog"}
    _render_phase(journal, journal_path, "start_requested")
    if check_cancel:
        check_cancel()
    started = project.StartRendering([native_job])
    _render_phase(journal, journal_path, "start_returned", api_returned=started)
    require(started, "Cannot start owned render job")
    _render_phase(journal, journal_path, "polling")
    next_status = 0
    while project.IsRenderingInProgress():
        if check_cancel:
            check_cancel()
        if time.monotonic() >= deadline:
            _stop_owned_render(project, native_job, provenance=journal.get('render_job_provenance', {}))
            raise RuntimeError("Episode export timed out; owned render stopped")
        if on_render and time.monotonic() >= next_status:
            snapshot = project.GetRenderJobStatus(native_job) or {}
            on_render(snapshot.get("CompletionPercentage"))
            next_status = time.monotonic() + 2
        time.sleep(min(0.5, max(0.01, deadline - time.monotonic())))
    _render_phase(journal, journal_path, "terminal_status_requested")
    status = project.GetRenderJobStatus(native_job) or {}
    journal["render_terminal_status"] = status
    _render_phase(journal, journal_path, "terminal_status_returned", job_status=status.get("JobStatus"))
    require(status.get("JobStatus") == "Complete", "Render did not complete: " + str(status))
    output = stage / (str(job["episode"]) + ".mp4")
    require(output.is_file() and output.stat().st_size > 0, "Resolve reported complete but the expected MP4 is missing or empty")
    journal["render_output"] = {"path": str(output), "bytes": output.stat().st_size}
    write_json(journal_path, journal)
    return output, status


def _validate_job(job):
    require(job.get("variant") in VARIANTS, "Unsupported export variant")
    require(type(job.get("episode")) is int and job["episode"] > 0, "Invalid episode filename")
    suffix = ".srt" if job["variant"] == "source_srt" else ".mp4"
    expected = Path(job["directory"]).resolve() / (str(job["episode"]) + suffix)
    require(Path(job["target"]).resolve() == expected, "Export target differs from episode-based output contract")
    require(job["baseline"]["uid"] == job["timeline_uid"], "Baseline timeline identity mismatch")
    require(fingerprint(job["baseline"]) == job["baseline"]["fingerprint"], "Baseline export plan was changed; inspect and plan again")
    no_subtitles = job["variant"] in ("no_subtitles", "no_music_no_subtitles")
    no_music = job["variant"] in ("no_music", "no_music_no_subtitles")
    allowed_kinds = ({"video", "subtitle"} if no_subtitles else set()) | ({"audio"} if no_music else set())
    if job["variant"] in ("final", "no_music") and job.get("subtitle_track") is not None:
        allowed_kinds.add("subtitle")
    tracks = {(row["kind"], row["index"]): row for row in job["baseline"]["tracks"]}
    chosen_subtitle_ids = set()
    if job["variant"] in ("final", "no_music") and _job_ready(job):
        candidates = [row for row in tracks.values() if row["kind"] == "subtitle" and row["items"]]
        if candidates or job.get("subtitle_track") is not None:
            selected = require(tracks.get(("subtitle", job.get("subtitle_track"))), "Video subtitle selection is missing; inspect and plan again")
            require(selected["items"] and selected["enabled"] and all(item["enabled"] for item in selected["items"]),
                    "Selected video subtitles are disabled or empty; review before export")
            chosen_subtitle_ids = {item["uid"] for item in selected["items"]}
    item_kinds = {item["uid"]: row["kind"] for row in tracks.values() for item in row["items"]}
    for target in job["changes"]["disable_tracks"]:
        key = (target["kind"], target["index"])
        require(key in tracks and key[0] in allowed_kinds, "Disable target is outside this material variant")
        if key[0] == "subtitle" and not no_subtitles:
            require(key[1] != job["subtitle_track"], "Selected video subtitle track cannot be disabled")
    for identity in job["changes"]["disable_items"]:
        require(item_kinds.get(identity) in allowed_kinds, "Disabled clip is outside this material variant")
        require(identity not in chosen_subtitle_ids, "Selected video subtitle cues cannot be disabled")
    return expected


def run_plan(resolve, plan, report_path, timeout=1800, *, report_only=False, prepare_video=None,
             on_job=None, ffmpeg=None, on_video_published=None):
    project = current_project(resolve, plan["project"]["name"], plan["project"]["uid"])
    with _project_guard(_uid(project)) as state_directory:
        return _run_plan_unlocked(resolve, plan, report_path, timeout, state_directory, report_only=report_only,
                                  prepare_video=prepare_video, on_job=on_job, ffmpeg=ffmpeg,
                                  on_video_published=on_video_published)


def _run_plan_unlocked(resolve, plan, report_path, timeout, state_directory, *, report_only=False,
                       prepare_video=None, on_job=None, ffmpeg=None, on_video_published=None, on_stage=None,
                       check_cancel=None):
    require(plan.get("schema_version") == SCHEMA_VERSION and plan.get("kind") == "material_export_plan", "Unsupported export plan")
    require(isinstance(timeout, (int, float)) and math.isfinite(timeout) and timeout > 0, "Render timeout must be positive")
    project = current_project(resolve, plan["project"]["name"], plan["project"]["uid"])
    require(not project.IsRenderingInProgress(), "Resolve is already rendering; no export or project change started")
    report_path = Path(report_path).resolve()
    journal_path = report_path.with_name(report_path.stem + ".recovery.json")
    if journal_path.exists():
        previous = read_json(journal_path)
        require(previous.get("kind") == "material_export_recovery" and not recovery_pending(previous),
                "An unfinished or unrecognized export recovery journal exists; review/recover before exporting")
    report = {"schema_version": SCHEMA_VERSION, "kind": "material_export_report", "started_at": now(),
              "project": plan["project"], "jobs": [], "issues": plan.get("issues", []),
              "ignored_folders": plan.get("ignored_folders", []), "skipped_timelines": plan.get("skipped_timelines", []),
              "journal": str(journal_path), "status": "running",
              "completion_scope": "file_render_and_state_restoration; embedded content assurance is reported per job"}
    write_json(report_path, report)
    audio_marker_checkpoint = state_directory / 'audio-qa-markers.json'
    content_marker_checkpoint = state_directory / 'content-qa-markers.json'
    has_video_jobs = not report_only and any(job.get('variant') in VARIANTS - {'source_srt'} for job in plan.get('jobs', []))
    report['audio_qa_marker_retries'] = (_retry_audio_qa_markers(resolve, project, audio_marker_checkpoint)
                                        if has_video_jobs else [])
    report['content_qa_marker_retries'] = (_retry_audio_qa_markers(resolve, project, content_marker_checkpoint,
        receipt_key='content_validation', marker_writer=_write_content_qa_marker) if has_video_jobs else [])
    stop = False
    for job in plan.get("jobs", []):
        result = {key: job[key] for key in ("id", "episode", "variant", "target", "timeline_name")}
        notification_warnings = result['notification_warnings'] = []
        result["content_assessment"] = job.get("content_assessment", {
            "scope": "legacy_plan_not_content_reviewed", "clean_content_verified": False, "unknown_content": True})
        result["subtitle_track"] = job.get("subtitle_track")
        result['quality_warnings'] = _content_warnings(job)
        journal = None
        stage = None
        try:
            if check_cancel:
                check_cancel()
            _notify(on_job, notification_warnings, job)
            current_project(resolve, plan["project"]["name"], plan["project"]["uid"])
            target = _validate_job(job)
            if target.exists():
                result.update(status="skipped_existing", reason="Existing files are retained without assuming they are valid exports")
            elif not _job_ready(job):
                result.update(status="needs_review", issues=_blocking_job_issues(job))
            else:
                timeline = _find_timeline(project, job["timeline_uid"])
                if job["variant"] != "source_srt":
                    _require_video_fps(project, timeline)
                target.parent.mkdir(parents=True, exist_ok=True)
                stage = target.parent / (".drama-auto-edit-" + uuid.uuid4().hex)
                stage.mkdir()
                current = project.GetCurrentTimeline()
                journal = {"kind": "material_export_recovery", "schema_version": SCHEMA_VERSION,
                           "project": plan["project"], "job_id": job["id"], "baseline": None,
                           "previous_timeline_uid": _uid(current) if current else None, "render_preset": None,
                           "render_job": None, "stage": str(stage), "target": str(target), "status": "prepared"}
                page = resolve.GetCurrentPage()
                timecode = current.GetCurrentTimecode() if current else None
                if isinstance(page, str) and page:
                    journal['previous_page'] = page
                if isinstance(timecode, str) and timecode:
                    journal['previous_timecode'] = timecode
                write_json(journal_path, journal)
                _register_recovery(state_directory, plan["project"]["uid"], journal_path)
                _select_timeline(project, timeline)
                actual = inspect_timeline(timeline)
                require(actual["fingerprint"] == job["baseline"]["fingerprint"], "Timeline changed after inspection; inspect and plan again")
                journal["baseline"] = actual
                write_json(journal_path, journal)
                if job["variant"] == "source_srt":
                    staged = stage / target.name
                    staged.write_text(srt_text(actual, job["subtitle_track"]), encoding="utf-8", newline="\n")
                    require(staged.read_text(encoding="utf-8") == srt_text(actual, job["subtitle_track"]), "SRT writeback validation failed")
                    validate_srt(staged.read_text(encoding="utf-8"))
                    result["subtitle_source"] = "current_native_timeline"
                else:
                    _open_deliver(resolve, journal)
                    callback = (lambda pct: _notify(on_stage, notification_warnings, job, 'render', pct)) if on_stage else None
                    staged, native_status = _render_one(project, timeline, job, stage, journal, journal_path, timeout,
                                                        **({'on_render': callback} if callback else {}),
                                                        **({'check_cancel': check_cancel} if check_cancel else {}))
                    result["render_job_status"] = native_status
                    result["compatibility"] = journal.get("compatibility", [])
                # Restore before publishing, so no result claims a safely finished job prematurely.
                _notify(on_stage, notification_warnings, job, 'restore', None)
                current_project(resolve, plan["project"]["name"], plan["project"]["uid"])
                _stop_owned_render(project, journal.get("render_job"), provenance=journal.get('render_job_provenance', {}))
                _restore_export(resolve, project, journal, journal_path)
                journal.update(status="restored", restored_at=now())
                write_json(journal_path, journal)
                result["restoration"] = journal.get("render_restoration", "timeline_unchanged")
                if check_cancel:
                    check_cancel()
                if job['variant'] != 'source_srt':
                    _notify(on_stage, notification_warnings, job, 'validate', None)
                    if prepare_video:
                        result['video_delivery'] = prepare_video(staged, job)
                    try:
                        validation=validate_render_audio(staged,ffmpeg=ffmpeg,cache_dir=state_directory/'audio-validation-cache',require_audio=True)
                    except Exception as error:
                        validation={'status':'unverified','reason':str(error)}
                    result['audio_validation']=validation
                    audio_status = delivery_audio_status(validation)
                    if audio_status == 'failed_audio_validation':
                        result.update(status='failed_audio_validation',staged_path=str(staged),
                                      reason='Rendered audio is missing, corrupt, or its receipt is unreadable; not published')
                    else:
                        if audio_status == 'exported_with_warnings':
                            if not report_only:
                                journal['status'] = 'qa_marker_selection'
                                write_json(journal_path, journal)
                                result['audio_qa_marker'] = _audio_qa_marker(resolve, project, timeline, validation,
                                    audio_marker_checkpoint, job)
                                journal.update(status='restored', restored_at=now())
                                write_json(journal_path, journal)
                            result['quality_status'] = validation.get('status')
                            result['reason'] = 'Audio quality requires human review; measurement receipt retained unchanged'
                        if result['quality_warnings']:
                            if not report_only:
                                journal['status'] = 'content_qa_marker_selection'
                                write_json(journal_path, journal)
                                result['content_qa_marker'] = _audio_qa_marker(resolve, project, timeline,
                                    {'content_assessment': result['content_assessment'],
                                     'quality_warnings': result['quality_warnings']}, content_marker_checkpoint, job,
                                    _write_content_qa_marker)
                                journal.update(status='restored', restored_at=now())
                                write_json(journal_path, journal)
                            result['content_quality_status'] = 'pending'
                            audio_status = 'exported_with_warnings'
                        if check_cancel:
                            check_cancel()
                        published = _publish_without_overwrite(staged, target)
                        result.update(status=audio_status if published else "skipped_existing", bytes=target.stat().st_size)
                        if published:
                            _notify(on_video_published, notification_warnings, job, target)
                else:
                    published = _publish_without_overwrite(staged, target)
                    result.update(status="exported" if published else "skipped_existing", bytes=target.stat().st_size)
        except ExportCancelled as exc:
            result.update(status='cancelled', reason=str(exc), cancelled=True)
            report['cancelled'] = True
            stop = True
        except Exception as exc:
            result.update(status="failed", reason=str(exc))
        finally:
            if journal and journal.get("status") != "restored":
                try:
                    current_project(resolve, plan["project"]["name"], plan["project"]["uid"])
                    _stop_owned_render(project, journal.get("render_job"), provenance=journal.get('render_job_provenance', {}))
                    _restore_export(resolve, project, journal, journal_path)
                    journal.update(status="restored", restored_at=now())
                    write_json(journal_path, journal)
                except Exception as exc:
                    journal.update(status="recovery_required", recovery_error=str(exc))
                    try:
                        write_json(journal_path, journal)
                    except OSError as journal_error:
                        result['recovery_journal_write_error'] = str(journal_error)
                    result.update(status="recovery_required", recovery_error=str(exc))
                    stop = True
            if journal and (journal.get('render_job') or journal.get('queue_add_uncertain')):
                _notify(on_stage, notification_warnings, job, 'cleanup', None)
                try:
                    result['render_queue_cleanup'] = _cleanup_render_queue(resolve, project, journal, journal_path)
                except Exception as error:
                    result['render_queue_cleanup'] = {'status':'warning','reason':str(error),'render_job_uid':journal.get('render_job'),
                        'manual_instruction':'请核对交付页本次任务 '+str(journal.get('render_job'))+' 并检查恢复日志，暂勿渲染所有任务。'}
            if stage and stage.exists():
                try:
                    stage.rmdir()  # Remove only this job's empty staging folder; keep failed artifacts.
                except OSError:
                    result["staging_retained"] = str(stage)
            report["jobs"].append(result)
            _save_result_report(report_path, report)
        if stop:
            break
    states = [row["status"] for row in report["jobs"]]
    exported_assessments = [row["content_assessment"] for row in report["jobs"] if row["status"] in ("exported", "exported_with_warnings")]
    report["content_summary"] = {
        "known_residual_jobs": sum(bool(row.get("known_residual")) for row in exported_assessments),
        "unknown_content_jobs": sum(bool(row.get("unknown_content")) for row in exported_assessments),
        "reviewed_clean_jobs": sum(bool(row.get("clean_content_verified")) for row in exported_assessments),
        "note": "Export success verifies files and restored state; unknown or present embedded content is not clean-content verification",
    }
    pending = bool(report["issues"] or any(state not in ("exported", "exported_with_warnings", "skipped_existing") for state in states))
    marker_records = {}
    ledger_error = None
    if audio_marker_checkpoint.is_file():
        try:
            marker_records = read_json(audio_marker_checkpoint).get('records', {})
        except Exception as error:
            ledger_error = str(error)
    report['audio_qa_summary'] = {'quality_findings_retained': len(marker_records),
        'pending_marker_writes': sum(row.get('marker', {}).get('status') != 'verified'
                                   for row in marker_records.values()),
        'scope': 'project audio delivery findings; quality is not reclassified as passed'}
    if ledger_error:
        report['audio_qa_summary'].update(ledger_error=ledger_error, checkpoint=str(audio_marker_checkpoint))
    content_records, content_ledger_error = {}, None
    if content_marker_checkpoint.is_file():
        try:
            content_records = read_json(content_marker_checkpoint).get('records', {})
        except Exception as error:
            content_ledger_error = str(error)
    report['content_qa_summary'] = {'quality_findings_retained': len(content_records),
        'pending_marker_writes': sum(row.get('marker', {}).get('status') != 'verified' for row in content_records.values()),
        'checkpoint': str(content_marker_checkpoint), 'ledger_error': content_ledger_error,
        'scope': 'embedded content quality remains pending; restored switch roles do not prove clean pixels/audio'}
    cleanup_warnings = [row for row in report["jobs"] if row.get("render_queue_cleanup", {}).get("status") == "warning"]
    report["render_queue_cleanup_summary"] = {
        "verified_removed": sum(row.get("render_queue_cleanup", {}).get("status") == "verified_removed" for row in report["jobs"]),
        "warnings": len(cleanup_warnings), "scope": "only_exact_owned_signed_stopped_jobs_after_restoration"}
    warnings = bool(marker_records or ledger_error or content_records or content_ledger_error or cleanup_warnings) or any(state == 'exported_with_warnings' for state in states)
    report.update(status="recovery_required" if 'recovery_required' in states else ("cancelled" if report.get('cancelled') else ("partial" if pending else ("complete_with_warnings" if warnings else ("complete" if states else "needs_review")))),
                  finished_at=now(), counts={state: states.count(state) for state in sorted(set(states))},
                  remaining_jobs=len(plan.get("jobs", [])) - len(states))
    _save_result_report(report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--project", required=True)
    inspect.add_argument("--output", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--project", required=True)
    plan.add_argument("--materials-root")
    plan.add_argument("--final-output")
    plan.add_argument("--episodes", help="Comma-separated episode numbers, e.g. 1,2,3")
    plan.add_argument("--variants", help="Optional subset of material-folder variants, e.g. no_music,source_srt; --final-output remains independent")
    plan.add_argument("--overrides")
    plan.add_argument("--output", required=True)
    run = commands.add_parser("run")
    run.add_argument("--plan", required=True)
    run.add_argument("--report", required=True)
    run.add_argument("--timeout", type=float, default=1800)
    run.add_argument("--user-requested-output", action="store_true")
    recovery = commands.add_parser("recover")
    recovery.add_argument("--journal", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        require(args.user_requested_output, "Explicit --user-requested-output is required before exporting")
    resolve = connect()
    if args.command == "inspect":
        result = inspect_project(resolve, args.project)
        write_json(args.output, result)
    elif args.command == "plan":
        episodes = [int(value.strip()) for value in args.episodes.split(",")] if args.episodes else None
        project = current_project(resolve, args.project)
        with _project_guard(_uid(project)):
            result = create_plan(_inspect_project_unlocked(resolve, args.project, _uid(project)), args.materials_root, args.final_output,
                                 episodes, read_json(args.overrides) if args.overrides else None,
                                 [value.strip() for value in args.variants.split(",")] if args.variants else None)
            write_json(args.output, result)
    elif args.command == "run":
        result = run_plan(resolve, read_json(args.plan), args.report, args.timeout)
    else:
        result = recover(resolve, args.journal)
    summary = {key: result[key] for key in ("status", "project", "counts", "remaining_jobs", "content_summary") if key in result}
    if "jobs" in result:
        summary["job_count"] = len(result["jobs"])
    print(json.dumps(summary or {"status": "inspected"}, ensure_ascii=True), flush=True)
    return 0 if result.get("status") not in ("partial", "recovery_required", "needs_review") else 2


if __name__ == "__main__":
    raise SystemExit(main())
