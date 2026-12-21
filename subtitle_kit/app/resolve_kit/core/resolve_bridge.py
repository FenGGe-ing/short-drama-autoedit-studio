"""Thread-safe direct bridge to DaVinci Resolve Studio 21.1 Scripting API."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

from ..config import AppConfig, discover_resolve_sdk, load_app_config, load_fallback_subtitle_preset
from ..engines import asr_verify_tool, patch_drt_subtitles
from .script_parser import workspace_episode


class ResolveConnectionError(RuntimeError):
    """Raised when DaVinci Resolve is unreachable or External Scripting is disabled."""


def activate_timeline(project: Any, timeline: Any) -> None:
    wanted = timeline.GetUniqueId()
    current = project.GetCurrentTimeline()
    if current is None or current.GetUniqueId() != wanted:
        if not project.SetCurrentTimeline(timeline):
            raise ResolveConnectionError(f"无法切到时间线「{timeline.GetName()}」。")
        current = project.GetCurrentTimeline()
    if current is None or current.GetUniqueId() != wanted:
        raise ResolveConnectionError(f"未能定位时间线「{timeline.GetName()}」。")


def guess_episode_number(name: str) -> Optional[int]:
    if not name:
        return None
    s = name.strip().removeprefix("临时_")
    if number := workspace_episode(s):
        return int(number)
    m = re.search(r"(?:第\s*|EP\s*|E\s*)(\d+)", s, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.match(r"^(\d+)(?:\D|$)", s)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)$", s)
    return int(m.group(1)) if m else None


class ResolveBridge:
    """Serialize access to the current project through DaVinciResolveScript."""

    def __init__(self, cfg: Optional[AppConfig] = None):
        self.cfg = cfg or load_app_config()
        self._lock = threading.RLock()
        self._dvr_module = None
        self._resolve = None
        self._sdk_paths: dict[str, Optional[Path]] = {}
        self._dll_dir_handle = None

    def _load_sdk(self) -> Any:
        with self._lock:
            if self._dvr_module is not None:
                return self._dvr_module
            sdk = discover_resolve_sdk(self.cfg)
            self._sdk_paths = sdk
            api_dir = sdk.get("api_dir")
            lib_path = sdk.get("lib_path")
            if not api_dir:
                raise ResolveConnectionError(
                    "未找到 DaVinci Resolve Scripting API (DaVinciResolveScript.py)。请确认已安装 DaVinci Resolve Studio。"
                )
            if not lib_path:
                raise ResolveConnectionError(
                    "未找到 fusionscript.dll。请先启动 DaVinci Resolve Studio，或在设置中指定 Resolve 安装目录。"
                )
            os.environ["RESOLVE_SCRIPT_API"] = str(api_dir)
            os.environ["RESOLVE_SCRIPT_LIB"] = str(lib_path)
            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                self._dll_dir_handle = os.add_dll_directory(str(lib_path.parent))
            modules_dir = str(api_dir / "Modules")
            if modules_dir not in sys.path:
                sys.path.insert(0, modules_dir)
            import DaVinciResolveScript as dvr  # type: ignore

            self._dvr_module = dvr
            return dvr

    def connect(self) -> tuple[Any, Any, Any]:
        with self._lock:
            dvr = self._load_sdk()
            resolve = self._resolve
            if resolve is not None:
                try:
                    if not resolve.GetVersionString():
                        resolve = None
                except Exception:
                    resolve = None
            if resolve is None:
                resolve = dvr.scriptapp("Resolve")
                self._resolve = resolve
            if resolve is None:
                raise ResolveConnectionError(
                    "无法连接 DaVinci Resolve。请确认：① Resolve Studio 已打开；②「偏好设置 → 系统 → 通用 → 外部脚本使用」已设为「本地」。"
                )
            pm = resolve.GetProjectManager()
            project = pm.GetCurrentProject() if pm else None
            if project is None:
                raise ResolveConnectionError("已连接 Resolve，但当前没有打开任何工程。请先打开目标短剧工程。")
            mp = project.GetMediaPool()
            return resolve, project, mp

    @staticmethod
    def _project_id(project: Any) -> str:
        project_id = project.GetUniqueId()
        if not project_id:
            raise ResolveConnectionError("无法取得当前 Resolve 工程的唯一 ID。")
        return str(project_id)

    def current_project_id(self) -> str:
        with self._lock:
            return self._project_id(self.connect()[1])

    @contextmanager
    def project_scope(self, expected_project_id: Optional[str] = None):
        """Serialize Resolve work and prevent a job from crossing into a different project."""
        with self._lock:
            resolve, project, media_pool = self.connect()
            if expected_project_id and self._project_id(project) != expected_project_id:
                raise ResolveConnectionError("当前 Resolve 工程已切换，请打开此任务的原工程后重试。")
            yield resolve, project, media_pool

    def health(self) -> dict[str, Any]:
        with self._lock:
            user_db = None
            presets: list[str] = []
            try:
                user_db = asr_verify_tool.find_resolve_user_db(self.cfg.user_db_path or None)
                if user_db:
                    presets = patch_drt_subtitles.list_user_db_presets(user_db)
            except Exception:
                pass
            fallback = load_fallback_subtitle_preset()
            try:
                resolve, project, _ = self.connect()
                active = project.GetCurrentTimeline()
                return {
                    "connected": True,
                    "version": resolve.GetVersionString(),
                    "project_id": self._project_id(project),
                    "project_name": project.GetName(),
                    "fps": float(active.GetSetting("timelineFrameRate")) if active and active.GetSetting("timelineFrameRate") else None,
                    "timeline_count": project.GetTimelineCount(),
                    "resolve_dll": str(self._sdk_paths.get("lib_path") or ""),
                    "user_db_path": str(user_db or ""),
                    "user_db_presets": presets,
                    "fallback_preset_ready": bool(fallback.get("fields_blob_hex")),
                    "hint": None,
                }
            except ResolveConnectionError as exc:
                return {
                    "connected": False,
                    "version": None,
                    "project_name": None,
                    "timeline_count": 0,
                    "resolve_dll": str(self._sdk_paths.get("lib_path") or ""),
                    "user_db_path": str(user_db or ""),
                    "user_db_presets": presets,
                    "fallback_preset_ready": bool(fallback.get("fields_blob_hex")),
                    "hint": str(exc),
                }

    def _build_clip_bin_map(self, media_pool: Any, *, strict: bool = False) -> dict[str, str]:
        mapping: dict[str, str] = {}

        def _walk(folder: Any, prefix: str) -> None:
            fname = folder.GetName()
            cur = f"{prefix}/{fname}" if prefix else fname
            for c in (folder.GetClipList() or []):
                try:
                    identity = c.GetUniqueId()
                    if not identity and strict:
                        raise ResolveConnectionError(f"无法确认「{cur}」中的原有素材身份。")
                    mapping[identity] = cur
                except Exception:
                    if strict:
                        raise
            for sub in (folder.GetSubFolderList() or []):
                _walk(sub, cur)

        root = media_pool.GetRootFolder()
        if root:
            _walk(root, "")
        return mapping

    def list_timelines(self) -> list[dict[str, Any]]:
        with self._lock:
            _, project, mp = self.connect()
            bin_map = self._build_clip_bin_map(mp)
            cnt = int(project.GetTimelineCount() or 0)
            out: list[dict[str, Any]] = []
            previous = project.GetCurrentTimeline()
            current_id = previous.GetUniqueId() if previous else None
            try:
                for idx in range(1, cnt + 1):
                    tl = project.GetTimelineByIndex(idx)
                    if not tl:
                        continue
                    timeline_id = tl.GetUniqueId()
                    if current_id != timeline_id:
                        if not project.SetCurrentTimeline(tl):
                            raise ResolveConnectionError(f"无法读取时间线「{tl.GetName()}」的轨道状态。")
                        current_id = timeline_id
                    mpi = tl.GetMediaPoolItem()
                    mpi_id = mpi.GetUniqueId() if mpi else ""
                    name = tl.GetName()
                    sub_cnt = int(tl.GetTrackCount("subtitle") or 0)
                    subtitle_items = sum(len(tl.GetItemListInTrack("subtitle", i) or []) for i in range(1, sub_cnt + 1))
                    audio_count = int(tl.GetTrackCount("audio") or 0)
                    audio_tracks = [{
                        "index": i,
                        "name": tl.GetTrackName("audio", i),
                        "enabled": bool(tl.GetIsTrackEnabled("audio", i)),
                        "clip_count": len(tl.GetItemListInTrack("audio", i) or []),
                    } for i in range(1, audio_count + 1)]
                    episode = guess_episode_number(name)
                    out.append({
                        "index": idx,
                        "id": timeline_id,
                        "name": name,
                        "fps": float(tl.GetSetting("timelineFrameRate") or 25.0),
                        "start_frame": int(tl.GetStartFrame()),
                        "end_frame": int(tl.GetEndFrame()),
                        "duration": int(tl.GetEndFrame()) - int(tl.GetStartFrame()),
                        "duration_frames": int(tl.GetEndFrame()) - int(tl.GetStartFrame()),
                        "video_tracks": int(tl.GetTrackCount("video") or 0),
                        "audio_tracks": audio_tracks,
                        "audio_track_count": audio_count,
                        "subtitle_tracks": sub_cnt,
                        "manual_subtitle_count": subtitle_items,
                        "has_subtitles": bool(subtitle_items),
                        "use_custom_settings": str(tl.GetSetting("useCustomSettings") or "0"),
                        "bin_path": bin_map.get(mpi_id, ""),
                        "episode_guess": episode,
                        "episode": episode,
                        "kit_output": bool(re.match(r"^(?:字幕|尾帧|配乐音效|配乐|音效|旧)_", name)),
                    })
            finally:
                if previous and current_id != previous.GetUniqueId():
                    project.SetCurrentTimeline(previous)
            return out

    def _find_timeline_obj(self, project: Any, tl_id: Optional[str] = None, name: Optional[str] = None) -> Any:
        cnt = int(project.GetTimelineCount() or 0)
        for idx in range(1, cnt + 1):
            tl = project.GetTimelineByIndex(idx)
            if not tl:
                continue
            if tl_id and tl.GetUniqueId() == tl_id:
                return tl
            if not tl_id and name and tl.GetName() == name:
                return tl
        return None

    def inspect_timeline(self, tl_id: str) -> dict[str, Any]:
        with self._lock:
            _, project, mp = self.connect()
            tl = self._find_timeline_obj(project, tl_id=tl_id)
            if tl is None:
                raise ResolveConnectionError(f"未找到时间线 ID: {tl_id}")

            prev_tl = project.GetCurrentTimeline()
            switched = False
            if prev_tl is None or prev_tl.GetUniqueId() != tl.GetUniqueId():
                if not project.SetCurrentTimeline(tl):
                    raise ResolveConnectionError(f"无法读取时间线「{tl.GetName()}」。")
                switched = True
            try:
                bin_map = self._build_clip_bin_map(mp)
                fps = float(tl.GetSetting("timelineFrameRate") or 25.0)

                def _read_track(track_type: str, t_idx: int) -> dict[str, Any]:
                    enabled = bool(tl.GetIsTrackEnabled(track_type, t_idx))
                    locked = bool(tl.GetIsTrackLocked(track_type, t_idx))
                    clips_out = []
                    for item in (tl.GetItemListInTrack(track_type, t_idx) or []):
                        mpi = item.GetMediaPoolItem()
                        props_clip = (mpi.GetClipProperty() or {}) if mpi else {}
                        mpi_id = mpi.GetUniqueId() if mpi else ""
                        speed_raw = item.GetSpeed() if track_type in ("video", "audio") else None
                        fades = item.GetFades() if track_type == "audio" else None
                        item_props = item.GetProperties() if track_type in ("video", "audio") else {}
                        linked = item.GetLinkedItems() or []
                        src_sf = item.GetSourceStartFrame()
                        src_ef = item.GetSourceEndFrame()
                        src_st = item.GetSourceStartTime()
                        src_et = item.GetSourceEndTime()
                        clips_out.append(
                            {
                                "id": item.GetUniqueId(),
                                "name": item.GetName(),
                                "start": int(item.GetStart()),
                                "end": int(item.GetEnd()),
                                "duration": int(item.GetDuration()),
                                "enabled": bool(item.GetClipEnabled()),
                                "speed": speed_raw,
                                "source_start_frame": int(src_sf) if src_sf is not None else None,
                                "source_end_frame": int(src_ef) if src_ef is not None else None,
                                "source_start_time": float(src_st) if src_st is not None else None,
                                "source_end_time": float(src_et) if src_et is not None else None,
                                "left_offset": int(item.GetLeftOffset() or 0),
                                "right_offset": int(item.GetRightOffset() or 0),
                                "fades": fades or {},
                                "properties": item_props or {},
                                "linked_count": len(linked),
                                "media_pool_id": mpi_id,
                                "file_path": props_clip.get("File Path") or "",
                                "clip_fps": float(props_clip["FPS"]) if props_clip.get("FPS") else None,
                                "clip_frames": int(props_clip["Frames"]) if str(props_clip.get("Frames") or "").isdigit() else None,
                                "clip_start_frame": int(props_clip["Start"]) if str(props_clip.get("Start") or "").isdigit() else 0,
                                "clip_type": props_clip.get("Type") or "",
                                "bin_path": bin_map.get(mpi_id, ""),
                            }
                        )
                    return {
                        "index": t_idx,
                        "name": tl.GetTrackName(track_type, t_idx),
                        "subtype": tl.GetTrackSubType("audio", t_idx) if track_type == "audio" else None,
                        "enabled": enabled,
                        "locked": locked,
                        "clips": clips_out,
                    }

                v_tracks = [_read_track("video", i) for i in range(1, int(tl.GetTrackCount("video") or 0) + 1)]
                a_tracks = [_read_track("audio", i) for i in range(1, int(tl.GetTrackCount("audio") or 0) + 1)]
                s_tracks = [_read_track("subtitle", i) for i in range(1, int(tl.GetTrackCount("subtitle") or 0) + 1)]

                return {
                    "id": tl.GetUniqueId(),
                    "project_id": self._project_id(project),
                    "name": tl.GetName(),
                    "fps": fps,
                    "start_frame": int(tl.GetStartFrame()),
                    "end_frame": int(tl.GetEndFrame()),
                    "duration": int(tl.GetEndFrame()) - int(tl.GetStartFrame()),
                    "use_custom_settings": str(tl.GetSetting("useCustomSettings") or "0"),
                    "retime_interpolation": tl.GetSetting("imageRetimeInterpolation") or project.GetSetting("imageRetimeInterpolation"),
                    "video_tracks": v_tracks,
                    "audio_tracks": a_tracks,
                    "subtitle_tracks": s_tracks,
                }
            finally:
                if switched and prev_tl is not None:
                    try:
                        project.SetCurrentTimeline(prev_tl)
                    except Exception:
                        pass

    def find_media_pool_clip(
        self,
        path_parts: Optional[list[str]] = None,
        filename: Optional[str] = None,
        media_pool_id: Optional[str] = None,
        media_pool: Any = None,
    ) -> tuple[Any, dict[str, Any]]:
        with self._lock:
            if media_pool is None:
                _, _, mp = self.connect()
            else:
                mp = media_pool
            root = mp.GetRootFolder()

            def _clip_info(clip: Any) -> dict[str, Any]:
                props = clip.GetClipProperty() or {}
                return {
                    "media_pool_id": clip.GetUniqueId(),
                    "name": clip.GetName(),
                    "file_path": props.get("File Path") or "",
                    "fps": float(props["FPS"]) if props.get("FPS") else None,
                    "frames": int(props["Frames"]) if str(props.get("Frames") or "").isdigit() else None,
                    "start_frame": int(props["Start"]) if str(props.get("Start") or "").isdigit() else 0,
                    "type": props.get("Type") or "",
                }

            if media_pool_id:
                def _search_id(folder: Any) -> Any:
                    for c in (folder.GetClipList() or []):
                        if c.GetUniqueId() == media_pool_id:
                            return c
                    for sub in (folder.GetSubFolderList() or []):
                        hit = _search_id(sub)
                        if hit:
                            return hit
                    return None

                hit = _search_id(root)
                if hit:
                    return hit, _clip_info(hit)

            if path_parts:
                parts = list(path_parts)
                if parts and parts[0] == root.GetName():
                    parts = parts[1:]
                folder = root
                for seg in parts[:-1]:
                    subs = [s for s in (folder.GetSubFolderList() or []) if s.GetName() == seg]
                    if not subs:
                        folder = None
                        break
                    folder = subs[0]
                if folder is not None and parts:
                    target_name = parts[-1]
                    for c in (folder.GetClipList() or []):
                        if c.GetName() == target_name:
                            return c, _clip_info(c)

            target_fname = filename or (path_parts[-1] if path_parts else None)
            if target_fname:
                def _search_name(folder: Any) -> Any:
                    for c in (folder.GetClipList() or []):
                        if c.GetName() == target_fname:
                            return c
                    for sub in (folder.GetSubFolderList() or []):
                        hit = _search_name(sub)
                        if hit:
                            return hit
                    return None

                hit = _search_name(root)
                if hit:
                    return hit, _clip_info(hit)

            raise ResolveConnectionError(f"媒体池中未找到素材：{path_parts or filename or media_pool_id}")

    def ensure_bin(self, bin_name: str, *, created_bins: list | None = None) -> Any:
        with self._lock:
            _, _, mp = self.connect()
            root = mp.GetRootFolder()
            hits = [f for f in (root.GetSubFolderList() or []) if f.GetName() == bin_name]
            if len(hits) > 1:
                raise ResolveConnectionError(f"媒体池根目录下存在多个同名文件夹「{bin_name}」，请先清理重名夹。")
            if len(hits) == 1:
                return hits[0]
            created = mp.AddSubFolder(root, bin_name)
            if not created:
                raise ResolveConnectionError(f"无法在根目录创建媒体夹「{bin_name}」。")
            if created_bins is not None:
                created_bins.append(created)
            return created

    def export_drt(self, tl_obj: Any, out_path: Path) -> Path:
        with self._lock:
            resolve, _, _ = self.connect()
            out_path = Path(out_path).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            ok = tl_obj.Export(str(out_path), resolve.EXPORT_DRT, resolve.EXPORT_NONE)
            if not ok or not out_path.is_file() or out_path.stat().st_size == 0:
                raise ResolveConnectionError(f"导出 DRT 失败：{out_path}")
            return out_path

    def _route_drt_media(
        self, pool: Any, timeline: Any, destination: Any, episode: str,
        previous: dict[str, str], overlay_path: str | None, created_bins: list,
    ) -> None:
        """Move only new media-pool IDs actually referenced by this imported timeline."""
        timeline_clip_id = timeline.GetMediaPoolItem().GetUniqueId()
        added = {}
        for clip in destination.GetClipList() or []:
            uid = clip.GetUniqueId()
            if uid and uid != timeline_clip_id and uid not in previous:
                added[uid] = clip
        if not added:
            return
        linked = set()
        for kind in ("video", "audio", "subtitle"):
            for track in range(1, int(timeline.GetTrackCount(kind) or 0) + 1):
                for item in timeline.GetItemListInTrack(kind, track) or []:
                    media = item.GetMediaPoolItem()
                    if media:
                        linked.add(media.GetUniqueId())
        root = pool.GetRootFolder()
        shared_paths = {Path(overlay_path).resolve()} if overlay_path else set()
        # A subtitle pass can follow the end-frame pass and carry its shared MOV.
        for clip in root.GetClipList() or []:
            path = clip.GetClipProperty("File Path")
            if path and Path(path).suffix.lower() == ".mov":
                shared_paths.add(Path(path).resolve())
        shared, local = [], []
        for uid, clip in added.items():
            if uid not in linked:
                continue
            path = clip.GetClipProperty("File Path")
            if path and Path(path).is_absolute():
                (shared if Path(path).resolve() in shared_paths else local).append(clip)
        for items, name in ((shared, None), (local, episode)):
            if not items:
                continue
            folder = self.ensure_bin(name, created_bins=created_bins) if name else root
            expected = {clip.GetUniqueId() for clip in items}
            if not pool.MoveClips(items, folder):
                raise ResolveConnectionError("无法归档回导时新增的关联素材。")
            present = {clip.GetUniqueId() for clip in folder.GetClipList() or []}
            left = {clip.GetUniqueId() for clip in destination.GetClipList() or []}
            if not expected <= present or expected & left:
                raise ResolveConnectionError("回导后关联素材的媒体夹位置不符。")

    def export_timeline_drt(
        self, tl_id: str, out_path: Path, *, expected_project_id: Optional[str] = None,
    ) -> Path:
        with self.project_scope(expected_project_id) as (_, project, _):
            timeline = self._find_timeline_obj(project, tl_id=tl_id)
            if timeline is None:
                raise ResolveConnectionError(f"源时间线 ID {tl_id} 已不存在。")
            return self.export_drt(timeline, out_path)

    def import_drt_safely(
        self,
        drt_path: Path,
        target_bin_name: str,
        final_name: str,
        use_custom_settings: Optional[str] = None,
        conflict_policy: str = "refuse",
        owned_tl_id: Optional[str] = None,
        *,
        owned_timeline_id: Optional[str] = None,
        expected_project_id: Optional[str] = None,
        verify: Optional[Callable[[Any], Any]] = None,
        overlay_path: Optional[str] = None,
    ) -> dict[str, Any]:
        if conflict_policy not in {"refuse", "error", "archive", "archive_owned", "replace_owned"}:
            raise ValueError(f"无效的同名冲突处理方式：{conflict_policy}")
        owns = owned_timeline_id or owned_tl_id
        with self.project_scope(expected_project_id) as (resolve, project, mp):
            project_id = self._project_id(project)
            drt_path = Path(drt_path).resolve()
            if not drt_path.is_file():
                raise ResolveConnectionError("要导入的 DRT 文件不存在。")
            episode = workspace_episode(final_name)
            previous_media = self._build_clip_bin_map(mp, strict=True) if episode else {}
            created_bins = []
            existing = self._find_timeline_obj(project, name=final_name)
            if episode and existing is not None and not any(
                folder.GetName() == target_bin_name for folder in mp.GetRootFolder().GetSubFolderList() or []
            ):
                raise ResolveConnectionError(f"目标时间线「{final_name}」已存在，无法归档到其他媒体夹。")
            target_bin = self.ensure_bin(target_bin_name, created_bins=created_bins)
            archived_as = None
            if existing is not None:
                ex_id = existing.GetUniqueId()
                existing_mpi = existing.GetMediaPoolItem()
                in_target = existing_mpi and self._bin_has_clip(target_bin, existing_mpi.GetUniqueId())
                may_archive = conflict_policy == "archive" or (
                    conflict_policy in {"archive_owned", "replace_owned"} and owns == ex_id
                )
                if not in_target or not may_archive:
                    raise ResolveConnectionError(f"目标时间线「{final_name}」已存在。请确认归档方式或更改输出命名。")
                archived_as = f"旧_{final_name}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

            prior_folder = mp.GetCurrentFolder()
            prior_timeline = project.GetCurrentTimeline()
            previous_ids = {
                item.GetUniqueId()
                for i in range(1, int(project.GetTimelineCount() or 0) + 1)
                if (item := project.GetTimelineByIndex(i)) is not None
            }
            imported = None
            archived = False
            try:
                if not mp.SetCurrentFolder(target_bin):
                    raise ResolveConnectionError(f"无法定位媒体夹「{target_bin_name}」。")
                staging_name = f"tmp_rk_{uuid.uuid4().hex[:12]}"
                imported = mp.ImportTimelineFromFile(str(drt_path), {"timelineName": staging_name})
                if imported is None:
                    raise ResolveConnectionError("Resolve 无法导入处理后的 DRT。")
                if not imported.GetUniqueId() or imported.GetUniqueId() in previous_ids:
                    imported = None
                    raise ResolveConnectionError("Resolve 未返回新导入的时间线 ID。")
                if imported.GetName() != staging_name:
                    imported.SetName(staging_name)
                    if imported.GetName() != staging_name:
                        raise ResolveConnectionError("无法命名待验收的暂存时间线。")
                mpi = imported.GetMediaPoolItem()
                if mpi is None:
                    raise ResolveConnectionError("导入的时间线缺少媒体池条目。")
                if not self._bin_has_clip(target_bin, mpi.GetUniqueId()):
                    if not mp.MoveClips([mpi], target_bin) or not self._bin_has_clip(target_bin, mpi.GetUniqueId()):
                        raise ResolveConnectionError(f"导入结果无法放入媒体夹「{target_bin_name}」。")
                if use_custom_settings is not None:
                    setting = str(use_custom_settings)
                    if str(imported.GetSetting("useCustomSettings")) != setting:
                        imported.SetSetting("useCustomSettings", setting)
                        if str(imported.GetSetting("useCustomSettings")) != setting:
                            raise ResolveConnectionError("导入后无法还原时间线的自定义设置。")
                if not project.SetCurrentTimeline(imported):
                    raise ResolveConnectionError("无法读取新导入的时间线。")
                if episode:
                    if self.current_project_id() != project_id:
                        raise ResolveConnectionError("回导后 Resolve 工程已切换。")
                    self._route_drt_media(mp, imported, target_bin, episode, previous_media, overlay_path, created_bins)
                    if not self._bin_has_clip(target_bin, mpi.GetUniqueId()):
                        raise ResolveConnectionError("归档关联素材后未找到目标时间线。")
                verified = verify(imported) if verify else None
                if self.current_project_id() != project_id:
                    raise ResolveConnectionError("验收过程中 Resolve 工程已切换。")
                if archived_as:
                    existing.SetName(archived_as)
                    archived = existing.GetName() == archived_as
                    if not archived:
                        raise ResolveConnectionError(f"无法归档旧时间线「{final_name}」。")
                imported.SetName(final_name)
                if imported.GetName() != final_name:
                    raise ResolveConnectionError(f"无法命名输出时间线「{final_name}」。")
                if not resolve.GetProjectManager().SaveProject():
                    raise ResolveConnectionError("Resolve 未能保存当前工程。")
                return {
                    "timeline": imported,
                    "timeline_id": imported.GetUniqueId(),
                    "timeline_name": final_name,
                    "bin_name": target_bin_name,
                    "archived_previous_as": archived_as,
                    "verification": verified,
                }
            except Exception as exc:
                cleanup = []
                if imported is not None and not mp.DeleteTimelines([imported]):
                    cleanup.append(f"暂存时间线「{imported.GetName()}」还在工程中")
                if archived:
                    existing.SetName(final_name)
                    if existing.GetName() != final_name:
                        cleanup.append(f"旧时间线可在「{archived_as}」找到")
                if created_bins and prior_folder:
                    mp.SetCurrentFolder(prior_folder)
                for folder in created_bins:
                    if folder.GetClipList() == [] and folder.GetSubFolderList() == []:
                        if not mp.DeleteFolders([folder]):
                            cleanup.append(f"新增空媒体夹「{folder.GetName()}」未能清理")
                if cleanup:
                    raise ResolveConnectionError(f"{exc}。{'。'.join(cleanup)}。") from exc
                raise
            finally:
                if prior_timeline:
                    project.SetCurrentTimeline(prior_timeline)
                if prior_folder:
                    mp.SetCurrentFolder(prior_folder)

    @staticmethod
    def _bin_has_clip(folder: Any, clip_id: str) -> bool:
        return any(clip.GetUniqueId() == clip_id for clip in (folder.GetClipList() or []))

    def delete_timeline_by_id(self, tl_id: str) -> bool:
        with self._lock:
            _, project, mp = self.connect()
            tl = self._find_timeline_obj(project, tl_id=tl_id)
            if tl is None:
                return False
            return bool(mp.DeleteTimelines([tl]))

    def save_project(self) -> bool:
        with self._lock:
            resolve, _, _ = self.connect()
            pm = resolve.GetProjectManager()
            return bool(pm.SaveProject())
