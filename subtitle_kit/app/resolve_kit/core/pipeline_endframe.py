"""Plan and verify an editable Resolve end frame on a timeline copy."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..config import DATA_DIR, EndFrameDefaults, make_session_temp_dir, resolve_workdir
from ..engines import asr_verify_tool, patch_drt_endframe
from .resolve_bridge import ResolveBridge, ResolveConnectionError, SaveUnconfirmed, _Selection, activate_timeline
from .script_parser import workspace_episode
from .timeline_capture import capture_timeline_frame, image_digest, png_size


_MUSIC_CATEGORIES = {"bgm", "music", "soundtrack", "音乐", "背景音乐", "原声音乐", "配乐"}
_MUSIC_NAME = re.compile(
    r"(?:^|[\s_.(\[（-])(?:bgm|music|soundtrack)(?=$|[\s_.()\[\]（）-]|\d)"
    r"|^(?:背景音乐|原声音乐|音乐|配乐)(?=$|[\s_.()\[\]（）-]|\d)",
    re.I,
)
_TRANSFORM_KEYS = (
    "Pan", "Tilt", "RotationAngle", "AnchorPointX", "AnchorPointY", "Pitch", "Yaw",
    "FlipX", "FlipY", "CropLeft", "CropRight", "CropTop", "CropBottom", "CropSoftness",
    "CropRetain", "Distortion", "Scaling", "ResizeFilter", "TransformEnabled", "CroppingEnabled",
    "CompositeMode", "Opacity", "CompositeEnabled", "LensCorrectionEnabled",
)


def compute_endframe_timing(
    fps: float,
    overlay_src_frames: int,
    overlay_fps: float,
    pre_roll_sec: float = 0.88,
    bgm_fade_mult: float = 1.5,
    freeze_duration_override: int | None = None,
) -> dict[str, int]:
    """Translate the full overlay and each duration to timeline frames."""
    overlay_fps = overlay_fps or fps
    if (
        not all(math.isfinite(v) for v in (fps, overlay_fps, pre_roll_sec, bgm_fade_mult))
        or fps <= 0 or overlay_fps <= 0 or overlay_src_frames <= 0
        or pre_roll_sec < 0 or bgm_fade_mult < 0
    ):
        raise ValueError("尾帧素材帧率、长度或尾帧时间设置无效。")
    pre_roll = round(pre_roll_sec * fps)
    overlay_tl_frames = max(1, round(overlay_src_frames * fps / overlay_fps))
    freeze_duration = overlay_tl_frames - pre_roll
    if freeze_duration_override is not None:
        freeze_duration = freeze_duration_override
    return {
        "pre_roll": pre_roll,
        "overlay_tl_frames": overlay_tl_frames,
        "freeze_duration": freeze_duration,
        "fade_out_frames": math.floor(overlay_tl_frames * bgm_fade_mult + 0.5),
    }


def _probe_tail_frames_ffmpeg(
    ffmpeg_bin: str,
    file_path: str,
    frame_index: int,
    clip_fps: float,
    thumb_out: Path | None,
    *,
    first_source_index: int = 0,
) -> dict[str, Any]:
    """Decode the selected source frame and up to four earlier frames in the trim."""
    if not ffmpeg_bin or not file_path or not Path(file_path).is_file():
        return {"checked": False, "reason": "missing_ffmpeg_or_media"}

    count = min(5, frame_index - first_source_index + 1)
    frame_size = 160 * 90

    def decode(first_frame: int, n: int, filters: str, output: list[str]):
        # Seek just before the media timestamp to avoid rounding past it in FFmpeg.
        seek = max(0.0, (first_frame - 0.25) / clip_fps)
        cmd = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{seek:.9f}", "-i", file_path, "-map", "0:v:0", "-an", "-sn", "-dn",
            "-frames:v", str(n), "-vf", filters, "-fps_mode", "passthrough",
            "-threads:v", "1", *output,
        ]
        return subprocess.run(
            cmd, capture_output=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    try:
        probe = decode(frame_index - count + 1, count, "scale=160:90,format=gray", ["-f", "rawvideo", "pipe:1"])
    except (OSError, subprocess.TimeoutExpired):
        return {"checked": False, "reason": "ffmpeg_unavailable"}
    if probe.returncode or len(probe.stdout) != count * frame_size:
        return {"checked": False, "reason": "could_not_decode_selected_frame"}

    luma_stats = []
    for offset in range(0, len(probe.stdout), frame_size):
        pixels = probe.stdout[offset:offset + frame_size]
        mean = sum(pixels) / frame_size
        variance = sum(pixel * pixel for pixel in pixels) / frame_size - mean * mean
        luma_stats.append((mean, math.sqrt(max(0.0, variance))))

    mean, deviation = luma_stats[-1]
    warning = mean < 14.0 or deviation < 8.0
    recommended_offset = 0
    if warning:
        recommended_offset = next((
            i for i, (previous_mean, previous_deviation) in enumerate(reversed(luma_stats[:-1]), 1)
            if previous_mean >= 14.0 and previous_deviation >= 8.0
        ), 0)

    thumbnail_path = ""
    if thumb_out is not None:
        thumb_out.parent.mkdir(parents=True, exist_ok=True)
        draft = thumb_out.with_name(f".{thumb_out.stem}_{uuid.uuid4().hex}.jpg")
        try:
            made = decode(frame_index, 1, "scale=480:-2", ["-q:v", "4", str(draft)])
            if made.returncode == 0 and draft.is_file() and draft.stat().st_size:
                draft.replace(thumb_out)
                thumbnail_path = str(thumb_out)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            draft.unlink(missing_ok=True)

    return {
        "checked": True,
        "luma_mean": round(mean, 2),
        "luma_std": round(deviation, 2),
        "black_frame_warning": warning,
        "recommended_offset": recommended_offset,
        "thumbnail_path": thumbnail_path,
    }


def _speed(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, dict):
        value = value.get("Percentage")
    return default if value is None else float(value)


def _overlaps(clip: dict, start: int, end: int) -> bool:
    return clip["start"] < end and clip["end"] > start


def _available_track(track: dict | None, start: int, end: int, *, stereo: bool = False) -> bool:
    if track is None:
        return True
    return (
        track["enabled"] and not track.get("locked")
        and (not stereo or (track.get("subtype") or "").casefold() in ("", "stereo"))
        and not any(_overlaps(clip, start, end) for clip in track["clips"])
    )


def _free_track(
    tracks: dict[int, dict], minimum: int, start: int, end: int, *, stereo: bool = False,
) -> int:
    return next(idx for idx in range(minimum, max(minimum, max(tracks, default=0) + 1) + 1)
                if _available_track(tracks.get(idx), start, end, stereo=stereo))


def _timeline_revision(meta: dict) -> str:
    data = {k: meta.get(k) for k in ("id", "name", "project_id", "fps", "start_frame", "end_frame", "use_custom_settings")}
    for fields in ("video_tracks", "audio_tracks", "subtitle_tracks"):
        data[fields] = [
            {**track, "clips": sorted(track["clips"], key=lambda c: (c["start"], c["end"], c.get("id") or ""))}
            for track in sorted(meta[fields], key=lambda track: track["index"])
        ]
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _read_tail_time_map(bridge: ResolveBridge, tl_id: str, project_id: str, clip: dict, track: int) -> str:
    with resolve_workdir("tail_map_") as work:
        path = bridge.export_timeline_drt(tl_id, work / "timing.drt", expected_project_id=project_id)
        try:
            return patch_drt_endframe.read_video_time_map(
                path, track, clip["start"], name=clip["name"], file_path=clip["file_path"],
            )
        except (ValueError, OSError) as exc:
            raise ResolveConnectionError(f"无法核对片尾片段「{clip['name']}」的时间图。{exc}") from exc


def _uses_timeline_frame(clip: dict, time_map: str, fps: float, interpolation: Any) -> bool:
    # Missing speed is not evidence that the timeline advances frame for frame.
    # Use the actual displayed frame for uncertain clocks as well as retimes.
    try:
        speed = _speed(clip.get("speed"))
    except (ValueError, TypeError, OverflowError):
        return True
    if speed != 100 or not patch_drt_endframe.is_regular_time_map(time_map):
        return True
    clip_fps = clip.get("clip_fps")
    # Decimal SDK frame rates can be rounded, and a non-zero media start
    # may be expressed either in the file's clock or in clip-local frames.
    if (not clip_fps or clip_fps <= 0 or not float(clip_fps).is_integer()
            or not float(fps).is_integer() or clip.get("clip_start_frame")):
        return True
    first, last = clip.get("source_start_frame"), clip.get("source_end_frame")
    if first is None or last is None or first < 0 or last < first:
        return True
    source_time = clip.get("source_start_time")
    if source_time is not None and not math.isclose(source_time * clip_fps, first, rel_tol=0, abs_tol=1e-6):
        return True
    # Even for nearest-frame conversion, require agreement with Resolve's
    # source endpoints before attempting a zero-speed video seed.
    ticks = clip["end"] - clip["start"] - 1
    visible_last = first + ticks * int(clip_fps) // int(fps)
    if ticks < 0 or (clip.get("clip_frames") is not None and visible_last >= clip["clip_frames"]):
        return True
    if last != visible_last:
        # The same constant-speed range may end inclusively in an imported
        # FCPXML, but exclusively when created by AppendToTimeline. Never use
        # that one-past-the-end value as an image or as a general tolerance.
        if (clip_fps != fps or last != visible_last + 1 or source_time is None
                or clip.get("duration") != ticks + 1):
            return True
        source_out = clip.get("source_end_time")
        if source_out is not None:
            if not math.isclose((source_out - source_time) * fps, ticks + 1, rel_tol=0, abs_tol=1e-6):
                return True
        elif clip.get("clip_frames") is None:
            return True
    if clip_fps == fps:
        return False
    process = (clip.get("properties") or {}).get("RetimeProcess", 0)
    project_process = re.sub(r"[^a-z]", "", str(interpolation).casefold())
    blends = process in (2, 3) or process in (0, None) and project_process in {"frameblend", "opticalflow"}
    return blends or source_time is None


def _record_frame(freeze: int, clip_start: int, offset: int) -> int:
    if type(offset) is not int or offset < 0 or freeze - 1 - offset < clip_start:
        raise ValueError("前移帧数超出了正片最后一个剪辑片段。")
    return freeze - 1 - offset


def _source_position(clip: dict, timeline_fps: float, frame_offset: int) -> tuple[int, int, float, float]:
    clip_fps = float(clip.get("clip_fps") or timeline_fps)
    if not math.isfinite(clip_fps) or clip_fps <= 0:
        raise ResolveConnectionError(f"无法读取片段「{clip['name']}」的源帧率。")
    clip_first = int(clip.get("clip_start_frame") or 0)
    source_start = clip.get("source_start_frame")
    source_time = clip.get("source_start_time")
    if source_time is None and source_start is not None and math.isclose(clip_fps, timeline_fps):
        source_time = (source_start - clip_first) / clip_fps
    if source_time is None or not math.isfinite(source_time):
        raise ResolveConnectionError(f"无法读取片段「{clip['name']}」的准确源入点。")
    if (
        clip_first and source_start is not None
        and abs(source_time * clip_fps - source_start) < 0.5
    ):
        source_time -= clip_first / clip_fps
    if source_time < -1e-6:
        raise ResolveConnectionError(f"片段「{clip['name']}」的源入点超出素材范围。")
    source_time = max(0.0, source_time)

    speed = _speed(clip.get("speed"), 100.0)
    if speed not in (0.0, 100.0):
        raise ResolveConnectionError(f"片段「{clip['name']}」有变速，无法可靠定位它的最后一帧。")
    duration = clip["end"] - clip["start"]
    last_time = source_time + ((duration - 1) / timeline_fps if speed else 0)
    first_index = math.floor(source_time * clip_fps + 1e-6)
    last_index = math.floor(last_time * clip_fps + 1e-6)
    # The UI offset counts displayed frames, not source frames. Convert
    # only after moving the playhead, especially for 30/25 or 50/25.
    selected = _record_frame(clip["end"], clip["start"], frame_offset)
    selected_time = source_time + ((selected - clip["start"]) / timeline_fps if speed else 0)
    selected_index = math.floor(selected_time * clip_fps + 1e-6)
    frames = clip.get("clip_frames")
    source_end = clip.get("source_end_frame")
    if (
        duration < 1 or (frames is not None and last_index >= frames)
        or (source_end is not None and clip_first + last_index > source_end)
    ):
        raise ResolveConnectionError(f"片段「{clip['name']}」的源时码与最后可见帧不一致。")
    if selected_index < first_index:
        raise ValueError("前移帧数超出了正片最后一个剪辑片段。")

    # Store a time inside the selected media frame even when its PTS is rounded.
    frame_time = selected_index / clip_fps
    epsilon = min(1e-7, 0.125 / clip_fps)
    time_to_hold = min(
        (selected_index + 1) / clip_fps - epsilon,
        max(frame_time + epsilon, selected_time),
    )
    return selected_index + clip_first, first_index, clip_fps, time_to_hold


def _looks_like_music(track: dict, clip: dict) -> bool:
    directory_parts = re.split(r"[/\\]+", clip.get("file_path", ""))[:-1]
    bin_parts = re.split(r"[/\\]+", clip.get("bin_path", ""))
    labels = {part.strip().casefold() for part in [*directory_parts, *bin_parts, track.get("name") or ""]}
    return bool(labels & _MUSIC_CATEGORIES or _MUSIC_NAME.search(clip.get("name") or ""))


def _bgm_plan(meta: dict, tracks: list[int], freeze: int, end: int, fade: int, warnings: list[str]) -> list[dict]:
    planned = []
    for track in meta["audio_tracks"]:
        index = track["index"]
        if not track["enabled"] or (tracks and index not in tracks):
            continue
        for clip in track["clips"]:
            start, old_end = clip["start"], clip["end"]
            if not clip["enabled"] or not start <= freeze - 1 < old_end:
                continue
            if not tracks and not _looks_like_music(track, clip):
                continue

            extension = end - old_end
            fades = clip.get("fades") or {}
            orig_fade_in = float(fades.get("FadeIn", 0.0) or 0.0)
            locked_or_linked = track.get("locked") or clip.get("linked_count")
            if locked_or_linked or not clip.get("media_pool_id") or _speed(clip.get("speed"), 100.0) != 100.0:
                warnings.append(f"A{index}「{clip['name']}」有锁定、链接或变速，保留原音乐。")
                continue
            if extension < 0:
                continue
            source_frames = clip.get("clip_frames")
            source_end = clip.get("source_end_frame")
            source_required = math.ceil(extension * (clip.get("clip_fps") or meta["fps"]) / meta["fps"] - 1e-8)
            source_room = None
            if source_frames is not None and source_end is not None:
                source_room = int(clip.get("clip_start_frame") or 0) + source_frames - source_end
            right_offset = clip.get("right_offset")
            if extension and (
                (right_offset is None and source_room is None)
                or (right_offset is not None and right_offset < extension)
                or (source_room is not None and source_room < source_required)
                or any(other is not clip and _overlaps(other, old_end, end) for other in track["clips"])
            ):
                warnings.append(f"A{index}「{clip['name']}」右侧素材或轨道空间不足，保留原音乐。")
                continue
            duration = end - start
            if fade + orig_fade_in > duration:
                warnings.append(f"A{index}「{clip['name']}」太短，无法同时保留原淡入并应用尾帧淡出。")
                continue
            planned.append({
                "track": index, "name": clip["name"], "source_id": clip.get("id"),
                "media_pool_id": clip["media_pool_id"], "file_path": clip.get("file_path", ""),
                "start": start, "end": old_end, "duration": old_end - start,
                "new_duration": duration, "target_end": end,
                "source_start_frame": clip.get("source_start_frame"),
                "source_end_frame": source_end,
                "orig_fade_in": orig_fade_in, "orig_fade_out": float(fades.get("FadeOut", 0.0) or 0.0),
                "target_fade_out": float(fade),
            })
    return planned


def _media_revision(info: dict) -> list:
    file_path = info.get("file_path", "")
    try:
        stat = Path(file_path).stat() if file_path else None
    except OSError:
        stat = None
    return [
        info["media_pool_id"], file_path, info.get("fps"), info.get("frames"), info.get("start_frame"),
        [stat.st_size, stat.st_mtime_ns] if stat is not None else None,
    ]


def plan_endframe(
    bridge: ResolveBridge,
    tl_id: str,
    defaults: EndFrameDefaults | None = None,
    overlay_media_pool_id: str | None = None,
    overlay_path: list[str] | None = None,
    frame_offset: int = 0,
    thumb_dir: Path | None = None,
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    defaults = defaults or EndFrameDefaults()
    if type(frame_offset) is not int or frame_offset < 0:
        raise ValueError("前移帧数必须是非负整数。")
    meta = bridge.inspect_timeline(tl_id)
    fps = float(meta["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ResolveConnectionError("无法读取时间线的准确帧率。")
    video_tracks = {track["index"]: track for track in meta["video_tracks"]}
    audio_tracks = {track["index"]: track for track in meta["audio_tracks"]}
    visible = [
        (clip["end"], index, clip["start"], clip)
        for index, track in video_tracks.items() if track["enabled"]
        for clip in track["clips"] if clip["enabled"]
    ]
    if not visible:
        raise ResolveConnectionError(f"时间线「{meta['name']}」末尾未找到可用视频片段。")
    freeze = max(row[0] for row in visible)
    ending = [row for row in visible if row[0] == freeze and row[3]["media_pool_id"]]
    if not ending:
        raise ResolveConnectionError("末段还有无法直接定格的视频内容。请确认正片接点后重试。")
    project_id = meta["project_id"]
    _, original_track, _, last_clip = max(ending, key=lambda row: row[1:3])
    time_map = _read_tail_time_map(bridge, tl_id, project_id, last_clip, original_track)
    native_capture = _uses_timeline_frame(last_clip, time_map, fps, meta.get("retime_interpolation"))
    if not native_capture and not last_clip["file_path"]:
        backed = [row for row in ending if row[3]["file_path"]]
        if not backed:
            raise ResolveConnectionError("末段没有可直接定格的源素材，请确认正片接点后重试。")
        _, original_track, _, last_clip = max(backed, key=lambda row: row[1:3])
        time_map = _read_tail_time_map(bridge, tl_id, project_id, last_clip, original_track)
        native_capture = _uses_timeline_frame(last_clip, time_map, fps, meta.get("retime_interpolation"))
    record_frame = _record_frame(freeze, last_clip["start"], frame_offset)
    if native_capture:
        source_frame = first_source_index = clip_fps = hold_time = None
    else:
        source_frame, first_source_index, clip_fps, hold_time = _source_position(last_clip, fps, frame_offset)
    with bridge.project_scope(project_id) as (_, _, media_pool):
        _, overlay = bridge.find_media_pool_clip(
            path_parts=(overlay_path or defaults.overlay_path) if not overlay_media_pool_id else None,
            media_pool_id=overlay_media_pool_id,
            media_pool=media_pool,
        )
        _, source_media = bridge.find_media_pool_clip(media_pool_id=last_clip["media_pool_id"], media_pool=media_pool)

    if not overlay.get("frames") or not overlay.get("fps"):
        raise ResolveConnectionError(f"无法读取尾帧素材「{overlay['name']}」的准确帧数和帧率。")
    timing = compute_endframe_timing(
        fps, overlay["frames"], overlay["fps"],
        defaults.pre_roll_sec, defaults.bgm_fade_mult, defaults.freeze_duration_override,
    )
    pre_roll, duration = timing["pre_roll"], timing["freeze_duration"]
    if duration < 1 or pre_roll + duration != timing["overlay_tl_frames"]:
        raise ValueError("提前量与定格时长之和须等于完整尾帧素材的时间线帧数。")
    overlay_start, common_end = freeze - pre_roll, freeze + duration
    if overlay_start < meta["start_frame"]:
        raise ValueError("尾帧叠层的入点早于时间线起点，请缩短提前量。")
    if any(clip["end"] > common_end for track in [*video_tracks.values(), *audio_tracks.values()]
           for clip in track["clips"]):
        raise ResolveConnectionError("现有音视频超过计划的尾帧出点，请先确认该段是否保留。")

    freeze_track = original_track
    if not _available_track(video_tracks[original_track], freeze, common_end):
        freeze_track = _free_track(video_tracks, max(video_tracks) + 1, freeze, common_end)
    highest_busy = max(
        (index for index, track in video_tracks.items()
         if any(_overlaps(clip, overlay_start, common_end) for clip in track["clips"])),
        default=freeze_track,
    )
    overlay_v_track = _free_track(video_tracks, max(freeze_track, highest_busy) + 1, overlay_start, common_end)
    overlay_a_track = _free_track(audio_tracks, 5, overlay_start, common_end, stereo=True)

    warnings: list[str] = []
    props = last_clip.get("properties") or {}
    base_zx, base_zy = [
        float(props[axis]) if not native_capture and props.get(axis) is not None else 1.0
        for axis in ("ZoomX", "ZoomY")
    ]
    if any(not math.isfinite(z) or z <= 0 for z in (base_zx, base_zy, defaults.zoom_start, defaults.zoom_end)):
        raise ValueError("尾帧缩放值必须是正数。")
    if props.get("DynamicZoomEnabled") and not native_capture:
        warnings.append("末段使用动态缩放，请检查定格接点的构图。")
    bgm = _bgm_plan(meta, defaults.bgm_tracks, freeze, common_end, timing["fade_out_frames"], warnings)

    ffmpeg = ffmpeg_bin or asr_verify_tool.find_ffmpeg(bridge.cfg.ffmpeg_path or None, {})
    thumb = (thumb_dir / f"ef_{uuid.uuid4().hex}.jpg") if thumb_dir is not None else None
    source_media_revision = _media_revision(source_media)
    overlay_revision = _media_revision(overlay)
    capture = None
    source_time = None
    if native_capture:
        asset = (thumb_dir or DATA_DIR / "endframe_stills") / f"ef_still_{uuid.uuid4().hex}.png"
        capture = capture_timeline_frame(bridge, project_id, tl_id, record_frame, fps, asset)
        # The desktop preview has a transport size limit. Keep the full PNG
        # exclusively for the freeze and use the regular JPEG preview in the UI.
        probe = _probe_tail_frames_ffmpeg(ffmpeg or "", capture["path"], 0, fps, thumb)
        probe.update(thumbnail_path=probe.get("thumbnail_path") or capture["path"],
                     timecode=capture["timecode"], frame_source="timeline")
    else:
        frame_index = source_frame - int(last_clip.get("clip_start_frame") or 0)
        source_time = frame_index / clip_fps
        probe = _probe_tail_frames_ffmpeg(
            ffmpeg or "", last_clip["file_path"], frame_index, clip_fps, thumb,
            first_source_index=first_source_index,
        )
    if not probe.get("checked") and native_capture:
        warnings.append("已从时间线取帧，黑场检查不可用，请核对预览。")
    elif not probe.get("checked"):
        warnings.append("未能从源素材解码定格帧，无法核对黑场或预览。")
    elif probe.get("black_frame_warning"):
        text = f"定格帧疑似黑场或淡出残帧（亮度 {probe['luma_mean']}，标准差 {probe['luma_std']}）。"
        if probe["recommended_offset"]:
            text += f"可将源帧再前移 {probe['recommended_offset']} 帧。"
        warnings.append(text)
    elif thumb is not None and not probe.get("thumbnail_path"):
        warnings.append("已检查定格帧，缩略图生成失败。")

    return {
        "project_id": project_id,
        "source_revision": _timeline_revision(meta),
        "retime_digest": hashlib.sha256(time_map.encode("ascii")).hexdigest(),
        "timeline_capture": capture,
        "timeline_id": meta["id"],
        "timeline_name": meta["name"],
        "timeline_start": meta["start_frame"],
        "final_name": f"{defaults.name_prefix}{meta['name']}",
        "target_bin": defaults.target_bin,
        "fps": fps,
        "use_custom_settings": meta["use_custom_settings"],
        "freeze_start": freeze,
        "record_frame": record_frame,
        "freeze_duration": duration,
        "pre_roll": pre_roll,
        "overlay_start": overlay_start,
        "common_end": common_end,
        "zoom_start": round(base_zx * defaults.zoom_start, 6),
        "zoom_end": round(base_zx * defaults.zoom_end, 6),
        "zoom_start_y": round(base_zy * defaults.zoom_start, 6),
        "zoom_end_y": round(base_zy * defaults.zoom_end, 6),
        "frame_offset": frame_offset,
        "freeze_video_track": freeze_track,
        "freeze_source_clip": {
            "name": last_clip["name"], "id": last_clip["id"], "track": original_track, "start": last_clip["start"],
            "media_pool_id": last_clip["media_pool_id"], "media_name": source_media["name"],
            "file_path": last_clip["file_path"], "clip_fps": clip_fps,
            "freeze_src_frame": source_frame, "freeze_src_time_sec": source_time, "hold_time_sec": hold_time,
            "source_media_revision": source_media_revision, "properties": props,
        },
        "overlay_asset": {
            **overlay, "video_track": overlay_v_track, "audio_track": overlay_a_track,
            "tl_frames": timing["overlay_tl_frames"], "media_revision": overlay_revision,
        },
        "bgm_clips": bgm,
        "clamp_subtitles_at": freeze if any(t["clips"] for t in meta["subtitle_tracks"]) else None,
        "frame_probe": probe,
        "warnings": warnings,
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ResolveConnectionError(message)


def _find_item(timeline: Any, kind: str, track: int, start: int, media_id: str, label: str) -> Any:
    def is_target(item):
        if item.GetStart() != start:
            return False
        media = item.GetMediaPoolItem()
        return media is not None and media.GetUniqueId() == media_id

    matches = [item for item in timeline.GetItemListInTrack(kind, track) or [] if is_target(item)]
    _require(len(matches) == 1, f"无法唯一确认「{label}」在 {kind} {track} 第 {start} 帧的条目。")
    return matches[0]


def _overlay_source_frames(item: Any, label: str) -> tuple[int, int]:
    # Resolve reports inclusive source bounds, unlike the timeline out-point.
    bounds = (item.GetSourceStartFrame(), item.GetSourceEndFrame())
    _require(all(type(n) in (int, float) and math.isfinite(n) and n == int(n) for n in bounds)
             and 0 <= bounds[0] <= bounds[1], f"{label} 无法核实源帧范围，实际为 {bounds}。")
    return int(bounds[0]), int(bounds[1])


def _verify_overlay_media(media: Any, overlay: dict, label: str) -> str:
    """A DRT may bind the template to another pool entry for the same file."""
    uid = media.GetUniqueId() if media is not None else None
    _require(bool(uid and overlay.get("media_pool_id")), f"{label} 缺少媒体池 ID。")
    props = media.GetClipProperty() or {}
    path = props.get("File Path") or ""
    context = f"{label}，实际 ID={uid}，文件={path or '未知'}"
    expected = _media_revision(overlay)
    _require(expected == overlay.get("media_revision") and expected[-1] and expected[-1][0] > 0,
             f"{context}。原尾帧素材的预览记录不符、文件不可用或已变动，请重新预览。")
    original = Path(overlay["file_path"])
    actual = Path(path)
    _require(original.is_absolute() and actual.is_absolute()
             and os.path.normcase(os.path.normpath(actual)) == os.path.normcase(os.path.normpath(original)),
             f"{context}。尾帧异源或缺少绝对路径，计划文件={original}。")
    try:
        same_file = actual.is_file() and original.samefile(actual)
    except OSError:
        same_file = False
    _require(same_file, f"{context}。无法确认文件仍是预览使用的尾帧素材。")
    try:
        # In particular, an absent Start is not evidence of source frame zero.
        fps = float(str(props.get("FPS")))
        frames, first = int(str(props.get("Frames"))), int(str(props.get("Start")))
    except (TypeError, ValueError) as exc:
        raise ResolveConnectionError(f"{context}。缺少有效的帧率、总帧数或源起帧。") from exc
    observed = _media_revision(dict(media_pool_id=uid, file_path=path, fps=fps, frames=frames, start_frame=first))
    _require(math.isfinite(fps) and fps > 0 and frames > 0 and first >= 0 and observed[2:] == expected[2:],
             f"{context}。帧率、总帧数、源起帧或文件状态不符，计划 {expected[2:]}，实际 {observed[2:]}。")
    return uid


def _overlay_candidates(timeline: Any, kind: str, track: int, start: int, end: int, overlay: dict) -> str:
    """Read other tracks for diagnostics only. Never choose an item from them."""
    notes = []
    for index in range(1, int(timeline.GetTrackCount(kind) or 0) + 1):
        for item in timeline.GetItemListInTrack(kind, index) or []:
            lo, hi = item.GetStart(), item.GetEnd()
            if index != track and not (lo < end and hi > start):
                continue
            media = item.GetMediaPoolItem()
            if media is None:
                continue
            uid = media.GetUniqueId()
            path = (media.GetClipProperty() or {}).get("File Path")
            if uid == overlay["media_pool_id"] or (path and Path(path) == Path(overlay["file_path"])):
                reason = "轨道错位" if index != track else "帧范围错位"
                notes.append(f"{reason} {kind} {index} [{lo}, {hi}) ID={uid}")
                if len(notes) == 3:
                    break
        if len(notes) == 3:
            break
    return "，".join(notes) or "条目缺失，未发现同源候选"


def _imported_overlay(
    timeline: Any, kind: str, overlay: dict, start: int, end: int, source_frames: tuple[int, int],
) -> tuple[Any, dict]:
    track = overlay[f"{kind}_track"]
    label = "尾帧视频" if kind == "video" else "尾帧音效"
    context = f"「{label}」计划 {kind} {track} [{start}, {end}) ID={overlay['media_pool_id']}"
    # The scratch track was empty across this entire interval. Even a matching
    # ID cannot disambiguate two overlapping items after re-import.
    candidates = []
    for item in timeline.GetItemListInTrack(kind, track) or []:
        lo, hi = item.GetStart(), item.GetEnd()
        if lo < end and hi > start:
            candidates.append((item, lo, hi))
    if not candidates:
        raise ResolveConnectionError(f"{context}。{_overlay_candidates(timeline, kind, track, start, end, overlay)}。")
    if len(candidates) != 1:
        details = []
        for item, lo, hi in candidates[:3]:
            media = item.GetMediaPoolItem()
            details.append(f"[{lo}, {hi}) ID={media.GetUniqueId() if media else '未知'}")
        raise ResolveConnectionError(f"{context}。重复或重叠的候选共 {len(candidates)} 个，{'，'.join(details)}。")
    [(item, lo, hi)] = candidates
    _track_ready(timeline, kind, track)
    media = item.GetMediaPoolItem()
    duration = item.GetDuration()
    if (lo, hi, duration) != (start, end, end - start):
        uid = media.GetUniqueId() if media is not None else None
        raise ResolveConnectionError(f"{context}。帧范围错位，实际 [{lo}, {hi})，长度 {duration}，ID={uid}。")
    uid = _verify_overlay_media(media, overlay, context)
    _require(bool(item.GetClipEnabled()), f"{context}。回导条目未启用，ID={uid}。")
    observed = _overlay_source_frames(item, context)
    _require(observed == source_frames, f"{context}。源帧范围不符，计划 {source_frames}，实际 {observed}，ID={uid}。")
    return item, {"track": track, "timeline_range": [start, end], "source_frames": list(observed),
                  "media_pool_id": uid, "planned_media_pool_id": overlay["media_pool_id"],
                  "match": "media_pool_id" if uid == overlay["media_pool_id"] else "same_file"}


def _track_ready(timeline: Any, kind: str, index: int, *, for_append: bool = False) -> None:
    _require(bool(timeline.GetIsTrackEnabled(kind, index)), f"目标轨 {kind} {index} 未启用。")
    if for_append:
        _require(not timeline.GetIsTrackLocked(kind, index), f"目标轨 {kind} {index} 已锁定。")
    if kind == "audio":
        subtype = timeline.GetTrackSubType(kind, index)
        _require(isinstance(subtype, str) and subtype.casefold() == "stereo", f"目标轨 A{index} 无法保留立体声。")


def _require_range(item: Any, start: int, end: int, label: str) -> None:
    _require(
        (item.GetStart(), item.GetEnd(), item.GetDuration()) == (start, end, end - start)
        and bool(item.GetClipEnabled()),
        f"「{label}」的启用状态或帧范围与计划不符，应为 [{start}, {end})。",
    )


class _FreezeSeedMismatch(ResolveConnectionError):
    """Only a rejected source-video seed can be retried as a captured PNG."""


def _append(
    project: Any, pool: Any, scratch: Any, source: Any, kind: str,
    track: int, start: int, end: int | None, source_start: int, source_end: float, label: str,
    *, freeze_seed: bool = False,
) -> Any:
    activate_timeline(project, scratch)
    _track_ready(scratch, kind, track, for_append=True)
    _require(not any((end is None or item.GetStart() < end) and item.GetEnd() > start
                     for item in scratch.GetItemListInTrack(kind, track) or []),
             f"目标轨 {kind} {track} 与「{label}」的帧范围重叠。")
    appended = pool.AppendToTimeline([{
        "mediaPoolItem": source, "startFrame": source_start, "endFrame": source_end,
        "mediaType": 1 if kind == "video" else 2, "trackIndex": track, "recordFrame": start,
    }]) or []
    if freeze_seed and not appended:
        raise _FreezeSeedMismatch(f"工作副本无法插入选定的第 {source_start} 源帧。")
    _require(len(appended) == 1, f"无法向工作副本插入「{label}」。")
    clip = _find_item(scratch, kind, track, start, source.GetUniqueId(), label)
    _require(clip.GetUniqueId() == appended[0].GetUniqueId(), f"「{label}」未写入计划的工作副本轨道。")
    if freeze_seed and (clip.GetEnd() != end or clip.GetDuration() != 1):
        raise _FreezeSeedMismatch(f"选定的第 {source_start} 源帧未形成单帧定格片段。")
    _require_range(clip, start, end if end is not None else clip.GetEnd(), label)
    return clip


def _linked_ids(clip: Any) -> set[str]:
    return {item.GetUniqueId() for item in clip.GetLinkedItems() or []}


def _set_overlay(timeline: Any, video: Any, audio: Any, screen: int) -> None:
    def video_is_screen():
        return video.GetProperty("CompositeMode") == screen and video.GetProperty("Opacity") == 100.0

    if not video_is_screen():
        _require(bool(video.SetProperties({"CompositeMode": screen, "Opacity": 100.0})), "无法设置尾帧滤色。")
    _require(video_is_screen(), "尾帧叠层的滤色模式或不透明度回读不符。")
    wanted_v, wanted_a = {audio.GetUniqueId()}, {video.GetUniqueId()}
    video_links, audio_links = _linked_ids(video), _linked_ids(audio)
    _require(video_links <= wanted_v and audio_links <= wanted_a, "尾帧叠层带有额外的链接条目。")
    if video_links != wanted_v or audio_links != wanted_a:
        _require(bool(timeline.SetClipsLinked([video, audio], True)), "无法链接尾帧叠层与自带音效。")
    _require(_linked_ids(video) == wanted_v and _linked_ids(audio) == wanted_a, "尾帧音画的双向链接回读不符。")


def _verify_frozen(clip: Any, source_frame: int, freeze: int, end: int, *, seed: bool = False) -> None:
    _require_range(clip, freeze, end, "定格")
    _require(not _linked_ids(clip), "定格视频带有额外的链接条目。")
    actual = (clip.GetSourceStartFrame(), clip.GetSourceEndFrame())
    speed = _speed(clip.GetSpeed())
    if speed != 0.0 or actual != (source_frame, source_frame):
        error = _FreezeSeedMismatch if seed else ResolveConnectionError
        raise error(f"定格应保持第 {source_frame} 源帧、0% 速度，实际源帧 {actual}、速度 {speed}%。")


def _verify_still(timeline: Any, plan: dict, end: int) -> dict:
    """Check a captured PNG, not a video held by a zero-speed time map."""
    capture, info = plan["timeline_capture"], plan["freeze_media"]
    track, freeze = plan["freeze_video_track"], plan["freeze_start"]
    expected_frame = _record_frame(freeze, plan["freeze_source_clip"]["start"], plan["frame_offset"])
    _require(capture.get("timeline_frame") == plan.get("record_frame", expected_frame) == expected_frame,
             "定格底图的时间线取帧位置与预览不符，请重新取帧。")
    # A still can be reported at 100% with virtual source bounds. Unlike a
    # retimed movie it has exactly one image, irrespective of its duration.
    candidates = [item for item in timeline.GetItemListInTrack("video", track) or []
                  if item.GetStart() < end and item.GetEnd() > freeze]
    _require(end > freeze and len(candidates) == 1,
             f"定格图像在 V{track} 的 [{freeze}, {end}) 范围内有 {len(candidates)} 个候选，无法唯一确认。")
    clip = candidates[0]
    _require_range(clip, freeze, end, "定格图像")
    _require(not _linked_ids(clip), "定格图像不应带有额外的链接条目。")
    media = clip.GetMediaPoolItem()
    uid = media.GetUniqueId() if media is not None else None
    _require(bool(uid and info.get("media_pool_id")), "定格图像缺少媒体池 ID。")
    actual = Path(media.GetClipProperty("File Path") or "")
    expected = Path(info["file_path"])
    _require(actual.is_absolute() and expected.is_absolute() and actual.resolve() == expected.resolve()
             and actual.suffix.casefold() == ".png", "回读的定格素材并非预览对应的 PNG。")
    _require(image_digest(actual) == capture["sha256"]
             and png_size(actual) == (capture["width"], capture["height"]),
             "定格图像的内容或分辨率与已确认的预览不一致。")
    return {"track": track, "timeline_range": [freeze, end], "timeline_frame": expected_frame,
            "media_pool_id": uid, "planned_media_pool_id": info["media_pool_id"]}


def _check_source(bridge: ResolveBridge, plan: dict, *, preparing_seed: bool = False) -> None:
    meta = bridge.inspect_timeline(plan["timeline_id"])
    _require(
        _timeline_revision(meta) == plan.get("source_revision"),
        "源时间线在预览后已发生改动，请刷新尾帧预览。",
    )
    info = plan["freeze_source_clip"]
    time_map = _read_tail_time_map(bridge, plan["timeline_id"], plan["project_id"], info, info["track"])
    clip = next((item for track in meta["video_tracks"] if track["index"] == info["track"]
                 for item in track["clips"] if item["id"] == info["id"]), None)
    _require(clip is not None and clip["start"] == info["start"] and clip["end"] == plan["freeze_start"]
             and clip["media_pool_id"] == info["media_pool_id"], "正片最后一个剪辑片段与预览记录不符。")
    record_frame = _record_frame(clip["end"], clip["start"], plan["frame_offset"])
    _require(record_frame == plan.get("record_frame", record_frame), "定格帧与预览位置不一致，请重新预览。")
    if digest := plan.get("retime_digest"):
        _require(hashlib.sha256(time_map.encode("ascii")).hexdigest() == digest,
                 "片尾变速曲线在预览后已改变，请重新取帧。")
    else:
        _require(not _uses_timeline_frame(clip, time_map, plan["fps"], meta.get("retime_interpolation")),
                 "此旧版预览需要从时间线重新取帧，请点重试尾帧。")
    if preparing_seed and not plan.get("timeline_capture") and (
        _uses_timeline_frame(clip, time_map, plan["fps"], meta.get("retime_interpolation"))
        or _source_position(clip, plan["fps"], plan["frame_offset"])[0] != info["freeze_src_frame"]
    ):
        raise _FreezeSeedMismatch("预览的源帧映射与当前时间线显示位置无法一致确认。")


@contextmanager
def _bind_freeze_media(bridge: ResolveBridge, plan: dict):
    capture = plan.get("timeline_capture")
    if not capture:
        yield plan
        return
    preview = Path(capture["path"]).resolve()
    _require(image_digest(preview) == capture["sha256"], "尾帧图像与预览时的底图不一致，请重试尾帧。")
    # A published timeline keeps its own link to the exact preview image.
    # Adjusting or clearing the preview can then never take a published still offline.
    path = preview.parent / "定格素材" / preview.name
    with bridge.project_scope(plan["project_id"]) as (_, project, pool):
        prior = _Selection.capture(plan["project_id"], project, pool)
        root = pool.GetRootFolder()
        episode = workspace_episode(plan["timeline_name"])
        created = []
        owns_media = False
        owns_file = False
        attempted_import = False
        still = None
        try:
            folder = bridge.ensure_bin(episode, created_bins=created, expected_project_id=prior.project_id) if episode else root
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                owns_file = True
                try:
                    os.link(preview, path)
                except OSError:
                    with preview.open("rb") as source, path.open("xb") as destination:
                        shutil.copyfileobj(source, destination)
            _require(image_digest(path) == capture["sha256"], "写回用的定格素材与预览图像不一致。")
            _require(bool(pool.SetCurrentFolder(folder)), "无法选择存放定格图像的媒体夹。")
            still = next((item for item in folder.GetClipList() or []
                          if item.GetClipProperty("File Path") and Path(item.GetClipProperty("File Path")).resolve() == path), None)
            if still is None:
                known = bridge._build_clip_bin_map(pool, strict=True)
                attempted_import = True
                imported = pool.ImportMedia([str(path)]) or []
                if not imported:
                    attempted_import = False
                _require(len(imported) == 1, "Resolve 无法将取帧图像导入为定格素材。")
                still = imported[0]
                owns_media = still.GetUniqueId() not in known
            actual = still.GetClipProperty("File Path")
            _require(bool(actual and Path(actual).resolve() == path), "导入的媒体不是预览时使用的定格图像。")
            _require(bool(still.GetUniqueId() and bridge._bin_has_clip(folder, still.GetUniqueId())),
                     "未能在对应分集媒体夹确认定格图像。")
            # Finish binding before the write transaction. A late folder reset
            # must never turn an already saved output into a failed publication.
            issues = bridge._restore_selection(project, pool, prior)
            _require(not issues, "。".join(issues))
            yield {**plan, "freeze_media": {
                "media_pool_id": still.GetUniqueId(), "media_name": still.GetName(), "file_path": str(path),
                "freeze_src_frame": 0, "hold_time_sec": None,
            }}
        except SaveUnconfirmed:
            # An uncertain output may depend on this still. Keep the file and
            # media-pool item and propagate the original non-retryable state.
            raise
        except Exception as exc:
            issues = bridge._restore_selection(project, pool, prior)
            try:
                _require(bridge.current_project_id() == prior.project_id, "工程已切换，未清理定格素材。")
                removed = False
                if owns_media and still is not None and str(still.GetClipProperty("Usage") or "0") == "0":
                    _require(bridge.current_project_id() == prior.project_id, "工程已切换，未清理定格素材。")
                    removed = bool(pool.DeleteClips([still]))
                    _require(removed, "取帧素材未能从媒体池清理。")
                if owns_file and (removed or not attempted_import and still is None):
                    path.unlink(missing_ok=True)
                    if not any(path.parent.iterdir()):
                        path.parent.rmdir()
                for added in created:
                    if not issues and added.GetClipList() == [] and added.GetSubFolderList() == []:
                        _require(bridge.current_project_id() == prior.project_id, "工程已切换，未清理定格媒体夹。")
                        _require(pool.DeleteFolders([added]), "未能清理定格媒体夹。")
            except Exception as error:
                issues.append(str(error))
            if issues:
                raise ResolveConnectionError(f"{exc}。{'。'.join(issues)}") from exc
            raise


def _freeze_media(plan: dict) -> dict:
    return plan.get("freeze_media") or plan["freeze_source_clip"]


def _export_seed(bridge: ResolveBridge, plan: dict, seed: Path, name: str) -> dict[str, tuple[int, int]]:
    with bridge.project_scope(plan["project_id"]) as (resolve, project, pool):
        _check_source(bridge, plan, preparing_seed=True)
        source_info, overlay = plan["freeze_source_clip"], plan["overlay_asset"]
        source_media, source_now = bridge.find_media_pool_clip(media_pool_id=source_info["media_pool_id"], media_pool=pool)
        overlay_media, overlay_now = bridge.find_media_pool_clip(media_pool_id=overlay["media_pool_id"], media_pool=pool)
        _require(
            _media_revision(source_now) == source_info["source_media_revision"]
            and _media_revision(overlay_now) == overlay["media_revision"],
            "正片或尾帧素材在预览后已发生改动，请刷新尾帧预览。",
        )
        _require(_verify_overlay_media(overlay_media, overlay, "尾帧原素材") == overlay["media_pool_id"],
                 "尾帧原素材的媒体池 ID 已改变，请重新预览。")
        source = bridge._find_timeline_obj(project, tl_id=plan["timeline_id"])
        _require(source is not None, "原时间线已不存在。")
        prior = _Selection.capture(plan["project_id"], project, pool)
        previous_ids = bridge._timeline_ids(project)
        _require({prior.timeline_id, plan['timeline_id']} <= previous_ids, "原时间线不在当前工程中，未开始写入。")
        scratch = None
        failure = None
        try:
            activate_timeline(project, source)
            _require(bridge.current_project_id() == prior.project_id, "工程已切换，未建立工作时间线。")
            candidate = source.DuplicateTimeline(name)
            scratch_id = candidate.GetUniqueId() if candidate else None
            _require(scratch_id and scratch_id not in previous_ids, "无法确认独立的尾帧工作时间线。")
            scratch = candidate
            activate_timeline(project, scratch)
            for kind, target in (("video", overlay["video_track"]), ("audio", overlay["audio_track"])):
                count = int(scratch.GetTrackCount(kind) or 0)
                for expected_count in range(count + 1, target + 1):
                    added = scratch.AddTrack("video") if kind == "video" else scratch.AddTrack("audio", "stereo")
                    _require(bool(added) and scratch.GetTrackCount(kind) == expected_count,
                             f"无法向工作时间线添加 {kind} {expected_count} 轨道。")

            still = plan.get("freeze_media")
            frame = _freeze_media(plan)["freeze_src_frame"]
            freeze = plan["freeze_start"]
            if still:
                still_item, _ = bridge.find_media_pool_clip(media_pool_id=still["media_pool_id"], media_pool=pool)
                frozen = _append(project, pool, scratch, still_item, "video", plan["freeze_video_track"],
                                 freeze, None, frame, frame + 1, "定格图像")
                _verify_still(scratch, plan, frozen.GetEnd())
            else:
                stop = frame + source_info["clip_fps"] / plan["fps"]
                if source_now.get("frames") is not None:
                    stop = min(stop, source_now["start_frame"] + source_now["frames"])
                frozen = _append(project, pool, scratch, source_media, "video", plan["freeze_video_track"],
                                 freeze, freeze + 1, frame, stop, "定格源帧", freeze_seed=True)
                observed = frozen.GetSourceStartFrame()
                if observed != frame:
                    raise _FreezeSeedMismatch(f"工作副本选定第 {frame} 源帧，实际读到 {observed}。")
                if not frozen.SetSpeed({"Percentage": 0.0, "RippleTimeline": False}):
                    raise _FreezeSeedMismatch(f"无法将第 {frame} 源帧定格为 0% 速度。")
                _verify_frozen(frozen, frame, freeze, frozen.GetEnd(), seed=True)

            overlay_src = overlay["start_frame"]
            start, end = plan["overlay_start"], plan["common_end"]
            video = _append(project, pool, scratch, overlay_media, "video", overlay["video_track"],
                            start, end, overlay_src, overlay_src + overlay["frames"], "尾帧视频")
            audio = _append(project, pool, scratch, overlay_media, "audio", overlay["audio_track"],
                            start, end, overlay_src, overlay_src + overlay["frames"], "尾帧音效")
            _set_overlay(scratch, video, audio, resolve.COMPOSITE_SCREEN)
            # Capture both real source ranges before discarding the scratch
            # timeline. Audio and video need not use the same source clock.
            sources = {"video": _overlay_source_frames(video, "工作副本尾帧视频"),
                       "audio": _overlay_source_frames(audio, "工作副本尾帧音效")}
            last = overlay_src + overlay["frames"] - 1
            for kind, (lo, hi) in sources.items():
                _require(overlay_src <= lo <= hi <= last and (
                    overlay["fps"] != plan["fps"] or (lo, hi) == (overlay_src, last)),
                    f"工作副本尾帧 {kind} 源帧范围不符，素材为 {overlay_src}..{last}，实际 {lo}..{hi}。")
            bridge.export_drt(scratch, seed)
            return sources
        except Exception as exc:
            failure = exc
            raise
        finally:
            issues = bridge._restore_selection(project, pool, prior)
            if scratch is not None:
                try:
                    _require(scratch.GetUniqueId() == scratch_id, "工作时间线身份已改变，未清理。")
                    _require(bridge.current_project_id() == prior.project_id, "工程已切换，未清理工作时间线。")
                    pool.DeleteTimelines([scratch])
                    _require(
                        bridge._find_timeline_obj(project, tl_id=scratch_id) is None,
                        f"工作时间线「{name}」未能清理，尾帧结果未保存。",
                    )
                except Exception as error:
                    issues.append(str(error))
            if issues:
                prefix = f"{failure}。" if failure else ""
                raise ResolveConnectionError(prefix + "。".join(issues)) from failure


def _verify_drt(path: Path, plan: dict, patch: dict) -> dict:
    info = _freeze_media(plan)
    return patch_drt_endframe.verify_endframe_drt(
        path,
        freeze_start=plan["freeze_start"],
        freeze_track=plan["freeze_video_track"],
        freeze_name=info.get("media_name"),
        freeze_file_path=info["file_path"],
        expected_duration=plan["freeze_duration"],
        expected_zoom={
            "ZoomX": [plan["zoom_start"], plan["zoom_end"]],
            "ZoomY": [plan["zoom_start_y"], plan["zoom_end_y"]],
        },
        expected_kf_start=patch["kf0"],
        expected_source_time=info["hold_time_sec"],
        bgm_targets=plan["bgm_clips"],
        require_subtitle_cutoff=True,
    )


def _verify_import(
    bridge: ResolveBridge, resolve: Any, source: Any, timeline: Any, plan: dict, patch: dict, readback: Path,
    *, overlay_sources: dict[str, tuple[int, int]] | None = None,
) -> dict:
    start, end, freeze = plan["overlay_start"], plan["common_end"], plan["freeze_start"]
    _require(math.isclose(float(timeline.GetSetting("timelineFrameRate")), plan["fps"], rel_tol=0, abs_tol=1e-6),
             "回导后时间线帧率发生变化。")
    info, overlay = _freeze_media(plan), plan["overlay_asset"]
    if overlay_sources is None:
        first = overlay["start_frame"]
        overlay_sources = dict.fromkeys(("video", "audio"), (first, first + overlay["frames"] - 1))
    video, video_check = _imported_overlay(timeline, "video", overlay, start, end, overlay_sources["video"])
    audio, audio_check = _imported_overlay(timeline, "audio", overlay, start, end, overlay_sources["audio"])
    _require(timeline.GetStartFrame() == plan["timeline_start"] and timeline.GetEndFrame() == end,
             f"时间线的总帧范围回读与尾帧计划不符，实际 [{timeline.GetStartFrame()}, {timeline.GetEndFrame()})。")
    _track_ready(timeline, "video", plan["freeze_video_track"])
    still_check = None
    if plan.get("timeline_capture"):
        still_check = _verify_still(timeline, plan, end)
    else:
        frozen = _find_item(timeline, "video", plan["freeze_video_track"], freeze, info["media_pool_id"], "定格")
        _verify_frozen(frozen, info["freeze_src_frame"], freeze, end)
        source_item = _find_item(source, "video", info["track"], info["start"], info["media_pool_id"], info["name"])
        _require(source_item.GetUniqueId() == info["id"], "原定格片段已被替换。")
        _require(bool(source_item.CopyGrades([frozen])), "无法将源画面的调色复制到定格段。")
        changes = {
            key: info["properties"][key]
            for key in _TRANSFORM_KEYS
            if key in info["properties"] and info["properties"][key] is not None
            and frozen.GetProperty(key) != info["properties"][key]
        }
        if changes:
            _require(bool(frozen.SetProperties(changes)), "无法保留源画面的构图参数。")
            _require(all(frozen.GetProperty(k) == v for k, v in changes.items()), "定格构图参数回读不符。")

    video_id, audio_id = video.GetUniqueId(), audio.GetUniqueId()
    _require(bool(video_id and audio_id and video_id != audio_id),
             "无法唯一确认尾帧视频和音效的时间线条目 ID。")
    _set_overlay(timeline, video, audio, resolve.COMPOSITE_SCREEN)

    music = []
    for bgm in plan["bgm_clips"]:
        track, start_frame = bgm["track"], bgm["start"]
        item = _find_item(timeline, "audio", track, start_frame, bgm["media_pool_id"], bgm["name"])
        _require_range(item, start_frame, end, bgm["name"])
        _require(bool(timeline.GetIsTrackEnabled("audio", track)) and not _linked_ids(item),
                 f"A{track} 背景音乐的启用状态或链接回读不符。")
        actual_source_end = item.GetSourceEndFrame()
        _require(
            (bgm["source_start_frame"] is None or item.GetSourceStartFrame() == bgm["source_start_frame"])
            and (bgm["source_end_frame"] is None or (
                actual_source_end is not None and (
                    actual_source_end > bgm["source_end_frame"] if bgm["end"] < end
                    else actual_source_end == bgm["source_end_frame"]
                )
            )), f"A{track} 背景音乐的源素材范围回读不符。",
        )
        expected = {"FadeIn": bgm["orig_fade_in"], "FadeOut": bgm["target_fade_out"]}
        fades = item.GetFades() or {}
        if fades != expected:
            _require(bool(item.SetFades(expected)), f"A{track} 背景音乐淡出设置失败。")
            fades = item.GetFades() or {}
        _require(all(key in fades and math.isclose(fades[key], value, rel_tol=0, abs_tol=1e-6)
                     for key, value in expected.items()), f"A{track} 背景音乐淡入淡出回读不符。")
        music.append({"track": track, "start": start_frame, "end": end,
                      "fade_in": fades["FadeIn"], "fade_out": fades["FadeOut"]})

    for track in range(1, int(timeline.GetTrackCount("subtitle") or 0) + 1):
        _require(all(item.GetEnd() <= freeze for item in timeline.GetItemListInTrack("subtitle", track) or []),
                 f"字幕轨 S{track} 仍有字幕延续到定格区间。")

    bridge.export_drt(timeline, readback)
    return {
        "timeline_start_frame": int(timeline.GetStartFrame()), "timeline_end_frame": int(timeline.GetEndFrame()),
        "overlay_readback": {"video": video_check, "audio": audio_check},
        **({"still_readback": still_check} if still_check else {}),
        "overlay_linked": True, "overlay_composite_mode": video.GetProperty("CompositeMode"),
        "overlay_opacity": video.GetProperty("Opacity"),
        "bgm_fades_verified": music, "drt_verify": _verify_drt(readback, plan, patch),
    }


def _retry_displayed_frame(
    bridge: ResolveBridge, plan: dict, work_dir: Path, conflict_policy: str,
    owned_tl_id: str | None, reason: str,
) -> dict:
    # _export_seed has already restored the previous timeline and proved the
    # rejected scratch is gone. A cleanup or source failure must never retry.
    with bridge.project_scope(plan["project_id"]):
        _check_source(bridge, plan)
    source = plan["freeze_source_clip"]
    record = _record_frame(plan["freeze_start"], source["start"], plan["frame_offset"])
    output = DATA_DIR / "endframe_stills" / f"ef_still_{uuid.uuid4().hex}.png"
    capture = capture_timeline_frame(
        bridge, plan["project_id"], plan["timeline_id"], record, plan["fps"], output,
    )
    try:
        _require(capture["timeline_frame"] == record and Path(capture["path"]).resolve() == output.resolve(),
                 "重新抓取的画面与计划位置不符，请重新预览尾帧。")
        ffmpeg = asr_verify_tool.find_ffmpeg(bridge.cfg.ffmpeg_path or None, {})
        probe = _probe_tail_frames_ffmpeg(ffmpeg or "", str(output), 0, plan["fps"], None)
        _require(probe.get("checked") and not probe.get("black_frame_warning"),
                 "重新抓取的画面疑似黑场或无法检查，请微调前移帧数后重新预览。")
        # The exported frame already contains the source clip's grade and
        # composition. Keep only the requested freeze zoom, once per axis.
        retry = {**plan, "timeline_capture": capture, "record_frame": record,
                 "warnings": [*plan["warnings"], f"{reason} 已改用时间线 {capture['timecode']} 的可见画面。"]}
        for suffix, axis in (("", "ZoomX"), ("_y", "ZoomY")):
            base = float(source["properties"].get(axis) or 1)
            for key in ("zoom_start" + suffix, "zoom_end" + suffix):
                retry[key] = round(plan[key] / base, 6)
        with _bind_freeze_media(bridge, retry) as bound:
            result = _write_endframe(bridge, bound, work_dir, conflict_policy, owned_tl_id)
        return {**result, "freeze_retry": {"reason": reason, "timeline_frame": record,
                                          "timecode": capture["timecode"], "method": capture["method"]}}
    finally:
        # _bind_freeze_media publishes a separate link under 定格素材.
        # This fallback did not create a user-facing preview.
        try:
            output.unlink(missing_ok=True)
        except OSError:
            # A locked temporary file must not turn a verified save into a
            # failed job, or hide a more important failure during recovery.
            pass


def execute_endframe(
    bridge: ResolveBridge,
    plan: dict[str, Any],
    temp_dir: Path | None = None,
    conflict_policy: str = "refuse",
    owned_tl_id: str | None = None,
) -> dict[str, Any]:
    _require(bool(plan.get("project_id") and plan.get("source_revision")), "请重新生成尾帧预览后再写入。")
    work_dir = make_session_temp_dir("ef_", base=temp_dir).resolve()
    try:
        try:
            with _bind_freeze_media(bridge, plan) as bound:
                return _write_endframe(bridge, bound, work_dir, conflict_policy, owned_tl_id)
        except _FreezeSeedMismatch as exc:
            if plan.get("timeline_capture") or plan.get("freeze_media"):
                raise
            return _retry_displayed_frame(bridge, plan, work_dir, conflict_policy, owned_tl_id, str(exc))
    finally:
        if temp_dir is None:
            shutil.rmtree(work_dir, ignore_errors=True)


def _write_endframe(bridge: ResolveBridge, plan: dict, work_dir: Path, conflict_policy: str, owned_tl_id: str | None) -> dict:
    name = f"tmp_ef_{uuid.uuid4().hex[:8]}"
    seed, patched, readback = [work_dir / f"{filename}.drt" for filename in ("seed", "patched", "checked")]
    overlay_sources = _export_seed(bridge, plan, seed, name)
    info = _freeze_media(plan)
    patch = patch_drt_endframe.patch_endframe_drt(
        seed, patched,
        freeze_start=plan["freeze_start"], freeze_duration=plan["freeze_duration"],
        freeze_track=plan["freeze_video_track"], freeze_name=info.get("media_name"), freeze_file_path=info["file_path"],
        freeze_source_time=info["hold_time_sec"], freeze_is_still=bool(plan.get("timeline_capture")),
        zoom_start=plan["zoom_start"], zoom_end=plan["zoom_end"],
        zoom_start_y=plan["zoom_start_y"], zoom_end_y=plan["zoom_end_y"],
        bgm_extends=plan["bgm_clips"], clamp_subtitles_at=plan["clamp_subtitles_at"],
    )
    _verify_drt(patched, plan, patch)

    with bridge.project_scope(plan["project_id"]) as (resolve, project, _):
        _check_source(bridge, plan)
        original = bridge._find_timeline_obj(project, tl_id=plan["timeline_id"])
        _require(original is not None, "原时间线已不存在。")

        imported = bridge.import_drt_safely(
            patched, plan["target_bin"], plan["final_name"],
            overlay_path=plan["overlay_asset"]["file_path"],
            use_custom_settings=plan["use_custom_settings"], conflict_policy=conflict_policy,
            owned_tl_id=owned_tl_id, expected_project_id=plan["project_id"],
            verify=lambda staged: _verify_import(bridge, resolve, original, staged, plan, patch, readback,
                                                  overlay_sources=overlay_sources),
        )

    return {
        "ok": True, "timeline_id": imported["timeline_id"], "timeline_name": imported["timeline_name"],
        "bin_name": imported["bin_name"], "archived_previous_as": imported.get("archived_previous_as"),
        "drt_patch": patch, "warnings": plan["warnings"], **imported["verification"],
        **({"restore_warning": imported["restore_warning"]} if imported.get("restore_warning") else {}),
    }
