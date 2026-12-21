"""Capture a precise Resolve timeline frame with subtitles disabled on a copy."""

from __future__ import annotations

import hashlib
import re
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from ..config import AppConfig, resolve_workdir
from .resolve_bridge import ResolveBridge, ResolveConnectionError, activate_timeline


_STILL_TIMEOUT = 15
_RENDER_TIMEOUT = 40
_EXPORT_CHILD = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('resolve_kit.core.timeline_capture',run_name='__main__')"
_TC = re.compile(r"(\d{2}):(\d{2}):(\d{2})([:;])(\d{2,3})")


def timeline_timecode(start_tc: str, relative_frame: int, fps: float) -> str:
    match = _TC.fullmatch(start_tc or "")
    if not match or relative_frame < 0:
        raise ResolveConnectionError("无法读取有效的时间线起始时码。")
    hour, minute, second, divider, number = match.groups()
    hour, minute, second, number = map(int, (hour, minute, second, number))
    nominal = round(fps)
    if not nominal or minute >= 60 or second >= 60 or number >= nominal:
        raise ResolveConnectionError("当前时间线的帧率与起始时码不一致。")
    drop = nominal // 15 if divider == ";" else 0
    if drop and nominal not in (30, 60, 120):
        raise ResolveConnectionError("当前掉帧时码的帧率无法定位。")
    minutes = hour * 60 + minute
    frame = ((minutes * 60 + second) * nominal + number) - drop * (minutes - minutes // 10)
    ten_minutes = nominal * 600 - drop * 9
    frame = (frame + relative_frame) % (ten_minutes * 6 * 24)
    if drop:
        blocks, remainder = divmod(frame, ten_minutes)
        frame += drop * (9 * blocks + max(0, (remainder - drop) // (nominal * 60 - drop)))
    seconds, number = divmod(frame, nominal)
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}:{second:02}{divider}{number:02}"


def _at_frame(project: Any, timeline_id: str, timecode: str) -> bool:
    active = project.GetCurrentTimeline()
    return bool(active and active.GetUniqueId() == timeline_id and
                str(active.GetCurrentTimecode()).replace(";", ":") == timecode.replace(";", ":"))


def png_size(path: Path) -> tuple[int, int]:
    try:
        with path.open("rb") as stream:
            head = stream.read(24)
        if head[:16] == b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" and len(head) == 24:
            width, height = struct.unpack(">II", head[16:])
            if width > 0 and height > 0:
                return width, height
    except OSError:
        pass
    raise ResolveConnectionError("Resolve 没有输出可用的定格图像。")


def image_digest(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise ResolveConnectionError("尾帧定格图像已不可读取，请重试尾帧。") from exc


def _export_current(project_id: str, timeline_id: str, timecode: str, path: Path) -> None:
    # Resolve's synchronous exporter runs in a child process so it can be timed out.
    application = Path(__file__).resolve().parents[2]
    try:
        run = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", "-c", _EXPORT_CHILD, str(application),
             project_id, timeline_id, timecode, str(path)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=_STILL_TIMEOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise ResolveConnectionError(f"Resolve 导出当前帧超过 {_STILL_TIMEOUT} 秒。") from exc
    except OSError as exc:
        raise ResolveConnectionError("无法启动 Resolve 当前帧导出进程。") from exc
    if run.returncode:
        detail = run.stderr.strip().splitlines()
        raise ResolveConnectionError(detail[-1] if detail else "Resolve 导出当前帧失败。")
    png_size(path)


def _render_current(project: Any, timeline: Any, frame: int, path: Path) -> None:
    if project.IsRenderingInProgress():
        raise ResolveConnectionError("当前工程正在渲染，请等渲染结束后重试尾帧。")
    formats = project.GetRenderFormats() or {}
    format_name = formats.get("PNG") or next((value for value in formats.values() if value.lower() == "png"), "")
    codecs = (project.GetRenderCodecs(format_name) or {}) if format_name else {}
    codec = next(iter(codecs.values()), "")
    if not codec:
        raise ResolveConnectionError("当前 Resolve 无法渲染 PNG 单帧。")
    preset = f"tmp_tail_{uuid.uuid4().hex}"
    original_mode = project.GetCurrentRenderMode()
    if not project.SaveAsNewRenderPreset(preset):
        raise ResolveConnectionError("无法暂存当前渲染设置，未启动单帧渲染。")

    job = None
    running = False
    try:
        if not project.SetCurrentRenderMode(1) or not project.SetCurrentRenderFormatAndCodec(format_name, codec):
            raise ResolveConnectionError("无法设置 Resolve 的单帧渲染格式。")
        settings = {
            "SelectAllFrames": False, "MarkIn": frame, "MarkOut": frame,
            "TargetDir": str(path.parent), "CustomName": path.stem, "UseUniqueFilenames": False,
            "ExportVideo": True, "ExportAudio": False, "ExportSubtitle": False,
            "UseFullExtents": False, "AddFrameHandles": 0, "DataBurnIn": "None",
            "FormatWidth": int(timeline.GetSetting("timelineResolutionWidth")),
            "FormatHeight": int(timeline.GetSetting("timelineResolutionHeight")),
        }
        if not project.SetRenderSettings(settings):
            raise ResolveConnectionError("Resolve 拒绝了指定帧的渲染范围。")
        job = project.AddRenderJob()
        if not job or not project.StartRendering([job], False):
            raise ResolveConnectionError("无法启动 Resolve 单帧渲染任务。")
        running = True
        deadline = time.monotonic() + _RENDER_TIMEOUT
        while time.monotonic() < deadline:
            status = project.GetRenderJobStatus(job) or {}
            state = str(status.get("JobStatus", "")).casefold()
            if state in {"complete", "completed"}:
                running = False
                break
            if state in {"failed", "cancelled", "canceled"}:
                running = False
                raise ResolveConnectionError("Resolve 报告单帧渲染失败或已取消。")
            time.sleep(0.15)
        if running:
            raise ResolveConnectionError(f"Resolve 单帧渲染超过 {_RENDER_TIMEOUT} 秒。")
        outputs = list(path.parent.glob(f"{path.stem}*.png"))
        if len(outputs) != 1:
            raise ResolveConnectionError("Resolve 未返回唯一的单帧 PNG。")
        if outputs[0] != path:
            outputs[0].replace(path)
        png_size(path)
    finally:
        if running:
            project.StopRendering()
        removed = not job or bool(project.DeleteRenderJob(job))
        restored = bool(project.LoadRenderPreset(preset))
        mode_restored = bool(project.SetCurrentRenderMode(original_mode))
        preset_removed = bool(project.DeleteRenderPreset(preset))
        if not all((removed, restored, mode_restored, preset_removed)):
            message = "单帧渲染结束后未能完整恢复渲染设置或移除测试队列项。"
            if failure := sys.exception():
                message = f"{failure} {message}"
            raise ResolveConnectionError(message)


def capture_timeline_frame(
    bridge: ResolveBridge, project_id: str, timeline_id: str, frame: int, fps: float, output: Path,
) -> dict[str, Any]:
    """Export the displayed timeline frame without burning subtitle tracks into the plate."""
    output = output.resolve()
    with bridge.project_scope(project_id) as (_, project, pool), resolve_workdir("grab_", output.parent) as work:
        if project.IsRenderingInProgress():
            raise ResolveConnectionError("当前工程正在渲染，请等渲染结束后重试尾帧。")
        source = bridge._find_timeline_obj(project, tl_id=timeline_id)
        if source is None or not source.GetStartFrame() <= frame < source.GetEndFrame():
            raise ResolveConnectionError("原时间线或选定的定格帧已不可用。")
        prior = project.GetCurrentTimeline()
        scratch = None
        name = f"tmp_tail_frame_{uuid.uuid4().hex[:12]}"
        try:
            activate_timeline(project, source)
            scratch = source.DuplicateTimeline(name)
            if not scratch or scratch.GetUniqueId() == timeline_id:
                scratch = None
                raise ResolveConnectionError("无法创建用于取帧的时间线副本。")
            activate_timeline(project, scratch)
            for track in range(1, int(scratch.GetTrackCount("subtitle") or 0) + 1):
                if scratch.GetIsTrackEnabled("subtitle", track):
                    scratch.SetTrackEnable("subtitle", track, False)
                    if scratch.GetIsTrackEnabled("subtitle", track):
                        raise ResolveConnectionError(f"无法在取帧副本中隐藏字幕轨 {track}。")
            timecode = timeline_timecode(scratch.GetStartTimecode(), frame - scratch.GetStartFrame(), fps)
            scratch_id = scratch.GetUniqueId()
            if not scratch.SetCurrentTimecode(timecode) or not _at_frame(project, scratch_id, timecode):
                raise ResolveConnectionError(f"Resolve 未能将取帧副本定位到 {timecode}。")
            selected = work / "current.png"
            method = "still"
            try:
                _export_current(project_id, scratch_id, timecode, selected)
            except ResolveConnectionError as direct_error:
                if not _at_frame(project, scratch_id, timecode):
                    raise ResolveConnectionError(f"{direct_error} 取帧副本已离开选定帧。") from direct_error
                selected = work / "single.png"
                method = "render"
                try:
                    _render_current(project, scratch, frame, selected)
                except ResolveConnectionError as render_error:
                    raise ResolveConnectionError(
                        f"时间线 {timecode} 取帧失败。{direct_error} {render_error}"
                    ) from render_error
            width, height = png_size(selected)
            digest = image_digest(selected)
        finally:
            try:
                current = project.GetCurrentTimeline()
                if prior and current and current.GetUniqueId() in (timeline_id, scratch.GetUniqueId() if scratch else None):
                    activate_timeline(project, prior)
            finally:
                if scratch is not None:
                    scratch_id = scratch.GetUniqueId()
                    pool.DeleteTimelines([scratch])
                    if bridge._find_timeline_obj(project, tl_id=scratch_id) is not None:
                        raise ResolveConnectionError(f"取帧副本「{name}」未能自动清理。")
        selected.replace(output)
        return {"path": str(output), "sha256": digest, "timeline_frame": frame, "timecode": timecode,
                "method": method, "width": width, "height": height}


def _child_export(project_id: str, timeline_id: str, timecode: str, path: str) -> None:
    with ResolveBridge(AppConfig()).project_scope(project_id) as (_, project, _):
        if not _at_frame(project, timeline_id, timecode):
            raise ResolveConnectionError("导出时当前时间线或播放头已改变。")
        export = getattr(project, "ExportCurrentFrameAsStill", None)
        if not callable(export) or not export(path):
            raise ResolveConnectionError("Resolve 没有成功导出当前时间线帧。")
        if not _at_frame(project, timeline_id, timecode):
            raise ResolveConnectionError("导出期间当前时间线或播放头已改变。")


if __name__ == "__main__":
    try:
        _child_export(*sys.argv[1:])
    except (ResolveConnectionError, OSError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
