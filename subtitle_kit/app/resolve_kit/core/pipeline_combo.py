"""Run the tailframe stage against the verified subtitle output."""

from pathlib import Path
from typing import Any

from ..config import EndFrameDefaults
from .pipeline_endframe import plan_endframe
from .resolve_bridge import ResolveBridge


def plan_subtitled_endframe(
    bridge: ResolveBridge,
    subtitle_result: dict[str, Any],
    defaults: EndFrameDefaults,
    *,
    thumb_dir: Path,
    frame_offset: int = 0,
    overlay_media_pool_id: str | None = None,
) -> dict[str, Any]:
    output_id = subtitle_result.get("timeline_id")
    if not output_id:
        raise ValueError("字幕结果缺少已验收的时间线 ID。")
    return plan_endframe(
        bridge, output_id, defaults, frame_offset=frame_offset,
        thumb_dir=thumb_dir, overlay_media_pool_id=overlay_media_pool_id,
    )
