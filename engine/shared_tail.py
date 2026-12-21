"""Select a root-level tail MOV by file identity and verified source frame properties."""
import math
import os
from pathlib import Path


def _tail_uid(entry):
    value = entry and entry.GetUniqueId()
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("无法确认尾帧素材或所在媒体夹的身份。")
    return value


def _verify_tail_aliases(items, source):
    # DRT re-import can create another pool ID for the same MOV. Require
    # positive evidence for every entry, including a reported source start.
    signatures = set()
    for item in items:
        _tail_uid(item)
        props = item.GetClipProperty()
        try:
            path = Path(props["File Path"])
            fps = float(str(props["FPS"]))
            frames = int(str(props["Frames"]))
            start = int(str(props["Start"]))
            if not path.is_absolute() or Path(os.path.normpath(path)) != source or not source.samefile(path):
                raise RuntimeError("工程中有多个不同来源的「尾帧.mov」，请在「素材与模板」明确指定尾帧文件。")
            stat = path.stat()
            if not math.isfinite(fps) or fps <= 0 or frames <= 0 or start < 0 or stat.st_size <= 0:
                raise ValueError
            signatures.add((fps, frames, start, stat.st_size, stat.st_mtime_ns))
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise RuntimeError("无法核实尾帧重复素材的文件、帧率、帧数或源起帧，请核对后明确指定尾帧文件。") from error
    if len(signatures) != 1:
        raise RuntimeError("尾帧重复素材的文件或源帧属性不一致，请先核对。")


def _root_tail_id(root, source):
    matches = []
    for item in root.GetClipList() or []:
        path = item.GetClipProperty("File Path")
        if path and Path(path).is_absolute() and Path(path).resolve() == source:
            matches.append(item)
    if len(matches) > 1:
        _verify_tail_aliases(matches, source)
    return min((_tail_uid(item) for item in matches), default=None)
