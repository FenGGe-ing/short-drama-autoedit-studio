"""Find linked secondary production audio covering gaps in the selected A1 edits."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import ntpath
import os
from pathlib import Path
import re


_BACKGROUND = re.compile(
    r"背景[声音乐]|配乐|音乐|音效|环境[声音]|拟音|"
    r"(?<![a-z])(?:music|bgm|sfx|fx|effects|background|ambien(?:ce|t)|foley)(?![a-z])",
    re.I,
)


def _active(row):
    return row.get("enabled", True) and not row.get("muted") and not row.get("mute")


def _path(path):
    return ntpath.normcase(ntpath.normpath(str(path))) if path else ""


def _continuous(previous, current, fps):
    if (previous["end"] != current["start"] or previous["media_id"] != current["media_id"]
            or _path(previous["file_path"]) != _path(current["file_path"])):
        return False
    # Two neighboring cuts of the same take can also be a deliberate jump.
    # Only stitch when the source clock follows through the edit.
    rate = float(previous.get("speed") or 1)
    if rate > 10:
        rate /= 100
    expected = previous["src_start_sec"] + (previous["end"] - previous["start"]) * rate / fps
    return abs(current["src_start_sec"] - expected) <= 1 / fps + 1e-9


def linked_windows(source, timeline, primary_clips, extra_clips) -> list[dict]:
    """Return half-open relative frame windows with the original A2 clip records.

    Called only for automatic A1 selection. Resolve exposes link counts, not
    pair identities, so require links on both sides plus an overlapping enabled
    video edit of the same pool item. Keep L/J cut handles for later ASR checks.
    """
    origin = timeline["start_frame"]
    length = timeline["duration"]
    fps = timeline["fps"]
    secondary = next((t for t in source.get("audio_tracks", ()) if int(t["index"]) == 2), None)
    if not secondary or not _active(secondary) or _BACKGROUND.search(secondary.get("name") or ""):
        return []

    video = defaultdict(list)
    for track in source.get("video_tracks", ()):
        if not _active(track):
            continue
        for item in track.get("clips") or ():
            media = item.get("media_pool_id")
            if media and _active(item) and (item.get("linked_count") or 0) > 0:
                video[str(media)].append((item["start"] - origin, item["end"] - origin))

    linked = set()
    for item in secondary.get("clips") or ():
        media = str(item.get("media_pool_id") or "")
        if (not _active(item) or (item.get("linked_count") or 0) <= 0 or media not in video
                or _BACKGROUND.search(item.get("name") or "")):
            continue
        start, end = item["start"] - origin, item["end"] - origin
        if any(max(start, a, 0) < min(end, b, length) for a, b in video[media]):
            linked.add((start, end, media, _path(item.get("file_path"))))
    if not linked:
        return []

    # A1 coverage is the union, including nested and abutting clips.
    covered = []
    for a, b in sorted((max(0, c["start"]), min(length, c["end"])) for c in primary_clips
                       if c["track"] == "A1" and _active(c)):
        if a >= b:
            continue
        if covered and a <= covered[-1][1]:
            covered[-1][1] = max(covered[-1][1], b)
        else:
            covered.append([a, b])
    ends = [b for _, b in covered]

    def gaps(start, end):
        result = []
        index = bisect_right(ends, start)
        while index < len(covered) and covered[index][0] < end:
            a, b = covered[index]
            if start < a:
                result.append([start, a])
            start = max(start, b)
            index += 1
        if start < end:
            result.append([start, end])
        return result

    windows = []
    seen = set()
    readable = {}
    for clip in sorted(extra_clips, key=lambda c: (c["start"], c["end"])):
        if clip["track"] != "A2" or not _active(clip):
            continue
        path = clip.get("file_path")
        key = (clip["start"], clip["end"], clip.get("media_id"), _path(path))
        if not path or key not in linked or key in seen:
            continue
        start, end = max(0, clip["start"]), min(length, clip["end"])
        holes = gaps(start, end)
        if not holes:
            continue
        if path not in readable:
            readable[path] = Path(path).is_file() and os.access(path, os.R_OK)
        if not readable[path]:
            continue
        seen.add(key)
        if windows and _continuous(windows[-1]["clips"][-1], clip, fps):
            window = windows[-1]
            window["end"] = end
            window["clips"].append(clip)
            if window["holes"][-1][1] == holes[0][0]:
                window["holes"][-1][1] = holes.pop(0)[1]
            window["holes"].extend(holes)
        else:
            windows.append({"start": start, "end": end, "clips": [clip], "holes": holes})
    return windows
