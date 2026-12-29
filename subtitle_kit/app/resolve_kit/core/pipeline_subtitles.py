"""Prepare, review, and write an episode's subtitle track."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import struct
import tempfile
import uuid
import wave
import xml.etree.ElementTree as ET
import zipfile
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..config import (
    RUNTIME_DIR,
    SUBTITLE_DRAFT_TEMPLATE,
    AppConfig,
    LLMSettings,
    ProfileConfig,
    SubtitleDefaults,
    load_fallback_subtitle_preset,
    resolve_workdir,
)
from ..engines import asr_verify_tool as asr
from ..engines import patch_drt_subtitles as drt
from ..engines import subtitle_waveform_tool as waveform
from .linebreak_engine import (
    alignment_text,
    clean_subtitle_text,
    is_inside_word,
    request_llm_correction,
    segment_timed_tokens,
    sentence_punctuation_offsets,
    visual_char_len,
)
from .model_pool import ModelPool
from .recognition_cache import RecognitionCache
from .resolve_bridge import ResolveBridge, ResolveConnectionError
from .script_parser import correct_episode_text, episode_hotwords, organization_references, script_diff
from .reference_context import resolve_reference

SAMPLE_RATE = 16000
STEP_MS = 10
_ALIGN_WINDOW_SEC = 150
_SUBTITLE_SECTION = re.compile(r"<SubtitleTrackVec\s*/>|<SubtitleTrackVec>.*?</SubtitleTrackVec>", re.S)
_CAPTION_REPAIR_CODES = frozenset({"ERR_LEAD_SILENCE", "ERR_SEVERE_TAIL_CLIP"})
_GENERATED_CUE_SOURCES = frozenset({"asr", "script", "llm"})
_DIALOGUE_TRACK = re.compile(
    r"对白|对话|台词|配音|旁白|人声|同期声|原声|"
    r"(?<![a-z])(?:dialog(?:ue)?|speech|voice(?:[\s_-]*over)?|vo|dx|adr)(?![a-z])",
    re.I,
)
_BACKGROUND_TRACK = re.compile(
    r"背景[声音乐]|配乐|音乐|音效|环境[声音]|拟音|"
    r"(?<![a-z])(?:music|bgm|sfx|fx|effects|background|ambien(?:ce|t)|foley)(?![a-z])",
    re.I,
)


def wav_slice(audio_path: str | Path, start_sec: float, duration_sec: float) -> bytes:
    """Read a relative interval from the compact review-audio cache."""
    if not math.isfinite(start_sec) or not math.isfinite(duration_sec) or start_sec < 0 or duration_sec <= 0:
        raise ValueError("音频切片需要有效的起始秒数与正时长。")
    output = io.BytesIO()
    with wave.open(str(audio_path), "rb") as source:
        rate = source.getframerate()
        start = round(min(start_sec, source.getnframes() / rate) * rate)
        source.setpos(start)
        samples = source.readframes(round(min(duration_sec, (source.getnframes() - start) / rate) * rate))
        with wave.open(output, "wb") as target:
            target.setparams(source.getparams())
            target.writeframes(samples)
    return output.getvalue()


def _timeline_metadata(timeline: dict, options: dict) -> dict:
    start = int(timeline["start_frame"])
    end = int(timeline["end_frame"])
    fps = float(timeline["fps"])
    if end <= start or not math.isfinite(fps) or fps <= 0:
        raise ValueError("时间线帧率或长度无效。")
    tracks = timeline.get("subtitle_tracks") or []
    enabled_tracks = [track for track in tracks if track.get("enabled", True)]
    manual_tracks = [track for track in enabled_tracks if track.get("clips")]
    default_track = next(iter(manual_tracks or enabled_tracks or tracks), {"index": 1})["index"]
    target = int(options.get("subtitle_track") or default_track)
    if target < 1 or target > max(1, len(tracks)):
        raise ValueError(f"时间线没有 S{target} 字幕轨。")
    return {
        "id": str(timeline["id"]),
        "project_id": timeline.get("project_id"),
        "name": str(timeline["name"]),
        "fps": fps,
        "start_frame": start,
        "end_frame": end,
        "duration": end - start,
        "subtitle_track": target,
        "use_custom_settings": timeline.get("use_custom_settings"),
    }


def _select_audio_tracks(timeline: dict, options: dict[str, Any]) -> list[dict]:
    tracks = timeline.get("audio_tracks") or []
    enabled = [track for track in tracks if track.get("enabled", True) and not track.get("muted")]
    requested = options.get("audio_tracks")
    if requested is None:
        requested = options.get("dialogue_tracks")
    if requested is None:
        requested = options.get("track_ids")
    if requested is not None:
        indices = {
            int(str(index).strip().lower().removeprefix("a"))
            for index in ([requested] if isinstance(requested, (str, int)) else requested)
        }
        missing = indices - {int(track["index"]) for track in tracks}
        if missing:
            raise ValueError("时间线没有下列对白轨 " + "、".join(f"A{index}" for index in sorted(missing)))
        return [track for track in enabled if int(track["index"]) in indices]

    usable = [
        track for track in sorted(enabled, key=lambda track: int(track["index"]))
        if any(clip.get("enabled", True) and clip.get("file_path") and Path(clip["file_path"]).is_file()
               for clip in track.get("clips") or ())
    ]
    # Generic track names carry no speech information. Mixing every enabled
    # track in that case can feed music and effects into the recognizer.
    dialogue = [track for track in usable if _DIALOGUE_TRACK.search(track.get("name") or "")]
    if dialogue:
        return dialogue
    return [track for track in usable if not _BACKGROUND_TRACK.search(track.get("name") or "")][:1]


def _audio_source_offset(clip: dict, fps: float) -> float:
    # Resolve exposes source time for audio-only media; absolute frame offsets work for AV clips.
    if clip.get("source_start_time") is not None:
        return max(0.0, float(clip["source_start_time"]))
    source_fps = float(clip.get("clip_fps") or fps)
    if clip.get("source_start_frame") is not None:
        offset = int(clip["source_start_frame"]) - int(clip.get("clip_start_frame") or 0)
    else:
        offset = int(clip.get("left_offset") or 0)
    return max(0.0, offset / source_fps)


def _dialogue_clips(tracks: Sequence[dict], timeline: dict) -> tuple[list[dict], list[str]]:
    clips: list[dict] = []
    warnings: list[str] = []
    for track in tracks:
        label = f"A{track['index']}"
        for clip in track.get("clips") or []:
            if not clip.get("enabled", True):
                continue
            start = int(clip["start"]) - timeline["start_frame"]
            end = int(clip["end"]) - timeline["start_frame"]
            if end <= max(0, start) or start >= timeline["duration"]:
                continue
            name = str(clip.get("name") or "")
            speed = clip.get("speed")
            if isinstance(speed, dict):
                speed = speed.get("Percentage", 100.0)
            if speed is not None and speed is not False:
                # GetSpeed returns a percentage, including very slow rates below 10%.
                speed = float(speed)
                if not math.isfinite(speed) or speed <= 0:
                    warnings.append(f"{label}「{name}」的倒放或定格音频无法按正向变速拼接。")
                    continue
                speed /= 100.0
                # The legacy stitcher interprets values above 10 as percentage.
                speed = speed * 100 if speed > 10 else speed
            clips.append({
                "start": start,
                "end": end,
                "track": label,
                "name": name,
                "speed": speed,
                "src_start_sec": _audio_source_offset(clip, timeline["fps"]),
                "file_path": str(clip.get("file_path") or ""),
                "media_id": str(clip.get("media_pool_id") or ""),
            })
            if not clips[-1]["file_path"] or not Path(clips[-1]["file_path"]).is_file():
                warnings.append(f"{label}「{name}」的源音频文件不可用。")
    return clips, warnings


def _linked_sync_windows(source: dict, timeline: dict, primary: list[dict]) -> list[dict]:
    if timeline.get("audio_track_indices") != [1]:
        return []
    extra = [track for track in source.get("audio_tracks", ()) if track.get("index") == 2
             and track.get("enabled", True) and not track.get("muted")
             and not _BACKGROUND_TRACK.search(str(track.get("name") or "")) and track.get("clips")]
    if not extra:
        return []
    from .supplement_windows import linked_windows
    secondary, _ = _dialogue_clips(extra, timeline)
    return linked_windows(source, timeline, primary, secondary)


def _sync_digest(windows: list[dict]) -> str:
    return _source_digest({"intervals": [[w["start"], w["end"], w["holes"]] for w in windows]},
                          [clip for window in windows for clip in window["clips"]])


def _source_digest(timeline: dict, clips: list[dict]) -> str:
    media = {}
    for file_path in sorted({clip["file_path"] for clip in clips if clip["file_path"]}):
        try:
            stat = Path(file_path).stat()
            media[file_path] = [stat.st_size, stat.st_mtime_ns]
        except OSError:
            media[file_path] = None
    payload = json.dumps([timeline, clips, media], ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _ffmpeg_path(cfg: AppConfig) -> str:
    executable = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    override = cfg.ffmpeg_path or os.environ.get("RESOLVE_KIT_FFMPEG")
    if override:
        return str(asr.find_ffmpeg(override))
    for portable in (RUNTIME_DIR / "ffmpeg" / "bin" / executable, RUNTIME_DIR / executable):
        if portable.is_file():
            return str(portable)
    ffmpeg = asr.find_ffmpeg()
    if not ffmpeg:
        raise FileNotFoundError("找不到 FFmpeg，请检查便携包运行时或设置 ffmpeg_path。")
    return str(ffmpeg)


def _covering_ranges(clips: Sequence[dict], length: int) -> list[list[int]]:
    intervals = {(max(0, clip["overlap"][0]), min(length, clip["overlap"][1])) for clip in clips}
    return [[start, end] for start, end in sorted(intervals) if start < end]


def _extract_waveform(pcm: Any, covered: list[list[int]], fps: float) -> dict:
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    full_db = waveform._pcm_to_10ms_db(pcm, SAMPLE_RATE, STEP_MS)
    if len(pcm) > 32:
        speech_filter = butter(4, [250, 3500], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        speech_pcm = sosfiltfilt(speech_filter, pcm).astype(np.float32)
    else:
        speech_pcm = pcm
    speech_db = waveform._pcm_to_10ms_db(speech_pcm, SAMPLE_RATE, STEP_MS)
    thresholds = waveform.compute_thresholds(speech_db, [])
    seconds_per_bin = STEP_MS / 1000
    islands = waveform.find_speech_islands(
        speech_db,
        [thresholds["speech_thresh_db"]] * len(speech_db),
        [thresholds["silence_thresh_db"]] * len(speech_db),
        0,
        len(speech_db),
        bridge_gap=max(1, round(2 / fps / seconds_per_bin)),
    )
    duration = len(pcm) / SAMPLE_RATE
    return {
        "step_ms": STEP_MS,
        "sample_rate": SAMPLE_RATE,
        "duration_sec": duration,
        "speech_db": speech_db,
        "full_db": full_db,
        "speech_islands": [
            {
                "start_sec": round(start * seconds_per_bin, 4),
                "end_sec": round(min(duration, end * seconds_per_bin), 4),
                "peak_db": peak,
            }
            for start, end, peak in islands
        ],
        "covered_ranges": covered,
    }


def _audit_waveform(payload: dict, fps: float) -> tuple[list[dict], tuple[dict, dict, dict]]:
    """Map the stitched 10 ms waveform back to frames for the existing auditor."""
    mapped = []
    by_id = {}
    bins_per_sec = 1000 / payload["step_ms"]
    for index, (start, end) in enumerate(payload["covered_ranges"]):
        first_bin = math.floor(start / fps * bins_per_sec)
        last_bin = math.ceil(end / fps * bins_per_sec)
        media_id = str(index)
        by_id[media_id] = {
            "speech_db": payload["speech_db"][first_bin:last_bin],
            "full_db": payload["full_db"][first_bin:last_bin],
            "step_ms": payload["step_ms"],
        }
        if by_id[media_id]["speech_db"]:
            mapped.append({
                "start": start,
                "end": end,
                "media_id": media_id,
                "src_start_sec": max(0.0, start / fps - first_bin / bins_per_sec),
            })
    return mapped, (by_id, {}, {})


def _cue_values(cue: dict) -> list:
    return [cue["start_frame"], cue["end_frame"], cue["text"]]


def _subtitle_flag_level(flag: dict) -> str:
    return str(flag.get("level") or flag.get("severity") or "").strip().upper()


def subtitle_has_error(cue: dict) -> bool:
    return any(_subtitle_flag_level(flag) == "ERROR" for flag in cue.get("flags") or ())


def _cue_issue(code: str, detail: str, **extra) -> dict:
    return {"level": "WARN", "code": code, "detail": detail, **extra}


def _adjacent_speech_bounds(
    left: dict, right: dict, wave_data: dict, island_ends: Sequence[float], fps: float, min_frames: int,
) -> tuple[int, int] | None:
    """Find a quiet gap that separates two cues near their current boundary."""
    if any(cue.get("source") not in _GENERATED_CUE_SOURCES for cue in (left, right)):
        return None
    left_in, left_out, right_in, right_out = (
        left["start_frame"], left["end_frame"], right["start_frame"], right["end_frame"],
    )
    if not 0 <= right_in - left_out <= fps * 0.50:
        return None
    index = bisect_right(island_ends, right_in / fps)
    if not 0 < index < len(island_ends):
        return None
    outgoing, incoming = wave_data["speech_islands"][index - 1:index + 1]
    tail, onset = outgoing["end_sec"], incoming["start_sec"]
    if (
        not -0.20 <= onset - right_in / fps <= 0.08
        or left_out / fps - tail > 0.55
        or min(tail, left_out / fps) - max(outgoing["start_sec"], left_in / fps) < 0.12
        or min(incoming["end_sec"], right_out / fps) - max(onset, right_in / fps) < 0.12
    ):
        return None

    step = wave_data["step_ms"] / 1000
    speech = wave_data["speech_db"]
    full = wave_data.get("full_db") or speech
    first = max(0, math.ceil(tail / step - 1e-9))
    last = min(len(speech), len(full), math.floor(onset / step + 1e-9))
    minimum_pause = max(0.10, 3 / fps)
    if (last - first) * step < minimum_pause:
        return None
    quiet_limit = min(-40.0, outgoing["peak_db"] - 16.0, incoming["peak_db"] - 16.0)
    # Full-band energy can include a consonant that lies below the speech-island threshold.
    gaps = []
    quiet_start = first
    for position in range(first, last):
        if max(speech[position], full[position]) > quiet_limit:
            gaps.append((quiet_start, position))
            quiet_start = position + 1
    gaps.append((quiet_start, last))
    gap_start, gap_end = max(gaps, key=lambda bounds: bounds[1] - bounds[0])
    if (gap_end - gap_start) * step < minimum_pause or max(gap_start - first, last - gap_end) * step > 0.12:
        return None

    end = min(left_out, max(left_in + min_frames, math.ceil(gap_start * step * fps - 1e-9)))
    start = min(right_in, math.floor(gap_end * step * fps + 1e-9))
    if (
        start - end < math.ceil(0.08 * fps - 1e-9)
        or end - left_in < min_frames or right_out - start < min_frames
        or (end, start) == (left_out, right_in)
    ):
        return None
    return end, start


def _repair_adjacent_speech(cues: list[dict], wave_data: dict, fps: float, min_frames: int) -> list[dict]:
    island_ends = [island["end_sec"] for island in wave_data.get("speech_islands", ())]
    changes = []
    for index, (left, right) in enumerate(zip(cues, cues[1:])):
        bounds = _adjacent_speech_bounds(left, right, wave_data, island_ends, fps, min_frames)
        if bounds is None:
            continue
        for cue_index, cue, key, value in (
            (index, left, "end_frame", bounds[0]), (index + 1, right, "start_frame", bounds[1]),
        ):
            if cue[key] != value:
                before = [cue["start_frame"], cue["end_frame"]]
                cue[key] = value
                changes.append({"cue_idx": cue_index, "before": before,
                                "after": [cue["start_frame"], cue["end_frame"]], "codes": ["SPEECH_BOUNDARY"]})
    return changes


def _internal_pause_warnings(cues: list[dict], wave_data: dict, fps: float, gap_sec: float) -> list[dict]:
    """Report a long, quiet interval between two audible parts of a generated cue."""
    bins_per_sec = 1000 / wave_data["step_ms"]
    db = wave_data["speech_db"]
    pause_bins = math.ceil(max(1.20, 2 * gap_sec) * bins_per_sec)
    flank_bins = math.ceil(0.64 * bins_per_sec)
    voiced_bins = math.ceil(0.08 * bins_per_sec)
    issues = []
    for index, cue in enumerate(cues):
        start, end, text = _cue_values(cue)
        if cue.get("source") == "manual" or (end - start) / fps < 2.15 or visual_char_len(text) < 4:
            continue
        first = max(0, math.ceil(start / fps * bins_per_sec - 1e-9))
        last = min(len(db), math.floor(end / fps * bins_per_sec + 1e-9))
        peak = max(db[first:last], default=-90.0)
        quiet_limit = min(-33.0, max(-42.0, peak - 16.0))
        voice_limit = max(-30.0, quiet_limit + 8.0)
        low_start = first
        for position in range(first, last):
            if db[position] < quiet_limit:
                continue
            if position - low_start >= pause_bins:
                preceding = db[max(first, low_start - flank_bins):low_start]
                following = db[position:min(last, position + flank_bins)]
                if sum(level >= voice_limit for level in preceding) >= voiced_bins and sum(
                    level >= voice_limit for level in following
                ) >= voiced_bins:
                    gap_start = math.ceil(low_start / bins_per_sec * fps - 1e-9)
                    gap_end = math.floor(position / bins_per_sec * fps + 1e-9)
                    issues.append({
                        "cue_idx": index, "start": start, "end": end, "text": text,
                        "suggested_start": None, "suggested_end": None,
                        **_cue_issue(
                            "WARN_BAD_BREAK",
                            f"同一条字幕横跨约 {(position - low_start) / bins_per_sec:.2f} 秒低声区，"
                            "前后都有明显声音，请试听确认是否需要分为两条。",
                            speech_gap={"start_frame": gap_start, "end_frame": gap_end},
                        ),
                    })
                    break
            low_start = position + 1
    return issues


def _review_quiet_tail_gaps(report: dict, cues: list[dict], wave_data: dict, fps: float) -> dict:
    """Keep a quieter gap for review when a waveform tail would overlap the next cue."""
    bins = wave_data["speech_db"]
    bins_per_frame = 1000 / (wave_data["step_ms"] * fps)
    voice_frames = math.ceil(0.48 * fps)

    def peak(start: int, end: int) -> float:
        first = max(0, math.ceil(start * bins_per_frame - 1e-9))
        last = math.floor(end * bins_per_frame + 1e-9)
        return max(bins[first:last], default=-90.0)

    for flag in report["flagged"]:
        if flag["code"] != "ERR_SEVERE_TAIL_CLIP" or flag["cue_idx"] + 1 >= len(cues):
            continue
        index = flag["cue_idx"]
        left, right = cues[index:index + 2]
        gap_start, gap_end = left["end_frame"], right["start_frame"]
        suggested = flag["suggested_end"]
        if (
            left.get("source") == "manual" or right.get("source") == "manual"
            or type(suggested) is not int or suggested <= gap_end
            or gap_end - gap_start < math.ceil(0.28 * fps)
        ):
            continue
        left_peak = peak(max(left["start_frame"], gap_start - voice_frames), gap_start)
        right_peak = peak(gap_end, min(right["end_frame"], gap_end + voice_frames))
        gap_peak = peak(gap_start, gap_end)
        if min(left_peak, right_peak) < -27.0 or gap_peak > min(-30.0, left_peak - 10, right_peak - 10):
            continue
        flag.update(_cue_issue(
            "WARN_TAIL_CLIP_BGM",
            f"两条字幕间的峰值为 {gap_peak:.1f} dB，至少比相邻字幕时段低 10 dB。请试听确认弱声是否是尾音。",
            suggested_end=None,
            speech_gap={
                "start_frame": gap_start, "end_frame": gap_end, "peak_db": gap_peak,
                "left_peak_db": left_peak, "right_peak_db": right_peak, "waveform_suggested_end": suggested,
            },
        ))
        report["error_count"] -= 1
        report["warn_count"] += 1
    return report


def _repair_acoustic_errors(
    cues: list[dict],
    initial: dict,
    inspect: Callable[[], dict],
    manual: list,
    duration: int,
    min_frames: int,
) -> dict:
    report = initial
    indices = sorted({
        flag["cue_idx"] for flag in initial["flagged"]
        if flag["level"] == "ERROR" and flag["code"] in _CAPTION_REPAIR_CODES
    })
    changes = []
    for index in indices:
        cue = cues[index]
        if cue["source"] not in _GENERATED_CUE_SOURCES:
            continue
        original_start, original_end = cue["start_frame"], cue["end_frame"]
        errors = Counter(
            (flag["cue_idx"], flag["code"]) for flag in report["flagged"] if flag["level"] == "ERROR"
        )
        onset = next((
            flag["suggested_start"] for flag in report["flagged"]
            if flag["cue_idx"] == index and flag["code"] == "ERR_LEAD_SILENCE"
            and type(flag["suggested_start"]) is int and original_start < flag["suggested_start"] < original_end
        ), None)
        tail = next((
            flag["suggested_end"] for flag in report["flagged"]
            if flag["cue_idx"] == index and flag["code"] == "ERR_SEVERE_TAIL_CLIP"
            and type(flag["suggested_end"]) is int and flag["suggested_end"] > original_end
        ), None)
        candidates = set()
        if onset is not None:
            candidates.add((onset, max(original_end, onset + min_frames)))
        if tail is not None:
            candidates.add((original_start, tail))
            if onset is not None:
                candidates.add((onset, max(tail, onset + min_frames)))
        previous_end = cues[index - 1]["end_frame"] if index else 0
        next_start = cues[index + 1]["start_frame"] if index + 1 < len(cues) else duration
        best = None
        for start, end in sorted(candidates):
            if not max(0, previous_end) <= start <= end - min_frames or end > min(duration, next_start):
                continue
            if any(start < manual_end and manual_start < end for manual_start, manual_end, _ in manual):
                continue
            cue["start_frame"], cue["end_frame"] = start, end
            try:
                audited = inspect()
            finally:
                cue["start_frame"], cue["end_frame"] = original_start, original_end
            remaining = Counter(
                (flag["cue_idx"], flag["code"]) for flag in audited["flagged"] if flag["level"] == "ERROR"
            )
            removed = errors - remaining
            repaired = sorted(code for cue_index, code in removed if cue_index == index and code in _CAPTION_REPAIR_CODES)
            if remaining - errors or not repaired:
                continue
            if audited["warn_count"] > report["warn_count"]:
                continue
            score = (
                -len(repaired), audited["error_count"], audited["warn_count"],
                abs(start - original_start) + abs(end - original_end),
            )
            if best is None or score < best[0]:
                best = score, start, end, audited, repaired
        if best is not None:
            _, start, end, report, repaired = best
            cue["start_frame"], cue["end_frame"] = start, end
            changes.append({
                "cue_idx": index, "before": [original_start, original_end], "after": [start, end],
                "codes": repaired,
            })
    if changes:
        report["timing_repairs"] = changes
    return report


def refresh_script_references(
    cues: list[dict], report: dict, script_lines: Sequence[str], hotwords: Sequence[str] = (),
) -> dict:
    """Refresh script hints on the existing cues, leaving the spoken text and frame ranges as stored."""
    issues = [flag for flag in report.get("flagged", []) if flag.get("code") != "SCRIPT_DIFF"]
    shown: set[tuple[int, str]] = set()
    for difference in script_diff(cues, script_lines, hotwords=hotwords):
        index = difference["cue_idx"]
        start, end, text = _cue_values(cues[index])
        reference = difference["script_reference"]
        if difference.get("missing_line") and not difference.get("between_cues"):
            detail = f"剧本在本条中间另有「{difference['script_text']}」，未自动补入，请回听确认。"
        elif difference.get("between_cues"):
            detail = f"本条与下一条之间，剧本有「{difference['script_text']}」，请试听核对。"
        elif difference.get("across_cues"):
            detail = f"相邻字幕里的「{difference['asr_text']}」与剧本的「{difference['script_text']}」不同，请试听核对。"
        elif not difference["script_text"]:
            detail = f"本条「{difference['asr_text']}」仅见于字幕，请试听核对。"
        else:
            detail = f"剧本参考「{reference}」"
        if (index, detail) in shown:
            continue
        shown.add((index, detail))
        issues.append({
            "cue_idx": index, "start": start, "end": end, "text": text,
            "suggested_start": None, "suggested_end": None,
            **_cue_issue("SCRIPT_DIFF", detail, script_text=reference),
        })
    indexed: dict[int, list[dict]] = {}
    for flag in issues:
        indexed.setdefault(flag["cue_idx"], []).append(flag)
    for index, cue in enumerate(cues):
        cue["cue_idx"] = index
        cue["flags"] = indexed.get(index, [])
    return {
        **report, "flagged": issues,
        "error_count": sum(flag["level"] == "ERROR" for flag in issues),
        "warn_count": sum(flag["level"] == "WARN" for flag in issues),
        "ok_cues": sum(not cue["flags"] for cue in cues),
    }


def _check_turn_warnings(issues: list[dict], cues: list[dict], timeline: dict) -> list[dict]:
    """Do not propose joining two known speakers. Never hide timing or structural errors."""
    turns = timeline.get("speaker_offsets")
    if not turns or any(c.get("source") not in _GENERATED_CUE_SOURCES for c in cues):
        return issues
    displayed = "".join(row["text"] for row in cues)
    if hashlib.sha256(displayed.encode("utf-8")).hexdigest() != timeline.get("speaker_text_hash"):
        return issues
    boundaries = set()
    pos = 0
    for i, (prev, nxt) in enumerate(zip(cues, cues[1:])):
        pos += len(prev["text"])
        if pos in turns and 0 <= nxt["start_frame"] - prev["end_frame"] <= 5:
            boundaries.add(i)
    kept = []
    for flag in issues:
        if flag.get("level") == "WARN" and flag.get("code") == "WARN_BAD_BREAK":
            detail, index = flag.get("detail", ""), flag.get("cue_idx", -1)
            if index in boundaries and detail.startswith(("Mergeable with next cue", "Dangling particle at end")):
                continue
            if index - 1 in boundaries and detail.startswith("Orphan particle at start"):
                continue
        kept.append(flag)
    return kept


def _audit(
    cues: list[dict],
    timeline: dict,
    wave_data: dict,
    manual_before: list,
    defaults: SubtitleDefaults,
    script_lines: Sequence[str] = (),
    hotwords: Sequence[str] = (),
    extra_issues: dict[int, list[dict]] | None = None,
    *,
    repair_generated: bool = False,
) -> dict:
    clips, waveform_data = _audit_waveform(wave_data, timeline["fps"])
    packet = {
        "episode": timeline["name"],
        "timeline_name": timeline["name"],
        "timeline_length": timeline["duration"],
        "fps": timeline["fps"],
        "clips": clips,
        "draft_cues": manual_before,
    }
    def inspect() -> dict:
        report = waveform.audit_episode(
            [_cue_values(cue) for cue in cues], packet, waveform_data,
            min_frames=defaults.min_frames, max_chars=defaults.max_visual_chars,
        )
        return _review_quiet_tail_gaps(report, cues, wave_data, timeline["fps"])

    boundary_changes = _repair_adjacent_speech(cues, wave_data, timeline["fps"], defaults.min_frames) if repair_generated else []
    report = inspect()
    if repair_generated and report["error_count"]:
        report = _repair_acoustic_errors(cues, report, inspect, manual_before, timeline["duration"], defaults.min_frames)
    if boundary_changes:
        report["timing_repairs"] = boundary_changes + report.get("timing_repairs", [])
    issues = [
        *_check_turn_warnings(report["flagged"], cues, timeline),
        *_internal_pause_warnings(cues, wave_data, timeline["fps"], defaults.gap_snap_sec),
    ]
    for index, cue in enumerate(cues):
        for flag in (extra_issues or {}).get(index, []):
            start, end, text = _cue_values(cue)
            issues.append({
                "cue_idx": index, "start": start, "end": end, "text": text,
                "suggested_start": None, "suggested_end": None, **flag,
            })
    return refresh_script_references(cues, {**report, "flagged": issues}, script_lines, hotwords)


def _asr_chunk_bounds(wave_data: dict, sample_count: int) -> list[int]:
    """Find a full partition with enough quiet audio on both sides of every cut."""
    minimum = 12 * SAMPLE_RATE
    if sample_count < 2 * minimum:
        return [0, sample_count]
    step_sec = wave_data["step_ms"] / 1000
    islands = wave_data["speech_islands"]
    bins = wave_data["speech_db"]
    candidate_samples = {0, sample_count}
    for left, right in zip(islands, islands[1:]):
        gap_start, gap_end = left["end_sec"], right["start_sec"]
        if gap_end - gap_start < 0.34:
            continue
        midpoint = (gap_start + gap_end) / 2
        first = max(0, math.ceil((midpoint - 0.14) / step_sec))
        last = math.floor((midpoint + 0.14) / step_sec)
        quiet_limit = min(-36.0, left["peak_db"] - 10.0, right["peak_db"] - 10.0)
        if first < last and max(bins[first:last], default=0.0) <= quiet_limit:
            candidate_samples.add(round(midpoint * SAMPLE_RATE))
    points = sorted(candidate_samples)
    ideal = 17 * SAMPLE_RATE
    for max_seconds in (22, 30):
        costs = {0: 0}
        previous = {}
        maximum = max_seconds * SAMPLE_RATE
        for right_index in range(1, len(points)):
            right = points[right_index]
            choices = (
                ((right - points[left_index] - ideal) ** 2 + costs[left_index], left_index)
                for left_index in range(bisect_left(points, right - maximum), bisect_right(points, right - minimum))
                if left_index in costs
            )
            selected = min(choices, default=None)
            if selected is not None:
                costs[right_index], previous[right_index] = selected
        point = len(points) - 1
        if point in previous:
            bounds = [sample_count]
            while point:
                point = previous[point]
                bounds.append(points[point])
            return list(reversed(bounds))
    return [0, sample_count]


def _timed_tokens(raw: Sequence[dict], duration: float, offset: float = 0) -> list[dict]:
    tokens = []
    for token in raw:
        text = clean_subtitle_text(str(token["text"]))
        start = float(token["start_sec"])
        end = float(token["end_sec"])
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("识别模型返回了无效时间戳。")
        if text:
            start = min(max(0.0, start), duration)
            end = min(max(start, end), duration)
            tokens.append({"text": text, "start_sec": start + offset, "end_sec": end + offset})
    if any(a["start_sec"] > b["start_sec"] for a, b in zip(tokens, tokens[1:])):
        raise ValueError("识别模型返回了乱序时间戳。")
    return tokens


def _recognized_tokens(result: dict, duration: float, offset: float = 0) -> tuple[str, list[dict]]:
    raw_text = result.get("asr_text") or ""
    text = clean_subtitle_text(raw_text)
    tokens = _timed_tokens(result.get("asr_tokens") or [], duration, offset)
    if "".join(token["text"] for token in tokens) == text:
        gaps = sentence_punctuation_offsets(raw_text)
        boundaries = sorted(gaps)
        position = 0
        mark = 0
        for token in tokens:
            if mark == len(boundaries):
                break
            end = position + len(token["text"])
            after = bisect_right(boundaries, end, mark)
            if after > mark:
                token["sentence_breaks"] = {boundary - position: gaps[boundary] for boundary in boundaries[mark:after]}
                mark = after
            position = end
    return text, tokens


def _asr_draft(tokens: Sequence[dict], speech_islands: Sequence[dict], gap_sec: float) -> str:
    parts: list[str] = []
    starts = [island["start_sec"] for island in speech_islands]
    for index, token in enumerate(tokens):
        if index:
            previous = tokens[index - 1]
            preceding_island = bisect_right(starts, previous["end_sec"]) - 1
            pause = token["start_sec"] - previous["end_sec"] >= gap_sec
            if not pause and 0 <= preceding_island < len(starts) - 1:
                island_end = speech_islands[preceding_island]["end_sec"]
                next_start = starts[preceding_island + 1]
                pause = (
                    next_start - island_end >= gap_sec
                    and island_end >= previous["end_sec"] - 0.12
                    and next_start <= token["start_sec"] + 0.12
                )
            if pause:
                parts.append("||[PAUSE]||")
        parts.append(token["text"])
    return "".join(parts)


def _time_groups(tokens: Sequence[dict]) -> list[tuple[int, int]]:
    """Keep each revised text alignment window within the model's context."""
    if not tokens:
        return []
    groups = []
    first = 0
    for index, token in enumerate(tokens):
        if index > first and token["end_sec"] - tokens[first]["start_sec"] > _ALIGN_WINDOW_SEC - 4:
            groups.append((first, index))
            first = index
    groups.append((first, len(tokens)))
    return groups


def _alignment_boundaries(original: str, revised: str, offsets: Sequence[int]) -> list[int]:
    matcher = SequenceMatcher(None, original, revised, autojunk=False)
    blocks = matcher.get_opcodes()
    starts = [block[1] for block in blocks]
    mapped = []
    for offset in offsets:
        _, old_start, old_end, new_start, new_end = blocks[bisect_right(starts, offset) - 1]
        fraction = (offset - old_start) / max(1, old_end - old_start)
        mapped.append(new_start + round((new_end - new_start) * fraction))
    return mapped


def _apply_script_spelling(tokens: list[dict], revised: str) -> list[dict]:
    """Keep the timings of the script parser's same-length spelling corrections."""
    corrected = []
    offset = 0
    for token in tokens:
        end = offset + len(token["text"])
        spelling = revised[offset:end]
        corrected.append(token if spelling == token["text"] else {**token, "text": spelling})
        offset = end
    return corrected


def _align_episode(pool: ModelPool, pcm: Any, text: str, language: str, baseline: list[dict]) -> list[dict]:
    duration = len(pcm) / SAMPLE_RATE
    if duration <= _ALIGN_WINDOW_SEC:
        tokens = _timed_tokens(pool.align(pcm, alignment_text(text, baseline), language=language), duration)
    else:
        if not baseline:
            raise ValueError("长音频的对齐需要原转写字词时间戳。")
        groups = _time_groups(baseline)
        offsets = [0]
        for token in baseline:
            offsets.append(offsets[-1] + len(token["text"]))
        original = "".join(token["text"] for token in baseline)
        target_bounds = [0, *_alignment_boundaries(
            original, text, [offsets[end] for _, end in groups[:-1]],
        ), len(text)]
        tokens = []
        for index, (first, last) in enumerate(groups):
            chunk_text = text[target_bounds[index]:target_bounds[index + 1]]
            if not chunk_text:
                continue
            start_sec = max(0.0, baseline[first]["start_sec"] - 0.5)
            end_sec = min(duration, baseline[last - 1]["end_sec"] + 0.5)
            if first:
                start_sec = max(start_sec, (baseline[first - 1]["end_sec"] + baseline[first]["start_sec"]) / 2)
            if last < len(baseline):
                end_sec = min(end_sec, (baseline[last - 1]["end_sec"] + baseline[last]["start_sec"]) / 2)
            first_sample = round(start_sec * SAMPLE_RATE)
            pcm_window = pcm[first_sample:round(end_sec * SAMPLE_RATE)]
            aligned = pool.align(
                pcm_window, alignment_text(chunk_text, baseline[first:last]), language=language,
            )
            tokens.extend(_timed_tokens(aligned, len(pcm_window) / SAMPLE_RATE, first_sample / SAMPLE_RATE))
    if "".join(token["text"] for token in tokens) != text or not tokens:
        raise ValueError("强制对齐返回的字词与待对齐字幕文本不一致。")
    if tokens[-1]["end_sec"] <= tokens[0]["start_sec"]:
        raise ValueError("强制对齐未返回有效语音区间。")
    return tokens


def _recover_collapsed_words(
    pool: ModelPool, pcm: Any, tokens: list[dict], wave_data: dict, free: list[tuple[int, int]],
    fps: float, defaults: SubtitleDefaults, language: str, hotwords: Sequence[str],
) -> list[dict]:
    """Re-align a word suffix that the model placed at a distant, quiet instant."""
    bins_per_sec = 1000 / wave_data["step_ms"]
    bins = wave_data["speech_db"]
    free_seconds = [(start / fps, end / fps) for start, end in free]

    def peak(start: float, end: float) -> float:
        return max(bins[max(0, math.floor(start * bins_per_sec)):math.ceil(end * bins_per_sec)], default=-90.0)

    repairs = []
    first = 1
    while first < len(tokens):
        instant = tokens[first]["start_sec"]
        if instant != tokens[first]["end_sec"]:
            first += 1
            continue
        last = first + 1
        while last < len(tokens) and tokens[last]["start_sec"] == tokens[last]["end_sec"] == instant:
            last += 1
        first_bad = first
        first = last
        anchor_end = tokens[first_bad - 1]["end_sec"]
        if instant - anchor_end < max(1.0, 2 * defaults.gap_snap_sec):
            continue
        tail = "".join(token["text"] for token in tokens[first_bad:last])
        if visual_char_len(tail) > 3:
            continue
        containing = next((span for span in free_seconds if span[0] <= anchor_end < instant < span[1]), None)
        if containing is None:
            continue
        lower, upper = containing
        anchor = first_bad - 1
        while anchor > 0:
            earlier, current = tokens[anchor - 1:anchor + 1]
            if (
                earlier["start_sec"] < max(lower, anchor_end - 3.0)
                or earlier["start_sec"] == earlier["end_sec"]
                or current["start_sec"] - earlier["end_sec"] >= defaults.gap_snap_sec
            ):
                break
            anchor -= 1
        anchor_start = tokens[anchor]["start_sec"]
        if anchor_start < lower or anchor_end <= anchor_start:
            continue
        anchor_peak = peak(anchor_start, anchor_end)
        if anchor_peak < -42.0 or peak(instant - 0.18, instant + 0.18) > anchor_peak - 12.0:
            continue
        prefix = "".join(token["text"] for token in tokens[anchor:first_bad])
        if not is_inside_word(prefix + tail, len(prefix), hotwords, defaults.max_visual_chars):
            continue
        # If alignment pins the suffix to the window edge, retry from the last short pause
        # and include more post-roll so the model can find the syllable's real release.
        retry_anchor = next((
            index for index in range(first_bad - 1, anchor, -1)
            if tokens[index]["start_sec"] - tokens[index - 1]["end_sec"] >= 0.24 - 1e-9
        ), anchor)
        for first_good, padding in ((anchor, 0.62), (retry_anchor, 0.96)):
            onset = tokens[first_good]["start_sec"]
            start = max(lower, onset - 0.35, tokens[first_good - 1]["end_sec"] if first_good else 0.0)
            end = min(upper, anchor_end + padding, instant - 0.2, len(pcm) / SAMPLE_RATE)
            first_sample, last_sample = round(start * SAMPLE_RATE), round(end * SAMPLE_RATE)
            if first_sample >= last_sample:
                continue
            start = first_sample / SAMPLE_RATE
            candidate = tokens[first_good:last]
            text = "".join(token["text"] for token in candidate)
            try:
                aligned = _align_episode(pool, pcm[first_sample:last_sample], text, language, candidate)
            except (RuntimeError, ValueError):
                continue
            aligned = _timed_tokens(aligned, (last_sample - first_sample) / SAMPLE_RATE, start)
            tail_end = aligned[-1]["end_sec"]
            tail_start = tail_end
            prefix_size = len(text) - len(tail)
            offset = 0
            for token in aligned:
                next_offset = offset + len(token["text"])
                if next_offset > prefix_size:
                    fraction = (prefix_size - offset) / len(token["text"])
                    tail_start = token["start_sec"] + fraction * (token["end_sec"] - token["start_sec"])
                    break
                offset = next_offset
            if (
                abs(aligned[0]["start_sec"] - onset) > 0.28
                or abs(tail_start - anchor_end) > 0.34
                or tail_end - tail_start < 0.08 - 1e-9
                or tail_end >= min(end - 0.03, anchor_end + 0.62)
                or peak(tail_start, tail_end) < max(-42.0, anchor_peak - 18.0)
            ):
                continue
            repairs.append((first_good, last, aligned))
            break
    if not repairs:
        return tokens
    recovered = tokens.copy()
    for first, last, aligned in reversed(repairs):
        recovered[first:last] = aligned
    return recovered


def _free_ranges(manual: Sequence[Sequence], duration: int) -> list[tuple[int, int]]:
    free = []
    previous_end = 0
    for start, end, _ in sorted(manual):
        if start > previous_end:
            free.append((previous_end, start))
        previous_end = max(previous_end, end)
    if duration > previous_end:
        free.append((previous_end, duration))
    return free


def _fill_uncovered(
    tokens: list[dict],
    free: list[tuple[int, int]],
    timeline: dict,
    wave_data: dict,
    defaults: SubtitleDefaults,
    hotwords: Sequence[str],
    source: str,
    preferred_breaks: Sequence[int],
    sentence_breaks: Mapping[int, int] | None = None,
    *,
    script_breaks: Sequence[int] = (),
    same_line_commas: Sequence[int] = (),
    original_reading: str = "",
    speaker_breaks: Sequence[int] = (),
    sentence_ends: Sequence[int] = (),
    substitutions: Sequence[dict] = (),
    timing_notes: Sequence[dict] = (),
) -> list[dict]:
    fps = timeline["fps"]
    results = []
    midpoints = [(token["start_sec"] + token["end_sec"]) / 2 for token in tokens]
    indices = range(len(tokens))
    offsets = [0]
    for token in tokens:
        offsets.append(offsets[-1] + len(token["text"]))
    name_aliases = organization_references("".join(token["text"] for token in tokens), hotwords)
    if same_line_commas and substitutions:
        from .phrase_display import map_offset
        same_line_commas = [map_offset(pos, substitutions) for pos in same_line_commas]
    for first, last in free:
        start_sec, end_sec = first / fps, last / fps
        # A recognizer can pin the final syllable to the exact end of the media.
        # The right edge of an internal gap still belongs to the manual caption.
        local_indices = [
            index for index, midpoint in zip(indices, midpoints)
            if start_sec <= midpoint < end_sec
            or (last == timeline.get("duration") and abs(midpoint - end_sec) < 1e-7
                and abs(tokens[index]["start_sec"] - end_sec) < 1e-7)
        ]
        if not local_indices:
            continue
        local_tokens = [
            {
                "text": tokens[index]["text"],
                "start_sec": min(end_sec, max(start_sec, tokens[index]["start_sec"])) - start_sec,
                "end_sec": min(end_sec, tokens[index]["end_sec"]) - start_sec,
            }
            for index in local_indices
        ]
        local_islands = [
            (max(start_sec, island["start_sec"]) - start_sec, min(end_sec, island["end_sec"]) - start_sec)
            for island in wave_data["speech_islands"]
            if island["start_sec"] < end_sec and island["end_sec"] > start_sec
        ]
        first_char = offsets[local_indices[0]]
        end_char = offsets[local_indices[-1] + 1]
        cues = segment_timed_tokens(
            local_tokens, fps,
            hotwords=hotwords, name_aliases=name_aliases, speech_islands=local_islands, timeline_frames=last - first,
            max_visual_chars=defaults.max_visual_chars, min_frames=defaults.min_frames,
            gap_snap_sec=defaults.gap_snap_sec,
            preferred_breaks=[offset - first_char for offset in preferred_breaks if first_char < offset < end_char],
            script_breaks=[offset - first_char for offset in script_breaks if first_char < offset < end_char],
            same_line_commas=[pos - first_char for pos in same_line_commas if first_char < pos < end_char],
            speaker_breaks=[offset - first_char for offset in speaker_breaks if first_char < offset < end_char],
            sentence_ends=[offset - first_char for offset in sentence_ends if first_char < offset < end_char],
            sentence_breaks={
                offset - first_char: gap for offset, gap in (sentence_breaks or {}).items()
                if first_char < offset < end_char
            },
        )
        if "".join(row["text"] for row in cues) != "".join(item["text"] for item in local_tokens):
            raise ValueError("断句前后文字不一致，已阻止写入。请保留任务记录并重新核对。")
        offset = first_char
        for cue in cues:
            row = {
                "start_frame": first + cue["start_frame"],
                "end_frame": first + cue["end_frame"],
                "text": cue["text"],
                "source": source,
                "confidence": None,
            }
            end = offset + len(cue["text"])
            if substitutions:
                from .phrase_display import original_slice
                heard = original_slice(original_reading, offset, end, substitutions)
            else:
                heard = original_reading[offset:end]
            if heard and heard != cue["text"]:
                row["_script_issues"] = [_cue_issue(
                    "SCRIPT_ADOPTED", f"原识别「{heard}」，已按剧本写为「{cue['text']}」。请回听。",
                    asr_text=heard, script_text=cue["text"],
                )]
            for note in timing_notes:
                if offset < note["end"] and end > note["start"]:
                    row.setdefault("_script_issues", []).append(_cue_issue(
                        "WARN_TIMING_UNCERTAIN", note["detail"],
                    ))
                    break
            offset = end
            results.append(row)
    return results


def _continuous_cut(cut: int, left: dict, right: dict, wave: dict, fps: float, ends: list[float]) -> int:
    """Resolve a fractional frame only when two adjoining syllables agree on its timestamp."""
    edge = cut / fps
    onset = right["start_sec"]
    if (abs(left["end_sec"] - onset) > 1e-6
            or not edge + .005 - 1e-9 <= onset < (cut + 1) / fps - 1e-9
            or any(len(t["text"]) != 1 or not "\u4e00" <= t["text"] <= "\u9fff"
                   or not .06 - 1e-9 <= t["end_sec"] - t["start_sec"] <= .30 + 1e-9 for t in (left, right))):
        return cut

    # Exclude islands separated by silence, weak detections, and the start of a new voice.
    island = bisect_left(ends, edge + .16)
    base = round(edge * 100)
    speech, full = wave["speech_db"], wave["full_db"]
    if (island == len(ends) or wave["speech_islands"][island]["start_sec"] > edge - .12
            or base < 10 or base + 16 > min(len(speech), len(full))):
        return cut
    prev, now, following = speech[base-10:base], speech[base:base+4], speech[base+4:base+16]
    if (not all(isinstance(x, (int, float)) and math.isfinite(x)
                for band in (speech, full) for x in band[base-10:base+16])
            or min(max(prev), max(now), max(following)) < -40
            or min(max(prev[-3:]), max(now[:2])) < -42):
        return cut
    # Within one waveform bin the clocks alone cannot establish a spill.
    # A short voiced pulse must independently rise and fall by at least 6 dB.
    if (onset - edge <= .010 + 1e-6
            and max(now) - max(max(prev[-3:]), max(following[2:5])) < 6):
        return cut

    # Give the outgoing syllable its final partial frame. Leave at least 40 ms
    # of the incoming syllable. Require a strong tail and a dip with recovery
    # on both the speech and full-band envelopes to allow one further frame.
    limit = right["end_sec"] - .040 + 1e-6
    if (cut + 1) / fps > limit:
        return cut
    if ((cut + 2) / fps <= limit and min(now) > -30 and min(now) >= max(max(prev), max(now)) - 12):
        trough = min(range(base + 4, base + 10), key=speech.__getitem__)
        if (round((trough + .5) * fps / 100) == cut + 2
                and all(min(max(x[base:base+4]), max(x[trough+1:base+16])) - x[trough] >= 10
                        for x in (speech, full))):
            return cut + 2
    return cut + 1


def _retime_joined_cues(cues: list[dict], tokens: list[dict], wave: dict, fps: float,
                        min_frames: int, script_lines: Sequence[str], protected: set[int]) -> None:
    """Only change the shared edge of two generated cues within a confirmed script line."""
    spoken = "".join(t["text"] for t in tokens)
    if (not 23.9 <= fps <= 30 or wave.get("step_ms") != 10 or not wave.get("speech_db")
            or not wave.get("full_db") or not wave.get("speech_islands") or not script_lines
            or "".join(c["text"] for c in cues) != spoken):
        return
    ends = [i["end_sec"] for i in wave["speech_islands"]]
    offsets = {}
    pos = 0
    for index, token in enumerate(tokens):
        offsets[pos] = index
        pos += len(token["text"])
    script = "\n".join(script_lines)
    plain = clean_subtitle_text(script)

    def eligible(cue):
        return cue.get("source") in {"asr", "script"} and not cue.get("_script_issues")

    pos = 0
    for index, (left, right) in enumerate(zip(cues, cues[1:])):
        pos += len(left["text"])
        at = offsets.get(pos)
        cut = right["start_frame"]
        if (not at or pos in protected or left["end_frame"] != cut
                or cut - left["start_frame"] < min_frames or right["end_frame"] - cut <= min_frames
                or len(left["text"]) < 2 or len(right["text"]) < 3 or not eligible(left) or not eligible(right)):
            continue
        # A two-character outgoing cue can still have a complete six-character
        # anchor. Borrow context, never time, from an uninterrupted automatic cue.
        short = len(left["text"]) == 2
        if short:
            if not index or pos - 2 in protected:
                continue
            previous = cues[index - 1]
            if (not eligible(previous) or not previous["text"]
                    or previous["end_frame"] != left["start_frame"]):
                continue
        anchor = spoken[pos - 3:pos + 3]
        if (anchor not in script or plain.find(anchor) != plain.rfind(anchor)
                or spoken.find(anchor) != spoken.rfind(anchor)
                or tokens[at - 1]["text"] != left["text"][-1] or tokens[at]["text"] != right["text"][0]):
            continue
        value = _continuous_cut(cut, tokens[at - 1], tokens[at], wave, fps, ends)
        # A short outgoing group needs the stronger two-band confirmation.
        # A confirmed +2 also establishes +1; do not discard that partial
        # frame merely because the incoming cue only has one spare frame.
        if short and value != cut + 2:
            continue
        value = min(value, right["end_frame"] - min_frames)
        if value > cut:
            left["end_frame"] = right["start_frame"] = value


def _trim_quiet_short_cues(
    pool: ModelPool, pcm: Any, cues: list[dict], wave_data: dict, free: list[tuple[int, int]],
    fps: float, min_frames: int, language: str,
) -> None:
    """Shorten a long hold only after a local exact-text alignment and a quiet waveform tail."""
    bins_per_sec = 1000 / wave_data["step_ms"]
    db = wave_data["speech_db"]

    def levels(start: float, end: float) -> list[float]:
        first = max(0, math.floor(start * bins_per_sec + 1e-9))
        last = math.ceil(end * bins_per_sec - 1e-9)
        return db[first:last]

    for index, cue in enumerate(cues):
        first, last, text = _cue_values(cue)
        if cue["source"] == "manual" or last - first < math.ceil(1.35 * fps) or visual_char_len(text) > 3:
            continue
        start, end = first / fps, last / fps
        peak = max(levels(start, start + 0.56), default=-90.0)
        if peak < -30.0:
            continue
        quiet_limit = min(-33.0, max(-42.0, peak - 16.0))
        first_bin = max(0, math.ceil(start * bins_per_sec - 1e-9))
        last_bin = min(len(db), math.floor(end * bins_per_sec + 1e-9))
        final_active = next((i for i in range(last_bin - 1, first_bin - 1, -1) if db[i] >= quiet_limit), None)
        if final_active is None or (last_bin - final_active - 1) / bins_per_sec < 0.48:
            continue
        waveform_end = (final_active + 1) / bins_per_sec
        preceding = cues[index - 1]["end_frame"] if index else 0
        free_start = next((left for left, right in free if left <= first < last <= right), first)
        window_start = max(free_start / fps, preceding / fps, start - 0.24)
        window_end = min(end, waveform_end + 0.20, len(pcm) / SAMPLE_RATE)
        first_sample, last_sample = round(window_start * SAMPLE_RATE), round(window_end * SAMPLE_RATE)
        window_start = first_sample / SAMPLE_RATE
        window_end = last_sample / SAMPLE_RATE
        try:
            aligned = _align_episode(pool, pcm[first_sample:last_sample], text, language, [])
        except (RuntimeError, ValueError):
            continue
        aligned_start = window_start + aligned[0]["start_sec"]
        aligned_end = window_start + aligned[-1]["end_sec"]
        if (
            abs(aligned_start - start) > 0.24 + 1e-9
            or aligned_end - aligned_start < 0.14
            or aligned_end > min(waveform_end + 0.08, window_end - 0.03)
            or any(
                token["end_sec"] <= token["start_sec"] or max(levels(
                    window_start + token["start_sec"], window_start + token["end_sec"],
                ), default=-90.0) < quiet_limit
                for token in aligned
            )
        ):
            continue
        protected_end = max(aligned_end, waveform_end + 0.08)
        shortened = max(first + min_frames, math.ceil(protected_end * fps - 1e-9))
        if last - shortened >= math.ceil(0.42 * fps):
            cue["end_frame"] = shortened


def _read_subtitle_section(archive: zipfile.ZipFile) -> tuple[str, str, re.Match, ET.Element]:
    # A retimed shot can have a sequence of its own. Read and patch the
    # same, uniquely linked project sequence throughout the round trip.
    name = drt.main_sequence_name(archive)
    xml = archive.read(name).decode("utf-8")
    sections = list(_SUBTITLE_SECTION.finditer(xml))
    if len(sections) != 1:
        raise ValueError("DRT 缺少唯一的字幕轨容器。")
    return name, xml, sections[0], ET.fromstring(sections[0].group())


def _drt_tracks(section: ET.Element) -> list[ET.Element]:
    return section.findall("Element/Sm2TiTrack")


def _drt_rows(track: ET.Element, origin: int) -> list[list]:
    items = track.find("Items")
    if items is None:
        raise ValueError("DRT 字幕轨缺少条目容器。")
    rows = []
    for item in items:
        generator = drt.generator(item)
        start = int(generator.findtext("Start")) - origin
        rows.append([start, start + int(generator.findtext("Duration")), generator.findtext("Name") or ""])
    return rows


def _read_drt_rows(path: Path, origin: int) -> list[list[list]]:
    with zipfile.ZipFile(path) as archive:
        _, _, _, section = _read_subtitle_section(archive)
    return [_drt_rows(track, origin) for track in _drt_tracks(section)]


def _section_archive(source: Path, target: Path, update: Callable[[ET.Element, str], None]) -> None:
    with zipfile.ZipFile(source) as archive:
        seq_name, xml, region, section = _read_subtitle_section(archive)
        update(section, xml)
        replacement = ET.tostring(section, encoding="unicode")
        patched = (xml[:region.start()] + replacement + xml[region.end():]).encode("utf-8")
        with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as output:
            for entry in archive.infolist():
                output.writestr(entry, patched if entry.filename == seq_name else archive.read(entry))


def _inject_blank_track(section: ET.Element, sequence_xml: str, template: Path) -> None:
    # Full Resolve exports can contain proprietary control characters in unrelated fields.
    sequence = re.search(
        r"<(?:Video|Audio)TrackVec>\s*<Element>\s*<Sm2TiTrack\b[^>]*>.*?<Sequence>([^<]+)</Sequence>",
        sequence_xml, re.S,
    )
    if not sequence:
        raise ValueError("DRT 时间线缺少序列 ID。")
    sequence_id = sequence.group(1)
    with zipfile.ZipFile(template) as archive:
        _, _, _, draft = _read_subtitle_section(archive)
        track, items = drt.track_items(draft, 1)
        for item in list(items):
            items.remove(item)
    track.set("DbId", str(uuid.uuid4()))
    sequence = track.find("Sequence")
    if sequence is None:
        raise ValueError("内置字幕轨模板缺少 Sequence 字段。")
    sequence.text = sequence_id
    wrapper = ET.SubElement(section, "Element")
    wrapper.append(track)


def _preset_blob(cfg: AppConfig, preset_name: str) -> tuple[str, str, str]:
    try:
        name, fields_blob = drt.resolve_preset_from_user_db(preset_name, cfg.user_db_path or None)
        return name, fields_blob.hex(), "user_db"
    except (FileNotFoundError, OSError, ValueError, sqlite3.Error, struct.error):
        fallback = load_fallback_subtitle_preset()
        fields_blob = fallback.get("fields_blob_hex") or ""
        if not fields_blob or len(bytes.fromhex(fields_blob)) != fallback.get("byte_length"):
            raise ValueError("本机字幕预设不可用，内置字幕预设也未通过校验。") from None
        return str(fallback["preset_name"]), fields_blob, "builtin"


def _subtitle_style_fields(blob: bytes) -> dict[str, bytes]:
    """Read the Qt subtitle map, disregarding its sequence-cache preference."""
    version, count = struct.unpack_from(">II", blob)
    if version != 1:
        raise ValueError("Unsupported Resolve subtitle style map version.")
    offset = 8
    fields = {}
    keys = set()
    for _ in range(count):
        size = struct.unpack_from(">I", blob, offset)[0]
        offset += 4
        key = blob[offset:offset + size].decode("utf-16-be")
        offset += size
        if not key or key in keys:
            raise ValueError("Invalid Resolve subtitle style map key.")
        keys.add(key)
        field_start = offset
        value_type, is_null = struct.unpack_from(">IB", blob, offset)
        offset += 5
        if value_type == 1:  # QVariant Bool
            value_length = 1
        elif value_type == 2:  # QVariant Int
            value_length = 4
        elif value_type in {10, 12}:  # QVariant QString or QByteArray
            size = struct.unpack_from(">I", blob, offset)[0]
            value_length = 4 + (0 if size == 0xFFFFFFFF else size)
        else:
            raise ValueError("Unsupported Resolve subtitle style map field.")
        end = offset + value_length
        if end > len(blob) or is_null not in {0, 1}:
            raise ValueError("Truncated Resolve subtitle style map field.")
        is_cache = (
            key == "ExcludeTrackFromSequenceCaching"
            and value_type == 1 and not is_null and blob[offset] in {0, 1}
        )
        if not is_cache:
            fields[key] = blob[field_start:end]
        offset = end
    if offset != len(blob):
        raise ValueError("Unexpected data at the end of the subtitle style map.")
    return fields


def _same_subtitle_style(expected: str, actual: str) -> bool:
    try:
        expected_bytes, actual_bytes = bytes.fromhex(expected), bytes.fromhex(actual)
        if expected_bytes == actual_bytes:
            return True
        return _subtitle_style_fields(expected_bytes) == _subtitle_style_fields(actual_bytes)
    except (ValueError, struct.error):
        return False


def _subtitle_write_selection(cues: Sequence[dict], timeline: dict) -> tuple[list[int], dict]:
    write_indices = []
    skipped_indices = []
    warn_indices = []
    flagged = []
    last_end = 0
    for index, cue in enumerate(cues):
        row = [cue.get(key) for key in ("start_frame", "end_frame", "text")]
        start, end, text = row
        flags = [
            {**flag, "cue_idx": index, "level": _subtitle_flag_level(flag)}
            for flag in cue.get("flags") or ()
        ]
        skip = subtitle_has_error(cue)
        if not skip:
            try:
                drt.cue_list([row], timeline["duration"], "cues", False)
            except ValueError:
                detail = "请检查入点、出点和字幕文字。时码须在时间线内，文字须有效且非空。"
            else:
                detail = "该条字幕与前一句的时码重叠或顺序有误。" if start < last_end else ""
            if detail:
                flags.append({
                    "cue_idx": index, "start": start, "end": end, "text": text,
                    "level": "ERROR", "code": "ERR_STRUCT", "detail": detail,
                    "suggested_start": None, "suggested_end": None,
                })
                skip = True
        flagged.extend(flags)
        if skip:
            skipped_indices.append(index)
            continue
        write_indices.append(index)
        last_end = end
        if any(flag["level"] == "WARN" for flag in flags):
            warn_indices.append(index)

    audit = {
        "episode": timeline["name"], "timeline_name": timeline["name"], "total_cues": len(cues),
        "error_count": sum(flag["level"] == "ERROR" for flag in flagged),
        "warn_count": sum(flag["level"] == "WARN" for flag in flagged),
        "ok_cues": len(cues) - len({flag["cue_idx"] for flag in flagged}),
        "flagged": flagged,
    }
    return write_indices, {
        "skipped_cue_indices": skipped_indices, "warn_cue_indices": warn_indices, "review_audit": audit,
    }


def _subtitle_patch(
    source: Path,
    output: Path,
    template: Path,
    timeline: dict,
    original_manual: list,
    manual_cue_indices: list[int],
    cues: list[dict],
    fields_blob: str | None,
    *,
    write_indices: Sequence[int] | None = None,
) -> tuple[list[list], str]:
    path_before, path_after = output.with_name("stage_base.drt"), output.with_name("stage_generated.drt")
    target_track = timeline["subtitle_track"]
    before_items: list[ET.Element] = []
    old_style = ""

    def clear_target(section: ET.Element, xml: str) -> None:
        nonlocal old_style
        if not _drt_tracks(section) and target_track == 1:
            _inject_blank_track(section, xml, template)
        track, items = drt.track_items(section, target_track)
        actual = _drt_rows(track, timeline["start_frame"])
        if actual != original_manual:
            raise ValueError("原时间线手工字幕已变动，请重新生成审校稿。")
        old_style = track.findtext("FieldsBlob") or ""
        before_items.extend(items)
        for item in before_items:
            items.remove(item)

    _section_archive(source, path_before, clear_target)
    selected = range(len(cues)) if write_indices is None else write_indices
    cue_rows = [_cue_values(cues[index]) for index in selected]
    positions = {index: position for position, index in enumerate(selected)}
    # The stable review cue indices let edits preserve each manual cue's Resolve generator.
    if len(before_items) != len(manual_cue_indices) or any(
        not 0 <= index < len(cues) or cues[index].get("source") != "manual" for index in manual_cue_indices
    ):
        raise ValueError("审校稿中的手工字幕标识与源时间线不一致。")
    plan = {
        "timeline_start_frame": timeline["start_frame"],
        "timeline_end_frame": timeline["end_frame"],
        "timeline_name": timeline["name"],
        "mode": "add",
        "track": target_track,
        "expected_before": [],
        "cues": cue_rows,
    }
    drt.patch_archive(path_before, path_after, plan, draft_path=template, fields_blob_hex=fields_blob)
    if not before_items:
        path_after.rename(output)
        return cue_rows, fields_blob or old_style

    def restore_manual(section: ET.Element, _: str) -> None:
        _, items = drt.track_items(section, target_track)
        for index, item, original in zip(manual_cue_indices, before_items, original_manual):
            if index not in positions:
                continue
            position = positions[index]
            before = copy.deepcopy(item)
            edited = cue_rows[position]
            if edited != original:
                generator = drt.generator(before)
                generator.find("Start").text = str(edited[0] + timeline["start_frame"])
                generator.find("Duration").text = str(edited[1] - edited[0])
                generator.find("Name").text = edited[2]
            items.remove(items[position])
            items.insert(position, before)

    _section_archive(path_after, output, restore_manual)
    return cue_rows, fields_blob or old_style


class SubtitlePipeline:
    """Run subtitle inference and preserve the separate review and commit steps."""

    use_workspace_script = False
    review_marker_writer = None

    def __init__(self, bridge: ResolveBridge, cfg: AppConfig, model_pool: ModelPool | None = None):
        self.bridge = bridge
        self.cfg = cfg
        self.model_pool = model_pool if model_pool is not None else ModelPool(cfg)
        self._recognition_cache = RecognitionCache()

    def prepare(
        self,
        timeline_id: str,
        work_dir: Path,
        *,
        profile: ProfileConfig | None = None,
        options: dict | None = None,
        script_lines: Sequence[str] = (),
        hotwords: Sequence[str] = (),
        progress: Callable[[str, str], None] | None = None,
    ) -> dict:
        import numpy as np

        options = dict(options or {})
        defaults = (profile or ProfileConfig()).subtitle
        if self.use_workspace_script and script_lines:
            hotwords = episode_hotwords(script_lines, hotwords)
        if all(options.get(key) is None for key in ("audio_tracks", "dialogue_tracks", "track_ids")):
            options["dialogue_tracks"] = defaults.dialogue_tracks or None
        notify = progress or (lambda stage, message: None)
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        notify("collecting", "正在读取时间线、对白轨与手工字幕。")
        source = self.bridge.inspect_timeline(timeline_id)
        timeline = _timeline_metadata(source, options)
        if options.get("expected_project_id") and options["expected_project_id"] != timeline["project_id"]:
            raise ResolveConnectionError("当前 Resolve 工程已切换，请打开此任务的原工程后重试。")
        selected = _select_audio_tracks(source, options)
        timeline["audio_track_indices"] = [int(track["index"]) for track in selected]
        clips, warnings = _dialogue_clips(selected, timeline)
        digest = _source_digest(timeline, clips)
        manual = []
        if source.get("subtitle_tracks"):
            with resolve_workdir("sub_src_", base=work_dir) as folder:
                draft_path = folder / "source.drt"
                self.bridge.export_timeline_drt(timeline_id, draft_path, expected_project_id=timeline["project_id"])
                tracks = _read_drt_rows(draft_path, timeline["start_frame"])
                manual = tracks[timeline["subtitle_track"] - 1]
            if any(not 0 <= start < end <= timeline["duration"] for start, end, _ in manual):
                raise ValueError("现有手工字幕超出时间线范围，无法安全继承。")
        cues = [
            {"start_frame": start, "end_frame": end, "text": text, "source": "manual", "confidence": None}
            for start, end, text in manual
        ]

        notify("extracting_audio", "正在按剪点和变速拼接原声。")
        sample_count = max(1, round(timeline["duration"] / timeline["fps"] * SAMPLE_RATE))
        if any(clip["file_path"] and Path(clip["file_path"]).is_file() for clip in clips):
            audio, used, _ = asr.stitch_timeline_pcm(
                _ffmpeg_path(self.cfg),
                {"fps": timeline["fps"], "clips": clips, "_parallel_decode": self.use_workspace_script},
                0, timeline["duration"],
            )
            audio = np.pad(audio, (0, max(0, sample_count - audio.size)))[:sample_count]
        else:
            audio, used = np.zeros(sample_count, dtype=np.float32), []
        if not used:
            warnings.append("没有可读取的对白音频，请检查「对白轨与字幕样式」里的音轨选择。")
        covered = _covering_ranges(used, timeline["duration"])
        model_audio = audio
        if used and options.get("vocal_separation"):
            notify("separating", "正在提取人声。")
            try:
                separated = np.asarray(self.model_pool.separate(audio, sr=SAMPLE_RATE), dtype=np.float32)
                if separated.shape != audio.shape or not np.isfinite(separated).all():
                    raise ValueError("人声模型返回了无效音轨。")
                model_audio = separated
            except Exception as exc:
                warnings.append(f"人声分离不可用，已按原对白轨继续处理。{exc}")
        wave_data = _extract_waveform(model_audio, covered, timeline["fps"])
        free = _free_ranges(manual, timeline["duration"])
        language = str(options.get("language") or "Chinese")
        sync_digest = None
        windows = []
        if (self.use_workspace_script and script_lines and free and not options.get("use_llm")
                and all(options.get(k) is None for k in ("audio_tracks", "dialogue_tracks", "track_ids"))):
            windows = _linked_sync_windows(source, timeline, clips)

        recognition = None

        def read_gaps(primary):
            nonlocal sync_digest
            from .supplement_audio import insert_verified, read_windows
            fps = timeline["fps"]

            def decode(window):
                return asr.stitch_timeline_pcm(
                    _ffmpeg_path(self.cfg), {"fps": fps, "clips": window["clips"]},
                    window["start"], window["end"],
                )

            notify("transcribing", "正在核对主对白轨空档内的关联同期声。")
            before = _sync_digest(windows)
            extra, failed = read_windows(
                windows, primary, script_lines, free, fps, language, recognition or self.model_pool, decode, _recognized_tokens,
                separate=model_audio is not audio,
            )
            if failed:
                warnings.append("有同期声片段无法复核，已保留主对白轨识别结果，请检查空档。")
            if not extra:
                return primary
            sync_digest = before
            augmented = insert_verified(primary, extra, audio, model_audio, fps, used)
            merged = _covering_ranges(used, timeline["duration"])
            wave_data.update(_extract_waveform(model_audio, merged, fps))
            timeline["verified_sync_dialogue"] = [
                {key: item[key] for key in ("start", "end", "text", "onset", "stop")} for item in extra
            ]
            notify("transcribing", f"已从 A2 关联同期声找回 {len(extra)} 段有原声和剧本依据的对白。")
            return augmented

        generated = []
        extra_asr_warning = None
        if free and used and max(wave_data["full_db"], default=-90.0) > -65.0:
            llm = options.get("llm") or self.cfg.llm
            if isinstance(llm, dict):
                llm = LLMSettings(**llm)
            notify("transcribing", "正在进行 Qwen 转写和字级对齐。")
            if (self.use_workspace_script and type(self.model_pool) is ModelPool
                    and not options.get("use_llm") and not options.get("vocal_separation")
                    and timeline["project_id"] and timeline["id"] and not warnings
                    and len(used) == len(clips) and all(c["media_id"] for c in clips)
                    and all(c["media_id"] for w in windows for c in w["clips"])):
                # Re-read the timeline, manual captions and PCM on every run. Only raw model
                # evidence from a completed draft with the same inputs can be reused.
                recognition = self._recognition_cache.begin(self.model_pool, self.cfg, (
                    digest, _sync_digest(windows) if windows else None, manual, language, hotwords,
                    asdict(defaults), tuple(options.get(k) for k in ("audio_tracks", "dialogue_tracks", "track_ids")),
                ), script_lines)
            generated, extra_asr_warning = self._transcribe_cues(
                model_audio, timeline, wave_data, free, defaults,
                language, script_lines, hotwords, llm if options.get("use_llm") else None, warnings, notify,
                **({"gap_reader": read_gaps} if windows else {}),
                **({"pool": recognition} if recognition else {}),
            )
            if recognition and recognition.hits:
                notify("aligning", f"已复用 {recognition.hits} 次相同原声的识别或对齐结果，正在复核字幕。")
            cues.extend(generated)
            if self.use_workspace_script and generated:
                # Keep this out of the digest of the original Resolve timeline.
                timeline["require_complete_subtitles"] = True
                selected_context = getattr(script_lines, "resolved", None)
                if selected_context is not None:
                    script_lines = selected_context
                    hotwords = selected_context.hotwords
        manual_order = {id(cue): index for index, cue in enumerate(cues) if cue["source"] == "manual"}
        cues.sort(key=lambda cue: cue["start_frame"])
        manual_cue_indices = sorted(
            (index for index, cue in enumerate(cues) if cue["source"] == "manual"),
            key=lambda index: manual_order[id(cues[index])],
        )
        extra_issues = {
            index: [extra_asr_warning]
            for index, cue in enumerate(cues)
            if extra_asr_warning and cue["source"] != "manual"
        }
        for index, cue in enumerate(cues):
            if issues := cue.pop("_script_issues", None):
                extra_issues.setdefault(index, []).extend(issues)
        if not cues:
            warnings.append("没有生成可写入的字幕。")

        notify("auditing", "正在按波形和剧本校验字幕。")
        audit = _audit(
            cues, timeline, wave_data, manual, defaults, script_lines, hotwords, extra_issues,
            repair_generated=True,
        )
        cache_dir = work_dir / f"review_{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory(dir=work_dir, prefix="draft_") as folder:
            draft_dir = Path(folder)
            asr._save_pcm_wav(audio, draft_dir / "dialogue.wav", SAMPLE_RATE)
            if model_audio is not audio:
                np.save(draft_dir / "vocals.npy", model_audio, allow_pickle=False)
            (draft_dir / "waveform.json").write_text(
                json.dumps(wave_data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
            )
            metadata = {
                "timeline": timeline,
                "source_digest": digest,
                "sync_digest": sync_digest,
                "manual": manual,
                "manual_cue_indices": manual_cue_indices,
                "script_lines": list(script_lines),
                "hotwords": list(hotwords),
                "language": language,
                "subtitle_defaults": asdict(defaults),
                "selected_preset_name": options.get("preset_name") or "",
                "extra_issues": extra_issues,
            }
            (draft_dir / "review.json").write_text(
                json.dumps(metadata, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
            )
            draft_dir.rename(cache_dir)
        if recognition and generated and not extra_asr_warning and not warnings and not audit.get("error_count"):
            recognition.commit()
        return {
            "timeline": timeline,
            "cues": cues,
            "audit": audit,
            "warnings": warnings,
            "audio_path": str(cache_dir / "dialogue.wav"),
            "waveform_path": str(cache_dir / "waveform.json"),
            "cache_path": str(cache_dir / "review.json"),
        }

    def _transcribe_cues(
        self, audio, timeline, wave_data, free, defaults, language,
        script_lines, hotwords, llm, warnings, notify, *, gap_reader=None, pool=None,
    ) -> tuple[list[dict], dict | None]:
        context = "人名与专有词：" + "、".join(hotwords) if hotwords else ""
        text, baseline = self._recognize(audio, wave_data, language, context, **({"pool": pool} if pool else {}))
        pool = pool or self.model_pool
        if not text and not baseline:
            return [], None
        if not text:
            text = "".join(token["text"] for token in baseline)
        if "".join(token["text"] for token in baseline) != text:
            baseline = _align_episode(pool, audio, text, language, baseline)
        if gap_reader is not None:
            baseline = gap_reader(baseline)
            text = "".join(token["text"] for token in baseline)
        if self.use_workspace_script and script_lines and llm is None:
            from .spoken_prefix import recover_prefixes
            baseline, recovered = recover_prefixes(
                baseline, script_lines, audio, pool, wave_data, free, timeline["fps"], language,
            )
            if recovered:
                text = "".join(token["text"] for token in baseline)
                timeline["spoken_prefixes"] = recovered
                notify("aligning", f"已通过三段原声交叉核对找回 {len(recovered)} 处句首漏字。")
        sentence_breaks = {}
        position = 0
        for token in baseline:
            sentence_breaks.update({position + mark: gap for mark, gap in token.get("sentence_breaks", {}).items()})
            position += len(token["text"])

        revised = text
        source = "asr"
        preferred_breaks = ()
        script_breaks = ()
        speaker_breaks = ()
        sentence_ends = ()
        supported = True
        if script_lines:
            if self.use_workspace_script:
                (script_lines, hotwords, revised, script_breaks, supported,
                 speaker_breaks, sentence_ends) = resolve_reference(script_lines, text, hotwords)
                if not supported:
                    warnings.append("对白和所选集数缺少连续匹配，请核对剧本、集数和对白轨。")
                notify("script", f"已核对 {len(script_lines)} 行剧本对白，匹配 {len(script_breaks)} 处句界。")
            else:
                correction = correct_episode_text(script_lines, text, hotwords=hotwords)
                revised = clean_subtitle_text(correction.get("text") or text)
            if revised != text:
                source = "script"
        if llm is not None:
            try:
                settings = replace(llm, enabled=True)
                correction = request_llm_correction(
                    settings, _asr_draft(baseline, wave_data["speech_islands"], defaults.gap_snap_sec),
                    script_lines, hotwords, defaults.max_visual_chars,
                )
                if correction:
                    proposed = clean_subtitle_text(correction["text"]) or revised
                    if script_lines and proposed != revised:
                        proposed = correct_episode_text(script_lines, proposed, hotwords=hotwords)["text"]
                    if proposed != revised:
                        revised = proposed
                        source = "llm"
                    preferred_breaks = correction.get("preferred_breaks") or ()
                else:
                    warnings.append("外部校对没有返回可用结果，已使用本地校对。")
            except Exception:
                warnings.append("外部校对请求失败，已使用本地校对。")

        warning = None
        local_spelling = revised != text and source == "script" and len(revised) == len(text)
        if local_spelling:
            baseline = _apply_script_spelling(baseline, revised)
        elif revised != text:
            notify("aligning", "正在用本地模型重新对齐改动后的文字。")
            try:
                baseline = _align_episode(pool, audio, revised, language, baseline)
            except (RuntimeError, ValueError):
                warnings.append("校对后的文本无法重新锁帧，已保留原转写供审校。")
                revised = text
                preferred_breaks = ()
                source = "asr"
                warning = _cue_issue("WARN_ALIGN_FAILED", "校对文本自动对齐失败，请核对原转写与时码。")
        if revised != text and sentence_breaks and not local_spelling:
            sentence_breaks = {
                mark + block.b - block.a: gap
                for block in SequenceMatcher(None, text, revised, autojunk=False).get_matching_blocks()
                for mark, gap in sentence_breaks.items() if block.a < mark < block.a + block.size
            }
        baseline = _recover_collapsed_words(
            pool, audio, baseline, wave_data, free, timeline["fps"], defaults, language, hotwords,
        )
        substitutions = []
        timing_notes = []
        if self.use_workspace_script and source != "llm" and len(revised) == len(text):
            from .phrase_timing import recover_clocks
            baseline, adjusted, timing_notes = recover_clocks(
                pool, audio, baseline, text, wave_data, free, timeline["fps"], language,
                sentence_breaks, sentence_ends, speaker_breaks, script_lines if supported else (),
            )
            if adjusted:
                notify("aligning", f"已通过局部原声复核修正 {len(adjusted)} 处异常时码。")
                timeline["local_timing_repairs"] = adjusted
            if supported and script_lines and len(free) == 1 and free[0] == (0, timeline["duration"]):
                # Variable-length substitutions must never bridge a manual caption.
                from .phrase_display import map_offset, recover_display
                (baseline, script_breaks, speaker_breaks, sentence_ends, substitutions) = recover_display(
                    baseline, script_lines, script_breaks, speaker_breaks, sentence_ends, text,
                )
                if substitutions:
                    source = "script"
                    sentence_breaks = {map_offset(pos, substitutions): gap for pos, gap in sentence_breaks.items()}
                    for note in timing_notes:
                        for key in ("start", "end"):
                            note[key] = map_offset(note[key], substitutions)
        if speaker_breaks and source != "llm" and list(free) == [(0, timeline["duration"])]:
            displayed = "".join(t["text"] for t in baseline)
            timeline["speaker_offsets"] = sorted(speaker_breaks)
            timeline["speaker_text_hash"] = hashlib.sha256(displayed.encode("utf-8")).hexdigest()
        cues = _fill_uncovered(
            baseline, free, timeline, wave_data, defaults, hotwords, source, preferred_breaks, sentence_breaks,
            script_breaks=script_breaks if source != "llm" else (),
            same_line_commas=getattr(script_lines, "same_line_commas", ()) if source != "llm" else (),
            speaker_breaks=speaker_breaks if source != "llm" else (),
            sentence_ends=sentence_ends if source != "llm" else (),
            original_reading=text if self.use_workspace_script and (local_spelling or substitutions) else "",
            substitutions=substitutions, timing_notes=timing_notes,
        )
        if cues and not supported:
            cues[0].setdefault("_script_issues", []).append(_cue_issue(
                "SCRIPT_UNMATCHED", "本集对白与剧本匹配不足，请检查剧本集数和对白音轨。",
            ))
        if (self.use_workspace_script and supported and script_lines and source != "llm"
                and list(free) == [(0, timeline["duration"])]):
            protected = {*script_breaks, *sentence_breaks, *speaker_breaks, *sentence_ends, *preferred_breaks}
            for repair in timeline.get("local_timing_repairs", ()):
                start, stop = repair["affected_start"], repair["end"]
                if substitutions:
                    start, stop = map_offset(start, substitutions), map_offset(stop, substitutions)
                protected.update(range(start, stop + 1))
            _retime_joined_cues(
                cues, baseline, wave_data, timeline["fps"], defaults.min_frames, script_lines, protected,
            )
        _trim_quiet_short_cues(
            pool, audio, cues, wave_data, free, timeline["fps"], defaults.min_frames, language,
        )
        return cues, warning

    def _recognize(self, audio: Any, wave_data: dict, language: str, context: str, *, pool=None) -> tuple[str, list[dict]]:
        pool = pool or self.model_pool
        batched = getattr(pool, "transcribe_segments", None)
        if callable(batched) and self.cfg.asr_device.lower() != "cpu":
            cuts = _asr_chunk_bounds(wave_data, len(audio))
            intervals = list(zip(cuts, cuts[1:]))
            if len(intervals) > 1:
                try:
                    results = batched([audio[start:end] for start, end in intervals], language=language, context=context)
                    if len(results) != len(intervals):
                        raise ValueError("语音分段的识别结果数量不一致。")
                    texts = []
                    tokens = []
                    for (start, end), result in zip(intervals, results):
                        text, timed = _recognized_tokens(result, (end - start) / SAMPLE_RATE, start / SAMPLE_RATE)
                        if not text or not timed or "".join(token["text"] for token in timed) != text:
                            raise ValueError("语音分段没有返回完整的逐字对齐。")
                        texts.append(text)
                        tokens.extend(timed)
                    return "".join(texts), tokens
                except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
                    # Whole-episode inference can recover text from ambiguous segment results.
                    pass
        recognized = pool.transcribe(audio, language=language, context=context)
        return _recognized_tokens(recognized, len(audio) / SAMPLE_RATE)

    @staticmethod
    def _review_data(prepared: dict) -> tuple[Path, dict, dict]:
        path = Path(prepared["cache_path"])
        metadata = json.loads(path.read_text(encoding="utf-8"))
        wave_data = json.loads(path.with_name("waveform.json").read_text(encoding="utf-8"))
        return path.parent, metadata, wave_data

    def update_cues(
        self,
        prepared: dict,
        cues: Sequence[dict],
        edits: Sequence[dict],
        *,
        insertions: Sequence[dict] = (),
        deletions: Sequence[int] = (),
        realign: bool = False,
        profile: ProfileConfig | None = None,
        script_lines: Sequence[str] | None = None,
    ) -> dict:
        work_dir, metadata, wave_data = self._review_data(prepared)
        timeline = metadata["timeline"]
        defaults = profile.subtitle if profile else SubtitleDefaults(**metadata["subtitle_defaults"])
        text_lines = metadata["script_lines"] if script_lines is None else script_lines
        state = prepared.get("review_state", metadata)
        issues = {int(index): list(flags) for index, flags in state["extra_issues"].items()}
        updated = [dict(cue) for cue in cues]
        to_align = set()
        removed = set()
        for index in deletions:
            if type(index) is not int or not 0 <= index < len(cues):
                raise ValueError(f"字幕序号无效：{index!r}")
            if index in removed:
                raise ValueError(f"同一批删除重复包含第 {index + 1} 条字幕。")
            if cues[index].get("source") == "manual":
                raise ValueError(f"第 {index + 1} 条为源时间线的手工字幕，无法删除。")
            removed.add(index)
        seen = set()
        for edit in edits:
            index = edit.get("cue_idx")
            if type(index) is not int or not 0 <= index < len(cues):
                raise ValueError(f"字幕序号无效：{index!r}")
            if index in removed:
                raise ValueError(f"同一批操作不能同时修改和删除第 {index + 1} 条字幕。")
            if index in seen:
                raise ValueError(f"同一批修改重复包含第 {index + 1} 条字幕。")
            seen.add(index)
            cue = updated[index]
            for key in ("start_frame", "end_frame"):
                if key in edit:
                    if type(edit[key]) is not int:
                        raise ValueError(f"字幕字段 {key} 必须是整数帧。")
                    cue[key] = edit[key]
            if "text" in edit:
                if not isinstance(edit["text"], str):
                    raise ValueError("字幕文本必须是字符串。")
                cue["text"] = edit["text"]
            if edit.get("realign", realign):
                to_align.add(index)
            retained = [flag for flag in issues.pop(index, []) if flag.get("code") == "SCRIPT_ADOPTED"
                        and flag.get("script_text") == cue["text"]]
            if retained:
                issues[index] = retained

        for insertion in insertions:
            start, end, text = (insertion.get(key) for key in ("start_frame", "end_frame", "text"))
            if type(start) is not int or type(end) is not int:
                raise ValueError("新增字幕的起止帧必须是整数。")
            if not isinstance(text, str) or not clean_subtitle_text(text):
                raise ValueError("请输入新增字幕的文字。")
            if insertion.get("realign", realign):
                to_align.add(len(updated))
            updated.append({"start_frame": start, "end_frame": end, "text": text, "source": "review"})

        order = sorted(
            (index for index in range(len(updated)) if index not in removed),
            key=lambda index: updated[index]["start_frame"],
        )
        positions = {old: new for new, old in enumerate(order)}
        updated = [updated[index] for index in order]
        last_end = 0
        for index, cue in enumerate(updated):
            start, end = cue["start_frame"], cue["end_frame"]
            if not 0 <= start < end <= timeline["duration"]:
                raise ValueError(f"第 {index + 1} 条字幕的起止帧超出时间线范围或顺序无效。")
            if start < last_end:
                raise ValueError(f"第 {index} 条和第 {index + 1} 条字幕的时码重叠。")
            last_end = end

        issues = {positions[index]: flags for index, flags in issues.items() if index in positions}
        for index in sorted(positions[old] for old in to_align):
            try:
                self._realign_cue(work_dir, metadata, wave_data, updated, index, defaults)
            except (RuntimeError, ValueError) as exc:
                issues.setdefault(index, []).append(
                    _cue_issue("WARN_ALIGN_FAILED", f"保留当前时码。{exc}")
                )
        audit = _audit(
            updated, timeline, wave_data, metadata["manual"], defaults, text_lines, metadata["hotwords"], issues,
        )
        return {
            "cues": updated,
            "audit": audit,
            "cue_index_map": [positions.get(index) for index in range(len(cues))],
            "review_state": {
                "manual_cue_indices": [positions[index] for index in state["manual_cue_indices"]],
                "extra_issues": issues,
            },
        }

    def _realign_cue(self, work_dir, metadata, wave_data, cues, index, defaults) -> None:
        import numpy as np

        cue = cues[index]
        text = clean_subtitle_text(cue["text"])
        if not text:
            raise ValueError("请输入要对齐的字幕。")
        timeline = metadata["timeline"]
        fps = timeline["fps"]
        sequence_start = cues[index - 1]["end_frame"] if index else 0
        sequence_end = cues[index + 1]["start_frame"] if index + 1 < len(cues) else timeline["duration"]
        lo = max(0, sequence_start)
        hi = min(timeline["duration"], sequence_end)
        pad = math.ceil(0.25 * fps)
        start = max(lo, cue["start_frame"] - pad)
        end = min(hi, cue["end_frame"] + pad)
        if end <= start:
            raise ValueError("相邻字幕之间没有有效的对齐范围。")
        if end - start > _ALIGN_WINDOW_SEC * fps:
            raise ValueError("待对齐字幕的范围过长，请先调整该句起止帧。")
        first_sample, last_sample = (round(frame * SAMPLE_RATE / fps) for frame in (start, end))
        vocal_path = work_dir / "vocals.npy"
        if vocal_path.is_file():
            pcm = np.load(vocal_path, mmap_mode="r", allow_pickle=False)[first_sample:last_sample]
        else:
            with wave.open(str(work_dir / "dialogue.wav"), "rb") as raw:
                raw.setpos(min(first_sample, raw.getnframes()))
                pcm = np.frombuffer(raw.readframes(last_sample - first_sample), dtype="<i2").astype(np.float32) / 32768

        baseline = [{"text": raw} for raw in cue["text"].split()]
        tokens = _align_episode(self.model_pool, pcm, text, metadata["language"], baseline)
        start_sec = first_sample / SAMPLE_RATE + tokens[0]["start_sec"]
        end_sec = first_sample / SAMPLE_RATE + tokens[-1]["end_sec"]
        tolerance = 3 / fps
        start_edge = min(
            (island["start_sec"] for island in wave_data["speech_islands"] if island["end_sec"] > start_sec),
            key=lambda edge: abs(edge - start_sec), default=start_sec,
        )
        end_edge = min(
            (island["end_sec"] for island in wave_data["speech_islands"] if island["start_sec"] < end_sec),
            key=lambda edge: abs(edge - end_sec), default=end_sec,
        )
        if abs(start_edge - start_sec) < tolerance:
            start_sec = start_edge
        if abs(end_edge - end_sec) < tolerance:
            end_sec = end_edge
        frame_start = max(lo, math.floor(start_sec * fps + 1e-6))
        island_ends = [island["end_sec"] for island in wave_data["speech_islands"]]
        if index:
            previous = _adjacent_speech_bounds(cues[index - 1], cue, wave_data, island_ends, fps, defaults.min_frames)
            if previous and lo <= previous[1] < cue["start_frame"]:
                frame_start = previous[1]
        frame_end = min(hi, max(frame_start + defaults.min_frames, math.ceil(end_sec * fps - 1e-6)))
        if index + 1 < len(cues):
            following = _adjacent_speech_bounds(cue, cues[index + 1], wave_data, island_ends, fps, defaults.min_frames)
            if following and following[0] < cue["end_frame"] and following[0] - frame_start >= defaults.min_frames:
                frame_end = following[0]
        frame_start = min(frame_start, max(lo, frame_end - defaults.min_frames))
        if frame_end <= frame_start:
            raise ValueError("重对齐没有返回可用的帧区间。")
        cue["start_frame"], cue["end_frame"] = frame_start, frame_end

    def commit(
        self,
        prepared: dict,
        cues: Sequence[dict],
        *,
        profile: ProfileConfig | None = None,
        owned_tl_id: str | None = None,
        conflict_policy: str | None = None,
        script_lines: Sequence[str] | None = None,
    ) -> dict:
        work_dir, metadata, wave_data = self._review_data(prepared)
        original = metadata["timeline"]
        defaults = profile.subtitle if profile else SubtitleDefaults(**metadata["subtitle_defaults"])
        reference_lines = metadata["script_lines"] if script_lines is None else script_lines
        write_indices, selection = _subtitle_write_selection(cues, original)
        if original.get("require_complete_subtitles") and any(
            cues[index].get("source") in _GENERATED_CUE_SOURCES for index in selection["skipped_cue_indices"]
        ):
            return {
                "timeline_id": None, "written_cues": 0, "audit": None,
                "incomplete_subtitles": True, **selection,
            }
        if not write_indices:
            return {"timeline_id": None, "written_cues": 0, "audit": None, **selection}
        source = self.bridge.inspect_timeline(original["id"])
        timeline = _timeline_metadata(source, {"subtitle_track": original["subtitle_track"]})
        selected = _select_audio_tracks(source, {"audio_tracks": original["audio_track_indices"]})
        timeline["audio_track_indices"] = [int(track["index"]) for track in selected]
        clips, _ = _dialogue_clips(selected, timeline)
        if _source_digest(timeline, clips) != metadata["source_digest"]:
            raise ValueError("源时间线或对白素材在审校期间发生变化，请重新生成审校稿。")
        if metadata.get("sync_digest") and _sync_digest(_linked_sync_windows(source, timeline, clips)) != metadata["sync_digest"]:
            raise ValueError("用于核对对白的 A2 同期声已变化，请重新生成审校稿。")

        final_name = defaults.name_prefix + original["name"]
        if final_name == original["name"]:
            raise ValueError("字幕成品需要使用与原时间线不同的名称。")
        chosen_policy = conflict_policy or ("archive_owned" if owned_tl_id else "refuse")
        target_track = original["subtitle_track"]
        origin = original["start_frame"]
        with resolve_workdir("sub_commit_", base=work_dir.parent) as temporary_dir:
            original_path = temporary_dir / "source.drt"
            output_path = temporary_dir / "output.drt"
            actual_path = temporary_dir / "readback.drt"
            self.bridge.export_timeline_drt(original["id"], original_path, expected_project_id=original["project_id"])
            with zipfile.ZipFile(original_path) as archive:
                _, _, _, section = _read_subtitle_section(archive)
                source_tracks = _drt_tracks(section)
                original_styles = [track.findtext("FieldsBlob") or "" for track in source_tracks]
                source_rows = [_drt_rows(track, origin) for track in source_tracks]
            requested_preset = metadata["selected_preset_name"]
            preserve_style = (
                metadata["manual"] and not requested_preset and defaults.preset_name == SubtitleDefaults().preset_name
                and target_track <= len(original_styles) and original_styles[target_track - 1]
            )
            if preserve_style:
                fields_blob = None
                preset_name = None
                preset_source = "original_track"
            else:
                preset_name, fields_blob, preset_source = _preset_blob(
                    self.cfg, requested_preset or defaults.preset_name
                )
            cue_rows, expected_style = _subtitle_patch(
                original_path, output_path, SUBTITLE_DRAFT_TEMPLATE, original,
                metadata["manual"], prepared.get("review_state", metadata)["manual_cue_indices"],
                list(cues), fields_blob, write_indices=write_indices,
            )
            expected_tracks = list(source_rows)
            if expected_tracks:
                expected_tracks[target_track - 1] = cue_rows
            else:
                expected_tracks.append(cue_rows)
            if _read_drt_rows(output_path, origin) != expected_tracks:
                raise ValueError("写回前的 DRT 字幕条目与审校稿不一致。")

            def verify(imported: Any) -> dict:
                if (
                    int(imported.GetStartFrame()) != origin
                    or int(imported.GetEndFrame()) != original["end_frame"]
                    or not math.isclose(float(imported.GetSetting("timelineFrameRate")), original["fps"])
                ):
                    raise ResolveConnectionError("导入后时间线起止帧或帧率与原时间线不一致。")
                if not imported.GetIsTrackEnabled("subtitle", target_track):
                    imported.SetTrackEnable("subtitle", target_track, True)
                    if not imported.GetIsTrackEnabled("subtitle", target_track):
                        raise ResolveConnectionError(f"导入后无法启用 S{target_track} 字幕轨。")
                self.bridge.export_drt(imported, actual_path)
                with zipfile.ZipFile(actual_path) as archive:
                    _, _, _, verified_section = _read_subtitle_section(archive)
                    tracks = _drt_tracks(verified_section)
                    readback = [_drt_rows(track, origin) for track in tracks]
                if readback != expected_tracks:
                    raise ResolveConnectionError("Resolve 回读字幕的文本、时码或轨道与审校稿不一致。")
                actual_style = tracks[target_track - 1].findtext("FieldsBlob") or ""
                if expected_style and not _same_subtitle_style(expected_style, actual_style):
                    raise ResolveConnectionError("Resolve 回读的字幕轨样式与选用预设不一致。")
                readback_cues = [
                    {
                        **cues[index], "start_frame": row[0], "end_frame": row[1], "text": row[2],
                    }
                    for index, row in zip(write_indices, readback[target_track - 1])
                ]
                flags = {
                    position: [
                        {**flag, "cue_idx": position, "level": _subtitle_flag_level(flag)}
                        for flag in cues[index].get("flags") or ()
                        if flag.get("code") == "WARN_ALIGN_FAILED"
                    ]
                    for position, index in enumerate(write_indices)
                }
                audit = _audit(
                    readback_cues, {**original, "name": final_name}, wave_data, metadata["manual"],
                    defaults, reference_lines, metadata["hotwords"], flags,
                )
                result = {"audit": audit, "written_cues": len(cue_rows), "style_verified": bool(expected_style)}
                if self.review_marker_writer is not None:
                    # Still inside the staged import. Failed verification must not replace a prior result.
                    result["review_markers"] = self.review_marker_writer(imported, cues, selection)
                return result

            imported = self.bridge.import_drt_safely(
                output_path, defaults.target_bin, final_name,
                use_custom_settings=original["use_custom_settings"],
                conflict_policy=chosen_policy, owned_tl_id=owned_tl_id,
                expected_project_id=original["project_id"], verify=verify,
            )
        return {
            "timeline_id": imported["timeline_id"],
            "timeline_name": imported["timeline_name"],
            "bin_name": imported["bin_name"],
            "archived_previous_as": imported["archived_previous_as"],
            "subtitle_track": target_track,
            "preset_source": preset_source,
            "preset_name": preset_name,
            **imported["verification"],
            **selection,
            **({"restore_warning": imported["restore_warning"]} if imported.get("restore_warning") else {}),
        }
