"""Conservative acoustic prosody evidence from existing source PCM.

The planner already has a 16 kHz mono 16-bit PCM copy of each source and
aligned character timestamps.  This module only reads those local artefacts:

    annotate(job, rows, groups, lines, report) -> None
    summary(line) -> str

``annotate`` writes ``prosody`` on every selected group and aggregates it on
the matching ``lines[group['line'] - 1]`` item.  ``summary`` returns a short
Chinese hint for a model prompt, or ``""`` when there is no usable evidence.

The measurements are deliberately descriptive: speech rate, quiet gaps,
relative segment loudness, and f0 when periodic voice frames are available.
A relative emphasis candidate requires at least two independent cues
(energy plus duration or pitch).  A loud but otherwise ordinary syllable is
reported only as a loud point.  No acoustic feature is mapped to an emotion
label and no editing decision is made here.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import math
from pathlib import Path
import wave

import numpy as np


SCHEMA_VERSION = 1
PCM_RATE = 16000
PCM_CHANNELS = 1
PCM_WIDTH = 2

FRAME_SECONDS = 0.025
HOP_SECONDS = 0.010
PITCH_FRAME_SECONDS = 0.040
PITCH_HOP_SECONDS = 0.020
MAX_PITCH_FRAMES = 900

PAUSE_MIN_SECONDS = 0.18
LONG_PAUSE_SECONDS = 0.35
SHORT_MIN_CHARS = 4
SHORT_MIN_SECONDS = 0.65
MIN_SNR_DB = 6.0
MIN_VOICED_FRAMES = 4
MIN_VOICED_RATIO = 0.12
PERIODICITY_MIN = 0.45

ENERGY_CUE_DB = 2.5
DURATION_CUE_RATIO = 1.20
PITCH_CUE_SEMITONES = 1.5
LOUD_POINT_DB = 3.0
VOLUME_TREND_DB = 1.5
PITCH_TREND_SEMITONES = 1.2

_NOTE_MEDIUM = "原声较清晰、周期性强且字级覆盖较完整；只表示声学测量中等可信，不等于情绪结论。"
_NOTE_LOW = "部分字音缺失、背景干扰或基频覆盖有限，仅作低可信参考，不单独据此判断情绪。"
_NOTE_SHORT = "短句声学样本偏短，仅作保守参考，不判断重音、语气或情绪。"
_NOTE_NONE = "没有足够清晰且可对齐的人声证据，不输出语气提示。"


class _PcmUnavailable(RuntimeError):
    """The row has no PCM compatible with the existing evidence cache."""


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _round(value, digits=3):
    if value is None or not math.isfinite(float(value)):
        return None
    result = round(float(value), digits)
    return 0.0 if result == 0 else result


def _amp_to_db(amplitude):
    return 20.0 * math.log10(max(float(amplitude), 1e-6))


def _power_mean_db(levels):
    if len(levels) == 0:
        return None
    powers = np.power(10.0, np.asarray(levels, dtype=np.float64) / 10.0)
    return float(10.0 * np.log10(max(float(np.mean(powers)), 1e-12)))


def _rms_db(pcm, rate, start_s, end_s):
    first = max(0, int(round(float(start_s) * rate)))
    last = min(len(pcm), int(round(float(end_s) * rate)))
    if last <= first:
        return -120.0
    segment = np.asarray(pcm[first:last], dtype=np.float64)
    rms = float(np.sqrt(np.mean(segment * segment)))
    return _amp_to_db(rms)


def _load_pcm(row):
    wav = row.get("wav") if isinstance(row, dict) else None
    if not wav:
        raise _PcmUnavailable("缺少原声 PCM")
    path = Path(wav)
    try:
        with wave.open(str(path), "rb") as stream:
            if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (
                PCM_CHANNELS,
                PCM_RATE,
                PCM_WIDTH,
            ):
                raise _PcmUnavailable("原声 PCM 需为 16 kHz 单声道 16-bit")
            frames = stream.getnframes()
            raw = stream.readframes(frames)
    except _PcmUnavailable:
        raise
    except (OSError, EOFError, wave.Error, ValueError, RuntimeError) as error:
        raise _PcmUnavailable(f"原声 PCM 不可读：{type(error).__name__}") from error
    if len(raw) < 2 or len(raw) % 2:
        raise _PcmUnavailable("原声 PCM 为空或长度异常")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return pcm


def _frame_table(pcm, rate):
    """Compute one short-time RMS table per loaded source."""
    frame = max(1, int(round(rate * FRAME_SECONDS)))
    hop = max(1, int(round(rate * HOP_SECONDS)))
    n = len(pcm)
    if n < frame:
        level = _amp_to_db(float(np.sqrt(np.mean(np.asarray(pcm, dtype=np.float64) ** 2))))
        return {
            "levels": np.asarray([level], dtype=np.float64),
            "centers": np.asarray([n / (2.0 * rate)], dtype=np.float64),
            "source_noise_db": -120.0,
        }
    energy = np.square(pcm, dtype=np.float64)
    cumulative = np.empty(n + 1, dtype=np.float64)
    cumulative[0] = 0.0
    np.cumsum(energy, out=cumulative[1:])
    del energy
    starts = np.arange(0, n - frame + 1, hop, dtype=np.int64)
    mean_square = (cumulative[starts + frame] - cumulative[starts]) / float(frame)
    levels = 10.0 * np.log10(np.maximum(mean_square, 1e-12))
    centers = (starts + (frame - 1) / 2.0) / float(rate)
    audible = levels[levels > -95.0]
    source_noise = float(np.percentile(audible, 15)) if len(audible) >= 8 else -120.0
    return {"levels": levels, "centers": centers, "source_noise_db": source_noise}


def _local_noise_db(table, start_s, end_s):
    levels = table["levels"]
    centers = table["centers"]
    mask = (centers >= start_s - 1.5) & (centers <= end_s + 1.5)
    context = levels[mask]
    audible = context[context > -95.0]
    if len(audible) >= 8:
        # The lower tail of audible nearby frames is room tone, breaths or
        # quiet gaps.  It is not assumed to equal the whole-file minimum.
        return float(np.percentile(audible, 15))
    return float(table["source_noise_db"])


def _pitch_frames(pcm, rate, start_s, end_s, floor_db):
    """Return periodic f0 observations and the active-frame denominator.

    The detector uses autocorrelation of 40 ms frames.  Only active,
    periodic frames in 60-350 Hz contribute; no f0 is fabricated for noise.
    """
    frame = int(round(rate * PITCH_FRAME_SECONDS))
    hop = int(round(rate * PITCH_HOP_SECONDS))
    first = max(0, int(math.floor(start_s * rate)))
    last = min(len(pcm), int(math.ceil(end_s * rate)))
    if last - first < frame:
        return np.empty(0), np.empty(0), np.empty(0), 0
    region = np.asarray(pcm[first:last], dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(region, frame)[::hop]
    offsets = np.arange(0, len(frames) * hop, hop, dtype=np.int64)
    frames = frames.astype(np.float64, copy=True)
    frames -= np.mean(frames, axis=1, keepdims=True)
    power = np.mean(frames * frames, axis=1)
    rms_db = 10.0 * np.log10(np.maximum(power, 1e-12))
    times = (first + offsets + (frame - 1) / 2.0) / float(rate)
    keep = (times >= start_s) & (times <= end_s) & (rms_db >= floor_db)
    frames = frames[keep]
    times = times[keep]
    if len(frames) < MIN_VOICED_FRAMES:
        return np.empty(0), np.empty(0), np.empty(0), int(len(frames))
    stride = max(1, int(math.ceil(len(frames) / MAX_PITCH_FRAMES)))
    frames = frames[::stride]
    times = times[::stride]
    frames *= np.hanning(frame)
    nfft = 1 << (2 * frame - 1).bit_length()
    spectrum = np.fft.rfft(frames, n=nfft, axis=1)
    spectral_power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    autocorrelation = np.fft.irfft(spectral_power, n=nfft, axis=1)
    min_lag = max(1, int(math.floor(rate / 350.0)))
    max_lag = min(nfft - 2, int(math.ceil(rate / 60.0)))
    if max_lag <= min_lag + 2:
        return np.empty(0), np.empty(0), np.empty(0), int(len(frames))
    zero_lag = autocorrelation[:, 0]
    usable = zero_lag > 1e-12
    normalized = autocorrelation / np.maximum(zero_lag[:, None], 1e-20)
    search = normalized[:, min_lag : max_lag + 1]
    peak_offset = np.argmax(search, axis=1)
    rows = np.arange(len(search))
    confidence = search[rows, peak_offset]
    lags = min_lag + peak_offset
    previous = normalized[rows, lags - 1]
    current = normalized[rows, lags]
    following = normalized[rows, lags + 1]
    denominator = previous - 2.0 * current + following
    adjustment = np.divide(
        0.5 * (previous - following),
        denominator,
        out=np.zeros_like(denominator),
        where=np.abs(denominator) > 1e-9,
    )
    adjustment = np.clip(adjustment, -0.5, 0.5)
    f0 = rate / (lags + adjustment)
    voiced = usable & (confidence >= PERIODICITY_MIN) & (f0 >= 60.0) & (f0 <= 350.0)
    return times[voiced], f0[voiced], confidence[voiced], int(len(frames))


def _group_bounds(group, line):
    start = group.get("script_start")
    end = group.get("script_end")
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        text = group.get("text")
        if isinstance(text, str) and text:
            if isinstance(line, dict) and type(line.get("start")) is int and type(line.get("end")) is int:
                start, end = line["start"], line["end"]
            else:
                start, end = 0, len(text)
        else:
            start, end = 0, 0
    if not 0 <= start < end:
        return 0, 0
    return start, end


def _mapped_segments(row, group, script_start, script_end):
    """Use the selected row['map'] positions, not an assumed uniform rate.

    The forced aligner repeats a word's span for every character in that
    word.  Identical consecutive spans therefore form one timed segment;
    they are never counted as several independent syllable durations.
    """
    units = row.get("units")
    mapping = row.get("map")
    if not isinstance(units, (list, tuple)) or not isinstance(mapping, dict):
        return []
    text = group.get("text") if isinstance(group.get("text"), str) else ""
    raw = []
    seen_indices = set()
    for position in range(script_start, script_end):
        index = mapping.get(position)
        if type(index) is not int or index in seen_indices or not 0 <= index < len(units):
            continue
        unit = units[index]
        if not isinstance(unit, (list, tuple)) or len(unit) < 3:
            continue
        start = _number(unit[1])
        end = _number(unit[2])
        if start is None or end is None or end <= start or start < 0:
            continue
        offset = position - script_start
        label = text[offset] if 0 <= offset < len(text) else (str(unit[0])[:1] or "字")
        seen_indices.add(index)
        raw.append({"position": position, "start": start, "end": end, "label": label})
    if not raw:
        return []
    by_span = {}
    for item in raw:
        key = (item["start"], item["end"])
        by_span.setdefault(key, []).append(item)
    segments = []
    for (start, end), items in by_span.items():
        items = sorted(items, key=lambda item: item["position"])
        segments.append(
            {
                "start": start,
                "end": end,
                "text": "".join(item["label"] for item in items),
                "chars": len(items),
                "script_index": items[0]["position"],
            }
        )
    segments.sort(key=lambda item: (item["start"], item["end"], item["script_index"]))
    return segments


def _union_seconds(intervals):
    if not intervals:
        return 0.0
    ordered = sorted((float(first), float(last)) for first, last in intervals if last > first)
    if not ordered:
        return 0.0
    total = 0.0
    current_start, current_end = ordered[0]
    for first, last in ordered[1:]:
        if first <= current_end + 1e-9:
            current_end = max(current_end, last)
        else:
            total += current_end - current_start
            current_start, current_end = first, last
    return total + current_end - current_start


def _empty_record(status, reason, script_chars=0, timed_chars=0, confidence="none"):
    coverage = timed_chars / script_chars if script_chars else 0.0
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "reason": reason,
        "confidence": confidence,
        "confidence_note": {
            "medium": _NOTE_MEDIUM,
            "low": _NOTE_LOW,
            "none": _NOTE_NONE,
        }.get(confidence, _NOTE_NONE),
        "group_count": 1,
        "script_chars": int(script_chars),
        "timed_chars": int(timed_chars),
        "coverage": _round(coverage),
        "span_s": None,
        "speech_time_s": None,
        "speech_rate_cps": None,
        "articulation_rate_cps": None,
        "pause_count": 0,
        "pause_total_s": 0.0,
        "long_pause_count": 0,
        "pauses": [],
        "segments": [],
        "level": {
            "rms_dbfs": None,
            "snr_db": None,
            "noise_floor_dbfs": None,
            "active_frame_ratio": None,
            "volume_trend": "insufficient",
            "volume_trend_db": None,
        },
        "pitch": {
            "available": False,
            "median_hz": None,
            "range_st": None,
            "trend": "insufficient",
            "trend_st": None,
            "voiced_frames": 0,
            "voiced_ratio": None,
        },
        "emphasis": {
            "candidates": [],
            "loud_points": [],
            "requires_multiple_cues": True,
        },
    }


def _pitch_summary(times, f0, voiced_frames, voiced_ratio):
    if len(f0) < MIN_VOICED_FRAMES:
        return {"available": False, "voiced_frames": int(voiced_frames), "voiced_ratio": _round(voiced_ratio)}
    median_hz = float(np.median(f0))
    low_hz, high_hz = np.percentile(f0, [10.0, 90.0])
    range_st = 12.0 * math.log2(max(float(high_hz), 1e-6) / max(float(low_hz), 1e-6))
    trend = "insufficient"
    trend_st = None
    if times.size:
        first_time, last_time = float(np.min(times)), float(np.max(times))
        span = last_time - first_time
        if span >= 0.8:
            early = f0[times <= first_time + span / 3.0]
            late = f0[times >= last_time - span / 3.0]
            if len(early) >= 2 and len(late) >= 2:
                trend_st = 12.0 * math.log2(float(np.median(late)) / float(np.median(early)))
                if trend_st >= PITCH_TREND_SEMITONES:
                    trend = "rising"
                elif trend_st <= -PITCH_TREND_SEMITONES:
                    trend = "falling"
                else:
                    trend = "steady"
    return {
        "available": True,
        "median_hz": _round(median_hz, 1),
        "range_st": _round(range_st, 2),
        "trend": trend,
        "trend_st": _round(trend_st, 2),
        "voiced_frames": int(voiced_frames),
        "voiced_ratio": _round(voiced_ratio),
    }


def _analyze_group(row, group, line, pcm, table, load_error):
    if "speech_tokens" in group:
        # An extra spoken address or a rewritten amount can shift all following
        # script offsets. Prefer verified source tokens, including an empty set.
        from speech_evidence import prosody_segments
        script_chars, segments = prosody_segments(group)
    else:
        script_start, script_end = _group_bounds(group, line)
        script_chars = max(0, script_end - script_start)
        segments = _mapped_segments(row, group, script_start, script_end) if row else []
    timed_chars = sum(segment["chars"] for segment in segments)
    record = _empty_record("insufficient", "选段没有可用的字级对齐时码", script_chars, timed_chars)
    if load_error:
        record.update(status="unavailable", reason=load_error)
        return record
    if not segments:
        return record
    rate = PCM_RATE
    duration = len(pcm) / float(rate)
    first_start = min(segment["start"] for segment in segments)
    last_end = max(segment["end"] for segment in segments)
    if first_start < -0.05 or last_end > duration + 0.05:
        record.update(status="unavailable", reason="原声 PCM 长度与字级对齐时码不一致")
        return record
    group_start = max(0.0, first_start)
    group_end = min(duration, last_end)
    if group_end <= group_start:
        record.update(status="insufficient", reason="选段时长无效")
        return record

    frame_mask = (table["centers"] >= group_start) & (table["centers"] <= group_end)
    frames = table["levels"][frame_mask]
    if len(frames) == 0:
        frames = np.asarray([_rms_db(pcm, rate, group_start, group_end)], dtype=np.float64)
    noise_db = _local_noise_db(table, group_start, group_end)
    loud_reference = float(np.percentile(frames, 90.0))
    if loud_reference <= -95.0:
        record.update(status="insufficient", reason="选段原声近似静音，未检出人声")
        return record
    active_threshold = max(loud_reference - 22.0, noise_db + 4.0)
    active = frames[frames >= active_threshold]
    record["level"]["noise_floor_dbfs"] = _round(noise_db, 2)
    if len(active) < 2:
        estimate_snr = loud_reference - noise_db
        record["level"]["rms_dbfs"] = _round(loud_reference, 2)
        record["level"]["snr_db"] = _round(max(0.0, estimate_snr), 2)
        if estimate_snr < MIN_SNR_DB:
            record.update(status="noisy", reason="背景噪声偏高，无法把清晰人声与噪声分开")
        else:
            record.update(status="insufficient", reason="有效语音帧不足")
        return record

    speech_rms_db = _power_mean_db(active)
    snr_db = speech_rms_db - noise_db
    active_ratio = len(active) / float(len(frames))
    record["level"].update(
        rms_dbfs=_round(speech_rms_db, 2),
        snr_db=_round(snr_db, 2),
        active_frame_ratio=_round(active_ratio),
    )
    if snr_db < MIN_SNR_DB:
        record.update(status="noisy", reason="背景噪声偏高，人声信噪比不足")
        return record

    pitch_floor = max(speech_rms_db - 18.0, noise_db + 3.0)
    pitch_times, pitch_f0, periodicity, pitch_candidates = _pitch_frames(
        pcm, rate, group_start, group_end, pitch_floor
    )
    voiced_frames = len(pitch_f0)
    voiced_ratio = voiced_frames / float(pitch_candidates) if pitch_candidates else 0.0
    if voiced_frames < MIN_VOICED_FRAMES or voiced_ratio < MIN_VOICED_RATIO:
        record["pitch"].update(
            voiced_frames=int(voiced_frames),
            voiced_ratio=_round(voiced_ratio),
        )
        record.update(status="insufficient", reason="未检出足够稳定的周期性人声")
        return record
    record["pitch"] = _pitch_summary(pitch_times, pitch_f0, voiced_frames, voiced_ratio)
    median_f0 = float(np.median(pitch_f0))

    span_s = last_end - first_start
    speech_time_s = _union_seconds((segment["start"], segment["end"]) for segment in segments)
    record["span_s"] = _round(span_s, 3)
    record["speech_time_s"] = _round(speech_time_s, 3)
    if span_s >= 0.25 and timed_chars >= 2:
        record["speech_rate_cps"] = _round(timed_chars / span_s, 2)
    if speech_time_s >= 0.20 and timed_chars >= 2:
        record["articulation_rate_cps"] = _round(timed_chars / speech_time_s, 2)

    detailed_segments = []
    for segment in segments:
        seg_rms = _rms_db(pcm, rate, segment["start"], segment["end"])
        seg_pitch = pitch_f0[
            (pitch_times >= segment["start"] - 0.01) & (pitch_times <= segment["end"] + 0.01)
        ]
        seg_f0 = float(np.median(seg_pitch)) if len(seg_pitch) else None
        detailed_segments.append(
            {
                "text": segment["text"],
                "chars": int(segment["chars"]),
                "script_index": int(segment["script_index"]),
                "start_s": _round(segment["start"], 3),
                "end_s": _round(segment["end"], 3),
                "duration_s": _round(segment["end"] - segment["start"], 3),
                "rms_dbfs": _round(seg_rms, 2),
                "f0_hz": _round(seg_f0, 1) if seg_f0 is not None else None,
                "_raw_start": segment["start"],
                "_raw_end": segment["end"],
                "_raw_rms": seg_rms,
                "_raw_f0": seg_f0,
            }
        )

    pauses = []
    for previous, following in zip(segments, segments[1:]):
        gap = following["start"] - previous["end"]
        if gap < PAUSE_MIN_SECONDS:
            continue
        trim = min(0.030, gap * 0.15)
        gap_db = _rms_db(pcm, rate, previous["end"] + trim, following["start"] - trim)
        if gap_db <= speech_rms_db - 10.0 and gap_db <= noise_db + 8.0:
            pauses.append(
                {
                    "after_text": previous["text"],
                    "after_char": previous["text"][-1:] or "字",
                    "after_script_index": int(previous["script_index"]),
                    "start_s": _round(previous["end"], 3),
                    "end_s": _round(following["start"], 3),
                    "seconds": _round(gap, 3),
                    "quiet_dbfs": _round(gap_db, 2),
                }
            )
    record["pauses"] = pauses
    record["pause_count"] = len(pauses)
    record["pause_total_s"] = _round(sum(item["seconds"] for item in pauses), 3)
    record["long_pause_count"] = sum(item["seconds"] >= LONG_PAUSE_SECONDS for item in pauses)

    short = timed_chars < SHORT_MIN_CHARS or span_s < SHORT_MIN_SECONDS
    if not short and len(detailed_segments) >= 3 and span_s >= 0.80:
        first_time = min(item["_raw_start"] for item in detailed_segments)
        last_time = max(item["_raw_end"] for item in detailed_segments)
        width = last_time - first_time
        early = []
        late = []
        for item in detailed_segments:
            center = (item["_raw_start"] + item["_raw_end"]) / 2.0
            if center <= first_time + width / 3.0:
                early.append(item["_raw_rms"])
            if center >= last_time - width / 3.0:
                late.append(item["_raw_rms"])
        if early and late:
            early_db = _power_mean_db(early)
            late_db = _power_mean_db(late)
            delta_db = late_db - early_db
            trend = "steady"
            if delta_db >= VOLUME_TREND_DB:
                trend = "rising"
            elif delta_db <= -VOLUME_TREND_DB:
                trend = "falling"
            record["level"]["volume_trend"] = trend
            record["level"]["volume_trend_db"] = _round(delta_db, 2)

    if not short and len(detailed_segments) >= 3:
        median_db = float(np.median([item["_raw_rms"] for item in detailed_segments]))
        median_per_char = float(
            np.median(
                [(item["_raw_end"] - item["_raw_start"]) / max(1, item["chars"]) for item in detailed_segments]
            )
        )
        candidates = []
        loud_points = []
        for item in detailed_segments:
            energy_delta = item["_raw_rms"] - median_db
            per_char = (item["_raw_end"] - item["_raw_start"]) / max(1, item["chars"])
            duration_ratio = per_char / max(median_per_char, 1e-9)
            pitch_delta = None
            if item["_raw_f0"] is not None and median_f0 > 0:
                pitch_delta = 12.0 * math.log2(item["_raw_f0"] / median_f0)
            cues = []
            if energy_delta >= ENERGY_CUE_DB:
                cues.append("energy")
            if duration_ratio >= DURATION_CUE_RATIO:
                cues.append("duration")
            if pitch_delta is not None and abs(pitch_delta) >= PITCH_CUE_SEMITONES:
                cues.append("pitch")
            if energy_delta >= LOUD_POINT_DB:
                loud_points.append(
                    {
                        "text": item["text"],
                        "script_index": item["script_index"],
                        "energy_delta_db": _round(energy_delta, 2),
                        "cues": ["energy"],
                    }
                )
            if len(cues) >= 2:
                candidates.append(
                    {
                        "text": item["text"],
                        "chars": item["chars"],
                        "script_index": item["script_index"],
                        "start_s": item["start_s"],
                        "end_s": item["end_s"],
                        "energy_delta_db": _round(energy_delta, 2),
                        "duration_ratio": _round(duration_ratio, 2),
                        "pitch_delta_st": _round(pitch_delta, 2),
                        "cues": cues,
                        "cue_count": len(cues),
                    }
                )
        candidates.sort(
            key=lambda item: (-item["cue_count"], -item["energy_delta_db"], str(item["script_index"]))
        )
        loud_points.sort(key=lambda item: -item["energy_delta_db"])
        record["emphasis"]["candidates"] = candidates[:3]
        record["emphasis"]["loud_points"] = loud_points[:3]

    if short:
        record.update(status="short", reason=None, confidence="low", confidence_note=_NOTE_SHORT)
        record["level"]["volume_trend"] = "insufficient"
        record["level"]["volume_trend_db"] = None
        record["pitch"]["trend"] = "insufficient"
        record["pitch"]["trend_st"] = None
    else:
        medium = (
            snr_db >= 12.0
            and voiced_ratio >= 0.25
            and record["coverage"] >= 0.80
            and record["pitch"]["available"]
        )
        record.update(
            status="ok",
            reason=None,
            confidence="medium" if medium else "low",
            confidence_note=_NOTE_MEDIUM if medium else _NOTE_LOW,
        )

    public_segments = []
    for item in detailed_segments:
        public_segments.append({key: value for key, value in item.items() if not key.startswith("_")})
    record["segments"] = public_segments
    return record


def _aggregate_line(records):
    """Aggregate selected caption groups for one script line conservatively."""
    records = [record for record in records if isinstance(record, dict)]
    if not records:
        return _empty_record("unavailable", "该句没有选中的对齐分组")
    if len(records) == 1:
        result = copy.deepcopy(records[0])
        result["group_count"] = 1
        return result

    script_chars = sum(int(item.get("script_chars") or 0) for item in records)
    timed_chars = sum(int(item.get("timed_chars") or 0) for item in records)
    result = _empty_record("insufficient", None, script_chars, timed_chars)
    result["group_count"] = len(records)
    result["segments"] = [
        copy.deepcopy(segment)
        for item in records
        for segment in (item.get("segments") or ())
        if isinstance(segment, dict)
    ]

    ok_records = [item for item in records if item.get("status") == "ok"]
    short_records = [item for item in records if item.get("status") == "short"]
    usable = ok_records or short_records
    if not usable:
        statuses = {item.get("status") for item in records}
        status = "noisy" if "noisy" in statuses else ("unavailable" if statuses == {"unavailable"} else "insufficient")
        result["status"] = status
        reasons = [item.get("reason") for item in records if isinstance(item.get("reason"), str)]
        result["reason"] = reasons[0] if reasons else _NOTE_NONE
        return result

    spans = [float(item["span_s"]) for item in records if item.get("span_s") is not None]
    speech_times = [
        float(item["speech_time_s"]) for item in records if item.get("speech_time_s") is not None
    ]
    span_s = sum(spans) if len(spans) == len(records) else None
    speech_time_s = sum(speech_times) if len(speech_times) == len(records) else None
    result["span_s"] = _round(span_s, 3) if span_s is not None else None
    result["speech_time_s"] = _round(speech_time_s, 3) if speech_time_s is not None else None
    if span_s and span_s >= 0.25 and timed_chars >= 2:
        result["speech_rate_cps"] = _round(timed_chars / span_s, 2)
    if speech_time_s and speech_time_s >= 0.20 and timed_chars >= 2:
        result["articulation_rate_cps"] = _round(timed_chars / speech_time_s, 2)

    pauses = []
    for item in records:
        pauses.extend(copy.deepcopy(item.get("pauses") or []))
    result["pauses"] = pauses
    result["pause_count"] = len(pauses)
    result["pause_total_s"] = _round(sum(p["seconds"] for p in pauses), 3)
    result["long_pause_count"] = sum(p["seconds"] >= LONG_PAUSE_SECONDS for p in pauses)

    level_records = [item for item in records if isinstance(item.get("level"), dict)]
    rms_items = [
        (item["level"]["rms_dbfs"], float(item.get("speech_time_s") or 0.0) or 1.0)
        for item in level_records
        if item["level"].get("rms_dbfs") is not None
    ]
    if rms_items:
        weighted = sum(10.0 ** (db / 10.0) * weight for db, weight in rms_items) / sum(
            weight for _, weight in rms_items
        )
        result["level"]["rms_dbfs"] = _round(10.0 * math.log10(max(weighted, 1e-12)), 2)
    snrs = [item["level"]["snr_db"] for item in level_records if item["level"].get("snr_db") is not None]
    if snrs:
        result["level"]["snr_db"] = _round(min(snrs), 2)
    active_ratios = [
        item["level"]["active_frame_ratio"]
        for item in level_records
        if item["level"].get("active_frame_ratio") is not None
    ]
    if active_ratios:
        result["level"]["active_frame_ratio"] = _round(sum(active_ratios) / len(active_ratios))

    pitch_items = [
        item["pitch"]
        for item in records
        if isinstance(item.get("pitch"), dict) and item["pitch"].get("available")
    ]
    if pitch_items:
        weights = [max(1, int(item.get("voiced_frames") or 1)) for item in pitch_items]
        median_hz = sum(float(item["median_hz"]) * weight for item, weight in zip(pitch_items, weights)) / sum(weights)
        ranges = [float(item["range_st"]) for item in pitch_items if item.get("range_st") is not None]
        result["pitch"].update(
            available=True,
            median_hz=_round(median_hz, 1),
            range_st=_round(max(ranges), 2) if ranges else None,
            voiced_frames=sum(int(item.get("voiced_frames") or 0) for item in pitch_items),
            voiced_ratio=_round(
                sum(float(item.get("voiced_ratio") or 0.0) * weight for item, weight in zip(pitch_items, weights))
                / sum(weights)
            ),
        )
    candidates = []
    loud_points = []
    for item in records:
        emphasis = item.get("emphasis") if isinstance(item.get("emphasis"), dict) else {}
        candidates.extend(copy.deepcopy(emphasis.get("candidates") or []))
        loud_points.extend(copy.deepcopy(emphasis.get("loud_points") or []))
    candidates.sort(key=lambda item: (-int(item.get("cue_count") or len(item.get("cues") or ())), -float(item.get("energy_delta_db") or -999.0)))
    loud_points.sort(key=lambda item: -float(item.get("energy_delta_db") or -999.0))
    result["emphasis"]["candidates"] = candidates[:3]
    result["emphasis"]["loud_points"] = loud_points[:3]

    if ok_records:
        result["status"] = "ok"
        result["reason"] = None
        all_medium = all(
            item.get("status") == "ok" and item.get("confidence") == "medium" for item in records
        )
        result["confidence"] = "medium" if all_medium else "low"
        result["confidence_note"] = _NOTE_MEDIUM if all_medium else _NOTE_LOW
    else:
        result["status"] = "short"
        result["reason"] = None
        result["confidence"] = "low"
        result["confidence_note"] = _NOTE_SHORT
    return result


def _row_for_group(group, rows):
    row = group.get("row") if isinstance(group, dict) else None
    if isinstance(row, dict):
        return row
    wanted = group.get("source") or group.get("path") if isinstance(group, dict) else None
    if not wanted:
        return None
    iterable = rows.values() if isinstance(rows, dict) else rows or ()
    for candidate in iterable:
        if isinstance(candidate, dict) and candidate.get("path") == wanted:
            return candidate
    return None


def annotate(job, rows, groups, lines, report):
    """Attach ``prosody`` to selected groups and corresponding line items.

    The function is intentionally in-memory and side-effect free outside the
    supplied ``groups``, ``lines`` and ``report`` dictionaries.  PCM is read
    once per selected source row; no cache files, models or network are used.
    """
    del job  # The existing row PCM and alignment are the complete input.
    groups = list(groups or ())
    lines = lines if isinstance(lines, list) else []
    line_count = len(lines)
    for line in lines:
        if isinstance(line, dict):
            line.pop("prosody", None)
    by_row = defaultdict(list)
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            continue
        row = _row_for_group(group, rows)
        if row is None:
            group["prosody"] = _empty_record("unavailable", "分组缺少对应素材行")
            continue
        group["row"] = row
        by_row[id(row)].append((index, group))

    for entries in by_row.values():
        row = entries[0][1]["row"]
        try:
            pcm = _load_pcm(row)
            table = _frame_table(pcm, PCM_RATE)
            load_error = None
        except _PcmUnavailable as error:
            pcm = None
            table = None
            load_error = str(error)
        for _, group in entries:
            line_number = group.get("line")
            line = (
                lines[line_number - 1]
                if type(line_number) is int and 1 <= line_number <= line_count
                else None
            )
            try:
                record = _analyze_group(row, group, line, pcm, table, load_error)
            except Exception as error:  # Defensive: acoustic evidence must never abort planning.
                record = _empty_record("unavailable", f"声学证据计算失败：{type(error).__name__}")
            group["prosody"] = record

    by_line = defaultdict(list)
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("prosody"), dict):
            continue
        line_number = group.get("line")
        if type(line_number) is int and 1 <= line_number <= line_count:
            by_line[line_number - 1].append(group["prosody"])
    for line_index, records in by_line.items():
        if isinstance(lines[line_index], dict):
            lines[line_index]["prosody"] = _aggregate_line(records)

    if isinstance(report, dict):
        counts = defaultdict(int)
        for group in groups:
            if isinstance(group, dict) and isinstance(group.get("prosody"), dict):
                counts[group["prosody"].get("status", "unavailable")] += 1
        report["dialogue_prosody"] = {
            "schema_version": SCHEMA_VERSION,
            "method": "existing_16khz_pcm_and_aligned_character_timestamps",
            "groups": len(groups),
            "status_counts": dict(sorted(counts.items())),
            "usable_groups": counts.get("ok", 0),
            "short_groups": counts.get("short", 0),
            "cautions": [
                "只描述声学相对变化，不把单一特征映射为情绪或剪除决定。",
                "无可用PCM、噪声过大、周期性人声不足或短句时不输出重语气提示。",
            ],
        }
    return None


def _trend_zh(value):
    return {"rising": "上行", "falling": "下行", "steady": "平稳"}.get(value, "")


def summary(line):
    """Return a short Chinese prompt hint, or ``""`` when evidence is unusable."""
    if not isinstance(line, dict):
        return ""
    prosody = line.get("prosody")
    if not isinstance(prosody, dict):
        return ""
    status = prosody.get("status")
    if status not in ("ok", "short"):
        return ""
    confidence = "中可信" if prosody.get("confidence") == "medium" else "低可信"
    rate = prosody.get("speech_rate_cps")
    rate_text = f"语速约{float(rate):.1f}字/秒" if isinstance(rate, (int, float)) else ""
    if status == "short":
        body = rate_text or "有效样本偏短"
        return f"短句声学线索（{confidence}）：{body}；不判断重音、语气或情绪。"

    parts = []
    if rate_text:
        parts.append(rate_text)
    pause_count = int(prosody.get("pause_count") or 0)
    pause_total = prosody.get("pause_total_s")
    if pause_count and isinstance(pause_total, (int, float)):
        parts.append(f"停顿{pause_count}处共{float(pause_total):.2f}秒")

    emphasis = prosody.get("emphasis") if isinstance(prosody.get("emphasis"), dict) else {}
    candidates = emphasis.get("candidates") if isinstance(emphasis.get("candidates"), list) else []
    if candidates and isinstance(candidates[0], dict):
        candidate = candidates[0]
        label = str(candidate.get("text") or "").strip()[:8]
        cues = candidate.get("cues") if isinstance(candidate.get("cues"), list) else []
        details = []
        if "energy" in cues and isinstance(candidate.get("energy_delta_db"), (int, float)):
            details.append(f"能量{float(candidate['energy_delta_db']):+.1f}dB")
        if "duration" in cues:
            details.append("时长偏长")
        if "pitch" in cues and isinstance(candidate.get("pitch_delta_st"), (int, float)):
            details.append(f"音高{float(candidate['pitch_delta_st']):+.1f}半音")
        if label:
            parts.append(f"重音候选“{label}”" + (f"（{'、'.join(details)}）" if details else ""))
    else:
        loud = emphasis.get("loud_points") if isinstance(emphasis.get("loud_points"), list) else []
        if loud and isinstance(loud[0], dict) and isinstance(loud[0].get("energy_delta_db"), (int, float)):
            label = str(loud[0].get("text") or "").strip()[:8]
            if label:
                parts.append(
                    f"较响字词“{label}”（{float(loud[0]['energy_delta_db']):+.1f}dB，仅音量线索）"
                )

    pitch = prosody.get("pitch") if isinstance(prosody.get("pitch"), dict) else {}
    if pitch.get("available") and isinstance(pitch.get("median_hz"), (int, float)):
        pitch_text = f"基频约{float(pitch['median_hz']):.0f}Hz"
        direction = _trend_zh(pitch.get("trend"))
        if direction:
            pitch_text += f"、音高{direction}"
        parts.append(pitch_text)
    level = prosody.get("level") if isinstance(prosody.get("level"), dict) else {}
    volume_trend = level.get("volume_trend")
    volume_db = level.get("volume_trend_db")
    if (
        volume_trend in ("rising", "falling")
        and isinstance(volume_db, (int, float))
        and abs(float(volume_db)) >= VOLUME_TREND_DB
    ):
        direction = "后段增强" if volume_trend == "rising" else "后段减弱"
        parts.append(f"音量{direction}约{abs(float(volume_db)):.1f}dB")
    if not parts:
        return ""
    return f"原声韵律（{confidence}）：{'；'.join(parts)}。仅作表演参考，不单独据此定情绪或删剪。"
