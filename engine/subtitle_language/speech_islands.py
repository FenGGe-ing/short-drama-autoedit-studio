"""Adaptive speech envelope from Resolve Short Drama Kit 0.1.11."""

import math

import numpy as np


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def percentile(vals, q):
    """Compute percentile (0..100) using numpy if available, else pure stdlib."""
    if not vals:
        return -60.0
    if np is not None:
        return float(np.percentile(vals, q))
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (q / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def compute_thresholds(clip_vals, media_vals):
    """Compute adaptive speech and silence thresholds for a clip."""
    base = media_vals if media_vals else clip_vals
    if not base:
        return {
            "noise_floor_db": -60.0,
            "speech_peak_db": -18.0,
            "speech_thresh_db": -30.0,
            "silence_thresh_db": -38.0,
            "snr_db": 42.0,
        }
    p5_media = percentile(base, 5)
    p10_clip = percentile(clip_vals, 10) if len(clip_vals) >= 25 else p5_media
    noise_floor = min(p10_clip, p5_media)
    peak_src = clip_vals if len(clip_vals) >= 10 else base
    speech_peak = max(percentile(peak_src, 95), noise_floor + 8.0)

    speech_thresh = clamp(max(noise_floor + 12.0, speech_peak - 22.0), -38.0, -18.0)
    silence_thresh = clamp(max(noise_floor + 7.0, speech_peak - 30.0), -44.0, -25.0)
    speech_thresh = max(speech_thresh, silence_thresh + 4.0)

    return {
        "noise_floor_db": round(noise_floor, 2),
        "speech_peak_db": round(speech_peak, 2),
        "speech_thresh_db": round(speech_thresh, 2),
        "silence_thresh_db": round(silence_thresh, 2),
        "snr_db": round(speech_peak - noise_floor, 2),
    }


def _pcm_to_10ms_db(samples_f32, sr=16000, step_ms=10):
    win = int(sr * step_ms / 1000)
    if win <= 0:
        win = 160
    n = len(samples_f32)
    if n == 0:
        return []
    n_bins = max(1, (n + win - 1) // win)
    if np is not None:
        pad = n_bins * win - n
        arr = np.pad(samples_f32, (0, pad)) if pad > 0 else samples_f32
        mat = arr.reshape(n_bins, win)
        rms = np.sqrt(np.mean(mat * mat, axis=1) + 1e-12)
        db = 20.0 * np.log10(np.maximum(rms, 1e-6))
        return [round(float(x), 1) for x in np.clip(db, -90.0, 0.0)]

    out = []
    for i in range(0, n, win):
        chunk = samples_f32[i : i + win]
        rms = math.sqrt(sum(x * x for x in chunk) / len(chunk) + 1e-12)
        db = 20.0 * math.log10(max(rms, 1e-6))
        out.append(round(clamp(db, -90.0, 0.0), 1))
    return out


def find_speech_islands(sp_vals, sp_th_arr, sil_th_arr, f_start, f_end, bridge_gap=2):
    """Find contiguous speech islands in [f_start, f_end) bridging <= bridge_gap micro-gaps."""
    n = len(sp_vals)
    f0 = max(0, f_start)
    f1 = min(n, f_end)
    if f0 >= f1:
        return []

    raw_runs = []
    in_run = False
    run_s = f0
    for f in range(f0, f1):
        if sp_vals[f] >= sil_th_arr[f]:
            if not in_run:
                in_run = True
                run_s = f
        else:
            if in_run:
                raw_runs.append([run_s, f])
                in_run = False
    if in_run:
        raw_runs.append([run_s, f1])

    if not raw_runs:
        return []

    merged = [raw_runs[0]]
    for rs, re_ in raw_runs[1:]:
        if rs - merged[-1][1] <= bridge_gap:
            merged[-1][1] = re_
        else:
            merged.append([rs, re_])

    islands = []
    for s, e in merged:
        peak = max(sp_vals[s:e])
        if any(sp_vals[f] >= sp_th_arr[f] for f in range(s, e)):
            islands.append((s, e, round(peak, 1)))
    return islands
