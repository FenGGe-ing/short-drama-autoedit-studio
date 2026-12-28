"""Waveform extraction, preparation, auditing, visualization, and audio slicing
for the resolve-add-subtitles skill.
"""

import argparse
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _numpy():
    # The directory and the script parser only need text width.
    try:
        import numpy as np
        return np
    except ImportError:  # pragma: no cover
        return None


@lru_cache(maxsize=1)
def _signal():
    try:
        from scipy import signal
        return signal
    except ImportError:  # pragma: no cover
        return None


PUNCT_RE = re.compile(
    r"[\s\u3000,.!?;:，。！？；：、\"\"''「」『』《》〈〉（）()【】\[\]—…·~～\-]"
)
DANGLING_END_RE = re.compile(r"(?:[的地得把被向给跟和与在将从对让比]|一个|那个|这个|有个|这种|那种|某个)$")
ORPHAN_START_RE = re.compile(r"^[的地得了吗吧呢啊呀着过]")

def _load_ffmpeg_from_config():
    script_dir = Path(__file__).resolve().parent
    for cand in (
        script_dir.parent / "config.local.json",
        script_dir.parent.parent / "config.local.json",
        Path.home() / ".resolve-skills-config.json",
    ):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict) and data.get("ffmpeg"):
                    return data["ffmpeg"]
            except (OSError, ValueError):
                pass
    return None


def find_ffmpeg(override=None):
    """Locate ffmpeg executable from override, env/config, PATH, python sibling dirs, or generic OS/toolkit paths."""
    explicit = override or os.environ.get("RESOLVE_SKILL_FFMPEG") or _load_ffmpeg_from_config()
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Specified ffmpeg not found: {explicit}")

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    py_dir = Path(sys.executable).resolve().parent
    candidates = [
        py_dir / "ffmpeg" / "bin" / "ffmpeg.exe",
        py_dir.parent / "ffmpeg" / "bin" / "ffmpeg.exe",
        py_dir / "ffmpeg.exe",
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
        Path("/usr/local/bin/ffmpeg"),
        Path("/opt/homebrew/bin/ffmpeg"),
        Path("/usr/bin/ffmpeg"),
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    import glob
    roots = []
    for r in (
        Path.home() / "Desktop",
        Path(os.environ["USERPROFILE"]) / "Desktop" if os.environ.get("USERPROFILE") else None,
        Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else None,
    ):
        if r and r.is_dir():
            roots.append(r)
    for root in roots:
        for pat in (
            "*/runtime/python/ffmpeg/bin/ffmpeg.exe",
            "*/payload/runtime/ffmpeg.exe",
            "*/runtime/ffmpeg.exe",
            "*/ffmpeg/bin/ffmpeg.exe",
        ):
            for hit in sorted(glob.glob(str(root / pat))):
                if Path(hit).is_file():
                    return hit

    raise FileNotFoundError("Could not locate ffmpeg. Pass --ffmpeg <path> or set RESOLVE_SKILL_FFMPEG.")


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def percentile(vals, q):
    """Compute percentile (0..100) using numpy if available, else pure stdlib."""
    if not vals:
        return -60.0
    np = _numpy()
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
    np = _numpy()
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


def _decode_pcm_ffmpeg(ffmpeg_bin, file_path, af_filter=None):
    cmd = [ffmpeg_bin, "-v", "error", "-i", str(file_path), "-vn", "-ac", "1", "-ar", "16000"]
    if af_filter:
        cmd.extend(["-af", af_filter])
    cmd.extend(["-f", "s16le", "pipe:1"])
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0 or not res.stdout:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed for {file_path}: {err}")
    raw = res.stdout
    usable = len(raw) - (len(raw) % 2)
    np = _numpy()
    if np is not None:
        arr = np.frombuffer(raw[:usable], dtype=np.int16).astype(np.float32) / 32768.0
        return arr
    count = usable // 2
    ints = struct.unpack(f"<{count}h", raw[:usable])
    return [x / 32768.0 for x in ints]


def _preflight_readable(file_path, label="Media file"):
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"{label} not found: {file_path}")
    try:
        with p.open("rb"):
            pass
    except PermissionError as exc:
        raise PermissionError(
            f"无法读取源媒体文件「{file_path}」。请检查文件权限或素材是否已挂载。"
        ) from exc


def extract_one_media(ffmpeg_bin, item):
    media_id = item.get("media_id") or item.get("id") or item.get("file_path") or item.get("name")
    file_path = item.get("file_path") or item.get("path")
    name = item.get("name") or (Path(file_path).name if file_path else str(media_id))
    if not file_path:
        raise FileNotFoundError(f"Media file not found for {name}: {file_path}")
    _preflight_readable(file_path, label=f"Media file for {name}")

    samples = _decode_pcm_ffmpeg(ffmpeg_bin, file_path)
    full_db = _pcm_to_10ms_db(samples, sr=16000, step_ms=10)

    np = _numpy()
    scipy_signal = _signal() if np is not None else None
    if np is not None and scipy_signal is not None:
        sos = scipy_signal.butter(4, [250.0, 3500.0], btype="bandpass", fs=16000, output="sos")
        sp_samples = scipy_signal.sosfilt(sos, samples).astype(np.float32)
        speech_db = _pcm_to_10ms_db(sp_samples, sr=16000, step_ms=10)
    else:
        sp_samples = _decode_pcm_ffmpeg(
            ffmpeg_bin, file_path, af_filter="highpass=f=250,lowpass=f=3500"
        )
        speech_db = _pcm_to_10ms_db(sp_samples, sr=16000, step_ms=10)

    stats = compute_thresholds(speech_db, speech_db)
    return media_id, {
        "name": name,
        "file_path": str(file_path),
        "step_ms": 10,
        "speech_db": speech_db,
        "full_db": full_db,
        "stats": stats,
    }


def _collect_media_items(raw):
    items = []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        if "media" in raw and isinstance(raw["media"], list):
            items = raw["media"]
        elif "clips" in raw and isinstance(raw["clips"], list):
            items = raw["clips"]
        elif "episodes" in raw and isinstance(raw["episodes"], list):
            for ep in raw["episodes"]:
                items.extend(ep.get("clips", []))
        else:
            for k, v in raw.items():
                if isinstance(v, dict) and ("file_path" in v or "path" in v):
                    entry = dict(v)
                    entry.setdefault("media_id", k)
                    items.append(entry)
    dedup = {}
    for it in items:
        fp = it.get("file_path") or it.get("path")
        mid = it.get("media_id") or it.get("id") or fp
        if mid and fp and mid not in dedup:
            dedup[mid] = {
                "media_id": mid,
                "file_path": fp,
                "name": it.get("name") or Path(fp).name,
            }
    return list(dedup.values())


def cmd_extract(args):
    ffmpeg_bin = find_ffmpeg(args.ffmpeg)
    raw = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    items = _collect_media_items(raw)
    if not items:
        raise ValueError("No valid media items found in input JSON.")

    out_path = Path(args.output)
    existing = {}
    if out_path.is_file() and not args.overwrite:
        existing = json.loads(out_path.read_text(encoding="utf-8-sig"))

    todo = [it for it in items if it["media_id"] not in existing]
    results = dict(existing)
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(extract_one_media, ffmpeg_bin, it): it for it in todo}
            for fut in as_completed(futs):
                mid, data = fut.result()
                results[mid] = data

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print(f"Extracted {len(todo)} new media ({len(results)} total) -> {out_path}")
    return 0


def load_waveforms(path):
    wf_map = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    by_path = {}
    by_name = {}
    for mid, wf in wf_map.items():
        if "stats" not in wf:
            wf["stats"] = compute_thresholds(wf.get("speech_db", []), wf.get("speech_db", []))
        fp = wf.get("file_path")
        nm = wf.get("name")
        if fp:
            by_path[fp.lower()] = (mid, wf)
        if nm:
            by_name[nm.lower()] = (mid, wf)
    return wf_map, by_path, by_name


def resolve_clip_waveform(clip, wf_map, by_path, by_name):
    mid = clip.get("media_id") or clip.get("id")
    if mid and mid in wf_map:
        return mid, wf_map[mid]
    fp = (clip.get("file_path") or "").lower()
    if fp and fp in by_path:
        return by_path[fp]
    nm = (clip.get("name") or "").lower()
    if nm and nm in by_name:
        return by_name[nm]
    return None, None


def normalize_speed(raw_speed):
    if raw_speed is None or raw_speed is False:
        return 1.0
    if isinstance(raw_speed, dict):
        raw_speed = raw_speed.get("Percentage", 100.0)
    spd = float(raw_speed)
    if spd <= 0:
        return 1.0
    return spd / 100.0 if spd > 10.0 else spd


def build_timeline_envelope(tl_len, fps, clips, waveforms_tuple):
    wf_map, by_path, by_name = waveforms_tuple
    sp_env = [-90.0] * tl_len
    full_env = [-90.0] * tl_len
    sp_th_arr = [-30.0] * tl_len
    sil_th_arr = [-38.0] * tl_len
    nf_arr = [-60.0] * tl_len
    snr_arr = [0.0] * tl_len
    has_clip = [False] * tl_len
    clip_thresholds = []

    for c_idx, c in enumerate(clips):
        mid, wf = resolve_clip_waveform(c, wf_map, by_path, by_name)
        c_start = int(c["start"])
        c_end = int(c["end"])
        spd = normalize_speed(c.get("speed", 100.0))
        src_start_sec = float(c.get("src_start_sec", 0.0))

        if wf is None:
            th = compute_thresholds([], [])
            clip_thresholds.append(th)
            continue

        sp_db = wf["speech_db"]
        fl_db = wf["full_db"]
        step_sec = wf.get("step_ms", 10) / 1000.0
        n_bins = len(sp_db)

        src_end_sec = src_start_sec + ((max(0, c_end - c_start)) / fps) * spd
        i_clip_0 = clamp(int(math.floor(src_start_sec / step_sec)), 0, max(0, n_bins - 1))
        i_clip_1 = clamp(int(math.ceil(src_end_sec / step_sec)), i_clip_0 + 1, n_bins)
        clip_vals = sp_db[i_clip_0:i_clip_1]
        th = compute_thresholds(clip_vals, sp_db)
        clip_thresholds.append(th)

        for f in range(max(0, c_start), min(tl_len, c_end)):
            t0 = src_start_sec + ((f - c_start) / fps) * spd
            t1 = src_start_sec + ((f + 1 - c_start) / fps) * spd
            i0 = clamp(int(math.floor(t0 / step_sec)), 0, max(0, n_bins - 1))
            i1 = clamp(int(math.ceil(t1 / step_sec)), i0 + 1, n_bins)
            f_sp = max(sp_db[i0:i1]) if i1 > i0 else -90.0
            f_fl = max(fl_db[i0:i1]) if i1 > i0 else -90.0
            if not has_clip[f] or f_sp > sp_env[f]:
                sp_env[f] = f_sp
                full_env[f] = max(full_env[f], f_fl) if has_clip[f] else f_fl
                sp_th_arr[f] = th["speech_thresh_db"]
                sil_th_arr[f] = th["silence_thresh_db"]
                nf_arr[f] = th["noise_floor_db"]
                snr_arr[f] = th["snr_db"]
                has_clip[f] = True
            else:
                full_env[f] = max(full_env[f], f_fl)

    return {
        "speech_db": sp_env,
        "full_db": full_env,
        "speech_thresh": sp_th_arr,
        "silence_thresh": sil_th_arr,
        "noise_floor": nf_arr,
        "snr": snr_arr,
        "has_clip": has_clip,
        "clip_thresholds": clip_thresholds,
    }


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


def _map_word_to_tl(w, clip, fps):
    if "tl_start" in w and "tl_end" in w:
        return float(w["tl_start"]), float(w["tl_end"])
    c_start = int(clip["start"])
    spd = normalize_speed(clip.get("speed", 100.0))
    src0 = float(clip.get("src_start_sec", 0.0))
    ws_sec = float(w.get("src_start_sec", src0))
    we_sec = float(w.get("src_end_sec", ws_sec))
    ws = c_start + (ws_sec - src0) * fps / spd
    we = c_start + (we_sec - src0) * fps / spd
    return ws, we


def cmd_prepare(args):
    ep_raw = json.loads(Path(args.episode).read_text(encoding="utf-8-sig"))
    wf_tuple = load_waveforms(args.waveforms)
    fps = float(ep_raw.get("fps", 25.0))
    tl_start = int(ep_raw.get("timeline_start_frame", 0))
    tl_end = int(ep_raw.get("timeline_end_frame", 0))
    tl_len = tl_end - tl_start if tl_end > tl_start else int(ep_raw.get("timeline_length", 0))
    if tl_len <= 0:
        tl_len = max((int(c["end"]) for c in ep_raw.get("clips", [])), default=1)

    clips = ep_raw.get("clips", [])
    env = build_timeline_envelope(tl_len, fps, clips, wf_tuple)
    sp = env["speech_db"]
    sp_th = env["speech_thresh"]
    sil_th = env["silence_thresh"]

    prepared_clips = []
    summary_lines = [
        f"=== EPISODE {ep_raw.get('episode', '?')} | TL '{ep_raw.get('timeline_name', '?')}' "
        f"| fps={fps} | len={tl_len}f ({tl_len / fps:.2f}s) ==="
    ]

    for c_idx, c in enumerate(clips):
        c_start = int(c["start"])
        c_end = int(c["end"])
        th = env["clip_thresholds"][c_idx]
        spd = normalize_speed(c.get("speed", 100.0))
        summary_lines.append(
            f"\n[{c.get('track', 'A?')}] [{c_start},{c_end}) '{c.get('name', '?')}' "
            f"spd={spd*100:.0f}% nf={th['noise_floor_db']}dB snr={th['snr_db']}dB"
        )

        mapped_words = []
        word_tokens = []
        prev_real_end = None
        pause_frames = int(round(0.5 * fps))
        for w in c.get("words", []):
            txt = w.get("text", "").strip()
            if not txt:
                continue
            ws, we = _map_word_to_tl(w, c, fps)
            if we <= c_start or ws >= c_end:
                continue
            ws_c = max(float(c_start), ws)
            we_c = min(float(c_end), we)
            w0 = max(c_start, int(math.floor(ws_c)))
            w1 = min(c_end, max(w0 + 1, int(math.ceil(we_c))))

            islands = find_speech_islands(sp, sp_th, sil_th, w0, w1, bridge_gap=2)
            ws_round = int(round(ws_c))
            flag = "OK"
            real_s, real_e = w0, w1
            lead_gap = 0

            if not islands or max(sp[w0:w1]) < th["silence_thresh_db"] + 4.0:
                flag = "SILENT"
                tok_str = f"{txt}[tr:{ws_round}-{int(round(we_c))} !SILENT]"
            else:
                isl0 = islands[0]
                if (
                    len(islands) >= 2
                    and isl0[0] <= w0 + 1
                    and (isl0[1] - isl0[0]) <= 6
                    and (islands[1][0] - isl0[1]) >= 5
                    and w0 > c_start
                    and sp[w0 - 1] >= sil_th[w0 - 1]
                    and sp[isl0[1] - 1] < sp[w0] - 6.0
                ):
                    real_s = islands[1][0]
                    real_e = islands[-1][1]
                    lead_gap = real_s - ws_round
                    flag = "LEAD_GAP"
                elif isl0[0] - ws_round >= 3:
                    sil_cnt = sum(1 for f in range(w0, isl0[0]) if sp[f] < sil_th[f])
                    if sil_cnt >= 3:
                        real_s = isl0[0]
                        real_e = islands[-1][1]
                        lead_gap = real_s - ws_round
                        flag = "LEAD_GAP"
                    else:
                        real_s = isl0[0]
                        real_e = islands[-1][1]
                else:
                    real_s = isl0[0]
                    real_e = islands[-1][1]

                if flag == "LEAD_GAP":
                    tok_str = f"{txt}[tr:{ws_round}-{int(round(we_c))} -> onset:{real_s}..{real_e} !GAP={lead_gap}f]"
                else:
                    tok_str = f"{txt}[{real_s}-{real_e}]"

            inter_gap = 0
            if prev_real_end is not None:
                cur_s_ref = real_s if flag != "SILENT" else ws_round
                inter_gap = cur_s_ref - prev_real_end
                if inter_gap >= pause_frames:
                    word_tokens.append(f"||[PAUSE {inter_gap}f]||")
                elif inter_gap >= 4:
                    word_tokens.append(f"|[gap {inter_gap}f]|")

            word_tokens.append(tok_str)
            if flag != "SILENT":
                prev_real_end = real_e

            mapped_words.append(
                {
                    "text": txt,
                    "tl_start": round(ws_c, 2),
                    "tl_end": round(we_c, 2),
                    "real_start": real_s,
                    "real_end": real_e,
                    "lead_gap": lead_gap,
                    "gap_before": inter_gap,
                    "flag": flag,
                }
            )

        if word_tokens:
            summary_lines.append("  " + " ".join(word_tokens))
        else:
            summary_lines.append("  (no transcription words)")

        c_copy = dict(c)
        c_copy["thresholds"] = th
        c_copy["mapped_words"] = mapped_words
        prepared_clips.append(c_copy)

    draft_cues = ep_raw.get("draft_cues", [])
    if draft_cues:
        summary_lines.append("\n[RESOLVE_DRAFT_CUES]")
        for ds, de, dt in draft_cues:
            summary_lines.append(f"  [{ds},{de}) {dt}")

    packet = {
        "episode": ep_raw.get("episode", ""),
        "timeline_name": ep_raw.get("timeline_name", ""),
        "fps": fps,
        "timeline_start_frame": tl_start,
        "timeline_end_frame": tl_start + tl_len,
        "timeline_length": tl_len,
        "clips": prepared_clips,
        "draft_cues": draft_cues,
    }

    Path(args.out_packet).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_packet).write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_summary).write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Prepared packet -> {args.out_packet} | summary -> {args.out_summary}")
    return 0


def _visual_char_len(text):
    cleaned = PUNCT_RE.sub("", text)
    if not cleaned:
        return 0
    total = sum(1.0 if ord(ch) > 127 else 0.5 for ch in cleaned)
    return max(1, int(math.floor(total)))


def _ascii_strip(sp_vals, sil_th, f0, f1):
    chars = []
    for f in range(max(0, f0), min(len(sp_vals), f1)):
        v = sp_vals[f]
        st = sil_th[f]
        if v < st:
            chars.append(".")
        elif v < st + 8.0:
            chars.append(":")
        elif v < st + 16.0:
            chars.append("+")
        else:
            chars.append("#")
    return "".join(chars)


def _match_draft(cs, ce, text, draft_cues):
    if not draft_cues:
        return None
    t_chars = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text))
    best = None
    best_score = -1
    for ds, de, dt in draft_cues:
        if de < cs - 30 or ds > ce + 30:
            continue
        d_chars = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", dt))
        shared = len(t_chars & d_chars)
        if shared >= 2:
            dist = abs(cs - ds) + abs(ce - de)
            score = shared * 100 - dist
            if score > best_score:
                best_score = score
                best = (int(ds), int(de), dt)
    return best


def audit_episode(cues, packet, wf_tuple, min_frames=13, max_chars=9):
    fps = float(packet.get("fps", 25.0))
    tl_len = int(packet.get("timeline_length", 0))
    if tl_len <= 0:
        tl_len = int(packet["timeline_end_frame"]) - int(packet["timeline_start_frame"])
    clips = packet.get("clips", [])
    draft_cues = packet.get("draft_cues", [])

    env = build_timeline_envelope(tl_len, fps, clips, wf_tuple)
    sp = env["speech_db"]
    sp_th = env["speech_thresh"]
    sil_th = env["silence_thresh"]
    snr_arr = env["snr"]
    has_clip = env["has_clip"]

    flagged = []
    prev_end_valid = None

    for idx, cue in enumerate(cues):
        if not isinstance(cue, (list, tuple)) or len(cue) != 3:
            flagged.append(
                {
                    "cue_idx": idx,
                    "start": 0,
                    "end": 0,
                    "text": str(cue),
                    "level": "ERROR",
                    "code": "ERR_STRUCT",
                    "detail": "Cue must be [start, end, text].",
                    "suggested_start": None,
                    "suggested_end": None,
                    "ascii_strip": "",
                }
            )
            continue

        cs, ce, text = cue
        issues = []

        if type(cs) is not int or type(ce) is not int:
            issues.append(("ERROR", "ERR_STRUCT", "Non-integer frame bounds.", None, None))
            cs_i = int(cs) if isinstance(cs, (int, float)) else 0
            ce_i = int(ce) if isinstance(ce, (int, float)) else 0
        else:
            cs_i, ce_i = cs, ce
            if cs < 0 or ce > tl_len or cs >= ce:
                issues.append(("ERROR", "ERR_STRUCT", f"Invalid frame range [{cs},{ce}) in 0..{tl_len}.", None, None))
            if prev_end_valid is not None and cs < prev_end_valid:
                issues.append(("ERROR", "ERR_STRUCT", f"Overlaps or unsorted vs prev end {prev_end_valid}.", None, None))
            if ce - cs < min_frames:
                issues.append(("ERROR", "ERR_STRUCT", f"Duration {ce - cs}f < {min_frames}f.", None, None))
            prev_end_valid = ce

        if not isinstance(text, str) or not text.strip():
            issues.append(("ERROR", "ERR_STRUCT", "Empty subtitle text.", None, None))
        else:
            if PUNCT_RE.search(text):
                issues.append(("ERROR", "ERR_STRUCT", "Contains punctuation or whitespace.", None, None))
            vlen = _visual_char_len(text)
            if vlen > max_chars:
                issues.append(("ERROR", "ERR_STRUCT", f"Visual chars {vlen} > {max_chars}.", None, None))

            # Semantic & rhythm line-break lint (Tier-2 WARN for Line-Break Auditor)
            if type(cs) is int and type(ce) is int:
                has_next = idx + 1 < len(cues) and isinstance(cues[idx + 1], (list, tuple)) and len(cues[idx + 1]) == 3 and isinstance(cues[idx + 1][0], int)
                has_prev = idx > 0 and isinstance(cues[idx - 1], (list, tuple)) and len(cues[idx - 1]) == 3 and isinstance(cues[idx - 1][1], int)
                next_gap = (cues[idx + 1][0] - ce) if has_next else 999
                prev_gap = (cs - cues[idx - 1][1]) if has_prev else 999
                next_text = str(cues[idx + 1][2]) if has_next else ""
                prev_text = str(cues[idx - 1][2]) if has_prev else ""

                mergeable = False
                if has_next and next_gap <= 4:
                    comb_len = _visual_char_len(text + next_text)
                    if comb_len <= max_chars:
                        mergeable = True
                        issues.append((
                            "WARN",
                            "WARN_BAD_BREAK",
                            f"Mergeable with next cue '{next_text}' (gap={next_gap}f, combined={comb_len}<={max_chars}).",
                            None,
                            None,
                        ))
                if has_next and next_gap <= 5 and DANGLING_END_RE.search(text):
                    issues.append((
                        "WARN",
                        "WARN_BAD_BREAK",
                        f"Dangling particle at end before '{next_text}' (gap={next_gap}f).",
                        None,
                        None,
                    ))
                if has_prev and prev_gap <= 5 and ORPHAN_START_RE.search(text):
                    issues.append((
                        "WARN",
                        "WARN_BAD_BREAK",
                        f"Orphan particle at start after '{prev_text}' (gap={prev_gap}f).",
                        None,
                        None,
                    ))
                if not mergeable and vlen <= 2 and (prev_gap <= 3 or next_gap <= 3):
                    issues.append((
                        "WARN",
                        "WARN_BAD_BREAK",
                        f"Tiny fragment ({vlen} chars) tightly attached (prev_gap={prev_gap}f, next_gap={next_gap}f).",
                        None,
                        None,
                    ))

        if 0 <= cs_i < ce_i <= tl_len:
            covered = [f for f in range(cs_i, ce_i) if has_clip[f]]
            if not covered:
                issues.append(("ERROR", "ERR_ALL_SILENT", "NO_DIALOGUE_CLIP covers cue range.", None, None))
            else:
                local_sil = min(sil_th[f] for f in covered)
                max_sp = max(sp[f] for f in covered)
                if max_sp < max(local_sil + 4.0, -42.0):
                    issues.append(
                        ("ERROR", "ERR_ALL_SILENT", f"Peak speech {max_sp:.1f} dB is silent.", None, None)
                    )
                else:
                    islands = find_speech_islands(sp, sp_th, sil_th, cs_i, ce_i, bridge_gap=2)
                    if not islands:
                        issues.append(
                            ("ERROR", "ERR_ALL_SILENT", "No speech island reaches speech threshold.", None, None)
                        )
                    else:
                        isl0_s, isl0_e, _ = islands[0]
                        if isl0_s > cs_i:
                            lead_gap = isl0_s - cs_i
                            sil_cnt = sum(1 for f in range(cs_i, isl0_s) if sp[f] < sil_th[f])
                            sug_s = isl0_s - 1 if (isl0_s - 1 >= cs_i and sp[isl0_s - 1] > sil_th[isl0_s - 1]) else isl0_s
                            if lead_gap >= 6 and sil_cnt >= 5:
                                issues.append(
                                    (
                                        "ERROR",
                                        "ERR_LEAD_SILENCE",
                                        f"Leading silence {sil_cnt}f (gap={lead_gap}f) before onset@{isl0_s}.",
                                        sug_s,
                                        None,
                                    )
                                )
                            elif 4 <= lead_gap <= 5 and sil_cnt >= 3:
                                issues.append(
                                    (
                                        "WARN",
                                        "WARN_LEAD_SILENCE",
                                        f"Minor leading silence {sil_cnt}f (gap={lead_gap}f) before onset@{isl0_s}.",
                                        sug_s,
                                        None,
                                    )
                                )
                        elif (
                            len(islands) >= 2
                            and (isl0_e - isl0_s) <= 6
                            and cs_i > 0
                            and has_clip[cs_i - 1]
                            and sp[cs_i - 1] >= sil_th[cs_i - 1]
                            and sp[cs_i] <= sp[cs_i - 1] + 2.0
                            and sp[isl0_e - 1] < sp[cs_i] - 4.0
                        ):
                            isl1_s = islands[1][0]
                            valley_sil = sum(1 for f in range(isl0_e, isl1_s) if sp[f] < sil_th[f])
                            lead_gap = isl1_s - cs_i
                            sug_s = isl1_s - 1 if (isl1_s - 1 >= cs_i and sp[isl1_s - 1] > sil_th[isl1_s - 1]) else isl1_s
                            if valley_sil >= 5 and lead_gap >= 6:
                                issues.append(
                                    (
                                        "ERROR",
                                        "ERR_LEAD_SILENCE",
                                        f"Tail bleed ({isl0_e - isl0_s}f) + {valley_sil}f silence valley before onset@{isl1_s}.",
                                        sug_s,
                                        None,
                                    )
                                )
                            elif valley_sil >= 3 and lead_gap >= 4:
                                issues.append(
                                    (
                                        "WARN",
                                        "WARN_LEAD_SILENCE",
                                        f"Minor tail bleed + {valley_sil}f silence valley before onset@{isl1_s}.",
                                        sug_s,
                                        None,
                                    )
                                )

                    next_start = cues[idx + 1][0] if idx + 1 < len(cues) and isinstance(cues[idx + 1][0], int) else None
                    prev_end = cues[idx - 1][1] if idx > 0 and isinstance(cues[idx - 1][1], int) else 0

                    # Tail clip check after ce_i
                    cont_loud = 0
                    for f in range(ce_i, min(tl_len, ce_i + 20)):
                        if has_clip[f] and sp[f] >= sp_th[f]:
                            cont_loud += 1
                        else:
                            break
                    if cont_loud > 0:
                        end_walk = ce_i + cont_loud
                        while end_walk < min(tl_len, ce_i + 30) and has_clip[end_walk] and sp[end_walk] >= sil_th[end_walk]:
                            end_walk += 1
                        if cont_loud >= 6 and (next_start is None or next_start - ce_i >= 6):
                            tail_slice = [
                                snr_arr[f]
                                for f in range(ce_i, min(tl_len, ce_i + cont_loud))
                                if has_clip[f]
                            ]
                            tail_snr = (
                                min(tail_slice)
                                if tail_slice
                                else min(snr_arr[f] for f in covered)
                            )
                            if tail_snr < 14.0 or cont_loud >= 18:
                                issues.append(
                                    (
                                        "WARN",
                                        "WARN_TAIL_CLIP_BGM",
                                        f"Continuous energy {cont_loud}f past end {ce_i} (snr={tail_snr:.1f}dB; possible BGM/SFX, verify with asr_verify_tool if unsure).",
                                        None,
                                        end_walk,
                                    )
                                )
                            else:
                                issues.append(
                                    (
                                        "ERROR",
                                        "ERR_SEVERE_TAIL_CLIP",
                                        f"Loud speech continues {cont_loud}f past end {ce_i} -> {end_walk}.",
                                        None,
                                        end_walk,
                                    )
                                )
                        elif 3 <= cont_loud <= 5 and (next_start is None or next_start - ce_i >= 4):
                            issues.append(
                                (
                                    "WARN",
                                    "WARN_TAIL_CLIP",
                                    f"Speech tail continues {cont_loud}f past end {ce_i} -> {end_walk}.",
                                    None,
                                    end_walk,
                                )
                            )

                    # Late onset check before cs_i (only if preceded by >=3f silence gap so split clauses don't false-alarm)
                    if cs_i > prev_end and has_clip[cs_i - 1] and sp[cs_i - 1] >= sil_th[cs_i - 1]:
                        scan_lo = max(0, prev_end, cs_i - 25)
                        pre_active = 0
                        f_cur = cs_i - 1
                        while f_cur >= scan_lo and has_clip[f_cur] and sp[f_cur] >= sil_th[f_cur]:
                            pre_active += 1
                            f_cur -= 1
                        if pre_active >= 4:
                            sil_before = 0
                            while f_cur >= max(0, scan_lo - 5) and has_clip[f_cur] and sp[f_cur] < sil_th[f_cur]:
                                sil_before += 1
                                f_cur -= 1
                            if sil_before >= 3 and any(sp[f] >= sp_th[f] for f in range(cs_i - pre_active, cs_i)):
                                issues.append(
                                    (
                                        "WARN",
                                        "WARN_LATE_ONSET",
                                        f"Speech starts {pre_active}f before cue start {cs_i} (after {sil_before}f silence).",
                                        cs_i - pre_active,
                                        None,
                                    )
                                )

                    # Draft cross-check (de-noised: require comparable length & non-silent draft edge)
                    dm = _match_draft(cs_i, ce_i, text, draft_cues)
                    if dm is not None:
                        ds, de, dt = dm
                        v_cue = _visual_char_len(text)
                        v_draft = _visual_char_len(dt)
                        t_chars = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text))
                        d_chars = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", dt))
                        ov_ratio = len(t_chars & d_chars) / max(1, min(len(t_chars), len(d_chars)))
                        if abs(v_cue - v_draft) <= 2 and ov_ratio >= 0.6:
                            ds_active = (
                                0 <= ds < tl_len
                                and (
                                    (has_clip[ds] and sp[ds] >= sp_th[ds])
                                    or (ds + 1 < tl_len and has_clip[ds + 1] and sp[ds + 1] >= sp_th[ds + 1])
                                )
                                and (
                                    ds >= cs_i
                                    or sum(1 for f in range(ds, cs_i) if (not has_clip[f]) or sp[f] < sil_th[f]) < 4
                                )
                            )
                            start_flag = abs(cs_i - ds) >= 8 and ds_active
                            ce_active = (
                                ce_i < tl_len
                                and (next_start is None or ce_i < next_start)
                                and has_clip[ce_i]
                                and sp[ce_i] >= sil_th[ce_i]
                            )
                            end_silence_pad = (
                                de < ce_i - 10
                                and 0 <= de < ce_i <= tl_len
                                and all((not has_clip[f]) or sp[f] < sil_th[f] for f in range(max(0, de), ce_i))
                            )
                            end_flag = abs(ce_i - de) >= 10 and (ce_active or end_silence_pad)
                            if start_flag or end_flag:
                                issues.append(
                                    (
                                        "WARN",
                                        "WARN_DRAFT_DIFF",
                                        f"Differs from Resolve draft [{ds},{de}) '{dt}'.",
                                        ds if start_flag else None,
                                        de if end_flag else None,
                                    )
                                )

                    # Low SNR check
                    min_snr = min(snr_arr[f] for f in covered)
                    if min_snr < 12.0:
                        issues.append(
                            ("WARN", "WARN_LOW_SNR", f"Low clip SNR {min_snr:.1f} dB (BGM/SFX masking risk).", None, None)
                        )

        for lvl, code, detail, sug_s, sug_e in issues:
            flagged.append(
                {
                    "cue_idx": idx,
                    "start": cs_i,
                    "end": ce_i,
                    "text": text,
                    "level": lvl,
                    "code": code,
                    "detail": detail,
                    "suggested_start": sug_s,
                    "suggested_end": sug_e,
                    "ascii_strip": _ascii_strip(sp, sil_th, cs_i - 5, ce_i + 5) if tl_len > 0 else "",
                }
            )

    err_cnt = sum(1 for x in flagged if x["level"] == "ERROR")
    warn_cnt = sum(1 for x in flagged if x["level"] == "WARN")
    return {
        "episode": packet.get("episode", ""),
        "timeline_name": packet.get("timeline_name", ""),
        "total_cues": len(cues),
        "error_count": err_cnt,
        "warn_count": warn_cnt,
        "ok_cues": len(cues) - len({x["cue_idx"] for x in flagged}),
        "flagged": flagged,
    }


def _load_cues_from_plan(plan_path):
    raw = json.loads(Path(plan_path).read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and "cues" in raw:
        return raw["cues"]
    raise ValueError(f"Unsupported plan JSON structure: {plan_path}")


def cmd_audit(args):
    cues = _load_cues_from_plan(args.plan)
    packet = json.loads(Path(args.packet).read_text(encoding="utf-8-sig"))
    wf_tuple = load_waveforms(args.waveforms)
    report = audit_episode(cues, packet, wf_tuple, min_frames=args.min_frames, max_chars=args.max_chars)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"AUDIT ep={report['episode']} total={report['total_cues']} "
        f"errors={report['error_count']} warns={report['warn_count']}"
    )
    for item in report["flagged"]:
        sug = ""
        if item["suggested_start"] is not None or item["suggested_end"] is not None:
            sug = f" suggest={item['suggested_start']}..{item['suggested_end']}"
        print(
            f"  [{item['level']}] #{item['cue_idx']} [{item['start']},{item['end']}) "
            f"\"{item['text']}\" {item['code']}: {item['detail']}{sug}"
        )

    if args.strict_errors and report["error_count"] > 0:
        return 2
    return 0


def _find_matplotlib_python():
    explicit = os.environ.get("RESOLVE_SKILL_PYTHON")
    if not explicit:
        script_dir = Path(__file__).resolve().parent
        for cand in (
            script_dir.parent / "config.local.json",
            script_dir.parent.parent / "config.local.json",
            Path.home() / ".resolve-skills-config.json",
        ):
            if cand.is_file():
                try:
                    data = json.loads(cand.read_text(encoding="utf-8-sig"))
                    if isinstance(data, dict) and data.get("python"):
                        explicit = data["python"]
                        break
                except (OSError, ValueError):
                    pass

    cands = []
    if explicit:
        cands.append(Path(explicit))

    import glob
    for r in (
        Path.home() / "Desktop",
        Path(os.environ["USERPROFILE"]) / "Desktop" if os.environ.get("USERPROFILE") else None,
        Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else None,
    ):
        if r and r.is_dir():
            for pat in ("*/runtime/python/python.exe", "*/python/python.exe"):
                for hit in sorted(glob.glob(str(r / pat))):
                    cands.append(Path(hit))

    for cmd_name in ("python3", "python"):
        w = shutil.which(cmd_name)
        if w:
            cands.append(Path(w))

    cur_norm = os.path.normcase(str(Path(sys.executable).resolve()))
    for p in cands:
        try:
            rp = p.resolve()
        except OSError:
            continue
        s_low = str(rp).lower()
        if not rp.is_file() or ("windowsapps" in s_low and rp.name.lower().startswith("python")):
            continue
        if os.path.normcase(str(rp)) == cur_norm:
            continue
        py_dir = rp.parent
        site_dirs = [py_dir / "Lib" / "site-packages", py_dir.parent / "Lib" / "site-packages"]
        for sd in site_dirs:
            if (sd / "matplotlib").is_dir():
                return str(rp)
    return None


def cmd_visualize(args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        if os.environ.get("_RESOLVE_SKILL_VIS_BRIDGED") != "1":
            vis_py = _find_matplotlib_python()
            if vis_py:
                env = dict(os.environ)
                env["_RESOLVE_SKILL_VIS_BRIDGED"] = "1"
                env["PYTHONUTF8"] = "1"
                proc = subprocess.run([vis_py, str(Path(__file__).resolve()), *sys.argv[1:]], env=env, check=False)
                return proc.returncode
        print(
            "visualize requires matplotlib; run with a full Python environment (not bare ResolvePython.exe).",
            file=sys.stderr,
        )
        return 1

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cues = _load_cues_from_plan(args.plan)
    packet = json.loads(Path(args.packet).read_text(encoding="utf-8-sig"))
    wf_tuple = load_waveforms(args.waveforms)

    fps = float(packet.get("fps", 25.0))
    tl_len = int(packet.get("timeline_length", 0))
    if tl_len <= 0:
        tl_len = int(packet["timeline_end_frame"]) - int(packet["timeline_start_frame"])
    env = build_timeline_envelope(tl_len, fps, packet.get("clips", []), wf_tuple)
    sp = env["speech_db"]
    fl = env["full_db"]
    sp_th = env["speech_thresh"]
    nf = env["noise_floor"]
    draft_cues = packet.get("draft_cues", [])

    grouped = {}
    if args.cues:
        for raw_idx in args.cues.split(","):
            idx = int(raw_idx.strip())
            if 0 <= idx < len(cues):
                grouped[idx] = {
                    "codes": ["MANUAL"],
                    "sug_s": None,
                    "sug_e": None,
                }
    elif args.audit:
        rep = json.loads(Path(args.audit).read_text(encoding="utf-8-sig"))
        for it in rep.get("flagged", []):
            if args.only_errors and it["level"] != "ERROR":
                continue
            if it["code"] == "WARN_BAD_BREAK":
                continue
            if not args.only_errors and it["level"] == "WARN" and it["code"] == "WARN_LOW_SNR":
                # Plot WARN_LOW_SNR only if no other cues, or skip clutter unless only errors not set
                pass
            idx = it["cue_idx"]
            g = grouped.setdefault(idx, {"codes": [], "sug_s": None, "sug_e": None})
            g["codes"].append(it["code"])
            if it.get("suggested_start") is not None and g["sug_s"] is None:
                g["sug_s"] = it["suggested_start"]
            if it.get("suggested_end") is not None and g["sug_e"] is None:
                g["sug_e"] = it["suggested_end"]
    else:
        raise ValueError("Provide either --audit or --cues.")

    if not grouped:
        print("No flagged cues to visualize.")
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(grouped.items(), key=lambda kv: kv[0])
    per_sheet = max(1, args.max_per_sheet)
    written = []

    for sheet_idx in range(0, len(ordered), per_sheet):
        chunk = ordered[sheet_idx : sheet_idx + per_sheet]
        n_rows = len(chunk)
        fig_h = max(2.8, 2.2 * n_rows + 0.6)
        fig, axes = plt.subplots(n_rows, 1, figsize=(14, fig_h), dpi=100, squeeze=False)
        for row_i, (c_idx, meta) in enumerate(chunk):
            ax = axes[row_i][0]
            cs, ce, text = cues[c_idx]
            w0 = max(0, cs - 25)
            w1 = min(tl_len, ce + 25)
            xs = list(range(w0, w1))

            ax.plot(xs, [fl[x] for x in xs], color="#888888", linestyle="--", linewidth=0.9, label="full_dB")
            ax.fill_between(xs, -75, [sp[x] for x in xs], color="#1f9ed8", alpha=0.32)
            ax.plot(xs, [sp[x] for x in xs], color="#0b6fa4", linewidth=1.3, label="speech_dB")

            ax.plot(xs, [nf[x] for x in xs], color="#666666", linestyle=":", linewidth=0.9)
            ax.plot(xs, [sp_th[x] for x in xs], color="#e67e22", linestyle=":", linewidth=1.0)

            # Adjacent cues in light gray
            for adj_i in (c_idx - 1, c_idx + 1):
                if 0 <= adj_i < len(cues):
                    acs, ace, _ = cues[adj_i]
                    if ace > w0 and acs < w1:
                        ax.axvspan(max(w0, acs), min(w1, ace), color="#bbbbbb", alpha=0.22)

            # Current cue in green
            ax.axvspan(cs, ce, color="#2ecc71", alpha=0.22)
            ax.axvline(cs, color="#1e8449", linewidth=1.3)
            ax.axvline(ce, color="#1e8449", linewidth=1.3, linestyle="-.")

            if meta["sug_s"] is not None:
                ax.axvline(meta["sug_s"], color="#e74c3c", linestyle="--", linewidth=1.6)
            if meta["sug_e"] is not None:
                ax.axvline(meta["sug_e"], color="#e74c3c", linestyle="--", linewidth=1.6)

            dm = _match_draft(cs, ce, text, draft_cues)
            if dm is not None:
                ax.axvline(dm[0], color="#8e44ad", linestyle=":", linewidth=1.4)
                ax.axvline(dm[1], color="#8e44ad", linestyle=":", linewidth=1.4)

            ax.set_xlim(w0, max(w0 + 1, w1 - 1))
            ax.set_ylim(-70, -5)
            ticks = list(range((w0 // 5) * 5, w1 + 1, 5))
            ax.set_xticks(ticks)
            ax.grid(True, axis="x", linestyle=":", alpha=0.5)
            sug_lbl = f" suggest={meta['sug_s']}..{meta['sug_e']}" if (meta["sug_s"] or meta["sug_e"]) else ""
            ax.set_title(
                f"#{c_idx} [{cs},{ce}) ({cs/fps:.2f}s-{ce/fps:.2f}s) \"{text}\" | {'+'.join(meta['codes'])}{sug_lbl}",
                fontsize=10,
                loc="left",
            )
            ax.set_ylabel("dB", fontsize=8)

        fig.tight_layout()
        out_png = out_dir / f"{args.prefix}_sheet_{sheet_idx // per_sheet + 1}.png"
        fig.savefig(out_png)
        plt.close(fig)
        written.append(str(out_png))
        print(f"Saved waveform sheet -> {out_png}")

    return 0


def _build_atempo_filter(speed):
    """Chain ffmpeg atempo filters safely for any positive speed factor."""
    if abs(speed - 1.0) < 1e-4:
        return None
    parts = []
    rem = speed
    while rem > 2.0:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.6f}")
    return ",".join(parts)


def cmd_slice_audio(args):
    ffmpeg_bin = find_ffmpeg(args.ffmpeg)
    packet = json.loads(Path(args.packet).read_text(encoding="utf-8-sig"))
    fps = float(packet.get("fps", 25.0))
    tl_len = int(packet.get("timeline_length", 0))
    pad_f = int(round(args.pad_sec * fps))
    req_s = max(0, int(args.start) - pad_f)
    req_e = min(tl_len if tl_len > 0 else int(args.end) + pad_f, int(args.end) + pad_f)

    # Cap to <= 12s safety limit
    max_f = int(round(12.0 * fps))
    if req_e - req_s > max_f:
        req_e = req_s + max_f

    best_clip = None
    best_ov = -1
    for c in packet.get("clips", []):
        ov = min(req_e, int(c["end"])) - max(req_s, int(c["start"]))
        if ov > best_ov:
            best_ov = ov
            best_clip = c

    if best_clip is None or best_ov <= 0:
        raise ValueError(f"No clip covers timeline range [{req_s},{req_e}).")

    file_path = best_clip.get("file_path")
    if not file_path:
        raise FileNotFoundError(f"Source clip file not found: {file_path}")
    _preflight_readable(file_path, label="Source clip file")

    c_start = int(best_clip["start"])
    c_end = int(best_clip["end"])
    s0 = max(req_s, c_start)
    s1 = min(req_e, c_end)
    spd = normalize_speed(best_clip.get("speed", 100.0))
    src_offset = float(best_clip.get("src_start_sec", 0.0))
    src_ss = src_offset + ((s0 - c_start) / fps) * spd
    src_dur = ((s1 - s0) / fps) * spd

    out_wav = Path(args.output)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-ss",
        f"{src_ss:.4f}",
        "-t",
        f"{src_dur:.4f}",
        "-i",
        str(file_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    atempo = _build_atempo_filter(spd)
    if atempo:
        cmd.extend(["-af", atempo])
    cmd.append(str(out_wav))

    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0 or not out_wav.is_file():
        raise RuntimeError(res.stderr.decode("utf-8", errors="replace"))

    with wave.open(str(out_wav), "rb") as wf:
        dur_sec = wf.getnframes() / float(wf.getframerate())
    print(f"Sliced [{s0},{s1}) spd={spd*100:.0f}% ({dur_sec:.2f}s) -> {out_wav}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Decode 10ms speech/full dB waveforms via ffmpeg pipe.")
    p_ext.add_argument("--input", required=True)
    p_ext.add_argument("--output", required=True)
    p_ext.add_argument("--workers", type=int, default=4)
    p_ext.add_argument("--overwrite", action="store_true")
    p_ext.add_argument("--ffmpeg")

    p_prep = sub.add_parser("prepare", help="Map words to timeline and flag pause-swallow gaps.")
    p_prep.add_argument("--episode", required=True)
    p_prep.add_argument("--waveforms", required=True)
    p_prep.add_argument("--out-packet", required=True)
    p_prep.add_argument("--out-summary", required=True)

    p_aud = sub.add_parser("audit", help="Audit subtitle plan against adaptive waveform rules.")
    p_aud.add_argument("--plan", required=True)
    p_aud.add_argument("--packet", required=True)
    p_aud.add_argument("--waveforms", required=True)
    p_aud.add_argument("--output", required=True)
    p_aud.add_argument("--min-frames", type=int, default=13)
    p_aud.add_argument("--max-chars", type=int, default=9)
    p_aud.add_argument("--strict-errors", action="store_true")

    p_vis = sub.add_parser("visualize", help="Render compact PNG waveform contact sheets.")
    p_vis.add_argument("--audit")
    p_vis.add_argument("--cues")
    p_vis.add_argument("--plan", required=True)
    p_vis.add_argument("--packet", required=True)
    p_vis.add_argument("--waveforms", required=True)
    p_vis.add_argument("--out-dir", required=True)
    p_vis.add_argument("--prefix", default="ep")
    p_vis.add_argument("--max-per-sheet", type=int, default=6)
    p_vis.add_argument("--only-errors", action="store_true")

    p_slc = sub.add_parser("slice-audio", help="Slice short speed-matched WAV snippet for listening.")
    p_slc.add_argument("--packet", required=True)
    p_slc.add_argument("--start", type=int, required=True)
    p_slc.add_argument("--end", type=int, required=True)
    p_slc.add_argument("--pad-sec", type=float, default=1.0)
    p_slc.add_argument("--output", required=True)
    p_slc.add_argument("--ffmpeg")

    args = parser.parse_args()
    handlers = {
        "extract": cmd_extract,
        "prepare": cmd_prepare,
        "audit": cmd_audit,
        "visualize": cmd_visualize,
        "slice-audio": cmd_slice_audio,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
