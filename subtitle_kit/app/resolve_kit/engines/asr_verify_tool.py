"""Offline local ASR and character/word-level forced-alignment verification tool
for GPT/Codex DaVinci Resolve subtitle workflows.

Top-level imports are strictly Python 3.8+ standard library only so `doctor`
and cross-Python bridging work from any clean Python runtime.
"""

import argparse
import glob
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path


PUNCT_RE = re.compile(
    r"[\s\u3000,.!?;:，。！？；：、\"\"''「」『』《》〈〉（）()【】\[\]—…·~～\-]"
)

LANG_TO_QWEN = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-hans": "Chinese",
    "chinese": "Chinese",
    "cn": "Chinese",
    "mandarin": "Chinese",
    "en": "English",
    "en-us": "English",
    "english": "English",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
}

LANG_TO_ISO = {
    "chinese": "zh",
    "zh": "zh",
    "zh-cn": "zh",
    "zh-hans": "zh",
    "cn": "zh",
    "mandarin": "zh",
    "english": "en",
    "en": "en",
    "en-us": "en",
    "cantonese": "yue",
    "yue": "yue",
    "japanese": "ja",
    "ja": "ja",
    "korean": "ko",
    "ko": "ko",
}


def _candidate_roots():
    roots = []
    seen = set()

    def _add(p):
        if not p:
            return
        try:
            rp = str(Path(p).expanduser())
        except OSError:
            return
        key = rp.lower()
        if key not in seen and Path(rp).is_dir():
            seen.add(key)
            roots.append(Path(rp))

    home = Path.home()
    _add(home / "Desktop")
    _add(os.environ.get("USERPROFILE", "") + "\\Desktop" if os.environ.get("USERPROFILE") else "")
    _add(os.environ.get("LOCALAPPDATA", ""))
    _add(home / ".cache" / "huggingface" / "hub")
    _add(home / ".cache" / "modelscope" / "hub")
    return roots


def load_local_config(config_override=None):
    candidates = []
    if config_override:
        candidates.append(Path(config_override))
    script_dir = Path(__file__).resolve().parent
    candidates.append(script_dir.parent / "config.local.json")
    candidates.append(script_dir.parent.parent / "config.local.json")
    candidates.append(Path.home() / ".resolve-skills-config.json")

    merged = {}
    loaded_from = None
    for cand in reversed(candidates):
        if cand and cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    merged.update({k: v for k, v in data.items() if v not in (None, "")})
                    loaded_from = str(cand)
            except (OSError, ValueError):
                pass
    return merged, loaded_from


def _is_windows_store_stub(py_path):
    s = str(py_path).lower()
    return "windowsapps" in s and Path(s).name.lower().startswith("python")


def _bounded_glob(roots, patterns):
    hits = []
    seen = set()
    for root in roots:
        for pat in patterns:
            full_pat = str(root / pat)
            for match in sorted(glob.glob(full_pat)):
                key = os.path.normcase(match)
                if key not in seen:
                    seen.add(key)
                    hits.append(Path(match))
    return hits


def find_ffmpeg(override=None, cfg=None):
    cfg = cfg or {}
    explicit = override or os.environ.get("RESOLVE_SKILL_FFMPEG") or cfg.get("ffmpeg")
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Specified ffmpeg not found: {explicit}")

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    py_dir = Path(sys.executable).resolve().parent
    direct_cands = [
        py_dir / "ffmpeg" / "bin" / "ffmpeg.exe",
        py_dir.parent / "ffmpeg" / "bin" / "ffmpeg.exe",
        py_dir / "ffmpeg.exe",
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
        Path("/usr/local/bin/ffmpeg"),
        Path("/opt/homebrew/bin/ffmpeg"),
        Path("/usr/bin/ffmpeg"),
    ]
    for cand in direct_cands:
        if cand.is_file():
            return str(cand)

    glob_hits = _bounded_glob(
        _candidate_roots(),
        [
            "*/runtime/python/ffmpeg/bin/ffmpeg.exe",
            "*/payload/runtime/ffmpeg.exe",
            "*/runtime/ffmpeg.exe",
            "*/ffmpeg/bin/ffmpeg.exe",
        ],
    )
    for hit in glob_hits:
        if hit.is_file():
            return str(hit)
    return None


def find_resolve_user_db(override=None, cfg=None):
    cfg = cfg or {}
    explicit = override or os.environ.get("RESOLVE_SKILL_USER_DB") or cfg.get("user_db")
    if explicit:
        p = Path(explicit)
        return str(p) if p.is_file() else None

    bases = []
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        bases.append(
            Path(appdata)
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Support"
            / "Resolve Project Library"
            / "Resolve Projects"
            / "Users"
        )
    home = Path.home()
    bases.append(
        home
        / "Library"
        / "Application Support"
        / "Blackmagic Design"
        / "DaVinci Resolve"
        / "Resolve Project Library"
        / "Resolve Projects"
        / "Users"
    )
    bases.append(
        home
        / ".local"
        / "share"
        / "DaVinciResolve"
        / "Resolve Project Library"
        / "Resolve Projects"
        / "Users"
    )
    for base in bases:
        guest_db = base / "guest" / "User.db"
        if guest_db.is_file():
            return str(guest_db)
        hits = sorted(glob.glob(str(base / "*" / "User.db")))
        if hits:
            return hits[0]
    return None


def find_qwen_models(asr_override=None, aligner_override=None, cfg=None):
    cfg = cfg or {}
    asr_dir = asr_override or os.environ.get("RESOLVE_SKILL_QWEN_ASR_MODEL") or cfg.get("qwen_asr_model")
    align_dir = aligner_override or os.environ.get("RESOLVE_SKILL_QWEN_ALIGNER_MODEL") or cfg.get("qwen_aligner_model")

    roots = _candidate_roots()
    if not asr_dir:
        asr_hits = _bounded_glob(
            roots,
            [
                "Qwen3-ASR*",
                "*/Qwen3-ASR*",
                "*/*/Qwen3-ASR*",
                "*/payload/autoedit/asr/models/Qwen3-ASR*",
                "*/autoedit/asr/models/Qwen3-ASR*",
                "*/models/Qwen3-ASR*",
                "models--Qwen--Qwen3-ASR*/snapshots/*",
                "Qwen/Qwen3-ASR*",
            ],
        )
        for h in asr_hits:
            if (h / "config.json").is_file():
                asr_dir = str(h)
                break

    if not align_dir:
        align_hits = _bounded_glob(
            roots,
            [
                "Qwen3-ForcedAligner*",
                "*/Qwen3-ForcedAligner*",
                "*/*/Qwen3-ForcedAligner*",
                "*/payload/autoedit/asr/models/Qwen3-ForcedAligner*",
                "*/autoedit/asr/models/Qwen3-ForcedAligner*",
                "*/models/Qwen3-ForcedAligner*",
                "models--Qwen--Qwen3-ForcedAligner*/snapshots/*",
                "Qwen/Qwen3-ForcedAligner*",
            ],
        )
        for h in align_hits:
            if (h / "config.json").is_file():
                align_dir = str(h)
                break

    return asr_dir, align_dir


def probe_python_backends(py_exe):
    py_path = Path(py_exe)
    if not py_path.is_file() or _is_windows_store_stub(py_path):
        return []

    found = []
    try:
        if py_path.resolve() == Path(sys.executable).resolve():
            for pkg, name in (("qwen_asr", "qwen-asr"), ("faster_whisper", "faster-whisper"), ("whisper", "openai-whisper")):
                if importlib.util.find_spec(pkg) is not None:
                    found.append(name)
            return found
    except OSError:
        pass

    py_dir = py_path.resolve().parent
    site_dirs = [
        py_dir / "Lib" / "site-packages",
        py_dir.parent / "Lib" / "site-packages",
    ]
    for pattern in ("lib/python*/site-packages", "../lib/python*/site-packages"):
        for m in glob.glob(str(py_dir / pattern)):
            site_dirs.append(Path(m))

    for sd in site_dirs:
        if not sd.is_dir():
            continue
        for pkg, name in (("qwen_asr", "qwen-asr"), ("faster_whisper", "faster-whisper"), ("whisper", "openai-whisper")):
            if name not in found and ((sd / pkg).is_dir() or (sd / f"{pkg}.py").is_file()):
                found.append(name)
    return found


def discover_asr_runtime(
    requested_backend="auto",
    asr_py_override=None,
    asr_model_override=None,
    aligner_model_override=None,
    allow_download=False,
    cfg=None,
):
    cfg = cfg or {}
    req_backend = (requested_backend or os.environ.get("RESOLVE_SKILL_ASR_BACKEND") or cfg.get("asr_backend") or "auto").lower()
    explicit_py = asr_py_override or os.environ.get("RESOLVE_SKILL_ASR_PYTHON") or cfg.get("asr_python")

    cand_pys = []
    seen = set()

    def _add_py(p):
        if not p:
            return
        try:
            rp = Path(p).resolve()
        except OSError:
            return
        if not rp.is_file() or _is_windows_store_stub(rp):
            return
        k = os.path.normcase(str(rp))
        if k not in seen:
            seen.add(k)
            cand_pys.append(rp)

    if explicit_py:
        _add_py(explicit_py)
    _add_py(sys.executable)

    for hit in _bounded_glob(
        _candidate_roots(),
        [
            "*/payload/autoedit/asr/python/python.exe",
            "*/autoedit/asr/python/python.exe",
            "*/runtime/python/python.exe",
            "*/asr/python/python.exe",
        ],
    ):
        _add_py(hit)

    for cmd_name in ("python3", "python"):
        w = shutil.which(cmd_name)
        if w:
            _add_py(w)

    py_backends = {}
    for py_p in cand_pys:
        py_backends[str(py_p)] = probe_python_backends(py_p)

    qwen_asr_dir, qwen_align_dir = find_qwen_models(asr_model_override, aligner_model_override, cfg)

    def _first_py_with(backend_name):
        for py_s, b_list in py_backends.items():
            if backend_name in b_list:
                return py_s
        return None

    selected_backend = None
    selected_python = None

    if req_backend == "auto":
        q_py = _first_py_with("qwen-asr")
        fw_py = _first_py_with("faster-whisper")
        ow_py = _first_py_with("openai-whisper")
        if q_py and (qwen_asr_dir or qwen_align_dir):
            selected_backend, selected_python = "qwen-asr", q_py
        elif fw_py:
            selected_backend, selected_python = "faster-whisper", fw_py
        elif ow_py:
            selected_backend, selected_python = "openai-whisper", ow_py
        elif q_py and allow_download:
            selected_backend, selected_python = "qwen-asr", q_py
            qwen_asr_dir = qwen_asr_dir or "Qwen/Qwen3-ASR-0.6B"
            qwen_align_dir = qwen_align_dir or "Qwen/Qwen3-ForcedAligner-0.6B"
    else:
        matched_py = _first_py_with(req_backend)
        if matched_py:
            selected_backend, selected_python = req_backend, matched_py
            if req_backend == "qwen-asr" and allow_download:
                qwen_asr_dir = qwen_asr_dir or "Qwen/Qwen3-ASR-0.6B"
                qwen_align_dir = qwen_align_dir or "Qwen/Qwen3-ForcedAligner-0.6B"

    ready = bool(selected_backend and selected_python)
    if selected_backend == "qwen-asr" and not (qwen_asr_dir or qwen_align_dir):
        ready = False

    return {
        "ready": ready,
        "requested_backend": req_backend,
        "selected_backend": selected_backend,
        "asr_python": selected_python,
        "qwen_asr_model": qwen_asr_dir,
        "qwen_aligner_model": qwen_align_dir,
        "whisper_model": os.environ.get("RESOLVE_SKILL_WHISPER_MODEL") or cfg.get("whisper_model") or "small",
        "discovered_pythons": py_backends,
    }


def _maybe_bridge_to_asr_python(runtime_info):
    if not runtime_info["ready"]:
        return
    if os.environ.get("_RESOLVE_SKILL_ASR_BRIDGED") == "1":
        return
    target_py = Path(runtime_info["asr_python"]).resolve()
    current_py = Path(sys.executable).resolve()
    if os.path.normcase(str(target_py)) == os.path.normcase(str(current_py)):
        return
    env = dict(os.environ)
    env["_RESOLVE_SKILL_ASR_BRIDGED"] = "1"
    env["PYTHONUTF8"] = "1"
    cmd = [str(target_py), str(Path(__file__).resolve()), *sys.argv[1:]]
    proc = subprocess.run(cmd, env=env, check=False)
    sys.exit(proc.returncode)


def _no_backend_exit(runtime_info, output_path=None):
    payload = {
        "ok": False,
        "error": "NO_ASR_BACKEND_READY",
        "message": (
            "No usable offline ASR backend was found. Install 'faster-whisper' (recommended universal: "
            "pip install faster-whisper) or 'qwen-asr', or set RESOLVE_SKILL_ASR_PYTHON / config.local.json."
        ),
        "runtime": runtime_info,
    }
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(payload["message"], file=sys.stderr)
    return 3


def _build_atempo_filter(speed):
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


def _normalize_speed(raw_speed):
    if raw_speed is None or raw_speed is False:
        return 1.0
    if isinstance(raw_speed, dict):
        raw_speed = raw_speed.get("Percentage", 100.0)
    spd = float(raw_speed)
    if spd <= 0:
        return 1.0
    return spd / 100.0 if spd > 10.0 else spd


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


def _decode_ffmpeg_s16le(ffmpeg_bin, file_path, start_sec=0.0, dur_sec=None, speed=1.0, *, single_thread=False):
    import numpy as np

    _preflight_readable(file_path)

    cmd = [ffmpeg_bin, "-v", "error"]
    if single_thread:
        cmd.extend(["-threads", "1", "-filter_threads", "1"])
    if start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.4f}"])
    if dur_sec is not None and dur_sec > 0.0:
        cmd.extend(["-t", f"{dur_sec:.4f}"])
    cmd.extend(["-i", str(file_path), "-vn", "-ac", "1", "-ar", "16000"])
    atempo = _build_atempo_filter(speed)
    if atempo:
        cmd.extend(["-af", atempo])
    cmd.extend(["-f", "s16le", "pipe:1"])
    res = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed for {file_path}: {err}")
    raw = res.stdout
    usable = len(raw) - (len(raw) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw[:usable], dtype=np.int16).astype(np.float32) / 32768.0


def _compute_energy_stats(pcm_f32):
    import numpy as np

    if pcm_f32.size == 0:
        return {"peak_db": -90.0, "rms_db": -90.0, "active_ratio": 0.0}
    win = 160  # 10ms @ 16kHz
    n_bins = max(1, (pcm_f32.size + win - 1) // win)
    pad = n_bins * win - pcm_f32.size
    arr = np.pad(pcm_f32, (0, pad)) if pad > 0 else pcm_f32
    mat = arr.reshape(n_bins, win)
    bin_rms = np.sqrt(np.mean(mat * mat, axis=1) + 1e-12)
    bin_db = np.clip(20.0 * np.log10(np.maximum(bin_rms, 1e-6)), -90.0, 0.0)
    overall_rms = float(np.sqrt(np.mean(pcm_f32 * pcm_f32) + 1e-12))
    rms_db = max(-90.0, min(0.0, 20.0 * math.log10(max(overall_rms, 1e-6))))
    peak_db = float(np.max(bin_db))
    active_ratio = float(np.mean(bin_db > -38.0))
    return {
        "peak_db": round(peak_db, 1),
        "rms_db": round(rms_db, 1),
        "active_ratio": round(active_ratio, 3),
    }


def _save_pcm_wav(pcm_f32, out_path, sr=16000):
    import numpy as np

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(pcm_f32, -1.0, 1.0)
    pcm_i16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(out_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())


def _decode_workers(packet):
    """Only prefetch short, local clips when the subtitle workspace opts in."""
    clips = packet.get("clips")
    if not packet.get("_parallel_decode") or not isinstance(clips, list) or len(clips) < 2:
        return 1
    workers = min(3, (os.cpu_count() or 1) // 2, len(clips))
    if workers < 2:
        return 1
    try:
        fps = float(packet.get("fps", 25.0))
        drives = set()
        for clip in clips:
            path = Path(clip.get("file_path") or "")
            if not path.is_absolute() or path.anchor.startswith(("\\\\", "//")):
                return 1
            seconds = (int(clip["end"]) - int(clip["start"])) / fps
            # Bound both decoded input and stretched output per worker.
            if not 0 < seconds * max(1.0, _normalize_speed(clip.get("speed"))) <= 45:
                return 1
            drives.add(path.anchor)
        if os.name == "nt":
            import ctypes
            if any(ctypes.windll.kernel32.GetDriveTypeW(root) != 3 for root in drives):
                return 1  # Only fixed local drives, including when a share has a drive letter.
    except (AttributeError, KeyError, OSError, TypeError, ValueError, ArithmeticError):
        return 1
    return workers


def _ordered_decodes(decode, clips, workers):
    if workers == 1:
        yield from map(decode, clips)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    # An unrestricted executor.map would retain the whole episode behind a slow first clip.
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="subtitle-pcm") as pool:
        pending = deque()
        for clip in clips:
            pending.append(pool.submit(decode, clip))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def stitch_timeline_pcm(ffmpeg_bin, packet, win_s, win_e):
    workers = _decode_workers(packet)
    if workers > 1:
        try:
            return _stitch_timeline_pcm(ffmpeg_bin, packet, win_s, win_e, workers)
        except (OSError, RuntimeError):
            # Resource-constrained hosts and older external FFmpeg builds get the serial path.
            pass
    return _stitch_timeline_pcm(ffmpeg_bin, packet, win_s, win_e, 1)


def _stitch_timeline_pcm(ffmpeg_bin, packet, win_s, win_e, workers):
    import numpy as np

    fps = float(packet.get("fps", 25.0))
    dur_sec = max(0.05, (win_e - win_s) / fps)
    total_samples = max(1, int(round(dur_sec * 16000)))
    mix = np.zeros(total_samples, dtype=np.float32)
    used_clips = []

    def decode(c):
        c_start = int(c["start"])
        c_end = int(c["end"])
        ov_s = max(win_s, c_start)
        ov_e = min(win_e, c_end)
        if ov_e <= ov_s:
            return None
        file_path = c.get("file_path")
        if not file_path or not Path(file_path).is_file():
            return None

        spd = _normalize_speed(c.get("speed", 100.0))
        src_offset = float(c.get("src_start_sec", 0.0))
        src_ss = max(0.0, src_offset + ((ov_s - c_start) / fps) * spd)
        src_dur = ((ov_e - ov_s) / fps) * spd
        options = {"single_thread": True} if workers > 1 else {}
        pcm = _decode_ffmpeg_s16le(ffmpeg_bin, file_path, start_sec=src_ss, dur_sec=src_dur, speed=spd, **options)
        return c, file_path, spd, ov_s, ov_e, pcm

    for decoded in _ordered_decodes(decode, packet.get("clips", []), workers):
        if decoded is None:
            continue
        c, file_path, spd, ov_s, ov_e, pcm = decoded
        if pcm.size == 0:
            continue

        dst_off = int(round(((ov_s - win_s) / fps) * 16000))
        dst_len = min(pcm.size, total_samples - dst_off)
        if dst_len > 0:
            mix[dst_off : dst_off + dst_len] += pcm[:dst_len]
            used_clips.append(
                {
                    "track": c.get("track", "A?"),
                    "name": c.get("name", Path(file_path).name),
                    "speed": round(spd * 100.0, 1),
                    "overlap": [ov_s, ov_e],
                }
            )

    np.clip(mix, -1.0, 1.0, out=mix)
    return mix, used_clips, _compute_energy_stats(mix)


def _qwen_tokens(time_stamps):
    if not time_stamps:
        return []
    return [
        {
            "text": token.text,
            "start_sec": round(float(token.start_time), 3),
            "end_sec": round(float(token.end_time), 3),
        }
        for token in time_stamps.items
    ]


def _qwen_result(transcription, language):
    return {
        "asr_text": (transcription.text or "").strip(),
        "language": transcription.language or language,
        "asr_tokens": _qwen_tokens(transcription.time_stamps),
        "aligned_tokens": [],
    }


def _qwen_cuda_memory_fallback(torch, load_both_models):
    # The resident ASR plus aligner use about 3.2 GiB on RTX 4060. Loading needs
    # additional headroom for tensor transfer, especially with WDDM graphics usage.
    minimum_mib = 3584 if load_both_models else 2048
    try:
        free_bytes, _ = torch.cuda.mem_get_info(0)
    except (AttributeError, OSError, RuntimeError):
        return "无法读取 CUDA 可用显存，已使用 CPU。"
    free_mib = free_bytes // (1024 * 1024)
    if free_mib < minimum_mib:
        return f"CUDA 可用显存为 {free_mib} MiB，模型加载需至少 {minimum_mib} MiB。已使用 CPU。"
    return None


class UnifiedASREngine:
    def __init__(
        self,
        backend,
        device="auto",
        qwen_asr_model=None,
        qwen_aligner_model=None,
        whisper_model="small",
        align_only=False,
    ):
        self.backend = backend
        self.device_pref = device
        self.qwen_asr_model_path = qwen_asr_model
        self.qwen_aligner_model_path = qwen_aligner_model
        self.whisper_model_name = whisper_model
        self.align_only = align_only
        self.model = None
        self.aligner_only_model = None
        self.resolved_device = "cpu"
        self.cuda_fallback_reason = None
        self._load()

    def _load(self):
        if self.backend == "qwen-asr":
            import torch
            try:
                from transformers.utils import logging as hf_logging
                hf_logging.set_verbosity_error()
            except Exception:
                pass

            use_cuda = self.device_pref in ("auto", "cuda") and torch.cuda.is_available()
            if use_cuda:
                load_both_models = bool(self.qwen_aligner_model_path) and not self.align_only
                self.cuda_fallback_reason = _qwen_cuda_memory_fallback(torch, load_both_models)
                use_cuda = self.cuda_fallback_reason is None
            dev = "cuda:0" if use_cuda else "cpu"
            self.resolved_device = dev
            if use_cuda:
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

            has_accel = importlib.util.find_spec("accelerate") is not None
            kw = {"dtype": dtype}
            if has_accel:
                kw["device_map"] = dev

            def _load_with_dtype_fallback(loader, path, extra_kw):
                try:
                    return loader(path, **extra_kw)
                except TypeError:
                    alt = dict(extra_kw)
                    dt = alt.pop("dtype", None)
                    if dt is not None:
                        alt["torch_dtype"] = dt
                    return loader(path, **alt)

            if self.align_only and self.qwen_aligner_model_path:
                from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner
                self.aligner_only_model = _load_with_dtype_fallback(
                    Qwen3ForcedAligner.from_pretrained, self.qwen_aligner_model_path, dict(kw)
                )
                if not has_accel:
                    self.aligner_only_model.model.to(dev)
                    self.aligner_only_model.device = torch.device(dev)
            else:
                from qwen_asr import Qwen3ASRModel
                fa_path = self.qwen_aligner_model_path if self.qwen_aligner_model_path else None
                load_kw = dict(kw)
                if fa_path:
                    load_kw["forced_aligner"] = fa_path
                    load_kw["forced_aligner_kwargs"] = dict(kw)
                self.model = _load_with_dtype_fallback(
                    Qwen3ASRModel.from_pretrained, self.qwen_asr_model_path, load_kw
                )
                if not has_accel:
                    self.model.model.to(dev)
                    self.model.device = torch.device(dev)
                    if self.model.forced_aligner is not None:
                        self.model.forced_aligner.model.to(dev)
                        self.model.forced_aligner.device = torch.device(dev)

        elif self.backend == "faster-whisper":
            from faster_whisper import WhisperModel
            use_cuda = False
            if self.device_pref in ("auto", "cuda"):
                try:
                    import torch
                    use_cuda = torch.cuda.is_available()
                except ImportError:
                    use_cuda = False
            self.resolved_device = "cuda" if use_cuda else "cpu"
            compute_type = "float16" if use_cuda else "int8"
            self.model = WhisperModel(
                self.whisper_model_name,
                device=self.resolved_device,
                compute_type=compute_type,
            )

        elif self.backend == "openai-whisper":
            import torch
            import whisper
            use_cuda = self.device_pref in ("auto", "cuda") and torch.cuda.is_available()
            self.resolved_device = "cuda" if use_cuda else "cpu"
            self.model = whisper.load_model(self.whisper_model_name, device=self.resolved_device)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def infer_batch(self, segments, language="Chinese", context=""):
        """Use one native Qwen batch and return one locally timed result per input."""
        if not segments:
            return []
        if (
            len(segments) == 1 or self.backend != "qwen-asr"
            or self.aligner_only_model is not None
            or any(pcm.size < 1600 for pcm in segments)
        ):
            return [self.infer(pcm, language=language, context=context) for pcm in segments]

        lang_qwen = LANG_TO_QWEN.get((language or "Chinese").strip().lower(), language or "Chinese")
        previous_batch_size = self.model.max_inference_batch_size
        self.model.max_inference_batch_size = len(segments)
        try:
            result = self.model.transcribe(
                audio=[(pcm, 16000) for pcm in segments],
                language=lang_qwen,
                context=context or "",
                return_time_stamps=self.model.forced_aligner is not None,
            )
            if len(result) != len(segments):
                raise RuntimeError("Qwen batch transcription returned an unexpected number of results")
            return [_qwen_result(transcription, lang_qwen) for transcription in result]
        finally:
            self.model.max_inference_batch_size = previous_batch_size

    def infer(self, pcm_f32, language="Chinese", context="", expected_text=None):
        asr_text = ""
        detected_lang = language
        asr_tokens = []
        aligned_tokens = []

        if pcm_f32.size < 1600:
            return {
                "asr_text": "",
                "language": detected_lang,
                "asr_tokens": [],
                "aligned_tokens": [],
            }

        if self.backend == "qwen-asr":
            lang_qwen = LANG_TO_QWEN.get((language or "Chinese").strip().lower(), language or "Chinese")
            if self.aligner_only_model is not None:
                if expected_text:
                    ares = self.aligner_only_model.align(
                        audio=(pcm_f32, 16000), text=expected_text, language=lang_qwen
                    )
                    aligned_tokens = _qwen_tokens(ares[0])
                return {
                    "asr_text": None,
                    "language": lang_qwen,
                    "asr_tokens": [],
                    "aligned_tokens": aligned_tokens,
                }

            has_fa = self.model.forced_aligner is not None
            res = self.model.transcribe(
                audio=(pcm_f32, 16000),
                context=context or "",
                language=lang_qwen,
                return_time_stamps=has_fa,
            )
            transcription = _qwen_result(res[0], lang_qwen)
            if expected_text and has_fa:
                ares = self.model.forced_aligner.align(
                    audio=(pcm_f32, 16000), text=expected_text, language=lang_qwen
                )
                transcription["aligned_tokens"] = _qwen_tokens(ares[0])
            return transcription

        elif self.backend == "faster-whisper":
            lang_iso = LANG_TO_ISO.get((language or "zh").strip().lower())
            segs, info = self.model.transcribe(
                pcm_f32,
                language=lang_iso,
                initial_prompt=context or None,
                word_timestamps=True,
                vad_filter=False,
            )
            detected_lang = getattr(info, "language", lang_iso or language)
            parts = []
            for seg in segs:
                if seg.text:
                    parts.append(seg.text.strip())
                for w in (getattr(seg, "words", None) or []):
                    asr_tokens.append(
                        {
                            "text": (w.word or "").strip(),
                            "start_sec": round(float(w.start), 3),
                            "end_sec": round(float(w.end), 3),
                            "prob": round(float(getattr(w, "probability", 1.0)), 3),
                        }
                    )
            asr_text = "".join(parts)

        elif self.backend == "openai-whisper":
            lang_iso = LANG_TO_ISO.get((language or "zh").strip().lower())
            res = self.model.transcribe(
                pcm_f32,
                language=lang_iso,
                initial_prompt=context or None,
                word_timestamps=True,
                fp16=(self.resolved_device == "cuda"),
            )
            asr_text = (res.get("text") or "").strip()
            detected_lang = res.get("language") or (lang_iso or language)
            for seg in res.get("segments", []):
                for w in seg.get("words", []):
                    asr_tokens.append(
                        {
                            "text": (w.get("word") or "").strip(),
                            "start_sec": round(float(w.get("start", 0.0)), 3),
                            "end_sec": round(float(w.get("end", 0.0)), 3),
                            "prob": round(float(w.get("probability", 1.0)), 3),
                        }
                    )

        return {
            "asr_text": asr_text,
            "language": detected_lang,
            "asr_tokens": asr_tokens,
            "aligned_tokens": aligned_tokens,
        }


def _clean_chars(text):
    return set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text or ""))


def _tokens_to_timeline(tokens, win_s, fps, tl_start_abs):
    out = []
    for tok in tokens:
        s_rel = round(win_s + tok["start_sec"] * fps, 2)
        e_rel = round(win_s + tok["end_sec"] * fps, 2)
        entry = {
            "text": tok["text"],
            "start_sec": tok["start_sec"],
            "end_sec": tok["end_sec"],
            "rel_start_f": s_rel,
            "rel_end_f": e_rel,
            "abs_start_f": round(tl_start_abs + s_rel, 2),
            "abs_end_f": round(tl_start_abs + e_rel, 2),
        }
        if "prob" in tok:
            entry["prob"] = tok["prob"]
        out.append(entry)
    return out


def _build_window_diagnostics(win_res, cue_start, cue_end, expected_text, energy):
    if energy["peak_db"] < -42.0 or energy["active_ratio"] < 0.02:
        return {"status": "SILENT_AUDIO", "char_overlap_ratio": 0.0}

    diag = {}
    asr_text = win_res.get("asr_text")
    if expected_text and asr_text is not None:
        e_chars = _clean_chars(expected_text)
        a_chars = _clean_chars(asr_text)
        ov = len(e_chars & a_chars) / max(1, min(len(e_chars), len(a_chars))) if (e_chars and a_chars) else 0.0
        diag["char_overlap_ratio"] = round(ov, 3)
    else:
        diag["char_overlap_ratio"] = None

    ref_tokens = win_res["aligned_tokens"] or win_res["asr_tokens"]
    if ref_tokens:
        span_s = int(math.floor(ref_tokens[0]["rel_start_f"]))
        span_e = int(math.ceil(ref_tokens[-1]["rel_end_f"]))
        diag["speech_span_rel"] = [span_s, span_e]
        if cue_start is not None and cue_end is not None:
            diag["start_delta_f"] = span_s - cue_start
            diag["end_delta_f"] = span_e - cue_end

    if diag.get("char_overlap_ratio") is not None and diag["char_overlap_ratio"] < 0.55:
        diag["status"] = "TEXT_MISMATCH"
    elif (
        diag.get("start_delta_f") is not None
        and (abs(diag["start_delta_f"]) >= 4 or abs(diag["end_delta_f"]) >= 4)
    ):
        diag["status"] = "TIMING_SHIFT"
    else:
        diag["status"] = "OK"
    return diag


def _collect_windows_for_job(job, max_windows=10, default_pad_sec=0.6):
    packet = json.loads(Path(job["packet"]).read_text(encoding="utf-8-sig"))
    fps = float(packet.get("fps", 25.0))
    tl_len = int(packet.get("timeline_length", 0))
    if tl_len <= 0:
        tl_len = int(packet["timeline_end_frame"]) - int(packet["timeline_start_frame"])
    job_pad = job.get("pad_sec")
    pad_sec_val = float(default_pad_sec if job_pad is None else job_pad)
    pad_f = int(round(pad_sec_val * fps))
    max_cap_f = int(round(12.0 * fps))

    plan_cues = []
    if job.get("plan") and Path(job["plan"]).is_file():
        raw_plan = json.loads(Path(job["plan"]).read_text(encoding="utf-8-sig"))
        plan_cues = raw_plan if isinstance(raw_plan, list) else raw_plan.get("cues", [])

    raw_requests = []
    if job.get("windows"):
        for spec in job["windows"]:
            if isinstance(spec, dict):
                raw_requests.append(
                    {
                        "cue_idx": spec.get("cue_idx"),
                        "cue_start": spec.get("cue_start", spec["start"]),
                        "cue_end": spec.get("cue_end", spec["end"]),
                        "expected_text": spec.get("expected_text", ""),
                        "reasons": spec.get("reasons", ["MANUAL"]),
                    }
                )
            else:
                parts = str(spec).split(":", 2)
                if len(parts) < 2:
                    raise ValueError(f"Invalid window spec '{spec}', expected F0:F1[:expected_text].")
                f0, f1 = int(parts[0]), int(parts[1])
                exp = parts[2] if len(parts) == 3 else ""
                raw_requests.append(
                    {
                        "cue_idx": None,
                        "cue_start": f0,
                        "cue_end": f1,
                        "expected_text": exp,
                        "reasons": ["MANUAL"],
                    }
                )
    elif job.get("audit") and Path(job["audit"]).is_file():
        rep = json.loads(Path(job["audit"]).read_text(encoding="utf-8-sig"))
        grouped = {}
        for item in rep.get("flagged", []):
            code = item.get("code", "")
            if code == "WARN_BAD_BREAK":
                continue
            idx = item["cue_idx"]
            g = grouped.setdefault(
                idx,
                {
                    "cue_idx": idx,
                    "cue_start": int(item["start"]),
                    "cue_end": int(item["end"]),
                    "expected_text": item.get("text", ""),
                    "reasons": [],
                    "prio": 9,
                },
            )
            g["reasons"].append(code)
            prio = 0 if item.get("level") == "ERROR" else (1 if code in ("WARN_LOW_SNR", "WARN_DRAFT_DIFF") else 2)
            g["prio"] = min(g["prio"], prio)
        ordered = sorted(grouped.values(), key=lambda x: (x["prio"], x["cue_idx"]))
        raw_requests = ordered[:max_windows]
    elif plan_cues:
        for idx, (cs, ce, txt) in enumerate(plan_cues[:max_windows]):
            raw_requests.append(
                {
                    "cue_idx": idx,
                    "cue_start": int(cs),
                    "cue_end": int(ce),
                    "expected_text": txt,
                    "reasons": ["PLAN"],
                }
            )

    windows = []
    seen_spans = set()
    for req in raw_requests[:max_windows]:
        cs = int(req["cue_start"])
        ce = int(req["cue_end"])
        w0 = max(0, cs - pad_f)
        w1 = min(tl_len if tl_len > 0 else ce + pad_f, ce + pad_f)
        if w1 - w0 > max_cap_f:
            w1 = w0 + max_cap_f
        if w1 <= w0:
            continue
        span_key = (w0, w1, req.get("expected_text", ""))
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)
        windows.append(
            {
                "cue_idx": req.get("cue_idx"),
                "cue_start": cs,
                "cue_end": ce,
                "win_start": w0,
                "win_end": w1,
                "expected_text": req.get("expected_text", ""),
                "reasons": req.get("reasons", []),
            }
        )
    return packet, windows


def cmd_doctor(args):
    cfg, cfg_path = load_local_config(args.config)
    ffmpeg_bin = None
    ffmpeg_err = None
    try:
        ffmpeg_bin = find_ffmpeg(args.ffmpeg, cfg)
    except FileNotFoundError as exc:
        ffmpeg_err = str(exc)

    runtime_info = discover_asr_runtime(
        requested_backend=args.backend,
        asr_py_override=args.asr_python,
        asr_model_override=args.qwen_asr_model,
        aligner_model_override=args.qwen_aligner_model,
        allow_download=args.allow_download,
        cfg=cfg,
    )
    user_db = find_resolve_user_db(args.user_db, cfg)

    libs = {}
    for mod in ("numpy", "scipy", "matplotlib", "PIL"):
        libs[mod] = importlib.util.find_spec(mod) is not None

    report = {
        "ok": bool(ffmpeg_bin and runtime_info["ready"]),
        "current_python": str(Path(sys.executable).resolve()),
        "python_version": sys.version.split()[0],
        "config_file": cfg_path,
        "waveform_libs": libs,
        "ffmpeg": {"found": bool(ffmpeg_bin), "path": ffmpeg_bin, "error": ffmpeg_err},
        "asr": runtime_info,
        "resolve_user_db": {"found": bool(user_db), "path": user_db},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_verify_file(args):
    cfg, _ = load_local_config(args.config)
    ffmpeg_bin = find_ffmpeg(args.ffmpeg, cfg)
    if not ffmpeg_bin:
        raise FileNotFoundError("Could not locate ffmpeg. Pass --ffmpeg or set RESOLVE_SKILL_FFMPEG.")

    runtime_info = discover_asr_runtime(
        requested_backend=args.backend,
        asr_py_override=args.asr_python,
        asr_model_override=args.qwen_asr_model,
        aligner_model_override=args.qwen_aligner_model,
        allow_download=args.allow_download,
        cfg=cfg,
    )
    if not runtime_info["ready"]:
        return _no_backend_exit(runtime_info, args.output)

    _maybe_bridge_to_asr_python(runtime_info)

    audio_path = Path(args.audio)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    dur_sec = None
    if args.end_sec is not None:
        dur_sec = max(0.05, args.end_sec - args.start_sec)
        if dur_sec > 20.0:
            dur_sec = 20.0

    pcm = _decode_ffmpeg_s16le(ffmpeg_bin, audio_path, start_sec=args.start_sec, dur_sec=dur_sec)
    energy = _compute_energy_stats(pcm)
    engine = UnifiedASREngine(
        backend=runtime_info["selected_backend"],
        device=args.device or os.environ.get("RESOLVE_SKILL_ASR_DEVICE") or cfg.get("asr_device") or "auto",
        qwen_asr_model=runtime_info["qwen_asr_model"],
        qwen_aligner_model=runtime_info["qwen_aligner_model"],
        whisper_model=args.whisper_model or runtime_info["whisper_model"],
        align_only=args.align_only,
    )
    res = engine.infer(
        pcm,
        language=args.language,
        context=args.context or "",
        expected_text=args.expected_text,
    )

    out = {
        "ok": True,
        "backend": runtime_info["selected_backend"],
        "device": engine.resolved_device,
        "audio": str(audio_path),
        "start_sec": args.start_sec,
        "duration_sec": round(pcm.size / 16000.0, 3),
        "energy": energy,
        "expected_text": args.expected_text,
        "asr_text": res["asr_text"],
        "language": res["language"],
        "asr_tokens": res["asr_tokens"],
        "aligned_tokens": res["aligned_tokens"],
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_check(args):
    cfg, _ = load_local_config(args.config)
    ffmpeg_bin = find_ffmpeg(args.ffmpeg, cfg)
    if not ffmpeg_bin:
        raise FileNotFoundError("Could not locate ffmpeg. Pass --ffmpeg or set RESOLVE_SKILL_FFMPEG.")

    runtime_info = discover_asr_runtime(
        requested_backend=args.backend,
        asr_py_override=args.asr_python,
        asr_model_override=args.qwen_asr_model,
        aligner_model_override=args.qwen_aligner_model,
        allow_download=args.allow_download,
        cfg=cfg,
    )
    if not runtime_info["ready"]:
        return _no_backend_exit(runtime_info, args.output)

    _maybe_bridge_to_asr_python(runtime_info)

    jobs = []
    if args.batch_json:
        batch = json.loads(Path(args.batch_json).read_text(encoding="utf-8-sig"))
        jobs = batch if isinstance(batch, list) else batch.get("episodes", [])
    elif args.packet:
        win_list = [w.strip() for w in args.windows.split(",") if w.strip()] if args.windows else None
        jobs = [
            {
                "packet": args.packet,
                "plan": args.plan,
                "audit": args.audit,
                "windows": win_list,
                "context": args.context or "",
                "language": args.language,
                "pad_sec": args.pad_sec,
            }
        ]
    else:
        raise ValueError("Provide either --packet or --batch-json.")

    prepared_jobs = []
    total_windows = 0
    for j in jobs:
        packet, windows = _collect_windows_for_job(
            j, max_windows=args.max_windows, default_pad_sec=args.pad_sec
        )
        prepared_jobs.append((j, packet, windows))
        total_windows += len(windows)

    if total_windows == 0:
        out = {
            "ok": True,
            "backend": runtime_info["selected_backend"],
            "episodes": [],
            "message": "No windows to verify.",
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("ASR CHECK: 0 windows to verify.")
        return 0

    engine = UnifiedASREngine(
        backend=runtime_info["selected_backend"],
        device=args.device or os.environ.get("RESOLVE_SKILL_ASR_DEVICE") or cfg.get("asr_device") or "auto",
        qwen_asr_model=runtime_info["qwen_asr_model"],
        qwen_aligner_model=runtime_info["qwen_aligner_model"],
        whisper_model=args.whisper_model or runtime_info["whisper_model"],
        align_only=args.align_only,
    )

    ep_reports = []
    for j, packet, windows in prepared_jobs:
        ep_id = packet.get("episode", "?")
        fps = float(packet.get("fps", 25.0))
        tl_start_abs = int(packet.get("timeline_start_frame", 0))
        lang = j.get("language") or args.language
        ctx = j.get("context") if j.get("context") is not None else (args.context or "")

        win_results = []
        for w in windows:
            pcm, used_clips, energy = stitch_timeline_pcm(ffmpeg_bin, packet, w["win_start"], w["win_end"])
            if args.save_wav_dir:
                wav_name = f"ep{ep_id}_win_{w['win_start']}_{w['win_end']}.wav"
                _save_pcm_wav(pcm, Path(args.save_wav_dir) / wav_name)

            raw_res = engine.infer(
                pcm,
                language=lang,
                context=ctx,
                expected_text=w["expected_text"] or None,
            )
            asr_toks = _tokens_to_timeline(raw_res["asr_tokens"], w["win_start"], fps, tl_start_abs)
            align_toks = _tokens_to_timeline(raw_res["aligned_tokens"], w["win_start"], fps, tl_start_abs)
            win_entry = {
                "cue_idx": w["cue_idx"],
                "cue_range_rel": [w["cue_start"], w["cue_end"]],
                "win_range_rel": [w["win_start"], w["win_end"]],
                "reasons": w["reasons"],
                "expected_text": w["expected_text"],
                "asr_text": raw_res["asr_text"],
                "energy": energy,
                "clips": used_clips,
                "asr_tokens": asr_toks,
                "aligned_tokens": align_toks,
            }
            win_entry["diagnostics"] = _build_window_diagnostics(
                win_entry, w["cue_start"], w["cue_end"], w["expected_text"], energy
            )
            win_results.append(win_entry)

            diag = win_entry["diagnostics"]
            ref_toks = align_toks or asr_toks
            tok_preview = " ".join(
                f"{t['text']}[{t['rel_start_f']:.0f}-{t['rel_end_f']:.0f}]" for t in ref_toks[:10]
            )
            print(
                f"[ep{ep_id} #{w['cue_idx']} {w['cue_start']}..{w['cue_end']} | {diag['status']}] "
                f"exp=\"{w['expected_text']}\" | asr=\"{raw_res['asr_text']}\" | "
                f"span={diag.get('speech_span_rel')} peak={energy['peak_db']}dB"
            )
            if tok_preview:
                print(f"    tokens: {tok_preview}")

        ep_reports.append(
            {
                "episode": ep_id,
                "timeline_name": packet.get("timeline_name", ""),
                "fps": fps,
                "windows": win_results,
            }
        )

    out = {
        "ok": True,
        "backend": runtime_info["selected_backend"],
        "device": engine.resolved_device,
        "align_only": args.align_only,
        "episodes": ep_reports,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ASR check complete ({total_windows} windows) -> {args.output}")
    return 0


def _add_common_runtime_args(p):
    p.add_argument("--config")
    p.add_argument("--ffmpeg")
    p.add_argument("--backend", default="auto", choices=["auto", "qwen-asr", "faster-whisper", "openai-whisper"])
    p.add_argument("--asr-python")
    p.add_argument("--qwen-asr-model")
    p.add_argument("--qwen-aligner-model")
    p.add_argument("--whisper-model")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--allow-download", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect ffmpeg, Python libraries, and available offline ASR backends.")
    _add_common_runtime_args(p_doc)
    p_doc.add_argument("--user-db")
    p_doc.add_argument("--json", action="store_true")

    p_vf = sub.add_parser("verify-file", help="Transcribe and force-align a standalone audio file/segment.")
    _add_common_runtime_args(p_vf)
    p_vf.add_argument("--audio", required=True)
    p_vf.add_argument("--start-sec", type=float, default=0.0)
    p_vf.add_argument("--end-sec", type=float)
    p_vf.add_argument("--expected-text")
    p_vf.add_argument("--context", default="")
    p_vf.add_argument("--language", default="Chinese")
    p_vf.add_argument("--align-only", action="store_true")
    p_vf.add_argument("--output")

    p_chk = sub.add_parser("check", help="Batch-verify flagged timeline windows with single model load.")
    _add_common_runtime_args(p_chk)
    p_chk.add_argument("--packet")
    p_chk.add_argument("--plan")
    p_chk.add_argument("--audit")
    p_chk.add_argument("--windows", help="Comma-separated F0:F1[:expected_text] specs.")
    p_chk.add_argument("--batch-json", help="JSON file with list of episode jobs.")
    p_chk.add_argument("--context", default="")
    p_chk.add_argument("--language", default="Chinese")
    p_chk.add_argument("--pad-sec", type=float, default=0.6)
    p_chk.add_argument("--max-windows", type=int, default=10)
    p_chk.add_argument("--align-only", action="store_true")
    p_chk.add_argument("--save-wav-dir")
    p_chk.add_argument("--output", required=True)

    args = parser.parse_args()
    handlers = {
        "doctor": cmd_doctor,
        "verify-file": cmd_verify_file,
        "check": cmd_check,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
