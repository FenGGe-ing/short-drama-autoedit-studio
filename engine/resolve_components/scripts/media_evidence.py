#!/usr/bin/env python3
"""Extract local media evidence; silence and sparse frames are not edit decisions.

Requires a user-supplied local ffmpeg executable; otherwise standard library only.
No network services, AI calls, dependency installation, or Resolve interaction.
"""
from __future__ import annotations

import argparse
import array
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave


SCHEMA_VERSION = 1
SAMPLE_RATE = 16000
WINDOW_SECONDS = 0.1
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mxf", ".mkv", ".avi", ".webm", ".m4v", ".mts", ".m2ts", ".ts", ".braw", ".r3d"}


class EvidenceError(ValueError):
    pass


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, prefix="." + path.name, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_sources(input_path: Path) -> list[Path]:
    data = json.loads(input_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise EvidenceError("Input must be a JSON object")
    if isinstance(data.get("media"), dict):
        entries = data["media"].get("files")
        target = data.get("requested_episode")
    else:
        entries, target = data.get("files"), None
    if not isinstance(entries, list):
        raise EvidenceError("Input needs media.files or files: [{path: ...}]")
    sources, seen = [], set()
    for index, item in enumerate(entries):
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise EvidenceError(f"File entry {index} has no string path")
        if target is not None and item.get("target_relation") == "other_episode":
            continue
        path = Path(item["path"])
        if not path.is_absolute():
            path = input_path.parent / path
        path = path.resolve()
        # Unknown episode files remain eligible for inspection; no identity is
        # inferred from their folder. Audio-only assets are not video inputs.
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            sources.append(path)
    if not sources:
        raise EvidenceError("Input contains no eligible video paths")
    return sources


def tool_identity(ffmpeg: Path) -> dict:
    if not ffmpeg.is_file():
        raise EvidenceError(f"ffmpeg executable does not exist: {ffmpeg}")
    info = ffmpeg.stat()
    try:
        result = subprocess.run([str(ffmpeg), "-version"], capture_output=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EvidenceError(f"Cannot run ffmpeg: {exc}") from exc
    if result.returncode:
        raise EvidenceError(f"ffmpeg -version failed with exit code {result.returncode}")
    first_line = result.stdout.decode("utf-8", errors="replace").splitlines()
    return {"path": str(ffmpeg.resolve()), "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns, "version_line": first_line[0] if first_line else ""}


def source_fingerprint(source: Path, tool: dict, parameters: dict) -> dict:
    info = source.stat()
    if not source.is_file():
        raise EvidenceError(f"Source is not a regular file: {source}")
    return {"schema_version": SCHEMA_VERSION, "source": {"path": str(source), "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
            "sha256": file_hash(source)}, "tool": tool, "parameters": parameters, "sampling_revision": 2}


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def run_ffmpeg(command: list[str], stderr_path: Path, timeout: float) -> dict:
    result: dict
    try:
        completed = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout, check=False)
        stderr = completed.stderr.decode("utf-8", errors="replace")
        result = {"status": "ok" if completed.returncode == 0 else "failed", "returncode": completed.returncode}
    except subprocess.TimeoutExpired as exc:
        raw = exc.stderr or b""
        stderr = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        result = {"status": "timeout", "returncode": None, "error": f"ffmpeg exceeded {timeout:g} seconds"}
    except OSError as exc:
        stderr = str(exc)
        result = {"status": "failed", "returncode": None, "error": str(exc)}
    stderr_path.write_text(stderr, encoding="utf-8")
    result.update({"command": command, "stderr_path": str(stderr_path), "stderr_tail": stderr[-4000:] if result["status"] != "ok" else ""})
    return result


def dbfs(amplitude: float) -> float:
    return max(-120.0, 20.0 * math.log10(amplitude)) if amplitude > 0 else -120.0


def analyze_wave(path: Path, threshold_db: float = -40.0, min_silence: float = 0.2) -> dict:
    windows = []
    with wave.open(str(path), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2 or audio.getframerate() != SAMPLE_RATE or audio.getcomptype() != "NONE":
            raise EvidenceError("Expected mono 16000 Hz signed 16-bit PCM WAV")
        frames_per_window = round(SAMPLE_RATE * WINDOW_SECONDS)
        position = 0
        while True:
            raw = audio.readframes(frames_per_window)
            if not raw:
                break
            samples = array.array("h")
            samples.frombytes(raw)
            if sys.byteorder != "little":
                samples.byteswap()
            count = len(samples)
            rms = math.sqrt(sum(value * value for value in samples) / count) / 32768.0
            peak = max(abs(value) for value in samples) / 32768.0
            rms_db = dbfs(rms)
            windows.append({"start_seconds": round(position / SAMPLE_RATE, 6), "end_seconds": round((position + count) / SAMPLE_RATE, 6),
                            "rms_dbfs": round(rms_db, 4), "peak_dbfs": round(dbfs(peak), 4), "below_threshold": rms_db <= threshold_db})
            position += count
    intervals, start, end = [], None, None
    for window in windows + [{"below_threshold": False}]:
        if window["below_threshold"]:
            if start is None:
                start = window["start_seconds"]
            end = window["end_seconds"]
        elif start is not None:
            duration = end - start
            if duration + 1e-8 >= min_silence:
                intervals.append({"start_seconds": start, "end_seconds": end, "duration_seconds": round(duration, 6)})
            start, end = None, None
    return {"schema_version": SCHEMA_VERSION, "wav_path": str(path), "sample_rate": SAMPLE_RATE, "channels": 1, "sample_width_bytes": 2,
            "duration_seconds": round(position / SAMPLE_RATE, 6), "window_seconds": WINDOW_SECONDS, "threshold_dbfs": threshold_db,
            "minimum_silence_seconds": min_silence, "dbfs_floor": -120.0, "silence_definition": "consecutive 0.1s windows with RMS <= threshold; last window may be shorter",
            "interpretation": "Low signal level is not proof of useless footage, missing dialogue, or an instruction to delete anything.",
            "windows": windows, "silence_intervals": intervals}


def duration_from_stderr(text: str) -> float | None:
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    return int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])


def artifact_manifest(paths: list[Path]) -> list[dict]:
    return [{"path": str(path), "size_bytes": path.stat().st_size, 'sha256': file_hash(path)} for path in paths if path.is_file()]


def read_cache(path: Path, fingerprint: dict) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") != "ok" or data.get("fingerprint") != fingerprint or not data.get("artifacts"):
            return None
        if any(not Path(a["path"]).is_file() or Path(a["path"]).stat().st_size != a["size_bytes"]
               or a.get('sha256') != file_hash(Path(a['path'])) for a in data["artifacts"]):
            return None
        data["cache_hit"] = True
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def process_video(source: Path, output: Path, ffmpeg: Path, tool: dict, parameters: dict) -> dict:
    fingerprint = source_fingerprint(source, tool, parameters)
    file_key = hashlib.sha256(os.path.normcase(str(source)).encode("utf-8")).hexdigest()[:20]
    run_key = digest(fingerprint)[:20]
    run_dir = output / file_key / run_key
    # Retain prior signatures; new source metadata or parameters use a new
    # isolated directory, so no stale frames or destructive cleanup is needed.
    if not run_dir.resolve().is_relative_to(output.resolve()):
        raise EvidenceError("Evidence path resolves outside the output directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    cached = read_cache(metadata_path, fingerprint)
    if cached:
        return cached
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    if not frames_dir.resolve().is_relative_to(run_dir.resolve()):
        raise EvidenceError("Frame directory resolves outside the current evidence run")
    interval, size = parameters["frame_interval_seconds"], parameters["max_dimension"]
    common = [str(ffmpeg), "-hide_banner", "-nostdin", "-nostats", "-y", "-i", str(source)]
    # Reuse duration from the required audio extraction, not a new model/probe.
    wav_path = run_dir / "audio_mono_16000.wav"
    audio_log = run_dir / "audio_ffmpeg.stderr.log"
    audio_command = common + ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(wav_path)]
    audio_stage = run_ffmpeg(audio_command, audio_log, parameters["timeout_seconds"])
    duration = duration_from_stderr(audio_log.read_text(encoding="utf-8"))
    if duration and parameters['max_frames'] > 1:
        interval = max(interval, duration / (parameters['max_frames'] - 1))
    frame_command = common + ["-map", "0:v:0", "-an", "-vf", f"setpts=PTS-STARTPTS,fps=1/{interval:.12g}:start_time=0:round=up,scale={size}:{size}:force_original_aspect_ratio=decrease:force_divisible_by=2",
                              "-frames:v", str(parameters["max_frames"]), "-q:v", "4", str(frames_dir / "frame_%03d.jpg")]
    frame_log = run_dir / "frames_ffmpeg.stderr.log"
    frame_stage = run_ffmpeg(frame_command, frame_log, parameters["timeout_seconds"])
    frames = sorted(frames_dir.glob("frame_[0-9][0-9][0-9].jpg"))
    if frame_stage["status"] == "ok" and not frames:
        frame_stage.update({"status": "failed", "error": "ffmpeg produced no sampled frames"})
    duration = duration or duration_from_stderr(frame_log.read_text(encoding="utf-8"))
    sampled_to = min(duration or float('inf'), (len(frames) - 1) * interval) if frames else 0
    full_span = bool(duration and frames and (parameters['max_frames'] > 1 or duration <= interval)
                     and sampled_to + interval >= duration - 1e-6)
    audio_result = None
    if audio_stage["status"] == "ok":
        try:
            audio_result = analyze_wave(wav_path, parameters["silence_threshold_dbfs"], parameters["minimum_silence_seconds"])
            atomic_json(run_dir / "audio_evidence.json", audio_result)
        except (OSError, ValueError, wave.Error, EOFError) as exc:
            audio_stage.update({"status": "failed", "error": f"WAV analysis failed: {exc}"})
    elif audio_stage["status"] == "failed" and "matches no streams" in audio_stage.get("stderr_tail", ""):
        audio_stage["status"] = "no_audio_stream"
    complete = frame_stage["status"] == "ok" and audio_stage["status"] in {"ok", "no_audio_stream"}
    if source_fingerprint(source, tool, parameters) != fingerprint:
        complete = False
        source_warning = "Source content or metadata changed during extraction; results must not be reused."
    else:
        source_warning = None
    report = {
        "schema_version": SCHEMA_VERSION, "source": str(source), "status": "ok" if complete else "partial_or_failed", "cache_hit": False,
        "fingerprint": fingerprint, "run_directory": str(run_dir), "metadata_path": str(metadata_path),
        "duration_seconds_from_ffmpeg": duration, "source_warning": source_warning,
        "frames": [{"path": str(path), "approximate_source_time_seconds": round(index * interval, 6)} for index, path in enumerate(frames)],
        "frame_count": len(frames), "sampling_note": "Bounded sparse samples span known duration. Times are approximate, not exact source-frame anchors or proof of all events.",
        "frame_limit_reached": len(frames) >= parameters["max_frames"],
        "visual_sampling": {"status": "full_span_sparse" if full_span else "partial_or_unknown",
                            "interval_seconds": interval, "sampled_to_seconds": sampled_to,
                            "duration_seconds": duration, "max_frames": parameters['max_frames'],
                            "unobserved_tail": None if full_span else [sampled_to, duration]},
        "audio": {"status": audio_stage["status"], "wav_path": str(wav_path) if wav_path.is_file() else None,
                  "evidence_path": str(run_dir / "audio_evidence.json") if audio_result is not None else None,
                  "window_count": len(audio_result["windows"]) if audio_result else 0,
                  "silence_intervals": audio_result["silence_intervals"] if audio_result else []},
        "stages": {"frames": frame_stage, "audio": audio_stage},
        "interpretation": "Evidence only: silence, peaks and sampled pictures are not quality verdicts and do not authorize deletion or trimming.",
    }
    artifacts = frames + [frame_log, audio_log]
    if audio_result is not None:
        artifacts += [wav_path, run_dir / "audio_evidence.json"]
    report["artifacts"] = artifact_manifest(artifacts)
    atomic_json(metadata_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="inspect_inputs manifest or {files:[{path:...}]}")
    parser.add_argument("--output", required=True, type=Path, help="Local evidence directory")
    parser.add_argument("--ffmpeg", required=True, type=Path, help="Existing local ffmpeg executable")
    parser.add_argument("--frame-interval", type=float, default=2.0, help="Seconds between low-resolution frame samples")
    parser.add_argument("--max-frames", type=int, default=30, help="Per-video frame cap, from 1 to 30")
    parser.add_argument("--max-dimension", type=int, default=512, help="Maximum sampled image width/height")
    parser.add_argument("--silence-threshold-db", type=float, default=-40.0, help="RMS dBFS threshold; low levels are not edit decisions")
    parser.add_argument("--min-silence-seconds", type=float, default=0.2)
    parser.add_argument("--timeout-seconds", type=float, default=120.0, help="Timeout for each ffmpeg extraction stage")
    args = parser.parse_args(argv)
    numeric = [args.frame_interval, args.silence_threshold_db, args.min_silence_seconds, args.timeout_seconds]
    if not all(math.isfinite(v) for v in numeric) or args.frame_interval <= 0 or not 1 <= args.max_frames <= 30 or args.max_dimension < 16 or not -120 <= args.silence_threshold_db <= 0 or args.min_silence_seconds < 0 or args.timeout_seconds <= 0:
        parser.error("Invalid extraction parameters (max-frames must be 1..30; threshold -120..0 dBFS; interval/timeout positive)")
    parameters = {"frame_interval_seconds": args.frame_interval, "max_frames": args.max_frames, "max_dimension": args.max_dimension,
                  "audio_sample_rate": SAMPLE_RATE, "audio_channels": 1, "audio_window_seconds": WINDOW_SECONDS,
                  "silence_threshold_dbfs": args.silence_threshold_db, "minimum_silence_seconds": args.min_silence_seconds, "timeout_seconds": args.timeout_seconds}
    try:
        sources = load_sources(args.input.resolve())
        ffmpeg = args.ffmpeg.resolve()
        tool = tool_identity(ffmpeg)
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        print(f"Media evidence input error: {exc}", file=sys.stderr)
        return 2
    report = {"schema_version": SCHEMA_VERSION, "input_manifest": str(args.input.resolve()), "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "parameters": parameters, "tool": tool, "files": [], "interpretation": "No silence-based removal, semantic decisions, or edits were performed."}
    for source in sources:
        try:
            result = process_video(source, output, ffmpeg, tool, parameters)
        except (OSError, ValueError, wave.Error, EOFError) as exc:
            result = {"source": str(source), "status": "failed", "cache_hit": False, "error": str(exc)}
        report["files"].append(result)
        report["summary"] = {"total": len(sources), "processed": len(report["files"]), "ok": sum(x["status"] == "ok" for x in report["files"]),
                             "failed_or_partial": sum(x["status"] != "ok" for x in report["files"]), "cache_hits": sum(x.get("cache_hit", False) for x in report["files"])}
        atomic_json(output / "report.json", report)
        print(json.dumps({"source": str(source), "status": result["status"], "cache_hit": result.get("cache_hit", False), "frames": result.get("frame_count", 0)}, ensure_ascii=False), flush=True)
    return 0 if report["summary"]["failed_or_partial"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
