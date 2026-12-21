#!/usr/bin/env python3
"""Bound a ResolvePython call without terminating or restarting DaVinci Resolve.

Usage: python run_resolve.py --resolve-python PATH --timeout 120 --log run.json
       [--engine resolve_edit.py|portable_project.py|material_export.py] -- <engine arguments>

On timeout only the child ResolvePython process created here is terminated.
An in-flight native Resolve operation may continue. The final state is unknown
and must be reconciled against Resolve and the editing engine's checkpoints.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import uuid


TAIL_BYTES = 65536
POLL_SECONDS = 0.1
TERMINATION_WAIT_SECONDS = 2.0


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_log(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, prefix=".run-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        # Windows readers may briefly hold the destination without delete-share.
        # Retain the old complete JSON and retry the atomic replacement, never
        # truncate in place or mistake a fleeting read lock for native failure.
        for attempt in range(11):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 10:
                    raise
                time.sleep(0.02)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def reserve_log(path: Path) -> Path:
    """Atomically publish valid JSON without replacing another attempt's log.

    A caller's first requested name is retained. Repeated calls get a short
    ASCII sibling name; engine arguments and user-selected folders never change.
    """
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".run-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump({"status": "starting", "started_at_utc": utc_now()}, handle)
        candidate = path
        while True:
            try:
                # Same-volume hard-link creation is atomic and cannot overwrite.
                os.link(temporary, candidate)
                return candidate
            except FileExistsError:
                candidate = path.parent / ("run_" + uuid.uuid4().hex[:12] + ".json")
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class TailCapture:
    """Drain a pipe continuously while keeping only a bounded byte tail."""
    def __init__(self, capacity: int = TAIL_BYTES):
        self.capacity = capacity
        self.data = bytearray()
        self.total_bytes = 0
        self.error = None
        self.lock = threading.Lock()

    def read(self, pipe) -> None:
        try:
            while True:
                chunk = os.read(pipe.fileno(), 8192)
                if not chunk:
                    break
                with self.lock:
                    self.total_bytes += len(chunk)
                    self.data.extend(chunk)
                    if len(self.data) > self.capacity:
                        del self.data[:-self.capacity]
        except (OSError, ValueError) as exc:
            with self.lock:
                self.error = str(exc)

    def snapshot(self) -> dict:
        with self.lock:
            return {"tail": bytes(self.data).decode("utf-8", errors="replace"), "total_bytes": self.total_bytes,
                    "truncated": self.total_bytes > self.capacity, "capture_error": self.error}


def stop_owned_child(process: subprocess.Popen) -> dict:
    """Operate only on the Popen object created by this watchdog, never a tree."""
    result = {"scope": "owned_resolve_python_child_only", "attempted": False, "method": None, "errors": []}
    if process.poll() is not None:
        result["child_exit_observed"] = True
        return result
    result["attempted"], result["method"] = True, "terminate"
    try:
        process.terminate()
    except OSError as exc:
        result["errors"].append(str(exc))
    try:
        process.wait(timeout=TERMINATION_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        result["method"] = "terminate_then_kill_owned_child"
        try:
            process.kill()
        except OSError as exc:
            result["errors"].append(str(exc))
        try:
            process.wait(timeout=TERMINATION_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            result["errors"].append("Child exit not observed after termination attempts")
    result["child_exit_observed"] = process.poll() is not None
    return result


def run_process(command: list[str], log_path: Path, timeout_seconds: float, heartbeat_seconds: float = 1.0) -> dict:
    """Run one bounded child. Native task cancellation is never inferred."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0 or not math.isfinite(heartbeat_seconds) or heartbeat_seconds <= 0:
        raise ValueError("Timeout and heartbeat intervals must be finite and positive")
    log_path = Path(log_path)
    requested_log = log_path.resolve()
    log_owned = False
    started = time.monotonic()
    report = {
        "schema_version": 1, "command": command, "log_path": str(requested_log),
        "requested_log_path": str(requested_log),
        "started_at_utc": utc_now(), "updated_at_utc": utc_now(), "finished_at_utc": None,
        "timeout_seconds": timeout_seconds, "heartbeat_seconds": heartbeat_seconds,
        "status": "starting", "outcome": None, "pid": None, "exit_code": None, "wrapper_exit_code": None,
        "reconcile_required": False, "native_operation_status": "not_started_by_watchdog_yet",
        "checkpoint_policy": "Checkpoints are owned by resolve_edit.py. This watchdog does not create, complete, roll back, or restore editing checkpoints.",
        "safety_scope": "Only the child created by this process may be terminated; DaVinci Resolve is never killed or restarted.",
        "heartbeat_count": 0, "elapsed_seconds": 0.0, "stdout_tail": "", "stderr_tail": "",
        "stdout_total_bytes": 0, "stderr_total_bytes": 0, "stdout_truncated": False, "stderr_truncated": False,
        "tail_byte_limit_per_stream": TAIL_BYTES, "termination": None,
    }
    captures = {"stdout": TailCapture(), "stderr": TailCapture()}
    readers: list[threading.Thread] = []
    process = None

    def snapshot() -> None:
        report["updated_at_utc"] = utc_now()
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        for stream, capture in captures.items():
            data = capture.snapshot()
            report[stream + "_tail"] = data["tail"]
            report[stream + "_total_bytes"] = data["total_bytes"]
            report[stream + "_truncated"] = data["truncated"]
            report[stream + "_capture_error"] = data["capture_error"]

    try:
        log_path = reserve_log(log_path)
        log_owned = True
        report["log_path"] = str(log_path)
        atomic_log(log_path, report)
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   shell=False, bufsize=0, creationflags=creationflags)
        report.update({"pid": process.pid, "status": "running", "native_operation_status": "not_verified"})
        for name, capture in captures.items():
            reader = threading.Thread(target=capture.read, args=(getattr(process, name),), daemon=True)
            reader.start()
            readers.append(reader)
        deadline = started + timeout_seconds
        next_heartbeat = time.monotonic()
        while True:
            child_code = process.poll()
            if child_code is not None:
                report.update({"status": "completed" if child_code == 0 else "failed",
                               "outcome": "exit_0" if child_code == 0 else "exit_nonzero", "exit_code": child_code,
                               "wrapper_exit_code": 0 if child_code == 0 else 1,
                               "reconcile_required": child_code != 0,
                               "native_operation_status": "engine_exited_zero_not_independently_verified" if child_code == 0 else "unknown_after_engine_failure"})
                break
            now = time.monotonic()
            if now >= deadline:
                report.update({"status": "unknown", "outcome": "timeout", "wrapper_exit_code": 124,
                               "reconcile_required": True, "native_operation_status": "unknown_native_operation_may_continue",
                               "message": "ResolvePython exceeded the timeout. Stopping this child does not prove that Resolve cancelled its native operation. Reconcile project state and engine checkpoints before retrying."})
                report["termination"] = stop_owned_child(process)
                report["exit_code"] = process.poll()
                break
            if now >= next_heartbeat:
                report["heartbeat_count"] += 1
                snapshot()
                atomic_log(log_path, report)
                next_heartbeat = now + heartbeat_seconds
            time.sleep(max(0.001, min(POLL_SECONDS, deadline - now, next_heartbeat - now)))
    except KeyboardInterrupt:
        report.update({"status": "unknown", "outcome": "interrupted", "wrapper_exit_code": 130,
                       "reconcile_required": process is not None, "native_operation_status": "unknown_native_operation_may_continue" if process else "not_started",
                       "message": "Watchdog interrupted. Native Resolve state was not checked or rolled back."})
        if process is not None:
            report["termination"] = stop_owned_child(process)
            report["exit_code"] = process.poll()
    except OSError as exc:
        launched = process is not None
        report.update({"status": "unknown" if launched else "failed", "outcome": "watchdog_io_error" if launched else "launch_or_log_failed",
                       "wrapper_exit_code": 2, "reconcile_required": launched,
                       "native_operation_status": "unknown_native_operation_may_continue" if launched else "not_started", "error": str(exc)})
        if process is not None:
            report["termination"] = stop_owned_child(process)
            report["exit_code"] = process.poll()
    finally:
        # A descendant could inherit a pipe. Reader joins are bounded; the
        # watchdog never searches for or kills descendants or Resolve itself.
        for reader in readers:
            reader.join(timeout=0.25)
        snapshot()
        report["output_capture_complete"] = all(not r.is_alive() for r in readers)
        report["finished_at_utc"] = utc_now()
        try:
            if log_owned:
                atomic_log(log_path, report)
        except OSError as exc:
            report["final_log_write_error"] = str(exc)
            report["wrapper_exit_code"] = 2
        if report["output_capture_complete"] and process is not None:
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
    return report


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolve-python", required=True, type=Path)
    parser.add_argument("--timeout", required=True, type=float, help="Total watchdog timeout in seconds")
    parser.add_argument("--log", required=True, type=Path, help="Atomic JSON status log")
    parser.add_argument("--engine", choices=("resolve_edit.py", "portable_project.py", "batch_edit.py", "material_export.py"), default="resolve_edit.py",
                        help="Fixed same-directory engine allowlist; arbitrary script paths are not accepted")
    if "--" not in arguments:
        if "--help" in arguments or "-h" in arguments:
            parser.parse_args(arguments)
        parser.error("Use -- to separate watchdog options from engine arguments")
    separator = arguments.index("--")
    args = parser.parse_args(arguments[:separator])
    engine_arguments = arguments[separator + 1:]
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.log.suffix.lower() != ".json":
        parser.error("--log must name a .json file")
    if not engine_arguments:
        parser.error("At least one engine argument is required after --")
    engine_path = Path(__file__).resolve().with_name(args.engine)
    python_path = args.resolve_python.resolve()
    log_path = args.log.resolve()
    if not python_path.is_file() or not engine_path.is_file():
        missing = python_path if not python_path.is_file() else engine_path
        report = {"schema_version": 1, "status": "failed", "outcome": "preflight_failed", "error": f"Required file does not exist: {missing}",
                  "reconcile_required": False, "native_operation_status": "not_started", "wrapper_exit_code": 2, "updated_at_utc": utc_now()}
        try:
            log_path = reserve_log(log_path)
            report["log_path"] = str(log_path)
            atomic_log(log_path, report)
        except OSError as exc:
            report["final_log_write_error"] = str(exc)
    else:
        report = run_process([str(python_path), str(engine_path), *engine_arguments], log_path, args.timeout)
    print(json.dumps({key: report.get(key) for key in ("status", "outcome", "log_path", "exit_code", "wrapper_exit_code", "reconcile_required", "native_operation_status", "error", "final_log_write_error")}, ensure_ascii=False))
    return report["wrapper_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
