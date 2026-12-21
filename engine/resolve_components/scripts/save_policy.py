"""Bound native saves without claiming unsaved timeline steps are complete.

The caller performs and verifies native edits, then supplies completed segment
rows. This module never edits a timeline, retries a failed save, or reconciles
unknown native state. ``write_checkpoint_callable`` is a zero-argument closure
which atomically writes the shared checkpoint state.
"""
from __future__ import annotations

import copy
import time


class SaveCadence:
    def __init__(self, manager, checkpoint_state, write_checkpoint_callable, interval=8):
        if type(interval) is not int or interval < 1:
            raise ValueError("Save interval must be a positive integer")
        if not isinstance(checkpoint_state, dict):
            raise TypeError("Checkpoint state must be a dictionary")
        if not callable(write_checkpoint_callable):
            raise TypeError("Checkpoint writer must be callable")
        completed = checkpoint_state.setdefault("completed", [])
        if not isinstance(completed, list):
            raise TypeError("Checkpoint completed must be a list")
        self.manager = manager
        self.state = checkpoint_state
        self.write_checkpoint = write_checkpoint_callable
        self.interval = interval
        self.metrics = checkpoint_state.setdefault("save_cadence", {})
        if not isinstance(self.metrics, dict):
            raise TypeError("Checkpoint save_cadence must be a dictionary")
        for name, default in (
            ("save_calls", 0), ("save_successes", 0), ("persisted_segments", 0),
            ("save_elapsed_seconds", 0.0), ("checkpoint_elapsed_seconds", 0.0),
            ("pending_buffer", []), ("events", []),
        ):
            self.metrics.setdefault(name, default)
        self.metrics["interval"] = interval
        self.pending_buffer = self.metrics["pending_buffer"]
        if not isinstance(self.pending_buffer, list):
            raise TypeError("Checkpoint pending_buffer must be a list")
        # A previous process's uncommitted rows require native readback. Merely
        # constructing a new cadence is not permission to save or replay them.
        if self.pending_buffer:
            self.state["native_reconciliation_required"] = True
        self._failed = bool(self.state.get("native_reconciliation_required"))

    def _require_ready(self):
        if self._failed or self.state.get("native_reconciliation_required"):
            raise RuntimeError("Native state requires reconciliation before further segment saves")

    def _write(self):
        started = time.perf_counter()
        try:
            self.write_checkpoint()
        finally:
            self.metrics["checkpoint_elapsed_seconds"] += time.perf_counter() - started

    def _failure(self, error, phase, native_saved, persist):
        self._failed = True
        self.state["native_reconciliation_required"] = True
        self.metrics["last_error"] = {
            "phase": phase, "message": str(error), "native_save_succeeded": native_saved,
        }
        if persist:
            try:
                self._write()
            except Exception as checkpoint_error:
                # Preserve the original native failure. The caller still owns
                # the in-memory pending rows if the checkpoint itself failed.
                self.metrics["last_error"]["checkpoint_error"] = str(checkpoint_error)

    def after_segment(self, row, force=False):
        """Buffer a verified native segment; return True only after a saved commit."""
        self._require_ready()
        if not isinstance(row, dict):
            raise TypeError("Completed segment row must be a dictionary")
        self.pending_buffer.append(copy.deepcopy(row))
        if force or len(self.pending_buffer) >= self.interval:
            return self.flush("forced_segment" if force else "interval")
        return False

    def flush(self, reason):
        """Save buffered rows once; a failed attempt requires external reconciliation."""
        self._require_ready()
        if not self.pending_buffer:
            return False
        event = {"reason": str(reason), "segments": len(self.pending_buffer),
                 "status": "saving", "native_save_succeeded": False}
        self.metrics["events"].append(event)
        self.metrics["save_calls"] += 1
        started = time.perf_counter()
        try:
            if not self.manager.SaveProject():
                raise RuntimeError("SaveProject did not confirm persistence of buffered segments")
        except Exception as error:
            event.update(status="save_failed", elapsed_seconds=time.perf_counter() - started)
            self.metrics["save_elapsed_seconds"] += event["elapsed_seconds"]
            self._failure(error, "native_save", False, persist=True)
            raise
        event.update(native_save_succeeded=True, elapsed_seconds=time.perf_counter() - started)
        self.metrics["save_elapsed_seconds"] += event["elapsed_seconds"]
        self.metrics["save_successes"] += 1

        rows = list(self.pending_buffer)
        completed = self.state["completed"]
        previous_count = len(completed)
        previous_persisted = self.metrics["persisted_segments"]
        completed.extend(rows)
        self.metrics["persisted_segments"] += len(rows)
        self.pending_buffer.clear()
        event["status"] = "persisted"
        try:
            self._write()
        except Exception as error:
            # The native save succeeded, but durable checkpoint status is
            # unknown. Do not expose new completed rows or retry the save.
            del completed[previous_count:]
            self.metrics["persisted_segments"] = previous_persisted
            self.pending_buffer.extend(rows)
            event["status"] = "checkpoint_failed"
            self._failure(error, "checkpoint_write", True, persist=False)
            raise
        return True
