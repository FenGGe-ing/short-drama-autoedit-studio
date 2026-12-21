"""Bounded SHA-256 reuse for unchanged sources within one local process.

This is an I/O optimization, not persistent content evidence. Entries are never
serialized, expire from their original read time, and are discarded after a
process change. Task runners should call ``clear()`` at each task boundary.
Native item/range/gain verification remains the caller's responsibility.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import math
import os
import stat
import threading
import time


class SourceChangedError(OSError):
    """The path or opened source changed while its bytes were being hashed."""


def _normalized_path(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def _identity(info):
    return (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino)


def _same_open_source(path_info, handle_info):
    # Windows/Python versions can expose creation time for stat(path).ctime
    # but change time for fstat(handle).ctime. Compare each ctime against its
    # own later sample, never the two APIs against one another. Both still
    # participate in the cache identity, including on Windows cache hits.
    fields = ('st_size', 'st_mtime_ns', 'st_dev', 'st_ino')
    return all(getattr(path_info, key) == getattr(handle_info, key) for key in fields)


class SourceHashCache:
    """Small process-local LRU with a fixed maximum age, never a disk cache.

    Metadata is used only to reuse a byte digest already read in this process.
    A new process, explicit clear, expiry, eviction, or metadata/identity change
    forces another complete byte read. Filesystems that hide changes to all
    these fields require the caller to clear before checking such sources.
    """

    def __init__(self, max_entries=128, max_age_seconds=300.0):
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError('max_entries must be a positive integer')
        if (type(max_age_seconds) not in (int, float)
                or not math.isfinite(max_age_seconds) or max_age_seconds <= 0):
            raise ValueError('max_age_seconds must be positive and finite')
        self.max_entries = max_entries
        self.max_age_seconds = float(max_age_seconds)
        self._entries = OrderedDict()
        self._pid = os.getpid()
        self._lock = threading.RLock()

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._pid = os.getpid()

    def sha256(self, path):
        canonical = _normalized_path(path)
        with self._lock:
            if os.getpid() != self._pid:
                self.clear()
            try:
                before = os.stat(canonical)
                if not stat.S_ISREG(before.st_mode):
                    raise OSError('Source hashing requires a regular file: ' + canonical)
                with open(canonical, 'rb') as handle:
                    opened = os.fstat(handle.fileno())
                    if not _same_open_source(before, opened):
                        raise SourceChangedError('Source changed before hashing: ' + canonical)
                    identity = (_identity(before), _identity(opened))
                    now = time.monotonic()
                    cached = self._entries.get(canonical)
                    if (cached is not None and cached[0] == identity
                            and 0 <= now - cached[2] < self.max_age_seconds):
                        if (_identity(os.fstat(handle.fileno())) != identity[1]
                                or _identity(os.stat(canonical)) != identity[0]):
                            raise SourceChangedError('Source changed during cache lookup: ' + canonical)
                        self._entries.move_to_end(canonical)
                        return cached[1]
                    # A rejected/expired entry must not survive a failed read.
                    self._entries.pop(canonical, None)
                    digest = hashlib.file_digest(handle, 'sha256').hexdigest()
                    if _identity(os.fstat(handle.fileno())) != identity[1]:
                        raise SourceChangedError('Opened source changed during hashing: ' + canonical)
                if _identity(os.stat(canonical)) != identity[0]:
                    raise SourceChangedError('Source path changed during hashing: ' + canonical)
                self._entries[canonical] = (identity, digest, time.monotonic())
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
                return digest
            except Exception:
                self._entries.pop(canonical, None)
                raise


_process_cache = SourceHashCache()


def sha256(path):
    return _process_cache.sha256(path)


def clear():
    """Begin/end a task or invalidate sources whose metadata cannot be trusted."""
    _process_cache.clear()
