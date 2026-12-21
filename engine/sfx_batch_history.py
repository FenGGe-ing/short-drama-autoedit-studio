"""Read-only identity lookup for effects successfully placed earlier in a batch.

The caller must pass an actually verified file hash, and must set
``canonical_verified=True`` only after checking the virtual-library identity
pair against that file. A recording_id is a first-second PCM marker, so its
match is reported separately from a verified content hash.
"""
from __future__ import annotations

import ntpath
import os
import posixpath
import re


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _hash(value):
    if not isinstance(value, str):
        return None
    value = value.lower()
    return value if _SHA256.fullmatch(value) else None


def _absolute_path(value):
    """Normalize a complete path lexically, without touching the filesystem."""
    try:
        value = os.fspath(value)
    except TypeError:
        return None
    if not isinstance(value, str) or not value or '\x00' in value:
        return None
    drive, _ = ntpath.splitdrive(value)
    if drive and ntpath.isabs(value):
        return 'win:' + ntpath.normcase(ntpath.normpath(value))
    if os.name != 'nt' and posixpath.isabs(value):
        return 'posix:' + posixpath.normpath(value)
    return None


def history_index(events):
    """Copy recognized identity evidence from successful events in input order.

    Non-list inputs and non-added events are ignored. Each position refers to
    its index in the original input list, including any skipped events. The
    source list and its nested dictionaries are never modified.
    """
    if not isinstance(events, list):
        return ()
    result = []
    for position, event in enumerate(events):
        if not isinstance(event, dict) or event.get('status') != 'added':
            continue
        provenance = event.get('library_provenance')
        if not isinstance(provenance, dict):
            provenance = {}
        hashes = frozenset(h for h in (_hash(provenance.get('sha256')),
                                       _hash(provenance.get('canonical_sha256'))) if h)
        paths = frozenset(p for p in (_absolute_path(event.get('library_source')),
                                      _absolute_path(provenance.get('path'))) if p)
        recording = _hash(event.get('recording_id'))
        if hashes or paths or recording:
            result.append((position, hashes, paths, recording))
    return tuple(result)


def close_history(index, events, attack, window):
    """Only an adjacent ending can compete with a new opening.

    Old callers without a duration supplied only the immediately preceding
    context. Preserve that short context, never penalize a distant new beat.
    """
    if not index or attack >= window:
        return ()
    def close(item):
        previous = events[item[0]]
        tail = previous.get('frames_to_next')
        return type(tail) is not int or 0 <= tail < window-attack
    return tuple(item for item in index if close(item))


def match_history(index, *, path, sha256=None, canonical_sha256=None,
                  canonical_verified=False, recording_id=None):
    """Count earlier matching events without reading any files.

    Actual and verified canonical SHA-256 values may cross-match. A matching
    first-second PCM marker is weaker evidence, not full-audio equivalence. A
    path fallback is used only for an earlier event that has no valid full,
    canonical or recording marker hash; equal filenames alone are never compared.
    """
    hashes = {_hash(sha256)}
    if canonical_verified is True:
        hashes.add(_hash(canonical_sha256))
    hashes.discard(None)
    current_path = _absolute_path(path)
    current_recording = _hash(recording_id)
    found = []
    evidence_order = {'content_hash': 0, 'recording_id_prefix': 1, 'path_fallback': 2}
    for position, previous_hashes, previous_paths, previous_recording in index:
        if hashes.intersection(previous_hashes):
            evidence = 'content_hash'
        elif current_recording and previous_recording == current_recording:
            evidence = 'recording_id_prefix'
        elif not previous_hashes and not previous_recording and current_path and current_path in previous_paths:
            evidence = 'path_fallback'
        else:
            continue
        found.append((position, evidence))
    return {'count': len(found), 'last_index': max((x[0] for x in found), default=None),
            'match': min((x[1] for x in found), key=evidence_order.get, default=None)}
