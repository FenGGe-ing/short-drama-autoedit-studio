"""Read the optional, packaged virtual-library reference catalogue.

The catalogue contains content hashes and historical *classification hints*,
not local paths, filenames, verified listening judgments, or local candidates.
The caller still has to verify each candidate against a local file.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import re
import warnings
import zlib


REFERENCE_PATH = Path(__file__).with_name("library_reference_v1.json.gz")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_FIELDS = {"canonical_sha256", "kind", "category", "duration_s"}
_MAX_UNCOMPRESSED_BYTES = 24 * 1024 * 1024
_MAX_RECORDS = 300_000


def _validated_records(payload: object) -> dict:
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "records"}:
        raise ValueError("invalid reference envelope")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("unsupported reference schema")
    records = payload["records"]
    if not isinstance(records, dict) or len(records) > _MAX_RECORDS:
        raise ValueError("invalid reference record count")
    for source_hash, value in records.items():
        if not isinstance(source_hash, str) or not _HASH.fullmatch(source_hash):
            raise ValueError("invalid source hash")
        if not isinstance(value, dict) or set(value) != _FIELDS:
            raise ValueError("invalid reference record fields")
        canonical = value["canonical_sha256"]
        if not isinstance(canonical, str) or not _HASH.fullmatch(canonical):
            raise ValueError("invalid canonical hash")
        if value["kind"] not in ("music", "sfx"):
            raise ValueError("invalid reference kind")
        category = value["category"]
        if (not isinstance(category, str) or len(category) > 80
                or any(ord(c) < 32 or c in "/\\" for c in category)):
            raise ValueError("invalid category hint")
        duration = value["duration_s"]
        if duration is not None and (type(duration) not in (int, float)
                                     or not math.isfinite(duration) or duration < 0):
            raise ValueError("invalid duration")
    for value in records.values():
        target = records.get(value["canonical_sha256"])
        if target is None or target != value:
            raise ValueError("reference alias has no matching canonical record")
    return records


def load_reference(path=None) -> dict:
    """Return {file_sha256: reference metadata}, or {} if unavailable.

    Hash keys include verified historical aliases. ``category`` is only an
    old catalogue classification hint. No path or audio is provided by this
    function and matching a hash does not itself create a local candidate.
    Missing, damaged, oversized, or incompatible optional data never prevents
    the caller from operating without the reference catalogue.
    """
    try:
        with gzip.open(REFERENCE_PATH if path is None else path, "rb") as stream:
            raw = stream.read(_MAX_UNCOMPRESSED_BYTES + 1)
        if len(raw) > _MAX_UNCOMPRESSED_BYTES:
            raise ValueError("reference data exceeds size limit")
        return _validated_records(json.loads(raw.decode("utf-8")))
    except FileNotFoundError:
        return {}
    except (OSError, EOFError, ValueError, TypeError, UnicodeError,
            RecursionError, OverflowError, zlib.error) as exc:
        warnings.warn(f"Optional library reference unavailable: {type(exc).__name__}",
                      RuntimeWarning, stacklevel=2)
        return {}
