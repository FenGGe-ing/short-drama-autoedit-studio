"""Build a deterministic, path-free optional reference from a read-only index.

Usage: python benchmarks/build_library_reference.py --database SOURCE.sqlite
       --output engine/library_reference_v1.json.gz

The input location must be provided by the operator; it is never included in
the output. This script reads no audio and does not write to the source index.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile


_HASH = re.compile(r"[0-9a-f]{64}\Z")
# Fixed generic historical categories only. All other input is replaced with a
# generic category; in particular filenames, paths, moods and albums are never
# copied. These are text hints, not measured or confirmed emotions.
_CATEGORIES = {
    "bgm": frozenset({
        "人声·主题歌", "动感·快节奏", "古风·年代·古典", "影视·游戏原声",
        "悲伤·虐心", "欢快·搞笑", "氛围·叙事", "温情·浪漫", "热血·大场面",
        "短剧项目配乐", "紧张·悬疑", "综合音乐",
    }),
    "sfx": frozenset({
        "人体与群体", "喜剧与情绪提示", "实物与日常拟音", "悬念与戏剧强调",
        "打击与重音", "环境与铺底", "科技与幻想", "综合音效", "转场与动势",
    }),
}
_KINDS = {"bgm": "music", "sfx": "sfx"}
_FALLBACK = {"bgm": "其他音乐", "sfx": "其他音效"}
_MAX_JSON_BYTES = 24 * 1024 * 1024


def _hash(value: object) -> str:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError("source contains an invalid SHA-256")
    return value


def _duration(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("source contains an invalid duration")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("source contains an invalid duration")
    return value


def _wal_active(database: Path) -> bool:
    wal = Path(str(database) + "-wal")
    return wal.exists() and wal.stat().st_size > 0


def build(database: Path, output: Path) -> dict:
    database = Path(database).resolve(strict=True)
    output = Path(output).resolve()
    if output == database:
        raise ValueError("output must not overwrite the source database")
    if _wal_active(database):
        raise ValueError("source has an active WAL; use a stable read-only snapshot")
    before = database.stat()
    records = {}
    kind_counts = {"music": 0, "sfx": 0}
    fallback_count = 0
    aliases = 0
    skipped_unavailable_aliases = 0
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        for sha, kind, category, duration in db.execute(
            "SELECT sha256, kind, category, duration_sec FROM assets "
            "WHERE available=1 AND playable=1 AND kind IN ('bgm','sfx') ORDER BY sha256"
        ):
            sha = _hash(sha)
            if sha in records:
                raise ValueError("duplicate canonical SHA-256")
            if category not in _CATEGORIES[kind]:
                fallback_count += 1
                category = _FALLBACK[kind]
            records[sha] = {
                "canonical_sha256": sha,
                "kind": _KINDS[kind],
                "category": "历史分类提示：" + category,
                "duration_s": _duration(duration),
            }
            kind_counts[_KINDS[kind]] += 1
        canonical_count = len(records)
        for source, target in db.execute(
            "SELECT source_sha, keep_sha FROM equivalent_audio ORDER BY source_sha, keep_sha"
        ):
            source, target = _hash(source), _hash(target)
            target_value = records.get(target)
            if target_value is None:
                skipped_unavailable_aliases += 1
                continue
            # Only accept an original source SHA directly mapped to an active,
            # self-canonical target. Do not infer transitive equivalence.
            if target_value["canonical_sha256"] != target:
                raise ValueError("historical alias target is not canonical")
            if source in records:
                if records[source] != target_value:
                    raise ValueError("conflicting historical alias")
                continue
            records[source] = target_value.copy()
            aliases += 1
    after = database.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino) or _wal_active(database):
        raise ValueError("source changed during reference generation")
    raw = json.dumps({"schema_version": 1, "records": records}, ensure_ascii=False,
                     sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError("generated reference exceeds loader size limit")
    compressed = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=compressed, compresslevel=9, mtime=0) as stream:
        stream.write(raw)
    data = compressed.getvalue()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".reference-", suffix=".tmp",
                                         dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return {
        "schema_version": 1,
        "canonical_count": canonical_count,
        "canonical_by_kind": kind_counts,
        "historical_aliases": aliases,
        "skipped_unavailable_aliases": skipped_unavailable_aliases,
        "fallback_categories": fallback_count,
        "total_keys": len(records),
        "json_bytes": len(raw),
        "json_sha256": hashlib.sha256(raw).hexdigest(),
        "gzip_bytes": len(data),
        "gzip_sha256": hashlib.sha256(data).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.database, args.output), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
