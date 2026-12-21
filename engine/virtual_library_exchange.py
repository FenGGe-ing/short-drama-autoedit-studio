"""Portable audio evidence. Only the host picker supplies a filesystem path.

Neither a file digest nor a classification in this document is proof about
the receiving computer. Match it to locally verified content before use.
"""
from __future__ import annotations

from collections.abc import Iterable
import json
import os
from pathlib import Path
import re
import stat
import tempfile


FORMAT = "xiaozhi.virtual-library"
VERSION = 1
MAX_BYTES = 64 * 1024 * 1024
MAX_RECORDS = 100_000
_SHA256 = re.compile("[0-9a-f]{64}")
_SKETCH = re.compile("[0-9a-f]{16}")
_KINDS = ("music", "sfx", "unknown")
_SOURCES = ("manual", "reference", "text", "acoustic", "imported", "role", "unknown")
# Freeze the wire format independently of future changes to library_audio.
_PCM = "sha256-pcm-f64le-rate-channels-v1"
_FINGERPRINT = "sampled-energy-zcr-projection-64-v1"
_FEATURE = "sampled-pcm-level-zcr-v1"
_LAYOUTS = ("", "mono", "stereo", "2.1", "3.0", "3.0(back)", "4.0", "quad", "quad(side)",
            "3.1", "5.0", "5.0(side)", "4.1", "5.1", "5.1(side)", "6.0", "6.0(front)",
            "hexagonal", "6.1", "6.1(back)", "6.1(front)", "7.0", "7.0(front)", "7.1",
            "7.1(wide)", "7.1(wide-side)", "octagonal", "hexadecagonal", "downmix", "22.2")
_ANALYSIS = {"duration_s", "sample_rate", "channels", "channel_layout", "kind_hint",
             "pcm_sha256", "pcm_sha256_algorithm", "fingerprint", "fingerprint_algorithm", "features"}
_FEATURES = {"algorithm", "sampled_frames", "sampled_rate_hz", "window_s", "window_count",
             "rms_dbfs", "sampled_peak_dbfs", "silence_ratio", "dynamic_range_db",
             "sampled_channel0_zero_crossing_rate"}


def _require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _fields(value: dict, allowed: set[str], exporting: bool) -> dict:
    _require(type(value) is dict, "素材库分析字段应为对象。")
    if not exporting:
        _require(value.keys() <= allowed, "导入记录含未知分析字段。")
    return {k: v for k, v in value.items() if k in allowed}


def _check_number(fields: dict, key: str, low: float, high: float, *, integer=False, nullable=False) -> None:
    if key not in fields or (nullable and fields[key] is None):
        return
    value = fields[key]
    # Bounded comparisons also exclude NaN and both infinities. bool is not a number here.
    _require(type(value) in ((int,) if integer else (int, float)) and low <= value <= high,
             f"素材库分析值 {key} 超出范围或类型错误。")


def _analysis(value: dict, exporting: bool) -> dict:
    data = _fields(value, _ANALYSIS, exporting)
    _check_number(data, "duration_s", 1e-9, 31 * 86400)
    _check_number(data, "sample_rate", 1, 768000, integer=True)
    _check_number(data, "channels", 1, 64, integer=True)
    _require(data.get("kind_hint", "unknown") in _KINDS, "音频分析的类型提示无效。")
    if "channel_layout" in data and data["channel_layout"] not in _LAYOUTS:
        _require(exporting, "无法识别声道布局。")
        del data["channel_layout"]
    for key, algorithm, pattern in (("pcm_sha256", _PCM, _SHA256), ("fingerprint", _FINGERPRINT, _SKETCH)):
        tag = key + "_algorithm"
        if key not in data and tag not in data:
            continue
        valid = (data.get(tag) == algorithm and type(data.get(key)) is str and pattern.fullmatch(data[key])
                 and (key != "pcm_sha256" or {"channels", "sample_rate"} <= data.keys()))
        if not valid:
            _require(exporting, "音频摘要或算法标识不完整。")
            data.pop(key, None)
            data.pop(tag, None)
    if "features" in data:
        f = _fields(data["features"], _FEATURES, exporting)
        if f.get("algorithm") != _FEATURE:
            _require(exporting, "音频特征算法版本不支持。")
            del data["features"]
            return data
        _check_number(f, "sampled_frames", 1, 2**53 - 1, integer=True)
        _check_number(f, "window_count", 1, 31 * 86400, integer=True)
        _check_number(f, "sampled_rate_hz", 1, 768000)
        _check_number(f, "window_s", 1, 1)
        _check_number(f, "rms_dbfs", -1000, 1000, nullable=True)
        _check_number(f, "sampled_peak_dbfs", -1000, 1000, nullable=True)
        _check_number(f, "dynamic_range_db", 0, 140, nullable=True)
        _check_number(f, "silence_ratio", 0, 1)
        _check_number(f, "sampled_channel0_zero_crossing_rate", 0, 1, nullable=True)
        data["features"] = f
    return data


def _record(value: dict, seen: set[str], *, exporting: bool) -> dict:
    _require(type(value) is dict and value.keys() == {"sha256", "kind", "source", "analysis"},
             "素材库条目字段不完整或含额外字段。")
    sha = value["sha256"]
    _require(type(sha) is str and _SHA256.fullmatch(sha), "素材库文件摘要无效。")
    _require(sha not in seen, "素材库文件含重复的文件摘要。")
    _require(value["kind"] in (*_KINDS, "ignore") and value["source"] in _SOURCES, "分类或来源无效。")
    seen.add(sha)
    return {**value, "analysis": _analysis(value["analysis"], exporting)}


def _unique_fields(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    _require(len(result) == len(pairs), "素材库 JSON 存在重复字段。")
    return result


def _parse(raw: bytes) -> list[dict]:
    # The only array is records. Bound parser allocations for hostile flat
    # arrays/objects too, before constructing their Python representations.
    _require(raw.count(b"[") == 1 and raw.count(b"{") <= 3 * MAX_RECORDS + 1
             and raw.count(b",") <= 25 * MAX_RECORDS + 2, "素材库 JSON 结构无效或记录过多。")
    try:
        doc = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_fields)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("无法读取素材库 JSON。") from exc
    _require(type(doc) is dict and doc.keys() == {"format", "version", "records"}
             and doc["format"] == FORMAT, "请选择工作台导出的虚拟素材库文件。")
    _require(type(doc["version"]) is int and doc["version"] == VERSION, "素材库导出版本不支持。")
    records = doc["records"]
    _require(type(records) is list and 0 < len(records) <= MAX_RECORDS, "素材库文件为空或记录过多。")
    seen = set()
    for index, row in enumerate(records):
        records[index] = _record(row, seen, exporting=False)
    return records


def _plain(info: os.stat_result) -> bool:
    return not (stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _target(path: Path) -> Path:
    _require(isinstance(path, (str, Path)), "请选择本地 JSON 文件。")
    path = Path(path)
    _require(path.is_absolute() and not path.as_posix().startswith("//")
             and path.suffix.lower() == ".json" and ".." not in path.parts
             and not any(":" in part or "\0" in part for part in path.parts[1:]),
             "请选择本机绝对路径下的 JSON 文件。")
    if os.name == "nt":
        import ctypes
        _require(re.fullmatch("[a-zA-Z]:", path.drive) and not path.is_reserved()
                 and not any(p.endswith((" ", ".")) for p in path.parts[1:])
                 and ctypes.windll.kernel32.GetDriveTypeW(path.anchor) in (2, 3, 5, 6),
                 "请选择本地磁盘上的普通 JSON 文件。")
    for folder in reversed(path.parents):
        info = folder.lstat()
        _require(_plain(info) and stat.S_ISDIR(info.st_mode), "导入导出目录不能包含链接或联接点。")
    return path


def _stamp(info: os.stat_result) -> tuple:
    _require(_plain(info) and stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
             "只允许普通文件，不能使用链接或设备。")
    # Windows Python 3.12 lstat and fstat can report different ctime semantics.
    created = info.st_birthtime_ns if hasattr(info, "st_birthtime_ns") else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, created


def import_data(path: Path) -> list[dict]:
    """Validate the whole document before giving any entries to the caller."""
    path = _target(path)
    info = path.lstat()
    initial = _stamp(info)
    _require(0 < info.st_size <= MAX_BYTES, "导入文件为空或超过体积限制。")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        _require(_stamp(os.fstat(stream.fileno())) == initial, "导入文件已变化，请重新选择。")
        raw = stream.read(info.st_size + 1)
        _require(len(raw) == info.st_size and _stamp(os.fstat(stream.fileno())) == initial,
                 "读取期间文件已变化，请重新选择。")
    return _parse(raw)


def _existing(path: Path) -> tuple | None:
    try:
        return _stamp(path.lstat())
    except FileNotFoundError:
        return None


def export_data(path: Path, records: Iterable[dict], *, overwrite: bool = False) -> int:
    """Publish a validated JSON snapshot atomically without clobbering other files."""
    path = _target(path)
    initial = _existing(path)
    if initial is not None:
        _require(overwrite is True, "覆盖已有素材库导出文件前需要确认。")
    seen = set()
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".vl-", suffix=".tmp", delete=False) as file:
            temp = Path(file.name)
            file.write(f'{{"format":"{FORMAT}","version":{VERSION},"records":[\n'.encode("ascii"))
            for row in records:
                _require(len(seen) < MAX_RECORDS, "素材库导出条目过多。")
                if seen:
                    file.write(b",\n")
                record = _record(row, seen, exporting=True)
                file.write(json.dumps(record, separators=(",", ":"), allow_nan=False).encode("ascii"))
                _require(file.tell() + 4 <= MAX_BYTES, "素材库导出超过体积限制。")
            _require(seen, "素材库中没有可导出的记录。")
            file.write(b"\n]}\n")
            file.flush()
            os.fsync(file.fileno())
        _require(_existing(_target(path)) == initial, "目标文件已变化，请重新选择。")
        if initial is not None:
            # Check the current contents after consuming the record iterator.
            # An unrelated file could have replaced the selected JSON meanwhile.
            import_data(path)
            _require(_existing(path) == initial, "目标文件已变化，请重新选择。")
            os.replace(temp, path)
            temp = None
        elif os.name == "nt":
            os.rename(temp, path)  # Windows refuses to replace a newly created destination.
            temp = None
        else:
            os.link(temp, path)
        return len(seen)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
