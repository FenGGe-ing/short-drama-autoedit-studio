"""Patch a DaVinci Resolve DRT archive for end-frame freeze duration,
Edit-page ZoomX/ZoomY keyframes, continuous BGM extension, and subtitle clamping.
"""

import argparse
import json
import math
import ntpath
import re
import struct
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.parsers.expat import ExpatError, ParserCreate


_OPEN_TAG = re.compile(rb"""<(?:[^"'<>]|"[^"]*"|'[^']*')+>""")
_ITEM_TEXT_FIELDS = {
    "Name", "Start", "Duration", "In", "MediaFilePath", "EffectFiltersBA", "MediaTimemapBA",
}
_FREEZE_KEYS_TAG = "KeyframesBA".encode("utf-16-be")
_FREEZE_KEYS = re.compile(rb"\x80\x0a\x09\x11(.{8})\x0a\x12\x09(.{8})\x11(.{8})", re.S)


@dataclass(slots=True)
class _XmlNode:
    tag: str
    start: int
    opening_end: int
    end: int = 0
    children: list = field(default_factory=list)
    text: list[str] = field(default_factory=list)

    def child(self, tag):
        matches = [node for node in self.children if node.tag == tag]
        require(len(matches) <= 1, f"Unexpected duplicate {tag} in {self.tag}.")
        return matches[0] if matches else None

    def value(self, tag):
        node = self.child(tag)
        return "".join(node.text) if node else ""


def _sequence_root(xml):
    # Resolve writes names such as ListMgt::LmVersionTable. Expat with namespaces
    # disabled reads these and gives byte offsets against the original archive.
    parser = ParserCreate()
    stack = []
    root = None

    def start(tag, _attrs):
        nonlocal root
        offset = parser.CurrentByteIndex
        opening = _OPEN_TAG.match(xml, offset)
        require(opening is not None, f"Cannot read the opening {tag} tag in the DRT.")
        node = _XmlNode(tag, offset, opening.end())
        if stack:
            stack[-1].children.append(node)
        else:
            root = node
        stack.append(node)

    def end(_tag):
        node = stack.pop()
        offset = parser.CurrentByteIndex
        node.end = (
            xml.index(b">", offset) + 1
            if xml[node.opening_end - 2:node.opening_end] != b"/>"
            else node.opening_end
        )

    def characters(data):
        if stack and stack[-1].tag in _ITEM_TEXT_FIELDS:
            stack[-1].text.append(data)

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = characters
    parser.Parse(xml, True)
    return root


def _sequence_name(archive):
    names = [
        name for name in archive.namelist()
        if name.startswith("SeqContainer/") and name.endswith(".xml")
    ]
    if len(names) == 1:
        return names[0]
    require(bool(names) and "project.xml" in archive.namelist(), "DRT 缺少可用的时间线记录。")
    # A retimed compound clip may include its own sequence in the same DRT.
    handle = re.search(rb"<TimelineHandleVec>\s*<Element>([0-9a-f-]{36})</Element>\s*</TimelineHandleVec>",
                       archive.read("project.xml"), re.I)
    require(handle is not None, "无法确认 DRT 中的主时间线标识。")
    sequence_ids = set()
    for folder in (name for name in archive.namelist() if name.startswith("MediaPool/") and name.endswith("/MpFolder.xml")):
        timeline = re.search(rb'<Sm2Timeline\b[^>]*\bDbId="' + handle[1] + rb'"[^>]*>(.*?)</Sm2Timeline>',
                             archive.read(folder), re.S | re.I)
        if timeline:
            sequence_ids.update(re.findall(rb'<Sm2Sequence\s+DbId="([0-9a-f-]{36})"', timeline[1], re.I))
    require(len(sequence_ids) == 1, "无法确认 DRT 主时间线与片段副本的对应关系。")
    tag = b"<Sequence>" + next(iter(sequence_ids)) + b"</Sequence>"
    matches = [name for name in names if tag in archive.read(name)]
    require(len(matches) == 1, "无法定位 DRT 主时间线。")
    return matches[0]


def _track_items(root, kind, tags):
    vector = root.child(f"{kind}TrackVec")
    if vector is None:
        return

    for index, wrapper in enumerate((x for x in vector.children if x.tag == "Element"), 1):
        track = wrapper.child("Sm2TiTrack")
        if track is None:
            # Retain support for the flat track vectors in older CLI fixtures.
            for clip in wrapper.children:
                if clip.tag in tags:
                    yield None, wrapper, clip
            continue
        items = track.child("Items")
        if items is None:
            continue
        for item in items.children:
            if item.tag == "Element":
                for clip in item.children:
                    if clip.tag in tags:
                        yield index, item, clip


def _field_edit(node, tag, value):
    old = node.child(tag)
    replacement = f"<{tag}>{value}</{tag}>".encode("ascii")
    if old is None:
        require(tag == "EffectFiltersBA", f"{node.tag} is missing {tag}.")
        offset = node.end - len(node.tag) - 3
        return offset, offset, replacement
    return old.start, old.end, replacement


def _path_key(path):
    if "\\" in path or re.match(r"^[a-zA-Z]:/", path):
        return ntpath.normcase(ntpath.normpath(path))
    return path


def _matches_path(node, file_path):
    return _path_key(node.value("MediaFilePath")) == _path_key(file_path)


def _frame_value(value):
    frames, separator, fraction = value.partition("|")
    base = float(frames or 0)
    if separator:
        base += struct.unpack("<d", bytes.fromhex(fraction))[0]
    require(math.isfinite(base), "DRT 片段的帧位置或时长无效。")
    # Resolve 21.1 exports whole audio frames as e.g. 217|00ffffffffffef3f
    # (217.99999999999997). Normalize only roundoff, far below one audio
    # sample. The same representation is used for matching, edits and readback.
    nearest = round(base)
    return nearest if abs(base - nearest) <= 1e-8 else base


def _clip_matches(root, kind, start, *, track=None, duration=None, name=None, file_path=None):
    rows = [
        (idx, clip)
        for idx, _, clip in _track_items(root, kind, {f"Sm2Ti{kind}Clip"})
        if (track is None or idx == track)
        and clip.value("Start")
        and _frame_value(clip.value("Start")) == start
        and (duration is None or _frame_value(clip.value("Duration")) == duration)
    ]
    if file_path:
        exact = [(idx, clip) for idx, clip in rows if _matches_path(clip, file_path)]
        if exact or not name:
            return exact
        # Resolve can retain the pre-relink path in a sequence clip. Fall back
        # to the exact archived clip name inside the same track/range.
    if name:
        return [(idx, clip) for idx, clip in rows if clip.value("Name") == name]
    return rows


def read_video_time_map(path, track, start, *, name, file_path):
    """Read native clip timing data, including speed points omitted by GetSpeed()."""
    with zipfile.ZipFile(path) as archive:
        root = _sequence_root(archive.read(_sequence_name(archive)))
    matches = _clip_matches(root, "Video", start, track=track, name=name, file_path=file_path)
    require(len(matches) == 1, f"无法在时间线导出中定位片尾片段「{name}」。")
    return matches[0][1].value("MediaTimemapBA").strip()


def is_regular_time_map(value):
    try:
        raw = bytes.fromhex(value)
    except ValueError:
        return False
    # Resolve 21.1 uses compact version-2 records for the unkeyed source range.
    return not raw or (raw[0] == 2 and len(raw) in (9, 41))


def is_hold_time_map(value):
    try:
        _freeze_time_map(value)
    except (ValueError, struct.error):
        return False
    return True


def _freeze_time_map(value, target=None):
    raw = bytes.fromhex(value)
    key_at = raw.find(_FREEZE_KEYS_TAG)
    require(key_at >= 0, "The source clip is missing a Resolve freeze time map.")
    size_at = key_at + len(_FREEZE_KEYS_TAG) + 5
    require(size_at + 4 <= len(raw), "The freeze time map has a truncated keyframe header.")
    size = struct.unpack_from(">I", raw, size_at)[0]
    start = size_at + 4
    keys = _FREEZE_KEYS.fullmatch(raw[start:start + size])
    require(keys is not None and len(raw) >= start + size, "Unexpected Resolve freeze time map.")
    y0, x1, y1 = (struct.unpack("<d", value)[0] for value in keys.groups())
    require(math.isfinite(y0) and y0 == y1 and math.isfinite(x1) and x1 > 0,
            "The source time map must hold a single source time.")
    if target is None:
        return y0

    require(math.isfinite(target) and target >= 0, "The planned freeze source time is invalid.")
    updated = bytearray(raw)
    for index in (1, 3):
        begin, end = keys.span(index)
        updated[start + begin:start + end] = struct.pack("<d", target)
    return updated.hex()


def _subtitle_items(root):
    for _, wrapper, generator in _track_items(root, "Subtitle", {"Sm2TiGenerator", "Sm2TiSubtitleGenerator"}):
        yield wrapper, generator, int(generator.value("Start")), int(generator.value("Duration"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def zstd_compress(raw_pb):
    """Compress protobuf payload to Zstd frame (stdlib/zstandard or RFC 8878 Raw Block)."""
    try:
        from compression import zstd
        return zstd.compress(raw_pb)
    except ImportError:
        pass
    try:
        import zstandard
        return zstandard.ZstdCompressor().compress(raw_pb)
    except ImportError:
        pass

    n = len(raw_pb)
    require(n < 65792, f"Raw payload too large for single RFC 8878 raw block: {n}")
    magic = b"\x28\xb5\x2f\xfd"
    if n < 256:
        fhd = b"\x20"
        fcs = bytes([n])
    else:
        fhd = b"\x60"
        fcs = struct.pack("<H", n - 256)
    block_hdr = struct.pack("<I", (n << 3) | 1)[:3]
    return magic + fhd + fcs + block_hdr + raw_pb


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _field_bytes(fn, data):
    return _varint((fn << 3) | 2) + _varint(len(data)) + data


def build_zoom_effect_hex(kf0, kf1, zoom_start=1.0, zoom_end=1.1, *, zoom_start_y=None, zoom_end_y=None):
    """Build Resolve 21.1 EffectFiltersBA hex for Edit-page ZoomX/ZoomY keyframes."""
    zoom_start_y = zoom_start if zoom_start_y is None else zoom_start_y
    zoom_end_y = zoom_end if zoom_end_y is None else zoom_end_y

    def make_kf_bytes(v0, v1):
        payload = struct.pack(">i", -32) + struct.pack("<IHhd", kf0, 0, 0x000C, float(v0))
        if kf1 != kf0:
            payload += struct.pack("<IHhd", kf1, 0, 0x000C, float(v1))
        return payload

    zx_msg = _varint((1 << 3) | 0) + _varint(42) + _field_bytes(10, make_kf_bytes(zoom_start, zoom_end))
    zy_msg = _varint((1 << 3) | 0) + _varint(43) + _field_bytes(10, make_kf_bytes(zoom_start_y, zoom_end_y))

    inner = bytearray()
    inner += _varint((1 << 3) | 0) + _varint(4)
    inner += _varint((7 << 3) | 0) + _varint(0)
    inner += _field_bytes(9, zx_msg)
    inner += _field_bytes(9, zy_msg)
    for _ in range(10):
        inner += _field_bytes(9, b"")

    raw_pb = _field_bytes(1, bytes(inner))
    comp = zstd_compress(raw_pb)
    wrapped = struct.pack(">II", 2, len(comp) + 1) + b"\x81" + comp
    return wrapped.hex()


def _subtitle_edits(root, clamp_frame):
    counts = {"dropped": 0, "clamped": 0}
    edits = []
    for wrapper, generator, start, duration in _subtitle_items(root):
        if start >= clamp_frame:
            dropped = wrapper if len(wrapper.children) == 1 else generator
            edits.append((dropped.start, dropped.end, b""))
            counts["dropped"] += 1
        elif start + duration > clamp_frame:
            edits.append(_field_edit(generator, "Duration", clamp_frame - start))
            counts["clamped"] += 1
    return edits, counts


def _bgm_spec(spec, delta):
    if isinstance(spec, str):
        parts = spec.split(":")
        require(len(parts) == 2, f"Invalid --bgm-extend '{spec}', expected <abs_start>:<old_dur>.")
        start, duration = map(int, parts)
        return start, duration, duration + delta, None, None, None

    start, duration, new_duration, track = (
        int(spec[key]) for key in ("start", "duration", "new_duration", "track")
    )
    name = spec.get("name")
    file_path = spec.get("file_path")
    require(track > 0 and (name or file_path), "A BGM edit must identify an audio track and its clip.")
    return start, duration, new_duration, track, name, file_path


def _music_clip(root, spec, start, duration, track, name, file_path):
    matches = _clip_matches(
        root, "Audio", start, track=track, duration=duration, name=name, file_path=file_path,
    )
    if len(matches) == 1:
        return matches[0]
    if isinstance(spec, str):
        raise ValueError(f"Expected one BGM clip at frame {start} with duration {duration}, found {len(matches)}.")
    nearby = []
    for index, _, clip in _track_items(root, "Audio", {"Sm2TiAudioClip"}):
        if index != track or not clip.value("Start"):
            continue
        at = _frame_value(clip.value("Start"))
        if abs(at - start) <= 1:
            length = _frame_value(clip.value("Duration"))
            nearby.append(f"「{clip.value('Name')}」起点 {at}，时长 {length} 帧")
            if len(nearby) >= 3:
                break
    detail = "、".join(nearby) or "附近没有片段"
    raise ValueError(f"无法唯一确认 A{track} 的片尾配乐「{name or file_path}」。"
                     f"计划起点 {start}，时长 {duration} 帧，匹配 {len(matches)} 条。回读到{detail}。")


def _apply_edits(xml, edits):
    fragments = []
    last = 0
    for start, end, data in sorted(edits):
        require(start >= last, "The DRT patch contains overlapping edits.")
        fragments.extend((xml[last:start], data))
        last = end
    fragments.append(xml[last:])
    return b"".join(fragments)


def patch_endframe_drt(
    source_path,
    output_path,
    freeze_start,
    freeze_duration=33,
    zoom_start=1.0,
    zoom_end=1.1,
    kf_start=None,
    bgm_extends=None,
    bgm_extend_delta=None,
    clamp_subtitles_at=None,
    *,
    freeze_track=None,
    freeze_name=None,
    freeze_file_path=None,
    freeze_source_time=None,
    freeze_is_still=False,
    zoom_start_y=None,
    zoom_end_y=None,
):
    source_path, output_path = Path(source_path), Path(output_path)
    require(source_path.is_file(), f"Source DRT not found: {source_path}")
    require(output_path.suffix.lower() == ".drt", "Output path must have a .drt extension.")
    require(not output_path.exists(), f"Output path already exists: {output_path}")
    require(freeze_duration > 0, "freeze_duration must be positive.")
    zoom_start_y = zoom_start if zoom_start_y is None else zoom_start_y
    zoom_end_y = zoom_end if zoom_end_y is None else zoom_end_y
    require(all(math.isfinite(z) and z > 0 for z in (zoom_start, zoom_end, zoom_start_y, zoom_end_y)),
            "Zoom values must be positive and finite.")

    delta = freeze_duration if bgm_extend_delta is None else bgm_extend_delta

    with zipfile.ZipFile(source_path, "r") as zin:
        seq_name = _sequence_name(zin)
        xml = zin.read(seq_name)
        root = _sequence_root(xml)

        freeze_matches = _clip_matches(
            root, "Video", freeze_start, track=freeze_track, name=freeze_name, file_path=freeze_file_path,
        )
        require(
            len(freeze_matches) == 1,
            f"Expected one freeze clip at frame {freeze_start}, found {len(freeze_matches)}.",
        )
        resolved_track, freeze = freeze_matches[0]
        if not freeze_is_still and (freeze_track is not None or freeze_source_time is not None):
            require(_frame_value(freeze.value("Duration")) == 1,
                    "The source DRT must contain an exact one-frame freeze seed.")
        if kf_start is None:
            require(freeze.child("In") is not None, "The freeze clip has no In element.")
            kf0 = int(round(_frame_value(freeze.value("In"))))
        else:
            kf0 = int(kf_start)
        kf1 = kf0 + freeze_duration - 1
        require(0 <= kf0 <= kf1 <= 0xFFFFFFFF, "Freeze keyframe positions are outside Resolve's range.")

        ef_hex = build_zoom_effect_hex(
            kf0, kf1, zoom_start, zoom_end, zoom_start_y=zoom_start_y, zoom_end_y=zoom_end_y,
        )
        edits = [
            _field_edit(freeze, "Duration", freeze_duration),
            _field_edit(freeze, "EffectFiltersBA", ef_hex),
        ]
        if freeze_source_time is not None:
            edits.append(_field_edit(
                freeze, "MediaTimemapBA", _freeze_time_map(freeze.value("MediaTimemapBA"), freeze_source_time),
            ))

        bgm_results = []
        seen = set()
        for spec in bgm_extends or []:
            start, old, new, track, name, file_path = _bgm_spec(spec, delta)
            require(old > 0 and new >= old, "Expected a positive BGM duration and a nonnegative extension.")
            matched_track, clip = _music_clip(root, spec, start, old, track, name, file_path)
            require(clip.start not in seen, "The same BGM clip was supplied more than once.")
            seen.add(clip.start)
            if new != old:
                if matched_track is not None:
                    for idx, _, other in _track_items(root, "Audio", {"Sm2TiAudioClip"}):
                        if idx != matched_track or other.start == clip.start:
                            continue
                        other_start = _frame_value(other.value("Start"))
                        other_end = other_start + _frame_value(other.value("Duration"))
                        require(other_start >= start + new or other_end <= start + old,
                                f"BGM extension would overlap another item on A{matched_track}.")
                edits.append(_field_edit(clip, "Duration", new))
            bgm_results.append({
                "track": matched_track, "start": start, "old_dur": old, "new_dur": new, "matched": 1,
            })

        sub_clamp_info = None
        if clamp_subtitles_at is not None:
            changes, sub_clamp_info = _subtitle_edits(root, clamp_subtitles_at)
            edits.extend(changes)
        new_xml = _apply_edits(xml, edits)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        dest = output_path.open("xb")
        try:
            with dest, zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for entry in zin.infolist():
                    data = new_xml if entry.filename == seq_name else zin.read(entry)
                    zout.writestr(entry, data)
        except (OSError, ValueError, zipfile.BadZipFile):
            output_path.unlink(missing_ok=True)
            raise

    return {
        "ok": True,
        "output": str(output_path),
        "freeze_start": freeze_start,
        "freeze_track": resolved_track,
        "freeze_duration": freeze_duration,
        "kf0": kf0,
        "kf1": kf1,
        "zoom": [zoom_start, zoom_end],
        "zoom_y": [zoom_start_y, zoom_end_y],
        "ef_hex_len": len(ef_hex),
        "bgm_extended": bgm_results,
        "subtitles_clamped": sub_clamp_info,
    }


def _read_varint(buf, off):
    val = 0
    shift = 0
    while off < len(buf):
        b = buf[off]
        off += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, off
        shift += 7
    raise ValueError("Truncated varint.")


def _zstd_decompress(comp):
    try:
        from compression import zstd
        return zstd.decompress(comp)
    except ImportError:
        pass
    try:
        import zstandard
        return zstandard.ZstdDecompressor().decompress(comp)
    except ImportError:
        pass

    # Pure-Python RFC 8878 single raw-block fallback
    if len(comp) >= 7 and comp[:4] == b"\x28\xb5\x2f\xfd":
        fhd = comp[4]
        single_seg = bool(fhd & 0x20)
        fcs_flag = (fhd >> 6) & 0x3
        dict_flag = fhd & 0x3
        off = 5
        if not single_seg:
            off += 1
        if dict_flag == 1:
            off += 1
        elif dict_flag == 2:
            off += 2
        elif dict_flag == 3:
            off += 4
        if fcs_flag == 0 and single_seg:
            off += 1
        elif fcs_flag == 1:
            off += 2
        elif fcs_flag == 2:
            off += 4
        elif fcs_flag == 3:
            off += 8
        if off + 3 <= len(comp):
            bh = comp[off] | (comp[off + 1] << 8) | (comp[off + 2] << 16)
            last_blk = bh & 1
            blk_type = (bh >> 1) & 3
            blk_sz = bh >> 3
            if blk_type == 0 and last_blk == 1 and off + 3 + blk_sz <= len(comp):
                return comp[off + 3 : off + 3 + blk_sz]

    # Optional ctypes libzstd fallback if present in PATH or runtime
    import ctypes
    import shutil
    for lib_name in ("libzstd.dll", "zstd.dll", "libzstd.so", "libzstd.dylib"):
        found = shutil.which(lib_name) or lib_name
        try:
            lib = ctypes.CDLL(found)
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
            out = ctypes.create_string_buffer(65536)
            n = lib.ZSTD_decompress(out, len(out), comp, len(comp))
            if n > 0 and n <= len(out):
                return out.raw[:n]
        except OSError:
            continue

    raise RuntimeError("Could not decompress Zstd EffectFiltersBA (no zstd decoder available).")


def _parse_zoom_keyframes(ef_hex):
    raw = bytes.fromhex(ef_hex)
    require(len(raw) >= 9, "EffectFiltersBA is truncated.")
    version, size = struct.unpack_from(">II", raw)
    require(version == 2 and size == len(raw) - 8, "Invalid EffectFiltersBA header.")
    mode = raw[8]
    require(mode in (0x80, 0x81), "Unsupported EffectFiltersBA encoding.")
    pb = _zstd_decompress(raw[9:]) if mode == 0x81 else raw[9:]

    def _iter_fields(buf):
        off = 0
        while off < len(buf):
            tag, off = _read_varint(buf, off)
            fn = tag >> 3
            wt = tag & 7
            if wt == 0:
                val, off = _read_varint(buf, off)
                yield fn, wt, val
            elif wt == 2:
                ln, off = _read_varint(buf, off)
                require(off + ln <= len(buf), "Truncated EffectFiltersBA protobuf field.")
                yield fn, wt, buf[off : off + ln]
                off += ln
            elif wt == 5:
                yield fn, wt, buf[off : off + 4]
                off += 4
            elif wt == 1:
                yield fn, wt, buf[off : off + 8]
                off += 8
            else:
                break

    zoom_kfs = {}
    for fn, wt, val in _iter_fields(pb):
        if fn == 1 and wt == 2:
            for ifn, iwt, ival in _iter_fields(val):
                if ifn == 9 and iwt == 2 and ival:
                    param_id = None
                    kf_blob = None
                    for pfn, pwt, pval in _iter_fields(ival):
                        if pfn == 1 and pwt == 0:
                            param_id = pval
                        elif pfn == 10 and pwt == 2:
                            kf_blob = pval
                    if param_id in (42, 43) and kf_blob and len(kf_blob) >= 20:
                        require((len(kf_blob) - 4) % 16 == 0, "Malformed Zoom keyframe values.")
                        axis = "ZoomX" if param_id == 42 else "ZoomY"
                        require(axis not in zoom_kfs, f"Duplicate {axis} curves in EffectFiltersBA.")
                        kfs = []
                        pos = 4  # skip >i header (-32)
                        while pos + 16 <= len(kf_blob):
                            frame, _pad, _flags, fval = struct.unpack_from("<IHhd", kf_blob, pos)
                            require(math.isfinite(fval), f"Invalid {axis} keyframe value.")
                            kfs.append({"frame": frame, "value": fval})
                            pos += 16
                        zoom_kfs[axis] = kfs
    return zoom_kfs


def verify_endframe_drt(
    drt_path,
    freeze_start=None,
    *,
    freeze_track=None,
    freeze_name=None,
    freeze_file_path=None,
    expected_duration=None,
    expected_zoom=None,
    expected_kf_start=None,
    expected_source_time=None,
    bgm_targets=None,
    require_subtitle_cutoff=False,
):
    drt_path = Path(drt_path)
    require(drt_path.is_file(), f"DRT not found: {drt_path}")
    with zipfile.ZipFile(drt_path, "r") as zin:
        root = _sequence_root(zin.read(_sequence_name(zin)))

    if freeze_start is not None:
        matches = _clip_matches(
            root, "Video", freeze_start, track=freeze_track, name=freeze_name, file_path=freeze_file_path,
        )
        require(len(matches) == 1, f"Expected one freeze clip at frame {freeze_start}, found {len(matches)}.")
        track, freeze = matches[0]
        kfs = _parse_zoom_keyframes(freeze.value("EffectFiltersBA"))
    else:
        matches = []
        for idx, _, item in _track_items(root, "Video", {"Sm2TiVideoClip"}):
            if freeze_track is not None and idx != freeze_track:
                continue
            if not item.value("EffectFiltersBA") or (freeze_file_path and not _matches_path(item, freeze_file_path)):
                continue
            try:
                item_keys = _parse_zoom_keyframes(item.value("EffectFiltersBA"))
            except (ValueError, RuntimeError, struct.error):
                continue
            if {"ZoomX", "ZoomY"} <= item_keys.keys():
                matches.append((idx, item, item_keys))
        require(len(matches) == 1, f"Found {len(matches)} Zoom keyframe candidates. Specify --freeze-start.")
        track, freeze, kfs = matches[0]

    st = int(freeze.value("Start"))
    du = int(freeze.value("Duration"))
    require(du > 0 and (expected_duration is None or du == expected_duration),
            f"Unexpected freeze duration {du} at frame {st}.")
    kf0 = round(_frame_value(freeze.value("In"))) if expected_kf_start is None else expected_kf_start
    expected_frames = [kf0, kf0 + du - 1] if du > 1 else [kf0]
    for axis in ("ZoomX", "ZoomY"):
        keys = kfs.get(axis, [])
        require([key["frame"] for key in keys] == expected_frames,
                f"{axis} keyframes do not cover the first and last visible freeze frames.")
        if expected_zoom is not None:
            wanted = expected_zoom[axis][:len(expected_frames)]
            require(len(wanted) == len(keys) and all(
                math.isclose(key["value"], value, rel_tol=0, abs_tol=1e-6)
                for key, value in zip(keys, wanted)
            ), f"{axis} keyframe values do not match the end-frame plan.")

    source_time = None
    if expected_source_time is not None:
        source_time = _freeze_time_map(freeze.value("MediaTimemapBA"))
        require(math.isclose(source_time, expected_source_time, rel_tol=0, abs_tol=1e-6),
                "The freeze time map does not hold the selected source frame.")

    verified_music = []
    for spec in bgm_targets or []:
        start, _, duration, track_index, name, file_path = _bgm_spec(spec, 0)
        _music_clip(root, spec, start, duration, track_index, name, file_path)
        verified_music.append({"track": track_index, "start": start, "end": start + duration})

    sub_max_end = max((start + duration for _, _, start, duration in _subtitle_items(root)), default=None)
    subtitles_cut = sub_max_end is None or sub_max_end <= st
    if require_subtitle_cutoff:
        require(subtitles_cut, "Subtitles extend beyond the first freeze frame.")

    return {
        "file": str(drt_path),
        "freeze_start": st,
        "freeze_duration": du,
        "freeze_track": track,
        "freeze_source_time": source_time,
        "zoom_keyframes": kfs,
        "bgm_verified": verified_music,
        "subtitle_max_end": sub_max_end,
        "subtitles_clamped_before_freeze": subtitles_cut,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--freeze-start", type=int)
    parser.add_argument("--freeze-track", type=int)
    parser.add_argument("--freeze-duration", type=int, default=33)
    parser.add_argument("--zoom-start", type=float, default=1.0)
    parser.add_argument("--zoom-end", type=float, default=1.1)
    parser.add_argument("--kf-start", type=int)
    parser.add_argument("--bgm-extend", action="append", default=[])
    parser.add_argument("--bgm-extend-delta", type=int)
    parser.add_argument("--clamp-subtitles-at", type=int)
    parser.add_argument("--batch-json", type=Path)
    parser.add_argument("--verify", action="append", default=[], type=Path)
    args = parser.parse_args()
    try:
        if args.verify:
            reports = [
                verify_endframe_drt(
                    p, freeze_start=args.freeze_start, freeze_track=args.freeze_track,
                    expected_kf_start=args.kf_start,
                )
                for p in args.verify
            ]
            print(json.dumps({"ok": True, "files": reports}, ensure_ascii=True))
            return 0

        if args.batch_json:
            raw_batch = json.loads(args.batch_json.read_text(encoding="utf-8-sig"))
            jobs = raw_batch if isinstance(raw_batch, list) else raw_batch.get("jobs", [])
            require(jobs, f"No jobs found in {args.batch_json}")
            results = []
            for j in jobs:
                res = patch_endframe_drt(
                    Path(j["source"]),
                    Path(j["output"]),
                    freeze_start=int(j["freeze_start"]),
                    freeze_track=j.get("freeze_track", args.freeze_track),
                    freeze_duration=int(j.get("freeze_duration", args.freeze_duration)),
                    zoom_start=float(j.get("zoom_start", args.zoom_start)),
                    zoom_end=float(j.get("zoom_end", args.zoom_end)),
                    kf_start=j.get("kf_start", args.kf_start),
                    bgm_extends=j.get("bgm_extend", args.bgm_extend),
                    bgm_extend_delta=j.get("bgm_extend_delta", args.bgm_extend_delta),
                    clamp_subtitles_at=j.get("clamp_subtitles_at", args.clamp_subtitles_at),
                )
                results.append(res)
            print(json.dumps({"ok": True, "jobs": results}, ensure_ascii=True))
            return 0

        require(
            args.source and args.output and args.freeze_start is not None,
            "Provide source, output, --freeze-start or --batch-json / --verify.",
        )
        res = patch_endframe_drt(
            args.source,
            args.output,
            freeze_start=args.freeze_start,
            freeze_track=args.freeze_track,
            freeze_duration=args.freeze_duration,
            zoom_start=args.zoom_start,
            zoom_end=args.zoom_end,
            kf_start=args.kf_start,
            bgm_extends=args.bgm_extend,
            bgm_extend_delta=args.bgm_extend_delta,
            clamp_subtitles_at=args.clamp_subtitles_at,
        )
    except (OSError, ValueError, KeyError, TypeError, ExpatError, struct.error, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"End-frame DRT patch failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
