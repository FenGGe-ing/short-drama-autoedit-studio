"""Resolve 21.1 editable clip volume. Work only on freshly exported timelines.

The interchange representation is not part of the public scripting API. Match
the observed, narrow subset exactly, never substitute a constant gain if a
curve cannot be proven. The source DR(T/P), project database and media are
never rewritten here.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import uuid
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .state import check
if __package__ == 'native':
    from music_envelope import gain_db_at, _MAX_KEYS, _MAX_STEP_DB
else:
    from ..music_envelope import gain_db_at, _MAX_KEYS, _MAX_STEP_DB


# In Resolve 21.1 the effect-124 parameters are volume, in/out fade and
# two fade shape controls. Every slot is present, even at its default.
_EFFECT = b'\x08\x7c'
_DOUBLE = b'\x1a\x0b\x0a\x09\x11'
_LINEAR = struct.Struct('<iHHd')
_MAX_FILTER = 65536
_EXPORT = ContextVar('music_drt_export', default=None)


@contextmanager
def export_session(app):
    """Use the current SDK constant. Never trust a numeric type from a saved plan."""
    token = _EXPORT.set(getattr(app, 'EXPORT_DRT', None))
    try:
        yield
    finally:
        _EXPORT.reset(token)


def supported(app, pool):
    """Only the 21.1 interchange schema is covered by exact archive fixtures."""
    try:
        version = app.GetVersion()
        return (tuple(version[:2]) == (21, 1)
                and type(app.EXPORT_DRT) in (int, float)
                and callable(getattr(pool, 'ImportTimelineFromFile', None)))
    except (TypeError, ValueError, AttributeError, RuntimeError):
        return False


def _varint(value):
    result = bytearray()
    while value >= 128:
        result.append(128 | (value & 127))
        value >>= 7
    result.append(value)
    return bytes(result)


def _part(key, value):
    return bytes([key]) + _varint(len(value)) + value


def _parse(data, offset, key):
    check(offset < len(data) and data[offset] == key, '配乐参数的字段或顺序不受支持')
    offset += 1
    length = 0
    for shift in (0, 7, 14):
        check(offset < len(data), '配乐参数长度残缺')
        b = data[offset]
        offset += 1
        length |= (b & 127) << shift
        if b < 128:
            stop = offset + length
            check(stop <= len(data), '配乐参数无法完整读取')
            return data[offset:stop], stop
    raise RuntimeError('配乐参数长度异常')


def _unpack(text):
    if not text:
        return _EFFECT + b'\x38\x00', [b''] * 5
    check(len(text) <= 2 * _MAX_FILTER and re.fullmatch(r'[0-9A-Fa-f]+', text)
          and len(text) % 2 == 0, '音量属性不是有效的十六进制字段')
    data = bytes.fromhex(text)
    check(len(data) >= 10 and struct.unpack('>II', data[:8]) == (2, len(data)-8)
          and data[8] in (0x80, 0x81), '未知的音量属性封装格式')
    raw = data[9:]
    if data[8] == 0x81:
        import zstandard as zstd
        try:
            count = zstd.frame_content_size(raw)
            check(0 < count <= _MAX_FILTER, '压缩音量参数过长')
            raw = zstd.ZstdDecompressor(max_window_size=1024).decompress(
                raw, max_output_size=_MAX_FILTER, allow_extra_data=False)
        except zstd.ZstdError as exc:
            raise RuntimeError('配乐属性解压失败') from exc
    effect, end = _parse(raw, 0, 0x0a)
    check(end == len(raw) and effect.startswith(_EFFECT), '曲线仅写入无附加效果的新增配乐')
    start = 4 if effect[2:4] == b'\x38\x00' else 2
    header = effect[:start]
    slots = []
    for _ in range(5):
        part, start = _parse(effect, start, 0x4a)
        slots.append(part)
    check(start == len(effect), '无法确认配乐片段的参数布局')
    return header, slots


def _pack(header, slots):
    raw = _part(0x0a, header + b''.join(_part(0x4a, slot) for slot in slots))
    # Both wrappers carry the same protobuf payload. The bundled runtime
    # already contains zstandard. Keep the 21.1 size convention.
    if len(raw) > 64:
        import zstandard as zstd
        data = b'\x81' + zstd.ZstdCompressor(level=3).compress(raw)
    else:
        data = b'\x80' + raw
    return (struct.pack('>II', 2, len(data)) + data).hex()


def _parameter(slot, number):
    if not slot:
        return 0., b''
    check(slot[:2] == bytes([8, number]), '配乐参数编号不符')
    data = slot[2:]
    if data.startswith(_DOUBLE):
        check(len(data) >= 13, '音量属性残缺')
        value = struct.unpack('<d', data[5:13])[0]
        check(math.isfinite(value), '音量数值异常')
        return value, data[13:]
    return 0., data


def _scalar(number, value, rest=b''):
    raw = _DOUBLE + struct.pack('<d', value) if value else b''
    return bytes([8, number]) + raw + rest if raw or rest else b''


def decode_filter(text):
    """Parse only known scalar fades and linear integer-frame volume keys."""
    header, slots = _unpack(text)
    gain, curve = _parameter(slots[0], 95)
    fades = {}
    for i, name in enumerate(('fade_in', 'fade_out'), 1):
        value, extra = _parameter(slots[i], 96+i)
        check(not extra and value >= 0 and value.is_integer(), '无法确认配乐的原生淡化帧数')
        fades[name] = int(value)
    points = []
    if curve:
        packed, end = _parse(curve, 0, 0x52)
        raw = packed[4:]
        check(end == len(curve) and len(raw) and len(raw) % _LINEAR.size == 0
              and len(raw) <= _MAX_KEYS*_LINEAR.size and struct.unpack('>i', packed[:4])[0] == -len(raw),
              '音量关键帧长度异常')
        for frame, fraction, flags, value in _LINEAR.iter_unpack(raw):
            check(fraction == 0 and flags == 12 and (not points or frame > points[-1][0])
                  and -100 <= value <= 30, '检测到未知或非线性的配乐关键帧')
            points.append((frame, value))
    return dict(gain_db=gain, native_fades=fades, points=points)


def key_points(row):
    """Fit the old same-source crossfade on the source clock, with sparse keys."""
    duration = row['duration']
    first = row['in']
    check(row['role'] == '配乐' and row['track'] in (3, 4)
          and type(first) is int and first >= 0 and type(duration) is int and duration > 0
          and row['out'] == first+duration and first+duration <= 0x7fffffff
          and row.get('source_fps', 25) == 25 and row.get('timeline_fps', 25) == 25,
          '配乐音量曲线需要对齐的 25 帧原曲与时间线')
    curve = row['gain_envelope']
    view = dict(gain_envelope=curve, gain_db=row['gain_db'], record_length_frames=duration)
    gain_db_at(view, 0)
    nodes = curve['points']
    check(4 <= len(nodes) <= 64 and len(nodes) % 2 == 0
          and nodes[0]['gain_db'] == nodes[1]['gain_db']
          and nodes[-1]['gain_db'] == nodes[-2]['gain_db'], '配乐关键帧缺少首尾平段')
    fades = row['native_fades']
    check(all(type(fades[k]) is int and fades[k] >= 0 for k in ('fade_in', 'fade_out'))
          and fades['fade_in'] <= nodes[1]['frame']
          and fades['fade_out'] <= duration - nodes[-2]['frame'], '配乐关键帧与片段外侧淡化冲突')
    # Resolve holds the first/last value before/after the curve. Avoid an
    # extra key at the exclusive out point or a redundant key at clip start.
    result = []
    for start, stop in zip(nodes[1::2], nodes[2::2]):
        at, end = start['frame'], stop['frame']
        g, h = start['gain_db'], stop['gain_db']
        check((not result or result[-1][1] == g) and g != h, '配乐音量变化缺少连续的平段')
        result.append((first+at, g))
        while at < end:
            lo, hi = at+1, end
            while lo < hi:
                mid = (lo+hi+1)//2
                if abs(gain_db_at(view, mid) - g) <= _MAX_STEP_DB:
                    lo = mid
                else:
                    hi = mid-1
            value = gain_db_at(view, lo)
            check(abs(g-value) <= _MAX_STEP_DB + 1e-7, '音量变化过快，无法安全拟合到整帧')
            result.append((first+lo, value))
            check(len(result) <= _MAX_KEYS, '单条配乐关键帧过多')
            at, g = lo, value
    return result


def _verify_filter(text, row, *, static=False):
    data = decode_filter(text)
    check(abs(data['gain_db'] - row['gain_db']) <= .0001, '配乐片段的首档音量不符')
    check(data['native_fades'] == row['native_fades'], '配乐首尾淡化发生变化')
    points = [] if static else key_points(row)
    check(len(data['points']) == len(points) and all(a == b and abs(g-h) <= .0001
          for (a, g), (b, h) in zip(data['points'], points)), '配乐音量关键帧读回与计划不符')
    return len(points)


def encode_filter(original_hex, row, *, replace_fades=False):
    """Change only the volume slot. Offline consolidation also sets outer fades."""
    header, slots = _unpack(original_hex)
    check(not slots[3] and not slots[4], '新增配乐含未知的淡化曲线，拒绝改写')
    if replace_fades:
        # Only used to migrate a known pre-split sample, never a user's track.
        for i, k in enumerate(('fade_in', 'fade_out'), 1):
            slots[i] = _scalar(96+i, row['native_fades'][k])
        original_hex = _pack(header, slots)
    _verify_filter(original_hex, row, static=True)
    points = key_points(row)
    data = b''.join(_LINEAR.pack(frame, 0, 12, value) for frame, value in points)
    slots[0] = _scalar(95, points[0][1], _part(0x52, struct.pack('>i', -len(data))+data))
    result = _pack(header, slots)
    _verify_filter(result, row)
    return result


_AUDIO = re.compile(rb'<AudioTrackVec>.*?</AudioTrackVec>', re.S)
_TRACK = re.compile(rb'<Sm2TiTrack\b[^>]*>.*?</Sm2TiTrack>', re.S)
_CLIP = re.compile(rb'<Sm2TiAudioClip\b[^>]*>.*?</Sm2TiAudioClip>', re.S)
_FILTER = re.compile(rb'<EffectFiltersBA(?:\s*/>|>[a-fA-F0-9]*</EffectFiltersBA>)')
_SEQ = re.compile(r'SeqContainer/[^/]+\.xml$')


def _frame(token):
    whole, sep, fraction = (token or '0').partition('|')
    part = struct.unpack('<d', bytes.fromhex(fraction))[0] if sep else 0.
    check(0 <= part <= 1, '达芬奇子帧不在有效范围内')
    return int(whole) + part


def _targets(rows):
    """Normalize full native rows and the persisted readback projection."""
    result = {}
    for row in rows:
        if 'gain_envelope' not in row:
            continue
        if 'track_index' in row:
            row = dict(row, track=row['track_index'], at=row['start_frame'],
                       duration=row['end_frame']-row['start_frame'],
                       **{'in': row['source_frames'][0], 'out': row['source_frames'][1]})
        address = row['track'], row['at']
        check(address not in result and key_points(row), '配乐关键帧缺少唯一的剪点')
        result[address] = row
    return result


def _same_file(left, right):
    return bool(left and right and os.path.normcase(os.path.normpath(left)) ==
                os.path.normcase(os.path.normpath(right)))


def _sequence(data, targets, origin, *, patch=False):
    """Return exact byte-range changes and a check of the other audio curves."""
    matches = list(_AUDIO.finditer(data))
    check(len(matches) == 1, '无法在导出的时间线中唯一定位音轨')
    vector = matches[0]
    tracks = list(_TRACK.finditer(data, *vector.span()))
    check(len(tracks) == len(ET.fromstring(vector.group()).findall('./Element/Sm2TiTrack')),
          '达芬奇导出的音轨结构未知')
    changes, others, found = [], [], set()
    for index, track in enumerate(tracks, 1):
        clips = list(_CLIP.finditer(data, *track.span()))
        check(len(clips) == len(ET.fromstring(track.group()).findall('./Items/Element/Sm2TiAudioClip')),
              '音轨中的片段结构不明确')
        for clip in clips:
            xml = ET.fromstring(clip.group())
            start = _frame(xml.findtext('Start')) - origin
            duration = _frame(xml.findtext('Duration'))
            cut_in = _frame(xml.findtext('In'))
            address = index, round(start)
            source = xml.findtext('MediaFilePath')
            raw = xml.findtext('EffectFiltersBA') or ''
            if address not in targets:
                # No edits to unrelated curves. Even changes that the SDK's
                # scalar property readback would miss reject the new copy.
                others.append((index, round(start, 6), round(duration, 6), round(cut_in, 6),
                               source, xml.findtext('MediaRef'), raw))
                continue
            row = targets[address]
            check(address not in found and len(xml.findall('EffectFiltersBA')) == 1
                  and _same_file(source, row['path'])
                  and abs(start - row['at']) < .00001 and abs(duration - row['duration']) < .00001
                  and abs(cut_in - row['in']) < .00001, '配乐关键帧的原曲、轨位或源时码不符')
            found.add(address)
            if patch:
                fields = list(_FILTER.finditer(data, *clip.span()))
                check(len(fields) == 1, '未能唯一定位新增配乐的音量字段')
                encoded = encode_filter(raw, row)
                changes.append((*fields[0].span(), b'<EffectFiltersBA>'+encoded.encode('ascii')+b'</EffectFiltersBA>'))
            else:
                _verify_filter(raw, row)
    check(found == set(targets), '导出时间线缺少要求的整段配乐')
    for first, last, replacement in reversed(changes):
        data = data[:first] + replacement + data[last:]
    return data, others


def _find_sequence(archive):
    files = archive.namelist()
    sequences = [f for f in files if _SEQ.fullmatch(f)]
    check(len(files) == len(set(files)) and len(sequences) == 1,
          '仅接受一条可唯一确认的原生时间线')
    return sequences[0]


def _inspect_drt(path, targets, origin):
    with ZipFile(path, 'r', metadata_encoding='utf-8') as archive:
        return _sequence(archive.read(_find_sequence(archive)), targets, origin)[1]


def rewrite_drt(source, destination, rows, origin):
    """Create a new archive. Never extract files or overwrite an old export."""
    targets = _targets(rows)
    check(targets, '没有需要写入的配乐音量关键帧')
    with ZipFile(source, 'r', metadata_encoding='utf-8') as archive:
        name = _find_sequence(archive)
        changed, others = _sequence(archive.read(name), targets, origin, patch=True)
        with ZipFile(destination, 'x') as output:
            output.comment = archive.comment
            for member in archive.infolist():
                payload = changed if member.filename == name else archive.read(member)
                output.writestr(member, payload)
    check(_inspect_drt(destination, targets, origin) == others, '非目标音频发生改变')
    return dict(clips=len(targets), keyframes=sum(len(key_points(r)) for r in targets.values()))


def _export(timeline, dest, export_type):
    check(type(export_type) in (int, float) and not dest.exists()
          and timeline.Export(str(dest), export_type) and dest.is_file(),
          '无法导出原生时间线核对音量关键帧')


def _read_timeline(timeline, targets, export_type):
    folder = Path(tempfile.gettempdir()) / ('xz_keys_' + uuid.uuid4().hex)
    folder.mkdir()
    path = folder/'check.drt'
    _export(timeline, path, export_type if export_type is not None else _EXPORT.get())
    others = _inspect_drt(path, targets, timeline.GetStartFrame())
    path.unlink()
    folder.rmdir()
    return others


def audio_fingerprint(timeline):
    """Protect an interrupted timeline even when only an interior key changed."""
    return hashlib.sha256(repr(_read_timeline(timeline, {}, None)).encode('utf-8')).hexdigest()


def verify_timeline(timeline, rows, export_type=None):
    """An SDK gain reading at a single playhead position cannot prove a curve."""
    targets = _targets(rows)
    if targets:
        _read_timeline(timeline, targets, export_type)


def _catalog(project):
    found = {}
    for i in range(1, project.GetTimelineCount()+1):
        item = project.GetTimelineByIndex(i)
        uid = check(item and item.GetUniqueId(), '曲线写入时无法读取时间线身份')
        check(uid not in found, '工程中出现重复的时间线身份')
        found[uid] = item.GetName()
    return found


def _selected(project, uid):
    current = project.GetCurrentTimeline()
    check(current and current.GetUniqueId() == uid, '切换了时间线，已停止写入配乐关键帧')


def replace_draft(app, project, draft, rows, work, guard, validate, *, prepared=None):
    """Create and check B next to scratch A. Only the owner may retire A.

    On interruption, keep any unverified or ambiguous result and its evidence.
    Callers must not claim an unknown timeline merely by its name.
    """
    guard()
    pool = project.GetMediaPool()
    check(supported(app, pool), '本机达芬奇版本未核实配乐关键帧格式')
    uid = draft.GetUniqueId()
    _selected(project, uid)
    before = _catalog(project)
    check(uid in before, '未找到本次待处理的配乐时间线')
    origin = draft.GetStartFrame()
    custom = str(draft.GetSetting('useCustomSettings'))
    check(custom in ('0', '1'), '无法确认配乐副本的时间线设置')
    folder = Path(work)/('keys_' + uuid.uuid4().hex[:12])
    folder.mkdir()
    exported, patched, proof = (folder/n for n in ('base.drt', 'volume.drt', 'observed.drt'))
    _export(draft, exported, app.EXPORT_DRT)
    receipt = rewrite_drt(exported, patched, rows, origin)
    targets = _targets(rows)
    others = _inspect_drt(patched, targets, origin)
    guard()
    _selected(project, uid)
    check(_catalog(project) == before, '导出配乐期间工程时间线已改变')
    result = pool.ImportTimelineFromFile(str(patched))
    new = result and result.GetUniqueId()
    guard()
    after = _catalog(project)
    check(new and new not in before and new in after and
          {k:v for k,v in after.items() if k != new} == before,
          '导入配乐关键帧未产生唯一的新时间线，已保留原件')
    if prepared is not None:
        prepared(result)
    name = '配乐曲线_' + uuid.uuid4().hex[:10]
    try:
        check(result.SetName(name) and result.GetName() == name, '无法命名新配乐时间线')
        active = project.GetCurrentTimeline()
        check(active and active.GetUniqueId() in (uid, new), '导入时已切换时间线')
        check(project.SetCurrentTimeline(result), '无法选择新配乐时间线')
        guard()
        _selected(project, new)
        if str(result.GetSetting('useCustomSettings')) != custom:
            check(result.SetSetting('useCustomSettings', custom)
                  and str(result.GetSetting('useCustomSettings')) == custom, '新时间线的设置继承方式不符')
        check(result.GetStartFrame() == origin, '导入后时间线起始帧改变')
        _export(result, proof, app.EXPORT_DRT)
        check(_inspect_drt(proof, targets, origin) == others, '其他声音片段的音量、效果或位置发生变化')
        validate(result)
        guard()
        _selected(project, new)
        check(_catalog(project) == {**before, new:name}, '核对关键帧时工程时间线已改变')
    except Exception:
        # The imported timeline may have been edited independently during a
        # failed validation. Never guess it is still safe to delete.
        guard()
        active = project.GetCurrentTimeline()
        if active and active.GetUniqueId() == new and result.GetName() == name:
            check(project.SetCurrentTimeline(draft), '无法恢复配乐草稿，保留现场')
        raise
    return result, receipt


def check_unused(project, draft):
    """Retire only our uncited staging timeline, never a nested sequence."""
    media = check(draft.GetMediaPoolItem(), '无法核对配乐草稿的媒体池身份')
    usage = media.GetClipProperty('Usage')
    if usage is None or not str(usage).strip():
        props = media.GetClipProperty() or {}
        usage = props.get('Usage') if isinstance(props, dict) else None
    if usage is not None and str(usage).strip():
        check(str(usage).strip() == '0', '配乐草稿已被其他内容引用或用量不明，已保留现场')
        return
    # Some Resolve builds return a blank Usage for timeline pool items.
    # Read the project graph without activating other timelines.
    uid = check(media.GetUniqueId(), '配乐草稿无媒体池身份')
    owner = check(draft.GetUniqueId(), '配乐草稿无时间线身份')
    before = _catalog(project)
    check(owner in before, '无法确认配乐草稿仍属于当前工程')
    for i in range(1, len(before)+1):
        other = check(project.GetTimelineByIndex(i), '无法核实时间线引用关系')
        if other.GetUniqueId() == owner:
            continue
        for kind in ('video', 'audio'):
            count = other.GetTrackCount(kind)
            check(type(count) is int and count >= 0, '无法核实配乐草稿的轨道引用')
            for index in range(1, count+1):
                entries = other.GetItemListInTrack(kind, index)
                check(isinstance(entries, (list, tuple)), '无法核实配乐草稿是否被嵌套使用')
                for item in entries:
                    asset = item.GetMediaPoolItem()
                    if asset:
                        reference = check(asset.GetUniqueId(), '时间线素材缺少身份，已保留配乐草稿')
                        check(reference != uid, '配乐草稿已被其他时间线引用，已保留现场')
    check(_catalog(project) == before, '检查配乐草稿引用期间时间线已改变')
