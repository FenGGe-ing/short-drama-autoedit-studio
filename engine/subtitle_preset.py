"""Carry a Resolve SubtitlePreset in the native subtitle track of the bundled blank DRT."""
import hashlib
from pathlib import Path
import os
import struct
import tempfile
from xml.etree import ElementTree
from zipfile import ZipFile


def _replace_track_style(blob, wrapper):
    # Resolve's track map stores EffectFiltersBA as a QVariant QByteArray.
    key = 'EffectFiltersBA'.encode('utf-16-be')
    field = struct.pack('>I',len(key)) + key + struct.pack('>IB',12,0)
    if blob[:4] != b'\0\0\0\1' or blob.count(field)!=1:
        raise ValueError('内置空时间线的字幕轨缺少唯一可识别的样式字段')
    start = blob.index(field) + len(field)
    length = int.from_bytes(blob[start:start+4],'big')
    old = blob[start+4:start+4+length]
    if len(old)!=length or len(old)<8 or struct.unpack('>II',old[:8])!=(2,length-8):
        raise ValueError('内置空时间线的原生字幕样式损坏')
    return blob[:start]+struct.pack('>I',len(wrapper))+wrapper+blob[start+4+length:]


def materialize_preset(preset, base_drt, work):
    preset, work = Path(preset), Path(work)
    if not 0 < preset.stat().st_size <= 4*1024*1024:
        raise ValueError(f'字幕预设文件为空或尺寸异常：{preset.name}')
    header, _, wrapper = preset.read_bytes().partition(b'\n')
    if header.rstrip(b'\r')!=b'PresetType: SubtitlePreset':
        raise ValueError(f'请选择达芬奇的字幕预设（SubtitlePreset）：{preset.name}')
    if len(wrapper)<9 or struct.unpack('>II',wrapper[:8])!=(2,len(wrapper)-8):
        raise ValueError(f'无法读取字幕预设的原生样式数据：{preset.name}')
    work.mkdir(parents=True,exist_ok=True)
    digest = hashlib.sha256(wrapper).hexdigest()[:16]
    target = work/f'自选字幕_{digest}.drt'
    with ZipFile(base_drt) as carrier:
        sequences = [n for n in carrier.namelist() if n.startswith('SeqContainer/') and n.endswith('.xml')]
        if len(sequences)!=1:
            raise ValueError('内置字幕载体需要有一条时间线')
        member = sequences[0]
        original = carrier.read(member)
        tree = ElementTree.fromstring(original)
        style = tree.findall('.//SubtitleTrackVec/Element/Sm2TiTrack/FieldsBlob')
        if len(style)!=1 or not style[0].text:
            raise ValueError('内置字幕载体需要有一条样式明确的字幕轨')
        encoded = style[0].text.strip().encode('ascii')
        if original.count(encoded)!=1:
            raise ValueError('无法唯一定位字幕轨样式数据')
        updated = _replace_track_style(bytes.fromhex(encoded.decode('ascii')),wrapper)
        xml = original.replace(encoded,updated.hex().encode('ascii'),1)
        with tempfile.NamedTemporaryFile(dir=work,suffix='.drt',delete=False) as temp:
            staging = Path(temp.name)
        try:
            with ZipFile(staging,'w') as archive:
                archive.comment = carrier.comment
                for item in carrier.infolist():
                    archive.writestr(item,xml if item.filename==member else carrier.read(item))
            os.replace(staging,target)
        finally:
            staging.unlink(missing_ok=True)
    return target
