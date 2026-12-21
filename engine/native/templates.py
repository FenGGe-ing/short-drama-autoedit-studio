"""Resolve selected local templates and check the style carried by a native subtitle track."""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import uuid
import xml.etree.ElementTree as ET
from xml.parsers import expat
import zipfile

from .state import check, write
if __package__ == 'native':
    from resolve_components.scripts import bundled_resources
else:
    from ..resolve_components.scripts import bundled_resources


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def chosen(job, key, default, extensions, label):
    supplied=job.get(key)
    path=Path(supplied) if supplied else default
    check(path.is_absolute() and path.is_file(), f'{label}不存在或不可读取：{path}')
    check(path.suffix.lower() in extensions, f'{label}格式不支持：{path.name}')
    return path.resolve()


def _sequence_tree(data):
    # Resolve writes literal names such as ListMgt::LmVersionTable into video
    # and audio tracks. Parse XML Names without treating colons as namespaces.
    builder=ET.TreeBuilder()
    parser=expat.ParserCreate()
    parser.StartElementHandler=builder.start
    parser.EndElementHandler=builder.end
    parser.CharacterDataHandler=builder.data
    parser.Parse(data,True)
    return builder.close()


def style_id(drt, *, template=False):
    """Compare the selected first native track's Qt effect bytes, excluding timeline/track IDs."""
    try:
        with zipfile.ZipFile(drt) as archive:
            records=[info for info in archive.infolist() if info.filename.startswith('SeqContainer/')
                     and info.filename.endswith('.xml')]
            check(len(records)==1,'DRT 需要包含一条分集时间线')
            sequence=_sequence_tree(archive.read(records[0]))
            check(sequence.tag=='Sm2SequenceContainer','DRT 缺少可读取的时间线结构')
            if template:
                check(not any(len(items) or (items.text or '').strip()
                              for items in sequence.findall('.//Sm2TiTrack/Items')),
                      '字幕 DRT 应为空模板，请移除样片和示例字幕后另存')
            vectors=sequence.findall('SubtitleTrackVec')
            check(len(vectors)==1 and len(vectors[0]) and vectors[0][0].tag=='Element',
                  'DRT 缺少明确的第一条原生字幕轨')
            tracks=vectors[0][0].findall('Sm2TiTrack')
            check(len(tracks)==1 and (tracks[0].findtext('Type') or '').strip()=='2',
                  'DRT 缺少明确的第一条原生字幕轨')
            fields=tracks[0].findall('FieldsBlob')
            check(len(fields)==1 and not len(fields[0]),'无法解析 DRT 字幕轨的样式字段')
            blob=bytes.fromhex(fields[0].text or '')
            key='EffectFiltersBA'.encode('utf-16-be')
            field=struct.pack('>I',len(key))+key
            check(blob.count(field)==1,'第一条字幕轨缺少唯一可继承的原生字幕样式')
            after=blob[blob.index(field)+len(field):]
            # QDataStream serializes QByteArray as type 12, null flag, byte length, data.
            check(after[:5]==b'\x00\x00\x00\x0c\x00' and len(after)>=9,'无法解析 DRT 字幕轨的样式数据')
            size=int.from_bytes(after[5:9],'big')
            payload=after[9:9+size]
            check(0<size==len(payload),'DRT 字幕样式数据不完整')
            return hashlib.sha256(payload).hexdigest()
    except (OSError, ValueError, zipfile.BadZipFile, expat.ExpatError, RuntimeError) as exc:
        raise ValueError(f'读取字幕模板样式失败（{drt}）：{exc}') from exc


def timeline_format(drt):
    with zipfile.ZipFile(drt) as archive:
        # Resolve uses XML-like names such as ListMgt::LmVersion, which a generic
        # XML parser rejects. Read the native sequence's numeric fields directly.
        project=archive.read('project.xml')
        pool=archive.read('MediaPool/Master/MpFolder.xml')
    version=re.search(rb'DbAppVer="([^"]+)"',project)
    sequence=re.search(rb'<Sm2Sequence\s[^>]*>(.*?)</Sm2Sequence>',pool,re.S)
    check(sequence,f'字幕模板缺少可读取的时间线版本信息：{drt}')
    frame=re.search(rb'<FrameRate>([0-9a-fA-F]+)</FrameRate>',sequence[1])
    size=re.search(rb'<Resolution>([0-9a-fA-F]+)</Resolution>',sequence[1])
    check(frame and size,f'字幕模板没有可读取的原生帧率或画幅：{drt}')
    frame_bytes=bytes.fromhex(frame[1].decode('ascii'))
    size_bytes=bytes.fromhex(size[1].decode('ascii'))
    check(len(frame_bytes)>=8 and len(size_bytes)==16, f'字幕模板的原生尺寸或帧率编码未知：{drt}')
    fps=struct.unpack('<d',frame_bytes[:8])[0]
    width,height=struct.unpack('>QQ',size_bytes)
    check(fps==25 and (width,height)==(1080,1920),
          f'字幕模板时间线为 {width}×{height}、{fps:g} fps，请选 1080×1920、25 fps 的 DRT')
    return dict(width=width,height=height,fps=fps,resolve_version=version[1].decode('ascii') if version else None)


def stream_coverage(stream):
    if stream.get('duration_ts') is not None and stream.get('time_base'):
        duration=Fraction(str(stream['duration_ts']))*Fraction(stream['time_base'])
    else:
        check(stream.get('duration') not in (None,'N/A'), '尾帧 MOV 轨道无可读时长')
        duration=Fraction(str(stream['duration']))
    start=Fraction(str(stream.get('start_time') or 0))
    return start,start+duration


def confirm_bound(selected):
    for source,expected in [('tail_source','tail_sha256'),('subtitle_source','subtitle_sha256'),('drt','drt_sha256')]:
        path=Path(selected[source])
        check(path.is_file() and digest(path)==selected[expected],f'剪辑期间模板文件已移动或更改：{path}')


def tail_audio_level(job,path,video_start,seconds):
    """Leave headroom for the overlay's overlap with dialogue and music."""
    from dialogue_loudness import measure_window,native_gain_step
    ceiling=-15.
    try:
        _,routed=measure_window(job,path,float(video_start),float(video_start+seconds))
        peak=routed.get('true_peak_dbtp')
        if isinstance(peak,(int,float)) and math.isfinite(peak):
            gain=native_gain_step(min(0.,ceiling-peak-.05))
            return dict(gain_db=gain,source_true_peak_dbtp=peak,target_true_peak_dbtp=ceiling,
                        predicted_peak_dbtp=round(peak+gain,2),status='measured')
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    return dict(gain_db=-15.,target_true_peak_dbtp=ceiling,status='conservative_gain')


def prepare(job, work):
    assets=Path(job['plugin_scripts']).resolve().parent/'assets'
    base=assets/'subtitle_profiles/domestic_native_v002.drt'
    subtitle=chosen(job,'subtitle_template',base,{'.drt','.preset'},'字幕模板')
    custom_tail = bool(job.get('tail_template'))
    _, manifest = bundled_resources._manifest(assets.parent)
    relative = manifest['tail']['path']
    original_hash = manifest['files'][relative]['sha256']
    if custom_tail:
        tail = chosen(job,'tail_template',None,{'.mov'},'尾帧 MOV')
    else:
        # Use the same offline asset manifest as the editing plugin, including its
        # recorded digest. Custom MOVs retain their own identity in the task.
        tail = chosen(job, 'tail_template', assets.parent/relative, {'.mov'}, '剪辑插件原版尾帧')
        check(tail.is_relative_to(assets.resolve()), '原版尾帧路径超出插件资源目录')
    subtitle_hash=digest(subtitle)
    if subtitle.suffix.lower()=='.preset':
        from subtitle_preset import materialize_preset
        drt=Path(materialize_preset(subtitle,base,work)).resolve()
    else:
        drt=subtitle
    style=style_id(drt,template=True)
    fmt=timeline_format(drt)
    tail_hash=digest(tail)
    if not custom_tail:
        check(tail_hash == original_hash, '内置尾帧与剪辑插件原版文件不一致，请修复工具箱安装')
    try:
        info=json.loads(subprocess.check_output([str(job['ffprobe']),'-v','error','-show_streams',
                        '-of','json',str(tail)],stderr=subprocess.PIPE))
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        raise ValueError(f'无法读取尾帧 MOV 的视频和原声：{tail}') from exc
    videos=[s for s in info['streams'] if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic')]
    check(videos, f'尾帧 MOV 没有视频轨道：{tail}')
    video_start,video_end=stream_coverage(videos[0])
    required=Fraction(55,25)
    check(video_end-video_start>=required-Fraction(1,1000000), f'尾帧 MOV 视频不足 2.2 秒：{tail}')
    audio=[s for s in info['streams'] if s['codec_type']=='audio']
    if audio:
        audio_start,audio_end=stream_coverage(audio[0])
        tolerance=1/Fraction(int(audio[0].get('sample_rate') or 48000))
        check(audio_start<=video_start+tolerance and audio_end+tolerance>=video_start+required,
              f'尾帧 MOV 自带原声未覆盖所用的 2.2 秒画面：{tail}')
    tail_level=tail_audio_level(job,tail,video_start,required) if audio else dict(gain_db=0.,status='no_audio')
    data=dict(subtitle_source=str(subtitle),subtitle_explicit=bool(job.get('subtitle_template')),
              subtitle_sha256=subtitle_hash,drt=str(drt),drt_sha256=digest(drt),style_sha256=style,drt_format=fmt,
              tail_source=str(tail),tail_explicit=custom_tail,tail_label=tail.name if custom_tail else '剪辑插件原版',
              tail_sha256=tail_hash,tail_is_original=tail_hash == original_hash,tail_has_audio=bool(audio),
              tail_video_seconds=float(video_end-video_start),tail_audio_seconds=float(audio_end-audio_start) if audio else None,
              tail_audio_level=tail_level)
    write(Path(work)/'模板选择.json',data)
    return data


def tail_range(facts, frames):
    fps=facts.get('fps')
    first=facts.get('start')
    limit=facts.get('out')
    check(fps and fps>0 and first is not None and limit is not None, '达芬奇未能读取尾帧 MOV 原生帧率或素材边界')
    count=math.ceil(Fraction(str(fps))*frames/25)
    check(limit-first>=count, f'尾帧 MOV 时长不足，需要覆盖末尾 {frames}/25 秒')
    return {'in':first,'out':first+count,'source_fps':fps}


def prepare_fonts(job, selected):
    from bundled_resources import ensure_fonts
    assets=Path(job['plugin_scripts']).resolve().parent/'assets'
    for profile in ('domestic','overseas'):
        packaged=assets/'subtitle_profiles'/f'{profile}_native_v002.drt'
        if packaged.is_file() and style_id(packaged)==selected['style_sha256']:
            try:
                receipt=ensure_fonts(profile,root=assets.parent)
                check(receipt.get('status')=='ready','本机字体登记未完成')
                return dict(status='ready',profile=profile,receipt=receipt)
            except (OSError, RuntimeError, ValueError) as error:
                return dict(status='blocked_font_dependency',profile=profile,
                            warning='所选模板精确字体待核对：'+str(error))
    return dict(status='custom_font_dependency',warning='已保留自选模板的原生样式，模板所用字体及本机显示效果请复核。')


def verify_style(app,timeline,expected,work):
    # Resolve does not expose native track style via GetSetting. Its native DRT export does.
    # Python 3.13+ TemporaryDirectory uses a private Windows ACL that Resolve's
    # external export can inherit incompatibly. A fresh child inherits this task
    # directory's existing ACL; no permission changes to user files are needed.
    directory=Path(work)/('style_'+uuid.uuid4().hex)
    directory.mkdir()
    path=directory/'style.drt'
    check(timeline.Export(str(path),app.EXPORT_DRT,app.EXPORT_NONE),
          f'无法从达芬奇读回已保存的原生字幕样式：{path}')
    actual=style_id(path)
    check(actual==expected,f'保存后的第一条字幕轨与所选模板样式不同。已保留回读文件：{path}')
    # Retain the native file when export, parse or style comparison fails.
    path.unlink()
    directory.rmdir()
    return actual
