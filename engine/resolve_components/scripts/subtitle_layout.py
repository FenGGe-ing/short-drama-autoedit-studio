"""Bound subtitle lines to the unchanged DRT style and exact local font bytes.

Uses Windows GDI glyph advances, not character counts. This conservative
layout check is not a Resolve render certificate and never rewrites subtitles.
Missing style decoding, exact font recognition or glyphs remain pending.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

ROOT=Path(__file__).resolve().parents[1]
BOUNDARY=re.compile(r'\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]')
SAFE_WIDTH_FRACTION=0.90

class LayoutUnavailable(RuntimeError): pass

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _varint(data,offset):
    value=0
    for shift in range(0,70,7):
        if offset>=len(data): raise LayoutUnavailable('Truncated native style protobuf')
        byte=data[offset];offset+=1;value|=(byte&127)<<shift
        if byte<128:return value,offset
    raise LayoutUnavailable('Invalid native style varint')

def _protobuf(data):
    rows=[];offset=0
    while offset<len(data):
        tag,offset=_varint(data,offset);field,wire=tag>>3,tag&7
        if not field:raise LayoutUnavailable('Invalid native style field')
        if wire==0:value,offset=_varint(data,offset)
        elif wire in (1,5):
            end=offset+(8 if wire==1 else 4);value=data[offset:end];offset=end
        elif wire==2:
            size,offset=_varint(data,offset);end=offset+size;value=data[offset:end];offset=end
        else:raise LayoutUnavailable('Unsupported native style wire type')
        if offset>len(data):raise LayoutUnavailable('Truncated native style field')
        rows.append((field,wire,value))
    return rows

def _one(data,field,wire):
    values=[v for f,w,v in _protobuf(data) if f==field and w==wire]
    if len(values)!=1:raise LayoutUnavailable('Missing/ambiguous native style field '+str(field))
    return values[0]

def _decompress(data):
    try:
        from compression.zstd import decompress
        return decompress(data)
    except ImportError:pass
    try:
        import zstandard
        return zstandard.ZstdDecompressor().decompress(data)
    except ImportError:pass
    # Resolve distributions commonly carry libzstd; use only configured local
    # runtime paths. No dependency download or Resolve connection is needed.
    candidates=[]
    try:
        cfg=json.loads((ROOT/'assets/defaults.json').read_text(encoding='utf-8-sig'))
        executable=Path(cfg['resolve_python']).resolve()
        candidates=[executable.parent/'libzstd.dll',executable.parent.parent/'PGTools/libzstd.dll']
    except (OSError,ValueError,KeyError):pass
    if os.name!='nt':raise LayoutUnavailable('Native style zstd decoder unavailable')
    for path in candidates:
        if not path.is_file():continue
        z=ctypes.CDLL(str(path))
        for name,result,args in (
            ('ZSTD_findFrameCompressedSize',ctypes.c_size_t,[ctypes.c_void_p,ctypes.c_size_t]),
            ('ZSTD_getFrameContentSize',ctypes.c_ulonglong,[ctypes.c_void_p,ctypes.c_size_t]),
            ('ZSTD_decompress',ctypes.c_size_t,[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]),
            ('ZSTD_isError',ctypes.c_uint,[ctypes.c_size_t])):
            f=getattr(z,name);f.restype=result;f.argtypes=args
        size=z.ZSTD_findFrameCompressedSize(data,len(data))
        if z.ZSTD_isError(size):raise LayoutUnavailable('Invalid native style zstd frame')
        decoded_size=z.ZSTD_getFrameContentSize(data,size)
        if not 0<decoded_size<=1048576:raise LayoutUnavailable('Native style frame size unknown/unsafe')
        output=ctypes.create_string_buffer(decoded_size)
        length=z.ZSTD_decompress(output,decoded_size,data,size)
        if z.ZSTD_isError(length):raise LayoutUnavailable('Cannot decode native style frame')
        return output.raw[:length]
    raise LayoutUnavailable('Native style zstd decoder unavailable')

def read_template_style(path,profile,*,template_sha256=None):
    expected=template_sha256
    if expected is None:
        manifest=json.loads((ROOT/'assets/subtitle_profiles/manifest.json').read_text(encoding='utf-8-sig'))
        expected=manifest['profiles'][profile]['template_sha256']
    actual=sha(path)
    if actual!=expected:raise LayoutUnavailable('Template bytes differ from the selected '+profile+' template')
    with zipfile.ZipFile(path) as archive:
        blobs=[]
        for name in archive.namelist():
            if name.startswith('SeqContainer/') and name.endswith('.xml'):
                root=ET.fromstring(archive.read(name))
                blobs.extend(node.text for node in root.findall('.//SubtitleTrackVec/Element/Sm2TiTrack/FieldsBlob'))
    if len(blobs)!=1:raise LayoutUnavailable('Template subtitle style is ambiguous')
    blob=bytes.fromhex(blobs[0]);magic=bytes.fromhex('28b52ffd');start=blob.find(magic)
    if start<0:raise LayoutUnavailable('Template subtitle style encoding is unsupported')
    try:payload=_decompress(blob[start:])
    except Exception as error:raise LayoutUnavailable('Could not decode the native subtitle style: '+str(error)) from error
    effects={}
    for field,wire,data in _protobuf(payload):
        if field!=1 or wire!=2:continue
        effects[_one(data,1,0)]=data
    text=effects.get(136)
    if text is None:raise LayoutUnavailable('Native text style effect is absent')
    values={}
    for field,wire,parameter in _protobuf(text):
        if field!=9 or wire!=2 or not parameter:continue
        key=_one(parameter,1,0)
        if key not in (18,19,17,42,43):
            if template_sha256 is not None and key!=143:
                raise LayoutUnavailable('模板使用额外的原生字幕样式参数，需画面核对：'+str(key))
            continue
        value=_one(_one(parameter,3,2),1,2)
        if key==18:values[key]=_one(value,3,2).decode('utf-8')
        elif key==19:values[key]=_one(value,1,0)
        elif key==17:values[key]=struct.unpack('>dd',_one(value,7,2))
        else:values[key]=struct.unpack('<d',_one(value,2,1))[0]
    family=values[18].split(',')[0]
    font_size=values[19];scale_x=values.get(42,1.0);scale_y=values.get(43,1.0)
    center_x=values[17][0]
    if not all(math.isfinite(x) and x>0 for x in (font_size,scale_x,scale_y)) or not 0<center_x<1:
        raise LayoutUnavailable('Native font size/scale/position is invalid')
    return {'profile':profile,'template_sha256':actual,'style_blob_sha256':hashlib.sha256(blob).hexdigest(),
            'style_payload_sha256':hashlib.sha256(payload).hexdigest(),'font_string':values[18],
            'family':family,'font_size':font_size,'scale_x':scale_x,'scale_y':scale_y,
            'center_x':center_x,'max_lines':1 if profile=='domestic' else 2}

def windows_glyph_widths(lines,style,font_sha256,*,bind_installed_font=False):
    if os.name!='nt':raise LayoutUnavailable('Exact local Windows glyph metrics unavailable')
    from ctypes import wintypes as w
    g=ctypes.WinDLL('gdi32',use_last_error=True)
    signatures={
        'CreateCompatibleDC':(w.HDC,[w.HDC]),'CreateFontW':(w.HFONT,[ctypes.c_int]*5+[w.DWORD]*8+[w.LPCWSTR]),
        'SelectObject':(w.HGDIOBJ,[w.HDC,w.HGDIOBJ]),'GetFontData':(w.DWORD,[w.HDC,w.DWORD,w.DWORD,ctypes.c_void_p,w.DWORD]),
        'GetTextFaceW':(ctypes.c_int,[w.HDC,ctypes.c_int,w.LPWSTR]),
        'GetTextExtentPoint32W':(w.BOOL,[w.HDC,w.LPCWSTR,ctypes.c_int,ctypes.POINTER(w.SIZE)]),
        'GetGlyphIndicesW':(w.DWORD,[w.HDC,w.LPCWSTR,ctypes.c_int,ctypes.POINTER(w.WORD),w.DWORD]),
        'DeleteObject':(w.BOOL,[w.HGDIOBJ]),'DeleteDC':(w.BOOL,[w.HDC])}
    for name,(result,args) in signatures.items():
        f=getattr(g,name);f.restype=result;f.argtypes=args
    dc=g.CreateCompatibleDC(None)
    if not dc:raise LayoutUnavailable('Cannot create glyph metrics context')
    widths=[[] for _ in lines]
    family=style['family'];families=[family];weights=[400]
    italic=0
    if bind_installed_font:
        descriptor=style['font_string'].split(',')
        label=descriptor[-1].strip().lower().replace(' ','')
        styles={'thin':100,'extralight':200,'light':300,'normal':400,'regular':400,
                'medium':500,'demibold':600,'semibold':600,'bold':700,'extrabold':800,'black':900}
        italic=int(label.endswith(('italic','oblique')) or (len(descriptor)>5 and descriptor[5]=='1'))
        weight=label.removesuffix('italic').removesuffix('oblique') or 'regular'
        if weight in styles:weights=[styles[weight]]
        elif label and not label.isdecimal():raise LayoutUnavailable('字重名称缺少本机测量映射：'+label)
    if family=='Noto Sans SC Medium':
        # Saved Medium/Bold is ambiguous in a variable font. Bound both exact
        # same-file interpretations, rather than pretending a render selected one.
        families.append('Noto Sans SC');weights=[500,700]
    try:
        for face in families:
            for weight in weights:
                height=math.ceil(style['font_size'])
                font=g.CreateFontW(-height,0,0,0,weight,italic,0,0,1,4,0,4,0,face)
                if not font:raise LayoutUnavailable('Cannot create selected font metrics')
                previous=g.SelectObject(dc,font)
                try:
                    actual=ctypes.create_unicode_buffer(128);g.GetTextFaceW(dc,128,actual)
                    if actual.value.casefold()!=face.casefold():raise LayoutUnavailable('Font family fallback: '+actual.value)
                    size=g.GetFontData(dc,0,0,None,0)
                    if not 0<size<64*1024*1024:raise LayoutUnavailable('Exact selected font bytes unreadable')
                    data=ctypes.create_string_buffer(size)
                    if g.GetFontData(dc,0,0,data,size)!=size:
                        raise LayoutUnavailable('Cannot read selected GDI font bytes')
                    actual_hash=hashlib.sha256(data.raw).hexdigest()
                    if bind_installed_font and font_sha256 is None:font_sha256=actual_hash
                    if actual_hash!=font_sha256:
                        raise LayoutUnavailable('Selected GDI font bytes differ from the bound font file')
                    for index,line in enumerate(lines):
                        if any(ord(c)>0xffff or unicodedata.category(c) in ('Cc','Cf','Mn','Mc','Me') or
                               unicodedata.bidirectional(c) in ('R','AL','AN') for c in line):
                            raise LayoutUnavailable('Complex/control glyph shaping requires an observed render')
                        count=len(line);glyphs=(w.WORD*max(1,count))()
                        if g.GetGlyphIndicesW(dc,line,count,glyphs,1)==0xffffffff or any(v==0xffff for v in glyphs[:count]):
                            raise LayoutUnavailable('Selected font lacks a planned subtitle glyph')
                        extent=w.SIZE()
                        if not g.GetTextExtentPoint32W(dc,line,count,ctypes.byref(extent)):
                            raise LayoutUnavailable('Cannot measure planned subtitle glyphs')
                        widths[index].append(extent.cx*style['scale_x'])
                finally:
                    g.SelectObject(dc,previous);g.DeleteObject(font)
    finally:g.DeleteDC(dc)
    return [{'minimum_pixels':min(values),'bound_pixels':max(values),'method':'same-font-file Windows GDI advances',
             **({'font_sha256':font_sha256} if bind_installed_font else {})} for values in widths]

def _observed_captions(plan,style,font_hash):
    """Exact current-cue observations can resolve conservative near-edge alerts.

    No observation is generated here. A file/hash is only binding; the saved
    reviewer declaration is the actual visual evidence and keeps its scope.
    """
    path=plan.get('subtitle_layout_evidence_path')
    if not path:return {}
    receipt=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    binding=receipt.get('binding',{})
    wanted={'template_sha256':style['template_sha256'],'font_sha256':font_hash,
            'style_blob_sha256':style['style_blob_sha256'],'width':plan['width'],'height':plan['height']}
    if receipt.get('schema_version')!=1 or binding!=wanted:
        raise LayoutUnavailable('Observed subtitle layout receipt has stale font/style/resolution binding')
    result={}
    for row in receipt.get('observations',[]):
        if not isinstance(row,dict) or row.get('status')!='observed' or not row.get('reviewer') or row.get('clipping') is not False:
            raise LayoutUnavailable('Subtitle visual observation is unconfirmed or reports clipping')
        index=row.get('subtitle_index')
        if type(index) is not int or not 0<=index<len(plan['subtitles']) or index in result:
            raise LayoutUnavailable('Subtitle visual observation index is ambiguous')
        cue=plan['subtitles'][index]
        if any(row.get(key)!=cue.get(key) for key in ('text','start','end')):
            raise LayoutUnavailable('Subtitle visual observation text/timing changed')
        frame=Path(row['frame_path'])
        data=frame.read_bytes()
        if hashlib.sha256(data).hexdigest()!=row.get('frame_sha256'):
            raise LayoutUnavailable('Subtitle observed frame bytes changed')
        if len(data)<24 or data[:8]!=b'\x89PNG\r\n\x1a\n' or struct.unpack('>II',data[16:24])!=(plan['width'],plan['height']):
            raise LayoutUnavailable('Subtitle observed frame resolution is not the bound output')
        left,right=row.get('ink_left'),row.get('ink_right')
        if (type(left) not in (int,float) or type(right) not in (int,float) or
                not math.isfinite(left) or not math.isfinite(right) or not 0<left<right<plan['width'] or
                row.get('visible_lines')!=len(BOUNDARY.split(cue['text'])) or row['visible_lines']>style['max_lines']):
            raise LayoutUnavailable('Subtitle observed ink bounds/line count are invalid')
        result[index]={'path':str(Path(path).resolve()),'frame_path':str(frame.resolve()),
                       'frame_sha256':row['frame_sha256'],'reviewer':row['reviewer'],
                       'ink_left':left,'ink_right':right,'visible_lines':row['visible_lines'],
                       'scope':'exact_current_caption_visual_observation'}
    return result

def inspect_subtitle_layout(plan,measure=None):
    contract=plan.get('style_contract') if isinstance(plan,dict) else None
    if not isinstance(contract,dict) or not plan.get('subtitles'):
        return {'status':'not_required','issues':[],'checked_lines':0,'resolve_render_verified':False}
    issues=[];rows=[]
    try:
        profile=contract['subtitle_profile'];font_hash=sha(contract['font_path'])
        if font_hash!=str(contract['font_sha256']).lower():raise LayoutUnavailable('Bound font file changed')
        style=read_template_style(plan['timeline_template'],profile)
        if style['template_sha256']!=str(contract['template_sha256']).lower():raise LayoutUnavailable('Bound template changed')
        width=plan.get('width')
        if type(width) is not int or width<=0:raise LayoutUnavailable('Output width is unknown')
        if plan.get('height')!=1920 or width!=1080:
            raise LayoutUnavailable('Template glyph sizing at this resolution requires calibration')
        # Five percent per side; use the native center position so moving the
        # style cannot silently create less horizontal room.
        safe_width=2*min(style['center_x']*width,(1-style['center_x'])*width)-width*(1-SAFE_WIDTH_FRACTION)
        canvas_width=2*min(style['center_x']*width,(1-style['center_x'])*width)
        observed=_observed_captions(plan,style,font_hash)
        flat=[];locations=[]
        for index,cue in enumerate(plan['subtitles']):
            lines=BOUNDARY.split(cue['text'])
            if len(lines)>style['max_lines']:
                issues.append({'code':'subtitle_layout_lines','severity':'error','subtitle_index':index,'at':cue['start'],
                               'message':'Subtitle exceeds profile maximum visible lines'})
            for line_index,line in enumerate(lines):flat.append(line);locations.append((index,line_index,cue['start']))
        metrics=(measure or windows_glyph_widths)(flat,style,font_hash)
        if len(metrics)!=len(flat):raise LayoutUnavailable('Incomplete subtitle glyph metrics')
        for text,metric,(index,line_index,at) in zip(flat,metrics,locations):
            pixels=metric['bound_pixels']
            if type(pixels) not in (int,float) or not math.isfinite(pixels) or pixels<0:
                raise LayoutUnavailable('Invalid subtitle glyph metrics')
            row={'subtitle_index':index,'line_index':line_index,'at':at,'text':text,**metric,
                 'safe_width_pixels':round(safe_width,3),'canvas_width_pixels':round(canvas_width,3),
                 'status':'within_bound'}
            minimum=metric.get('minimum_pixels',pixels)
            if type(minimum) not in (int,float) or not math.isfinite(minimum) or not 0<=minimum<=pixels:
                raise LayoutUnavailable('Invalid minimum subtitle glyph metrics')
            if pixels>safe_width:
                if index in observed:
                    row.update(status='observed_fits',visual_observation=observed[index])
                else:
                    row['status']='overwidth' if minimum>canvas_width else 'needs_visualcheck'
            rows.append(row)
            if row['status'] in ('overwidth','needs_visualcheck'):
                confirmed=row['status']=='overwidth'
                issues.append({'code':'subtitle_layout_overwidth' if confirmed else 'subtitle_layout_near_edge',
                    'severity':'error' if confirmed else 'pending','subtitle_index':index,'line_index':line_index,
                    'at':at,'minimum_pixels':minimum,'bound_pixels':pixels,'safe_width_pixels':round(safe_width,3),
                    'canvas_width_pixels':round(canvas_width,3),
                    'message':f'Subtitle glyph width range {minimum:.1f}–{pixels:.1f}px; safe area {safe_width:.1f}px, canvas {canvas_width:.1f}px; '+
                    ('reflow at semantic boundaries or split on verified word timing' if confirmed else 'conservative near-edge estimate needs an affected-frame observation, not automatic text or timing changes')})
        return {'schema_version':1,'status':'invalid' if any(i['severity']=='error' for i in issues) else 'pending' if issues else 'verified_bounds','issues':issues,'lines':rows,
                'checked_lines':len(rows),'style':style,'font_sha256':font_hash,'safe_width_fraction':SAFE_WIDTH_FRACTION,
                'resolve_render_verified':False,'meaning':'Conservative unchanged-style glyph width bound; not native render approval'}
    except (LayoutUnavailable,OSError,ValueError,TypeError,KeyError,AttributeError,struct.error,zipfile.BadZipFile) as error:
        return {'status':'pending','issues':[{'code':'subtitle_layout_unverified','severity':'pending','message':str(error)}],
                'lines':rows,'checked_lines':len(rows),'resolve_render_verified':False}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args(argv)
    report=inspect_subtitle_layout(json.loads(args.plan.read_text(encoding='utf-8-sig')))
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'checked_lines':report['checked_lines'],
                     'issues':len(report['issues']),'report':str(args.report.resolve())},ensure_ascii=True))
    return 2 if report['status']=='invalid' else 0

if __name__=='__main__':raise SystemExit(main())
