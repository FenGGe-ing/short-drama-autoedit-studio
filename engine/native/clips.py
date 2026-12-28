"""Conform source ranges for independently editable picture, dialogue, score and SRT."""
import math
import os
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
import wave
import json

import resolve_edit as redit
from .state import check
if __package__=='native':
    from audio_track_contract import (LIBRARY_TRACKS,SOURCE_ROLE,SOURCE_TRACKS,TAIL_FREEZE_FRAMES,
        TRANSITION_EDGES,audio_role,checked_transitions,dialogue_layout,fixed_layout,native_layout,
        original_tracks,role_tracks,fit_music_fades)
else:
    from ..audio_track_contract import (LIBRARY_TRACKS,SOURCE_ROLE,SOURCE_TRACKS,TAIL_FREEZE_FRAMES,
        TRANSITION_EDGES,audio_role,checked_transitions,dialogue_layout,fixed_layout,native_layout,
        original_tracks,role_tracks,fit_music_fades)


def file_key(path):
    return os.path.normcase(str(Path(path).resolve()))


@lru_cache(maxsize=128)
def _library_checks(project_uid,timeline_uid):
    # Shared by repeated trims, save/readback and DRP checks of one write.
    # A new worker re-hashes the selected sources when resuming a journal.
    return {}


def _verify_library_file(path,proof):
    if __package__=='native':
        from library_selection import verify_sha256
    else:
        from ..library_selection import verify_sha256
    checked=_library_checks(proof['project_uid'],proof['timeline_uid'])
    try:
        verify_sha256(path,proof['sha256'],checked=checked)
    except ValueError as error:
        raise RuntimeError(str(error)) from error


def _library_original(spec):
    # A legacy rendered WAV may carry the digest of the recording it came
    # from. That digest cannot identify the independently rendered file.
    return 'library_sha256' in spec and (spec.get('music_reference')=='original'
                                         or spec.get('sfx_reference')=='original')


def library_identities(specs,project_uid,timeline_uid):
    """Bind selected, digest-bearing originals to this write, before media import."""
    result={}
    for spec in specs:
        if not _library_original(spec):
            continue
        role=spec.get('role')
        check(project_uid and timeline_uid and role in ('music','sfx') and spec.get(role+'_reference')=='original',
              '虚拟库引用缺少工程、时间线或原件类型')
        check(all(isinstance(spec.get(k),(str,Path)) and Path(spec[k]).is_absolute()
                  for k in ('path','library_source')) and file_key(spec['path'])==file_key(spec['library_source']),
              '虚拟库原件和实际导入路径不一致')
        digest=spec['library_sha256']
        if 'sfx_source_version' in spec:
            version=spec['sfx_source_version']
            check(isinstance(version,dict) and str(version.get('sha256','')).lower()==digest,
                  '音效原件的版本摘要与虚拟库不一致')
        key=file_key(spec['path'])
        proof=dict(project_uid=project_uid,timeline_uid=timeline_uid,sha256=digest)
        if key in result:
            check(result[key]==proof,'同一素材路径包含不同的虚拟库原件摘要')
        else:
            _verify_library_file(spec['path'],proof)
            result[key]=proof
    return result


def verify_library_media(media,path,proof,*,project_uid=None,remap=None,readback=False):
    """Resolve can renumber media in a *different* project imported from DRP."""
    actual=media.GetClipProperty('File Path') if media else None
    check(actual and Path(actual).is_absolute() and file_key(actual)==file_key(path),
          '虚拟库原件的媒体路径不符')
    uid=check(media.GetUniqueId(),'虚拟库原件缺少媒体池身份')
    expected=check(proof.get('media_uid'),'虚拟库原件缺少导入身份')
    if project_uid and project_uid!=proof['project_uid'] and remap is not None:
        # Both directions matter. Reused trims may not split into different
        # items, nor may different recordings collapse onto one media ID.
        check(remap.setdefault(('source',expected),uid)==uid and remap.setdefault(('import',uid),expected)==expected,
              '回导后虚拟库原件的媒体池身份无法一一对应')
    else:
        check(uid==expected,'虚拟库原件的媒体池身份已变化')
    if readback:
        # A shorter Media Pool subclip can have exactly the same path and
        # bytes as the original. Check its native clock and full duration.
        from native_media_preflight import _source_facts
        props=media.GetClipProperty()
        source=_source_facts(props)
        check((not props.get('File Path') or file_key(props['File Path'])==file_key(path))
              and source['media_kind']=='audio' and source['start']==0
              and source['fps']==proof['fps'] and source['out']==proof['out'],
              '虚拟库原件的媒体路径、帧率或完整时长已变化')
    _verify_library_file(actual,proof)


def source_frame(seconds,rate):
    n=float(seconds)
    check(math.isfinite(n) and n>=0, "Invalid seconds")
    return math.floor(Fraction(str(seconds))*Fraction(str(rate))+Fraction(1,2))


def _conform_rate(source, spec):
    """Reconcile abbreviated NTSC video labels with the measured source clock."""
    rate=source['fps']
    if source.get('media_kind')=='video':
        numerator={23.976:24000,29.97:30000,47.952:48000,59.94:60000,119.88:120000}.get(rate)
        measured=spec.get('source_fps')
        if numerator and type(measured) in (float,int):
            exact=numerator/1001
            # A true 29.97 source is distinct from a 30000/1001 source. Do
            # not infer a new timebase from a display label alone.
            if abs(measured-exact)<1e-9:
                return exact
    return rate


def audio_window(row):
    window=dict(role=row['role'],track_index=row['track'],start_frame=row['at'],
                end_frame=row['at']+row['duration'],path=row['path'],
                **{key:row[key] for key in (*TRANSITION_EDGES,'native_fades','source_cut_fade_out','display_name','metered_gain_db','library_identity')
                   if key in row})
    if 'gain_envelope' in row:
        check(row['role']=='配乐','只有新增配乐能写入音量关键帧')
        window.update(gain_envelope=row['gain_envelope'],gain_db=row['gain_db'],
                      source_fps=row['source_fps'],source_frames=[row['in'],row['out']])
    if row.get('sfx_reference')=='original':
        # A single source can supply several different sounds at the same
        # duration. Path and record time alone cannot prove the right trim.
        window.update(sfx_reference='original',gain_db=row['gain_db'],source_fps=row['source_fps'],
                      source_frames=[row['in'],row['out']])
        if 'sfx_readback_frames' in row:
            window['sfx_readback_frames']=row['sfx_readback_frames']
    return window


def check_original_effect(spec):
    """Check the 25 fps selection before using a shared library asset."""
    if spec.get('sfx_reference')!='original':
        return
    check(spec.get('role')=='sfx' and not spec.get('music_reference')
          and not any(k in spec for k in (*TRANSITION_EDGES,'closing_fade','ending_music')),
          '原文件音效不能带有配乐或转场标记')
    check(all(isinstance(spec.get(k),(str,Path)) and Path(spec[k]).is_absolute()
              for k in ('path','library_source')) and Path(spec['path'])==Path(spec['library_source']),
          '音效必须直接引用素材库原文件的绝对路径')
    for edge in ('in','out'):
        value=spec.get(f'source_{edge}_s')
        original=spec.get(f'library_source_{edge}_s')
        check(all(type(n) in (int,float) and math.isfinite(n) and n>=0 and abs(n*25-round(n*25))<1e-5
                  for n in (value,original)) and round(value*25)==round(original*25),
              '音效源入出点必须与素材库选段一致并对齐 25 帧时间基')
    start=spec.get('record_start_s')
    check(type(start) in (int,float) and math.isfinite(start) and start>=0 and abs(start*25-round(start*25))<1e-5,
          '原文件音效起点须对齐 25 帧时间基')
    length=spec.get('record_length_frames')
    check(type(length) is int and length>0
          and round(spec['source_out_s']*25)-round(spec['source_in_s']*25)==length,
          '音效原文件选段与计划时长不符')
    gain=spec.get('gain_db')
    check(type(gain) in (int,float) and -100<=gain<=30,'音效原文件片段需要有效的可编辑增益')


def add_effect_fades(row, spec, length, timeline_fps=25):
    """Keep a standalone effect's tail duration independent of its attack position."""
    check(not any(edge in spec for edge in TRANSITION_EDGES),'素材库音频的原生转场仅用于配乐')
    if 'native_fades' not in spec:
        return
    fades=spec['native_fades']
    check(audio_role(spec['role'])=='音效' and spec.get('music_reference')!='original'
          and isinstance(fades,dict) and set(fades)=={'fade_in','fade_out'}
          and type(fades['fade_in']) is int and fades['fade_in']>=0
          and (fades['fade_in']==0 or spec.get('sfx_reference')=='original')
          and type(fades['fade_out']) is int and fades['fade_out']>0
          and type(length) is int and sum(fades.values())<length,
          '独立音效淡化须为整数帧，保留正数淡出和至少一帧原声，仅原文件音效支持淡入')
    check(row['duration']>1,'音效换算后没有足够帧数保留起音和淡出')
    # Quantize once at the destination rate, leaving at least one unfaded frame.
    lead=round(Fraction(fades['fade_in'],25)*timeline_fps)
    lead=min(row['duration']-2,max(int(fades['fade_in']>0),lead))
    tail=round(Fraction(fades['fade_out'],25)*timeline_fps)
    row['native_fades']=dict(fade_in=lead,fade_out=max(1,min(row['duration']-1-lead,tail)))


def library_row(spec, source, track, at, duration, *, timeline_fps=25):
    """Map an editable standalone audio range to its native media coordinates."""
    check_original_effect(spec)
    rate=source.get('fps')
    check(source.get('media_kind')=='audio' and type(rate) in (int,float,Fraction) and math.isfinite(rate)
          and rate>0 and source.get('start') is not None and source.get('out') is not None,
          '无法核实音频文件的原生长度：'+str(spec['path']))
    first=source['start']+source_frame(spec['source_in_s'],rate)
    last=source['start']+source_frame(spec['source_out_s'],rate)
    compatible=round((last-first)*float(timeline_fps)/rate)
    check(source['start']<=first<last<=source['out'] and duration>0 and abs(compatible-duration)<=2,
          f'音频原文件可用区间与计划不符：{spec["path"]} {first}:{last}，计划 {duration} 帧')
    if spec.get('sfx_reference')=='original':
        # Native coordinates and the measured file duration are independent
        # limits. Do not round a short file up to the duration of the plan.
        seconds=source.get('file_duration_s')
        # On a different clock the selection's last boundary is pinned to
        # the native end. At 60 fps it can be two ticks off a rounded length.
        check(not source.get('conflicting_bounds') and (seconds is None or spec['source_out_s']<=seconds+1e-6)
              and type(duration) is int and (timeline_fps!=25 or duration==spec['record_length_frames']),
              '音效选段超出原文件或与时间线帧数不符')
    elif spec.get('music_reference')=='original':
        check(file_key(spec['library_source'])==file_key(spec['path']) and all(
              abs(spec[f'source_{edge}_s']-spec[f'library_source_{edge}_s'])<1e-6 for edge in ('in','out')),
              '原曲时间线片段必须直接引用完整原曲及其入出点')
    row=dict(kind='audio',track=track,at=at,duration=duration,path=str(Path(spec['path']).resolve()),
             source_fps=rate,timeline_fps=float(timeline_fps),gain_db=spec.get('gain_db'),
             **{'in':first,'out':last})
    if 'gain_envelope' in spec:
        check(spec.get('music_reference')=='original' and spec.get('role')=='music'
              and timeline_fps==rate==25 and last-first==duration,
              '只有 25 帧原曲才能使用音量关键帧')
        row['gain_envelope']=spec['gain_envelope']
    if spec.get('sfx_reference')=='original':
        row['sfx_reference']='original'
    if _library_original(spec):
        proof=source.get('library_identity')
        check(proof and proof.get('media_uid') and proof['sha256']==spec['library_sha256'],
              '虚拟库选段缺少已核实的原件或媒体池身份')
        row['library_identity']=proof
    return row


def add_rows(plan, metadata, *, selected_effects=None, skipped_effects=()):
    rows=[]
    offset=0
    names=role_tracks(plan)
    fixed=fixed_layout(plan)
    editable=native_layout(plan)
    originals=original_tracks(plan)
    boundaries=[]
    def add(spec,kind,track,at):
        key=file_key(spec["path"])
        source=metadata[key]
        rate=_conform_rate(source,spec)
        nominal=spec.get("source_fps")
        planned_rate=None
        if nominal is not None and (kind=="video" or source.get("media_kind")=="video"):
            from native_media_preflight import _rate
            planned_rate=_rate(nominal)
            native_rate=_rate(rate)
            # Same label precision as native media preflight. Keep old duration-
            # derived estimates only when they select the same actual frames.
            check(planned_rate and native_rate and abs(planned_rate-native_rate)<Fraction(1,1000),
                  f"计划源帧率与原生素材不符：{nominal} / {rate}，{key}")
        first=source["start"]+source_frame(spec["source_in_s"],rate)
        last=source["start"]+source_frame(spec["source_out_s"],rate)
        check(source["start"]<=first<last<=source["out"], f"Invalid addressable range for {key}: {first}:{last} vs {source}")
        duration=math.floor((last-first)*25/rate+1e-7)
        row={"kind":kind,"track":track,"at":at,"duration":duration,"in":first,"out":last,
             "path":str(Path(spec["path"]).resolve()),"source_fps":rate,
             "gain_db":spec.get("gain_db") if kind=="audio" else None}
        if planned_rate is not None:
            if planned_rate!=native_rate:
                check(first-source["start"]==source_frame(spec["source_in_s"],planned_rate)
                      and last-source["start"]==source_frame(spec["source_out_s"],planned_rate),
                      f"计划源帧率与原生素材的入出帧不同：{nominal} / {rate}，{key}")
            row["planned_source_fps"]=nominal
        check(duration>0,"Empty native window")
        rows.append(row)
        return row
    for spec in plan["segments"]:
        v=add(spec,"video",1,offset)
        if "record_start_s" in spec:
            check(source_frame(spec["record_start_s"],25)==offset,"画面计划的剪点和源帧换算不同")
        if "record_length_frames" in spec:
            check(spec["record_length_frames"]==v["duration"],"画面计划与素材原生时长不同")
        boundaries.append([v,None])
        offset+=v["duration"]
    # Legacy plans carry synchronous sound on the picture; new plans can cut source audio and V1
    # independently. Link only items that actually share an entire source and record range.
    if "dialogue_segments" in plan:
        dialogue=[(source_frame(s["record_start_s"],25),s) for s in plan["dialogue_segments"]]
    else:
        dialogue=[(pair[0]["at"],s) for pair,s in zip(boundaries,plan["segments"]) if s.get("has_audio",True)]
    picture_at={pair[0]["at"]:pair for pair in boundaries}
    dialogue_end=0
    source_windows=[]
    for at,spec in sorted(dialogue,key=lambda item:item[0]):
        if spec.get('dialogue_normalization'):
            from dialogue_loudness import verify_spec
            verify_spec(spec)
        original=dict(spec,gain_db=spec.get("gain_db",spec.get("original_gain_db",plan.get("original_gain_db"))))
        track=spec.get('track',originals[0]) if fixed else originals[0]
        check(track in originals,'同期声音轨不属于视频素材音频轨')
        sound=add(original,"audio",track,at)
        if editable:
            sound['role']=SOURCE_ROLE
            sound.update({key:spec[key] for key in (*TRANSITION_EDGES,'native_fades','source_cut_fade_out') if key in spec})
        if spec.get('dialogue_normalization'):
            sound['dialogue_normalization']=spec['dialogue_normalization']
        if 'voice_isolation' in spec:
            isolation=spec['voice_isolation']
            check(isinstance(isolation,dict),'人声分离设置须包含启用状态和强度')
            sound['voice_isolation']=check(
                voice_isolation_values(isolation.get('enabled'),isolation.get('amount')),
                '人声分离设置须包含启用状态和 0–100 的整数强度')
        check(spec.get("has_audio",True) and (editable or at>=dialogue_end),"同期声重叠或来自无声素材")
        if "record_length_frames" in spec:
            check(spec["record_length_frames"]==sound["duration"],"同期声计划与素材原生时长不同")
        dialogue_end=at+sound["duration"]
        check(dialogue_end<=offset,"同期声延伸到剧情画面之外")
        if editable:
            source_windows.append(audio_window(sound))
        pair=picture_at.get(at)
        if pair and all(pair[0][key]==sound[key] for key in ("path","in","out","duration")):
            pair[1]=sound
    music_windows=[]
    if editable:
        assignments,_=dialogue_layout(source_windows)
        check([row['track_index'] for row in source_windows]==assignments,'原生同期声切点与分轨计划不符')
    ends={}
    for index,spec in enumerate(plan.get("audio",[])):
        if index in skipped_effects:
            check(spec.get('role')=='sfx' and spec.get('sfx_reference')=='original','只有原文件音效允许缺省')
            continue
        # Preserve the accepted plan's track mapping and effect indices even
        # when some deferred cues were rejected before importing their media.
        if (selected_effects is not None and spec.get('requires_isolated_a1_check')
                and index not in selected_effects):
            continue
        role=audio_role(spec['role'])
        at=source_frame(spec["record_start_s"],25)
        allowed=LIBRARY_TRACKS.get(role,()) if fixed else (names[role],)
        track=spec.get('track') if fixed else names[role]
        if fixed or 'audio' in plan.get('track_names',{}):
            check(spec.get('track') in allowed,'音频片段轨号与已接受计划不符')
        if spec.get('music_reference')=='original' or spec.get('sfx_reference')=='original':
            s=library_row(spec,metadata[file_key(spec['path'])],track,at,spec.get('record_length_frames'))
            rows.append(s)
        else:
            s=add(spec,"audio",track,at)
        if editable or s.get('sfx_reference')=='original':
            if 'record_length_frames' in spec:
                check(spec['record_length_frames']==s['duration'],'音频计划与素材原生时长不同')
            s['role']=role
            if role=='配乐':
                spec=fit_music_fades(spec,s['duration'])
                s.update({key:spec[key] for key in (*TRANSITION_EDGES,'native_fades') if key in spec})
            else:
                add_effect_fades(s,spec,s['duration'])
            if 'display_name' in spec:
                label=spec['display_name']
                check(role in ('音效','环境声') and isinstance(label,str) and bool(label)
                      and label==label.strip() and label.isprintable(),
                      '音效标签须为非空的单行可显示文字')
                s['display_name']=label
        if spec.get('requires_isolated_a1_check') is True:
            s['isolated_sfx_index']=index
        if role in ('音效','环境声') and spec.get('sfx_peak_profile'):
            s['sfx_peak_index']=index
        if role=="配乐":
            s["score"]={key:spec[key] for key in ("library_source","library_in_s","library_out_s",
                        "library_source_in_s","library_source_out_s","emotion","trigger_line",
                        "score_kind","scene_intensity","section_indexes","arc","score_cue","music_reference",
                        "closing_fade_reason") if key in spec}
            for old,new in [('library_in_s','library_source_in_s'),('library_out_s','library_source_out_s')]:
                if old in spec and new in spec:
                    check(abs(float(spec[old])-float(spec[new]))<1e-6,'配乐源曲起止位置记录不一致')
                if new in spec:
                    s['score'].setdefault(old,spec[new])
                elif old in spec:
                    s['score'][new]=spec[old]
        closing=spec.get('closing_fade')
        end=s['at']+s['duration']
        if closing is None:
            ending=spec.get('music_reference')=='original' and spec.get('ending_music') is True
            if ending:
                check(role=='配乐' and any(other.get('score_cue')==spec.get('score_cue') and other.get('closing_fade')
                                            for other in plan['audio']),'片尾配乐缺少对应的尾淡段')
            check(end<=offset+(TAIL_FREEZE_FRAMES if ending else 0),'普通音频片段超出正片')
        else:
            check(role=='配乐' and isinstance(closing,dict) and end==offset+TAIL_FREEZE_FRAMES
                  and closing.get('end_frame')==end and type(closing.get('start_frame')) is int
                  and s['at']<=closing['start_frame']<end,
                  '末首配乐须在含尾帧的画面末帧完成淡出')
            fade=end-closing['start_frame']
            if editable:
                check(isinstance(s.get('native_fades'),dict) and s['native_fades'].get('fade_out')==fade
                      and 'transition_out' not in s,'末首配乐的原生尾淡须和尾帧范围一致')
            if not editable or 'fade_out_s' in spec:
                check(source_frame(spec.get('fade_out_s',0),25)==fade,'末首配乐的尾淡时长与尾帧范围不符')
            s['score'].update(closing_fade=closing,fade_out_s=fade/25 if editable else spec['fade_out_s'])
        for lo,hi in ends.get(track,[]):
            check(s['at']>=hi or end<=lo,'同一音轨上的片段发生重叠')
        ends.setdefault(track,[]).append((s['at'],end))
        if editable and role=='配乐':
            music_windows.append(audio_window(s))
    if editable:
        checked_transitions(music_windows,'配乐')
    subtitles=[]
    for sub in plan.get("subtitles",[]):
        start=source_frame(sub["start_s"],25); end=source_frame(sub["end_s"],25)
        check(0<=start<end<=offset and str(sub["text"]).strip(),"Invalid subtitle")
        check(not subtitles or start>=subtitles[-1]["end"],"Overlapping subtitles")
        subtitles.append({"start":start,"end":end,"text":sub["text"]})
    return rows,boundaries,names,subtitles


def addressed_item(t,r):
    target = t.GetStartFrame() + r["at"]
    for x in t.GetItemListInTrack(r["kind"],r["track"]) or []:
        if x.GetStart() == target:
            return x
    return None


def row_address(row):
    return row['kind'], row['track'], row['at']


def index_track_items(timeline, rows):
    """Read one fresh index for a phase without clip insertion or trimming."""
    origin = timeline.GetStartFrame()
    tracks = {(row['kind'], row['track']) for row in rows}
    items = {}
    for kind, track in sorted(tracks):
        for item in timeline.GetItemListInTrack(kind, track) or []:
            address = kind, track, item.GetStart() - origin
            items.setdefault(address, item)
    return items


def full_pcm_window(row, source):
    """Prove this is the entire standalone WAV from independent sample metadata."""
    if row.get('sfx_reference')=='original':
        return False
    if not (source.get("media_kind")=="audio" and str(row["path"]).lower().endswith(".wav") and
             row["in"]==source["start"]==0 and row["out"]==source["out"]):
        return False
    try:
        with wave.open(row["path"],"rb") as wav:
            frames=Fraction(wav.getnframes(),wav.getframerate())*Fraction(str(row.get('timeline_fps',25)))
            return abs(frames-row['duration'])<Fraction(1,2) if 'timeline_fps' in row else frames==row['duration']
    except (wave.Error, EOFError):
        return False


def audio_gain(x):
    """Read the actual clip gain across Resolve SDK property interfaces."""
    for method,args in (("GetProperty",("AudioVolume",)),("GetProperties",()),("GetProperty",())):
        try:
            value=getattr(x,method)(*args)
            if isinstance(value,dict): value=value.get("AudioVolume")
            if value is not None and not isinstance(value,bool): return float(value)
        except (AttributeError,TypeError,ValueError,RuntimeError):
            pass
    return None


def apply_audio_gain(x,target):
    """Setter status varies by SDK; verified readback is the acceptance condition."""
    target=float(target)
    check(math.isfinite(target) and -100<=target<=30,'Requested clip gain is outside the verified -100..30 dB range')
    def matches():
        actual=audio_gain(x)
        return actual is not None and abs(actual-target)<.02
    if matches(): return
    for method,args in (("SetProperty",("AudioVolume",target)),
                        ("SetProperties",("AudioVolume",target)),
                        ("SetProperties",({"AudioVolume":target},))):
        try:
            getattr(x,method)(*args)
        except (AttributeError,TypeError,ValueError,RuntimeError):
            pass
        if matches(): return
    check(False,f"无法确认片段音量：要求 {target} dB，原生读回 {audio_gain(x)}；请更新达芬奇后重新尝试本集")


def read_native_fades(item):
    try:
        raw=item.GetFades()
    except (AttributeError,TypeError,ValueError,RuntimeError):
        return None
    if not isinstance(raw,dict):
        return None
    result={}
    for field,sdk_key in (('fade_in','FadeIn'),('fade_out','FadeOut')):
        value=raw.get(sdk_key)
        if (type(value) not in (int,float) or not math.isfinite(value)
                or value<0 or abs(value-round(value))>=.01):
            return None
        result[field]=round(value)
    return result


def _live_effect_source(item):
    from native_media_preflight import _source_facts
    source=_source_facts(item.GetMediaPoolItem().GetClipProperty())
    check(source.get('media_kind')=='audio' and source.get('start') is not None and source.get('out') is not None,
          '无法复核音效原文件的物理范围')
    return source


def _check_effect_trim(row, source, bounds):
    """Bind the first half-open SDK readback to this occurrence, not just its file."""
    first,last=row['source_frames'] if 'source_frames' in row else (row['in'],row['out'])
    check(source.get('media_kind')=='audio' and not source.get('conflicting_bounds')
          and source.get('fps')==row['source_fps'] and source['start']<=first<last<=source['out'],
          '音效原文件的媒体类型、帧率或范围已变化')
    actual=[bounds['start'],bounds['end_exclusive']]
    # Audio endpoint rounding can differ by one native tick, just as for an
    # original song. Never reinterpret a trimmed attack as the file head.
    check(abs(actual[0]-first)<=1 and abs(actual[1]-last)<=1
          and (actual[0]==source['start'])==(first==source['start']),
          f'音效原文件的入出点与计划不符，计划 {first}:{last}，读回 {actual}')
    if 'sfx_readback_frames' in row:
        check(row['sfx_readback_frames']==actual,'音效原文件入出点与首次写入的读回不同')


def observed_audio_fields(item, row):
    observed={}
    if row.get('sfx_reference')=='original' and 'track_index' in row:
        # Re-open and re-import use the compact native_audio_plan evidence.
        # Resolve may give imported media new IDs. Verify its path (caller),
        # live source clock, trim and gain instead of persisting session IDs.
        check('source_frames' in row and row['role']=='音效','原文件音效复核缺少剪点证据')
        source=_live_effect_source(item)
        bounds=redit.checked_physical_source_bounds(item,source)
        _check_effect_trim(row,source,bounds)
        gain=audio_gain(item)
        check(gain is not None and abs(gain-row['gain_db'])<.02,'音效原文件片段的增益读回不符')
        _check_normal_speed(item)
    if 'metered_gain_db' in row:
        actual=audio_gain(item)
        check(actual is not None and abs(actual-row['metered_gain_db'])<.02,'音效原生校准增益读回不符')
        observed['metered_gain_db']=actual
    if 'native_fades' in row:
        fades=read_native_fades(item)
        expected=row.get('fade_review',{}).get('observed',row['native_fades'])
        check(fades==expected,
              f"达芬奇原生淡化读回与计划不同，要求 {expected}，读回 {fades}")
        observed['native_fades']=fades
    if 'display_name' in row:
        label=item.GetName()
        check(label==row['display_name'],f"达芬奇音效标签读回与计划不同，要求 {row['display_name']}，读回 {label}")
        observed['display_name']=label
    return observed


def apply_audio_fields(item, row, *, allow_fade_review=False):
    if 'native_fades' in row and read_native_fades(item)!=row['native_fades']:
        gain=audio_gain(item)
        requested=row['native_fades']
        try:
            redit.apply_checked_fades(item,requested)
        except (AttributeError,TypeError,ValueError,RuntimeError) as error:
            actual=read_native_fades(item)
            if actual is None:
                raise RuntimeError('无法写入并核对片段原生淡化，达芬奇未返回可核对的淡化帧数') from error
            if actual!=requested:
                # Only a stand-alone copy may keep a bounded fader discrepancy.
                # The exact observed pair is rechecked after commit and after save.
                # Two aligned copies of one music excerpt would sum in phase
                # if either side of a level ramp lost its complementary fade.
                shortened_ramp = any(
                    (row.get(edge) or {}).get('id','').startswith('body-') and actual[field]!=requested[field]
                    for edge,field in (('transition_in','fade_in'),('transition_out','fade_out')))
                if (not allow_fade_review or shortened_ramp or row.get('role') not in ('配乐','音效')
                        or sum(actual.values())>row['duration']
                        or any(actual[k]>requested[k] for k in actual)):
                    raise RuntimeError(f'片段原生淡化未通过核对，计划 {requested}，实际 {actual}') from error
                row['fade_review']=dict(requested=dict(requested),observed=actual)
        # Resolve only serializes these audio fader edits after an audio property write.
        # Submit the current gain again to preserve both the fades and the mix level.
        check(gain is not None and -100<=gain<=30,'无法读取用于保存原生淡化的片段音量')
        try:
            committed=item.SetProperties({'AudioVolume':gain})
        except (AttributeError,TypeError,ValueError,RuntimeError) as error:
            raise RuntimeError('达芬奇无法提交片段原生淡化的音频属性') from error
        actual=audio_gain(item)
        check(committed and actual is not None and abs(actual-gain)<.02,
              '达芬奇未能在保持片段音量的情况下提交原生淡化')
    if 'display_name' in row and item.GetName()!=row['display_name']:
        try:
            item.SetName(row['display_name'])
        except (AttributeError,TypeError,ValueError,RuntimeError) as error:
            raise RuntimeError('达芬奇无法写入音效片段名称，请使用支持该接口的本机达芬奇') from error


def voice_isolation_values(enabled,amount):
    if type(enabled) is bool and type(amount) in (int,float) and amount in range(101):
        return dict(enabled=enabled,amount=int(amount))
    return None


def read_voice_isolation(item, properties=None):
    """Read clip-level Voice Isolation on the active timeline."""
    try:
        raw=item.GetVoiceIsolationState()
    except (AttributeError,TypeError,ValueError,RuntimeError):
        raw=None
    if isinstance(raw,dict):
        state=voice_isolation_values(raw.get('isEnabled'),raw.get('amount'))
        if state is not None:
            return state
    if isinstance(properties,dict):
        return voice_isolation_values(properties.get('AudioVoiceIsolationEnabled'),
                                      properties.get('AudioVoiceIsolationAmount'))
    if properties is None:
        for method in ('GetProperties','GetProperty'):
            try:
                raw=getattr(item,method)()
            except (AttributeError,TypeError,ValueError,RuntimeError):
                continue
            if isinstance(raw,dict):
                state=voice_isolation_values(raw.get('AudioVoiceIsolationEnabled'),raw.get('AudioVoiceIsolationAmount'))
                if state is not None:
                    return state
    return None


def set_voice_isolation(item,setting):
    setter=getattr(item,'SetVoiceIsolationState',None)
    check(callable(setter),'当前达芬奇无法设置片段级 AI 人声分离，请使用支持该功能的达芬奇 Studio')
    try:
        setter(dict(isEnabled=setting['enabled'],amount=setting['amount']))
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:
        raise RuntimeError('达芬奇无法设置片段级 AI 人声分离，请核对 Studio 版本') from error


def verify_voice_isolation(item,setting):
    actual=read_voice_isolation(item)
    check(actual==setting,f'片段级 AI 人声分离读回与计划不同，要求 {setting}，达芬奇读回 {actual}')
    return actual


def dialogue_isolation(row):
    setting=row.get('voice_isolation')
    if setting is not None:
        check(row['kind']=='audio' and row['track'] in SOURCE_TRACKS,'片段级 AI 人声分离仅用于视频素材音频轨')
    return setting


def verify_dialogue_route(x,receipt,voice_isolation_enabled=False):
    expected=receipt['source_measurement']['channels']
    try:
        raw=x.GetSourceAudioChannelMapping()
        check(isinstance(raw,str) and raw,'当前达芬奇无法读取人声声道映射，本集增益未验收；请更新达芬奇后重新分析并重试')
        mapping=json.loads(raw)
        props=None
        for method in ('GetProperty','GetProperties'):
            try:props=getattr(x,method)()
            except (AttributeError,TypeError):continue
            if isinstance(props,dict):break
        check(isinstance(mapping,dict) and isinstance(props,dict),'当前达芬奇无法读回人声声道或音量状态；请更新后重试')
    except (AttributeError,TypeError,ValueError) as error:
        raise RuntimeError('当前达芬奇无法读取人声声道映射，本集增益未验收；请更新达芬奇后重新分析并重试') from error
    routes_value=mapping.get('track_mapping',{})
    check(isinstance(routes_value,dict),'达芬奇返回的人声声道映射格式不支持，请更新达芬奇后重试')
    routes=list(routes_value.values())
    check(mapping.get('embedded_audio_channels')==expected and not mapping.get('linked_audio') and len(routes)==1
          and isinstance(routes[0],dict) and routes[0].get('channel_idx')==list(range(1,expected+1)) and routes[0].get('mute') is False
          and routes[0].get('type')==('mono' if expected==1 else 'stereo'),
          '人声原生声道映射与响度计量不同，本集增益未验收；请核对素材声道属性后重新分析')
    pan=props.get('AudioPan',0)
    check(props.get('AudioVolumeEnabled') is True and isinstance(pan,(int,float)) and abs(pan)<.001
          and not props.get('AudioDialogueLevelerEnabled')
          and (voice_isolation_enabled or not props.get('AudioVoiceIsolationEnabled')),
          '人声存在未计入测量的原生效果或声像设置，本集增益未验收；请核对音量、声像和人声效果')


def _check_normal_speed(item):
    speed=item.GetSpeed()
    check(isinstance(speed,dict) and speed.get("Percentage")==100
          and not speed.get("Reverse") and not speed.get("FreezeFrame"),"Timeline item is retimed")


def validate(x,t,r,src):
    media=x.GetMediaPoolItem()
    if 'library_identity' in r:
        verify_library_media(media,r['path'],r['library_identity'],readback=True)
    else:
        check(file_key(media.GetClipProperty("File Path"))==file_key(r["path"]),"Wrong source identity")
    start = x.GetStart()
    check(start-t.GetStartFrame()==r["at"],"Record start differs")
    check(x.GetEnd()-start==r["duration"],f"Timeline duration differs {r}")
    if 'timeline_fps' in r and callable(getattr(x,'GetTrackTypeAndIndex',None)):
        track=x.GetTrackTypeAndIndex()
        check(isinstance(track,(list,tuple)) and len(track)==2 and str(track[0]).casefold()==r['kind']
              and track[1]==r['track'],'新增音频的原生轨号与计划不一致')
    # The source media kind governs both V1 and its embedded audio. The
    # independent 25 fps template check runs before building these rows.
    if r.get('sfx_reference')=='original' and 'sfx_media_uid' in r:
        check(x.GetMediaPoolItem().GetUniqueId()==r['sfx_media_uid'],'音效原文件的媒体身份已变化')
        src=_live_effect_source(x)
    bounds=redit.checked_physical_source_bounds(x,src,segment=r,timeline_fps=r.get('timeline_fps',25))
    if bounds.get('mixed_rate_boundary'):
        check(redit.is_output_fps25(redit.timeline_frame_rate(t)),
              '源片边界复核时，时间线帧率与原剪辑不同')
    if r.get('sfx_reference')=='original':
        _check_effect_trim(r,src,bounds)
    elif full_pcm_window(r,src):
        # The Resolve SDK can report a frame-derived end for long audio that differs
        # from the sample boundary (e.g. 1845 instead of 1847 for 3,546,240 samples).
        # Whole-file insertion specifies no source trim. Verify using the native
        # trim handles and subframe timeline duration in addition to physical samples.
        left,right=x.GetLeftOffset(True),x.GetRightOffset(True)
        duration=x.GetDuration(True)
        check(bounds["start"]==0 and abs(left)<.5 and abs(right)<.5 and abs(duration-r["duration"])<.5,
              f"音频全长与原生剪辑范围不符，左余量 {left}，右余量 {right}，实际时长 {duration}，计划 {r['duration']}")
    else:
        check(abs(bounds["start"]-r["in"])<=1 and abs(bounds["end_inclusive"]+1-r["out"])<=1,
              f"Source endpoints differ materially: {r} vs {bounds}")
    check(x.GetClipEnabled() is True, "Timeline item disabled")
    _check_normal_speed(x)
    if r.get("gain_db") is not None:
        actual=audio_gain(x)
        check(actual is not None and abs(actual-float(r["gain_db"]))<0.02,"Gain readback differs")
    isolation=dialogue_isolation(r)
    if isolation is not None:
        verify_voice_isolation(x,isolation)
    if r.get('dialogue_normalization',{}).get('source_measurement',{}).get('channels') in (1,2):
        verify_dialogue_route(x,r['dialogue_normalization'],bool(isolation and isolation['enabled']))
    observed_audio_fields(x,r)
    return bounds


def _withdraw_rounding_probe(t,item,row,start,guard):
    """A retry may only replace the single, freshly inserted item at this cut."""
    media=item.GetMediaPoolItem()
    path=media.GetClipProperty('File Path') if media else None
    check(path and file_key(path)==file_key(row['path']),'写入返回的素材与计划不符，已停止撤回')
    def at_cut():
        live=t.GetItemListInTrack(row['kind'],row['track'])
        check(live is not None,'无法回读试写片段所在轨道，已停止重试')
        return [entry for entry in live if entry.GetStart()==start]
    matches=at_cut()
    check(len(matches)==1,'无法唯一定位试写片段，已停止撤回')
    if matches[0] is not item:
        uid=item.GetUniqueId()
        check(uid and matches[0].GetUniqueId()==uid,'试写片段身份发生变化，已停止撤回')
    if guard:
        guard()
    check(t.DeleteClips([item],False),"Cannot withdraw this isolated rounding probe")
    if guard:
        guard()
    check(not at_cut(),'试写片段未撤回，已停止重复写入')


def append(t,mp,clip,r,src,*,guard=None,source_edges=None,on_insert=None,allow_fade_review=False):
    def verified(item):
        bounds=validate(item,t,r,src)
        if r.get('sfx_reference')=='original':
            uid=check(clip.GetUniqueId(),'音效原文件没有素材箱身份')
            check(item.GetMediaPoolItem().GetUniqueId()==uid,'写入的音效未引用所选的素材库原文件')
            r.update(sfx_media_uid=uid,sfx_readback_frames=[bounds['start'],bounds['end_exclusive']])
        if source_edges is not None and bounds.get('mixed_rate_boundary'):
            keys=('kind','track','at','duration','path','in','out','source_fps','planned_source_fps')
            source_edges.append(dict(row={key:r[key] for key in keys if key in r},proof=bounds))
        return item

    isolation=dialogue_isolation(r)
    x=addressed_item(t,r)
    if x:
        check(on_insert is None,'副本的目标剪点已被占用，保留现有片段')
        if guard:
            guard()
        return verified(x)
    if 'library_identity' in r:
        verify_library_media(clip,r['path'],r['library_identity'])
    info={"trackIndex":r["track"],"recordFrame":t.GetStartFrame()+r["at"],"mediaPoolItem":clip,
          "mediaType":1 if r["kind"]=="video" else 2,"startFrame":r["in"],"endFrame":r["out"]-1}
    whole=full_pcm_window(r,src)
    if whole:
        info.pop("startFrame")
        info.pop("endFrame")
    for attempt in range(3):
        if guard:
            guard()
        items=check(mp.AppendToTimeline([info]),f"Could not append {r}")
        if guard and on_insert is None:
            guard()
        check(isinstance(items,(list,tuple)) and len(items)==1,'单个剪点返回多个或无法识别的片段，已停止重试')
        x=check(items[0],"No timeline item returned")
        if 'library_identity' in r:
            # Do not touch gain, fades, or a rounding probe on a different item.
            verify_library_media(x.GetMediaPoolItem(),r['path'],r['library_identity'])
        start=x.GetStart()
        check(start==info["recordFrame"],'写入返回的剪点位置与计划不符，已停止重试')
        delta=r["duration"]-(x.GetEnd()-start)
        if on_insert is not None:
            if delta==0:
                on_insert(x)
            if guard:
                guard()
        if delta==0:
            if r.get("gain_db") is not None:
                apply_audio_gain(x,r["gain_db"])
            if isolation is not None:
                set_voice_isolation(x,isolation)
            apply_audio_fields(x,r,allow_fade_review=allow_fade_review)
            return verified(x)
        _withdraw_rounding_probe(t,x,r,start,guard)
        check(not whole,"原生整段音频写入时长与源采样数不符")
        check(attempt<2 and abs(delta)<=2,f"Unusable mixed-FPS conversion: {r}, delta {delta}")
        info["endFrame"],_=redit.checked_rounding_retry_endpoint(info,r,src,delta)


def subtitle_import(mp,t,subs,work,*,guard=None):
    if not subs: return
    if guard:
        guard()
    if (t.GetTrackCount("subtitle") or 0)==0:
        check(t.AddTrack("subtitle"),"Could not create subtitle track")
    if t.GetItemListInTrack("subtitle",1): return
    srt=work/"匹配剧本台词.srt"
    srt.write_text("\n\n".join(f"{n}\n{redit.srt_time(s['start'],25)} --> {redit.srt_time(s['end'],25)}\n{s['text']}" for n,s in enumerate(subs,1))+"\n",encoding="utf-8")
    clip=check(mp.ImportMedia([str(srt)]),"Could not import SRT")[0]
    if guard:
        guard()
    check(mp.AppendToTimeline([{"mediaPoolItem":clip,"trackIndex":1}]),"Could not add SRT")
    if guard:
        guard()
    return clip


