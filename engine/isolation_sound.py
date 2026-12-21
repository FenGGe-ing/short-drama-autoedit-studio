"""Check prospective effects against source windows or an explicitly supplied stem."""

import json
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from audio_mix_preview import (EFFECT_MIX_GUARD_FRAMES, EFFECT_PEAK_DBFS, FPS, RATE, SAMPLES_PER_FRAME,
                               effect_pcm, matching_accent, matching_waveform, measured_accent,
                               metered_effect_gain, metered_effect_window, PERCEPTUAL_PROFILE,
                               original_effect_pcm, source_pcm, stereo_pcm, effect_mix_window as window)
from music_gain import db
from sfx_perception import MIN_PERCEPTUAL_DBFS, MAX_PERCEPTUAL_DBFS
from sfx_rhythm import IMPACTS, family_of
from sfx_spacing import Span, clash, existing_spans, sync_action, protected_ranges, protected_window, track_span


def _peak(data):
    return float(np.max(np.abs(data))) if len(data) else 0.


def _mono8(data):
    return resample_poly(np.asarray(data).mean(axis=1),1,6)


def source_effects(job,work,plan):
    """Resolve deferred cues before insertion, without rendering or mutating the accepted plan."""
    audio=[dict(row) for row in plan.get('audio',())]
    pending={index for index,row in enumerate(audio) if row.get('requires_isolated_a1_check')}
    if not pending:
        return {}
    keep=resolve_isolated_effects(job,work,dict(plan,audio=audio),None,
                                  total_frames=plan['timeline_frames'],use_source=True)
    if not isinstance(keep,set) or not keep<=pending:
        raise ValueError('原声核对返回了未列入计划的音效')
    for index in keep:
        audio[index].pop('requires_isolated_a1_check')
        audio[index]['sfx_mix_reference']='source_windows'
    return {index:audio[index] for index in keep}


def resolve_isolated_effects(job,work,plan,wav,unavailable_reason=None,*,first_frame=0,total_frames=None,use_source=False):
    """Use short local windows for timeline delivery. Only a real stem proves post-isolation levels."""
    if use_source and (wav or first_frame or not total_frames):
        raise ValueError('原声核对需要完整的计划时长和从零起算的素材剪点')
    if use_source:
        from native.state import check_cancel
    dialogue=plan.get('dialogue_segments',())
    reference='原声' if use_source else '隔离后同期声'
    pending=[(index,row) for index,row in enumerate(plan.get('audio',())) if row.get('requires_isolated_a1_check')]
    accepted=set()
    details=[]
    fixed=[other for other in (*plan.get('audio',()),*plan.get('sfx_mix_reference_tracks',()))
           if other.get('role')=='sfx' and not other.get('requires_isolated_a1_check')]
    placed=existing_spans(job)+[track_span(other) for other in fixed]
    protected=protected_ranges(job,plan.get('timeline_frames') or total_frames)
    isolated=None
    if wav:
        try:
            isolated,rate=sf.read(wav,dtype='float32',always_2d=True)
            if rate!=RATE or not np.isfinite(isolated).all():
                raise ValueError('隔离后同期声音频格式无效')
            if total_frames is not None:
                wanted=total_frames*SAMPLES_PER_FRAME
                if abs(len(isolated)-wanted)>SAMPLES_PER_FRAME//2+1:
                    raise ValueError('隔离后同期声长度无法对齐配乐计划')
                isolated=np.pad(isolated[:wanted],((0,max(0,wanted-len(isolated))),(0,0)))
        except (OSError,ValueError,RuntimeError) as error:
            isolated=None
            unavailable_reason=str(error)
    def samples(first,stop):
        if use_source:
            return window(job,dialogue,first,stop)
        return isolated[(first-first_frame)*SAMPLES_PER_FRAME:(stop-first_frame)*SAMPLES_PER_FRAME]

    for index,row in pending:
        if use_source:
            check_cancel(job,work)
        at=round(row['record_start_s']*FPS)
        audit=dict(index=index,type=row.get('event_type','sfx'),frame=row.get('attack_frame',at),
                   display_name=row.get('display_name'),family=row.get('effect_family'),
                   library_source=row.get('library_source'),status='held')
        profile=row.get('sfx_peak_profile')
        target=row.get('sfx_target_dbfs',EFFECT_PEAK_DBFS)
        if profile is not None or 'sfx_target_dbfs' in row:
            audit['sfx_target_dbfs']=target
        if profile is not None:
            audit['sfx_peak_profile']=profile
        details.append(audit)
        if use_source:
            if row.get('source_effect_match') or row.get('isolation_original_effect'):
                audit.update(status='source_retained',reason='原声已有同一录音或动作声，避免叠放。人声分离后请试听。')
                placed.append(track_span(row))
                continue
            if not dialogue:
                audit['reason']='缺少可核对的原声区间'
                continue
        elif isolated is None:
            audit['reason']=unavailable_reason or '隔离后同期声尚无可核对的回读'
            continue
        try:
            if profile==PERCEPTUAL_PROFILE and (type(row.get('sfx_target_dbfs')) not in (int,float)
                                                or not MIN_PERCEPTUAL_DBFS<=target<=MAX_PERCEPTUAL_DBFS):
                raise ValueError('待补音效缺少有效的听感峰值上限')
            extra=effect_pcm(row,job)
            count=len(extra)//SAMPLES_PER_FRAME
            end_frame=total_frames if use_source else first_frame+len(isolated)//SAMPLES_PER_FRAME
            family=row.get('effect_family')
            search=1.50 if family in IMPACTS else .80 if family=='whoosh' else .44
            alternate=row.get('isolation_match_reference')
            padding=round(search*FPS)+2
            lo=max(first_frame,at-padding)
            hi=min(end_frame,at+count+padding)
            if alternate:
                lo=max(first_frame,min(lo,alternate['first']-padding))
                hi=min(end_frame,max(hi,alternate['first']+alternate['frames']+padding))
            if lo>at or hi<at+count:
                raise ValueError('待补音效超出'+reference+'核对区间')
            heard=samples(lo,hi)
            heard8=_mono8(heard)
            reference8=_mono8(extra)
            anchor=row.get('attack_frame',at)
            span=track_span(row)
            proof=matching_accent(heard8,reference8,(at-lo)*8000//FPS,(anchor-at)*8000//FPS,
                                  search_s=search)
            reference_span=span
            if alternate and not (proof and proof['matched']):
                if profile==PERCEPTUAL_PROFILE and row.get('sfx_reference')=='original':
                    start=round(alternate['source_in_s']*RATE)
                    alternate_pcm=original_effect_pcm(job,alternate['path'])[start:start+alternate['frames']*SAMPLES_PER_FRAME]
                    reference8=_mono8(alternate_pcm)
                else:
                    reference8=source_pcm(job,alternate['path'],alternate['source_in_s'],alternate['frames']/FPS,
                                          rate=8000,mono=True)
                proof=matching_accent(heard8,reference8,(alternate['first']-lo)*8000//FPS,
                                      alternate['lead']*8000//FPS,search_s=search)
                reference_span=track_span(dict(alternate,record_start_s=alternate['first']/FPS,
                    record_length_frames=alternate['frames'],attack_frame=anchor,effect_family=family,
                    library_source=alternate['path'],sfx_beat=span.beat))
            if proof and proof['matched']:
                audit.update(status='source_retained',reason=reference+'里已有可辨认的同一音效',match=proof)
                offset=round(float(np.median(proof['offsets_ms']))*FPS/1000)
                placed.append(Span(anchor+offset,reference_span.start+offset,reference_span.stop+offset,
                                   reference_span.family,reference_span.recording,span.beat,span.editorial))
                continue
            original=row.get('isolation_original_effect')
            if family:
                after=measured_accent(heard8,lo,anchor,family,speech=row.get('accent_on_speech',False))
                if not after:
                    after=sync_action(heard8,lo,anchor,family,row.get('accent_speech_ranges'))
                if after:
                    audit.update(status='source_retained',reason=reference+('已有清晰的动作声' if
                                 after.get('feature')=='existing_action' else '已测到同类撞击或扫风'),measurement=after)
                    placed.append(Span(after['peak_frame'],after['record_frame'],after['record_end_frame'],
                                       family,beat=span.beat,editorial=span.editorial))
                    continue
            elif original:
                first,stop=original['record_frame'],original['record_end_frame']
                first=max(first_frame,first)
                stop=min(hi,stop)
                if first>=stop:
                    raise ValueError('原有动作声超出隔离后核对区间')
                post=isolated[(first-first_frame)*SAMPLES_PER_FRAME:(stop-first_frame)*SAMPLES_PER_FRAME]
                raw=window(job,plan.get('dialogue_segments',()),first,stop)
                reduction=db(_peak(post))-db(_peak(raw))
                recovered=matching_waveform(heard8,_mono8(raw),(first-lo)*8000//FPS)
                audit.update(original_attack_dbfs=round(db(_peak(raw)),2),
                             isolated_attack_dbfs=round(db(_peak(post)),2),delta_db=round(reduction,2))
                if _peak(post)>.022 and (reduction>-13 or recovered and recovered['matched']):
                    audit.update(status='source_retained',reason='隔离后仍能测到对应动作声，保留原音')
                    placed.append(span)
                    continue
            if family_of(row) or row.get('sfx_editorial') or protected:
                first_free,last_free=protected_window(protected,anchor,end_frame,span.family)
                if not first_free<=at<at+count<=last_free:
                    audit['reason']='补入的音效会挤占保留音轨或片尾原声'
                    continue
                if issue:=clash(span,placed):
                    audit['reason']=issue
                    continue
            if profile is not None or 'sfx_target_dbfs' in row:
                others=[other for other_index,other in enumerate(plan['audio']) if other_index!=index and
                        (not other.get('requires_isolated_a1_check') or other_index in accepted)]
                others.extend(plan.get('sfx_mix_reference_tracks',()))
                def background(first,stop):
                    other_audio=window(job,others,first,stop)
                    if lo<=first and stop<=hi:
                        start=(first-lo)*SAMPLES_PER_FRAME
                        bed=heard[start:start+len(other_audio)]
                    else:
                        bed=samples(first,stop)
                    return other_audio+stereo_pcm(bed)

                if profile==PERCEPTUAL_PROFILE and row.get('sfx_perception'):
                    # Mix the selected dialogue reference with the other tracks once.
                    levels=metered_effect_window(job,others,at,extra,perception=row['sfx_perception'],
                                                 target_dbfs=target,attack_frame=anchor,first_available=first_frame,
                                                 on_speech=row.get('accent_on_speech',False),
                                                 total_frames=end_frame,background=background)
                else:
                    guard=EFFECT_MIX_GUARD_FRAMES if profile is not None else 0
                    mix_start=max(first_frame,at-guard)
                    mix_stop=min(end_frame,at+count+guard)
                    base=background(mix_start,mix_stop)
                    levels=metered_effect_gain(base,extra,target_dbfs=target,profile=profile,
                                               return_receipt=True,effect_offset=(at-mix_start)*SAMPLES_PER_FRAME,
                                               current_gain_db=row.get('gain_db',0.))
                row.update(levels)
                audit.update(levels)
            accepted.add(index)
            placed.append(span)
            audit.update(status='added',reason=reference+'已核对，该落点缺少所需效果')
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
            audit['reason']=str(error)[:150]
    name='原声落点核对.json' if use_source else '隔离后音效核对.json'
    Path(work,name).write_text(json.dumps(dict(
        reference='source_windows' if use_source else 'isolated_a1',post_isolation_measured=isolated is not None,
        a1_pcm=str(wav) if isolated is not None else None,
        a1_first_record_frame=first_frame,added=len(accepted),events=details),ensure_ascii=False,indent=2),encoding='utf8')
    return accepted
