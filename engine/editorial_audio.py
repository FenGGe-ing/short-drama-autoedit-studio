"""Bind external editorial effects, align their measured rhythm and verify original audio."""
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.signal import resample_poly

from audio_mix_preview import (BUS_HEADROOM_DBTP, MIN_PERCEPTUAL_DBFS, _voiced_attack, effect_peak, matching_accent,
                               measured_accent, metered_effect_window, MixHeadroomError,
                               original_effect_pcm, effect_mix_window as window)
from local_evidence import file_state
from original_effect import (provisional_level, reference as source_reference, release_span,
                             select as select_effect, selected_preview)
from original_effect import _digest as source_digest
from sfx_batch_history import close_history, history_index, match_history
from sfx_guide import (VARIANTS, adverse_claim, bound_assets, confirmed_joy, financial_cost, ranked_assets,
                       replacement_assets, unsuitable_tone)
from sfx_hearing import local_pool, lookup as hearing_lookup, scene_options
from sfx_rhythm import IMPACTS, IMPACT_FOLEY, _duplicate, family_of, placement_order, worth_retrying
from sfx_spacing import (REUSE_FRAMES, Span, clash, existing_spans, sync_action, protected_ranges, protected_window,
                         recording_id, tail_protection, track_span, variant_span)
from sound_events import FOLEY
from sound_library import PALETTE, bind_palette, normalized_name, palette_hint, preferred_assets
from sound_spotting import EVENT_FAMILIES, _count_density


RATE=48000
FPS=25
STEP=RATE//FPS
HOP=RATE//100
NOMINAL_SECONDS={'drum':3.,'hit':2.9,'whoosh':2.4,'whoosh_hit':3.6,'ding':3.2,'drop':1.7}
LABELS={'drum':'出场鼓','hit':'重击','whoosh':'轻扫风','whoosh_hit':'扫风重击','ding':'线索叮','drop':'内心落点'}
_LOW_PRIORITY_HIT=next(row['sha256'] for row in VARIANTS if row['id']=='hit_essential')


def _bounds(row):
    first=round(row['record_start_s']*FPS)
    frames=row.get('record_length_frames')
    return first,first+(frames if frames is not None else round((row['source_out_s']-row['source_in_s'])*FPS))


def _first_impact_sample(raw, coarse, end):
    """Refine only the same attack, never jump forward to a louder tail."""
    width=RATE//50
    step=RATE//500
    start=max(0,coarse-7*HOP)
    stop=min(len(raw),end,coarse+3*HOP)
    if stop-start<width:
        return coarse
    x=raw[start:stop].astype('float64')
    energy=np.cumsum(np.pad(np.mean(x*x,axis=1),(1,0)))
    power=(energy[width:]-energy[:-width:])[::step]
    if len(power)<3 or not np.isfinite(power.max()) or power.max()<=0:
        return coarse
    # A low-frequency swell often has several nearly equal maxima. Use
    # the earliest perceptually strong one within this short attack.
    mask=(power[1:-1]>=power[:-2]) & (power[1:-1]>power[2:]) & (power[1:-1]>=.71*power.max())
    peaks=np.flatnonzero(mask)
    if not len(peaks):
        return coarse
    point=start+width//2+(int(peaks[0])+1)*step
    return point if point<=coarse+HOP else coarse


def _measure(raw):
    blocks=raw[:len(raw)//HOP*HOP].reshape(-1,HOP,raw.shape[1])
    env=np.sqrt(np.mean(blocks.astype('float64')**2,axis=(1,2)))
    if not len(env) or env.max()<.002:
        raise ValueError('音效首段没有可辨认的声音')
    top=float(env.max())
    on=int(np.flatnonzero(env>=max(.0005,.025*top))[0])
    last=int(np.flatnonzero(env>=max(.0004,.025*top))[-1]+1)*HOP
    # The first strong crest is the narrative arrival; a louder echo much later
    # belongs to the tail. Smoothing the sweep keeps a single noisy sample from leading it.
    early=env[on:on+200]
    # A louder second take can otherwise move the anchor past a complete
    # first sound, pulling both attacks into the same editable clip.
    quiet=early<.05*np.maximum.accumulate(early)
    gap=np.flatnonzero(np.convolve(quiet,np.ones(28,dtype=int),'valid')==28)
    end=on+int(gap[0]) if len(gap) else len(env)
    early=env[on:min(end,on+200)]
    impact_first=on+int(np.flatnonzero(early>=.77*early.max())[0])
    impact=impact_first+int(np.argmax(env[impact_first:min(end,impact_first+7)]))
    wind=on+int(np.flatnonzero(early>=.075*early.max())[0])
    # For a sweep use the first crest of the broad envelope. Search beyond
    # two seconds only for a sound that is still building at that boundary.
    kernel=np.hanning(9)
    smooth=np.convolve(np.pad(env,(4,4),mode='edge'),kernel/kernel.sum(),mode='valid')
    stop=min(end,on+200)
    if stop<end and smooth[stop-12:stop].mean()>=.78*smooth[on:stop].max():
        stop=min(end,on+340)
    early=smooth[on:stop]
    arrival_first=on+int(np.flatnonzero(early>=.92*early.max())[0])
    arrival=arrival_first+int(np.argmax(smooth[arrival_first:min(stop,arrival_first+13)]))
    arrival=min(arrival,last//HOP-1)
    contact=max(on*HOP,_first_impact_sample(raw,impact*HOP,end*HOP))
    return dict(onset=on*HOP, impact=contact, arrival=arrival*HOP, wind_start=wind*HOP,
                end=last, samples=len(raw), rate=RATE)


def _approved_profile(job,path,asset):
    from sfx_favorites import frames
    # Analyze only the selected interval. Keep absolute coordinates throughout
    # for native rendering, audition, provenance and frame-accurate readback.
    first,stop=frames(asset)
    state=file_state(path)
    raw=original_effect_pcm(job,path,max(6.,stop/FPS))[:stop*STEP]
    if file_state(path)!=state or len(raw)<(first+3)*STEP:
        raise ValueError('精选音效区间不可读取或原件已变化')
    offset=first*STEP
    measured=_measure(raw[offset:])
    for key in ('onset','impact','arrival','wind_start','end'):
        measured[key]+=offset
    return raw,dict(measured,recording_id=recording_id(raw),state=state,min_source_frame=first)


def _profile(job,path):
    from local_evidence import asset_identity,cache_path,cached_json,save

    cache=None
    identity=None
    if job.get('evidence_cache'):
        identity=asset_identity(path)
        cache=cache_path(job,'editorial-sfx-timing-v5',[identity,asset_identity(job['ffmpeg']),RATE])
    state=file_state(path)
    raw=original_effect_pcm(job,path)
    if file_state(path)!=state:
        raise ValueError('读取期间音效原文件已发生变动')
    measured=cached_json(cache)
    needed=('onset','impact','arrival','wind_start','end')
    if not (isinstance(measured,dict) and measured.get('samples')==len(raw) and measured.get('rate')==RATE
            and all(type(measured.get(key)) is int and 0<=measured[key]<=len(raw) for key in needed)
            and all(measured['onset']<=measured[key]<measured['end'] for key in ('impact','arrival'))):
        measured=_measure(raw)
        if cache and asset_identity(path)==identity:
            save(cache,measured)
    return raw,dict(measured,recording_id=recording_id(raw),state=state)


def _source_duration(job,path):
    """Measure full duration, not just the six-second analysis prefix."""
    import soundfile as sf
    try:
        duration=float(sf.info(str(path)).duration)
        if math.isfinite(duration) and duration>0:
            return duration
    except (OSError,RuntimeError,ValueError):
        pass
    ffprobe=job.get('ffprobe')
    if not ffprobe and job.get('ffmpeg'):
        tool=Path(job['ffmpeg'])
        ffprobe=tool.with_name('ffprobe.exe' if tool.suffix.casefold()=='.exe' else 'ffprobe')
    if not ffprobe:
        raise ValueError('无法核实音效完整时长')
    options=dict(stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                 timeout=12,check=True)
    if os.name=='nt':
        options['creationflags']=getattr(subprocess,'CREATE_NO_WINDOW',0)
    result=subprocess.run([str(ffprobe),'-v','error','-protocol_whitelist','file,pipe',
                           '-select_streams','a:0','-show_entries','format=duration:stream=duration',
                           '-of','json',str(path)],**options)
    try:
        data=json.loads(result.stdout.decode('utf-8'))
        values=[data.get('format',{}).get('duration')]
        values.extend(row.get('duration') for row in data.get('streams',()))
        durations=[]
        for value in values:
            try:
                number=float(value)
                if math.isfinite(number) and number>0:
                    durations.append(number)
            except (TypeError,ValueError):
                pass
        if durations:
            return max(durations)
    except (TypeError,ValueError,UnicodeError,AttributeError):
        pass
    raise ValueError('无法核实音效完整时长')


def _untrusted_tone(profile,family):
    """Conservative local checks for a hinted, non-curated effect.

    These checks reject obvious speech/bed/wrong-shape candidates; they do not
    claim semantic recognition or guarantee a recording contains no voice.
    """
    raw,timing=profile
    # Pick one real channel; a phase-cancelled stereo downmix can hide speech.
    powers=np.mean(np.asarray(raw,dtype='float64')**2,axis=0)
    channel=int(np.argmax(powers))
    mono=resample_poly(raw[:,channel],1,6)
    consecutive=0
    for start in range(0,max(0,len(mono)-400)+1,640):
        consecutive=consecutive+1 if _voiced_attack(mono,start) else 0
        if consecutive>=2:
            return 'voice_risk','候选音效疑似含连续人声，需人工核对'
    blocks=raw[:len(raw)//HOP*HOP].reshape(-1,HOP,raw.shape[1])
    env=np.sqrt(np.mean(blocks.astype('float64')**2,axis=(1,2)))
    if not len(env) or not np.isfinite(env).all() or float(env.max())<.002:
        return 'no_attack','候选音效没有可核实的有效起音'
    peak=int(timing['impact']//HOP)
    if peak>=len(env) or timing['impact']>2*RATE:
        return 'no_attack','候选音效前段没有可核实的主击'
    if family in ('hit','drum','ding','drop','whoosh_hit'):
        tail=env[min(len(env),peak+10):]
        if not len(tail) or float(tail.min())>=.65*float(env[peak]):
            return 'no_attack','候选音效未呈现清晰主击及衰减'
        if np.count_nonzero(env>=.65*float(env[peak]))*HOP/RATE>1.2:
            return 'no_attack','候选声音持续过长，未核实为独立主击'
    if family in ('whoosh','whoosh_hit'):
        arrival=timing['arrival'] if family=='whoosh' else timing['impact']
        if arrival-timing['wind_start']<round(.06*RATE):
            return 'no_sweep','候选音效没有可核实的扫风上升段'

    if family in ('drum','ding','whoosh'):
        center=(timing['arrival'] if family=='whoosh' else timing['impact'])
        first=max(0,min(len(raw)-1,center-round(.04*RATE)))
        segment=raw[first:min(len(raw),first+round(.16*RATE)),channel]
        if len(segment)<HOP:
            return 'no_attack','候选音效的主击区间过短'
        spectrum=np.abs(np.fft.rfft(segment*np.hanning(len(segment))))**2
        total=float(spectrum.sum())
        if total<=1.e-12:
            return 'no_attack','候选音效的主击区间无有效声音'
        freq=np.fft.rfftfreq(len(segment),1/RATE)
        if family=='drum' and float(spectrum[freq<250].sum()/total)<.15:
            return 'tone_mismatch','候选缺少出场鼓所需的低频主击'
        if family=='ding' and (float(spectrum[freq>400].sum()/total)<.35 or
                               float(spectrum.max()/total)<.025):
            return 'tone_mismatch','候选未呈现清晰的提示音色'
        if family=='whoosh' and float(spectrum.max()/total)>.20:
            return 'tone_mismatch','候选更像持续单音，未核实扫风音色'
    return None


def _verify_candidate(job,path,row,checked):
    registered=(job.get('_virtual_audio') or {}).get('sfx')
    if registered is None:
        if row and hearing_lookup(row,None)[0]:
            from library_selection import verify_sha256
            verify_sha256(path.resolve(),row['sha256'],checked=checked)
        return
    expected=registered.get(os.path.normcase(str(path)))
    if (not isinstance(row,dict) or expected is None or
            expected!=(row.get('sha256'),row.get('canonical_sha256'))):
        raise ValueError('音效不在已核验的本机素材列表中')
    from library_selection import verify_sha256
    verify_sha256(path,expected[0],checked=checked)


def _excerpt(profile,at,free_start,free_end,family,strength,*,asset=None):
    raw,timing=profile
    anchor_type='arrival' if family=='whoosh' else 'impact'
    anchor=timing[anchor_type]
    # Preserve the measured rise. A combined swell/impact can retain its complete
    # lead, while a long pass-by starts just before the audible sweep.
    if family=='whoosh_hit':
        desired=min(anchor,round(1.20*RATE))
    elif family=='whoosh':
        desired=max(0,anchor-timing['wind_start'])+2*STEP
    else:
        desired=max(0,anchor-timing['onset'])+STEP
    source_floor=timing.get('min_source_frame',0)
    lead=min(at-free_start,anchor//STEP-source_floor,math.ceil(desired/STEP))
    if asset and asset['id']=='whoosh_draw' and lead<round(.64*FPS):
        return None
    if family=='whoosh' and desired>5*STEP and lead<min(12,desired//(2*STEP)):
        return None
    # Quantize the source only once. Keep a leading transient intact when
    # the picture does not provide a whole frame of preroll.
    begin=((anchor + (STEP//2 if lead else 0))//STEP-lead)*STEP
    first=at-lead
    # Resolve can round a one-frame audio trim back to file start. Include
    # that frame on both clocks before measuring the excerpt and its gain.
    if begin==STEP:
        if first<=free_start:
            return None
        begin=0
        lead+=1
        first-=1
    span=asset['seconds'] if asset else NOMINAL_SECONDS[family]
    full,source_limit=release_span(raw,begin=begin,anchor=anchor,nominal=round(span*FPS))
    frames=min(free_end-first,full)
    # Fading a long hit down in a handful of frames removes the click but
    # still sounds cut off. Try a genuinely short recording or leave room.
    if family in IMPACTS and frames-lead<min(round(.65*FPS),math.ceil(.7*(full-lead))):
        return None
    if frames-lead<3 or family in ('whoosh','whoosh_hit') and lead<min(2,anchor//STEP-source_floor):
        return None
    choice=select_effect(raw,state=timing['state'],identity=timing['recording_id'],begin=begin,
                         anchor=anchor,first=first,requested=frames,available=min(source_limit,free_end-first),
                         family=family,strength=strength,lead=lead)
    if choice:
        choice['measured'].update(onset_s=timing['onset']/RATE,main_hit_s=timing['impact']/RATE,
                                  arrival_s=timing['arrival']/RATE,anchor_type=anchor_type,
                                  preferred_release_frames=full)
    return choice


def _editorial_spec(choice,path,spot,family,strength,level,extra):
    label=LABELS[family]
    if family=='hit' and strength==1:
        label='轻击'
    if family=='whoosh' and strength==3:
        label='强扫风'
    title=' '.join(''.join(char if char.isprintable() else ' ' for char in path.stem).split())
    return dict(source_reference(path,choice),
                 event_type=spot['effect'],effect_family=family,strength=strength,attack_frame=spot['frame'],
                 display_name=f'{label} · {title}',sfx_editorial=True,
                 sfx_beat=spot.get('beat',spot['id']),
                 **level,**extra)


def import_replacement(job, previous, asset):
    """Re-measure a comparable favorite inside the already approved cue window."""
    path=asset['path']
    at=previous['attack_frame']
    first=round(previous['record_start_s']*FPS)
    stop=first+previous['record_length_frames']
    if not first<=at<stop:
        return None
    family,strength=previous['effect_family'],previous['strength']
    choice=_excerpt(_approved_profile(job,path,asset),at,first,stop,family,strength,asset=asset)
    if not choice or not (first<=choice['first']<=at<choice['stop']<=stop):
        return None
    spot=dict(effect=previous['event_type'],frame=at,id=previous.get('sfx_beat',''))
    extra={key:previous[key] for key in ('track','accent_on_speech','accent_speech_ranges') if key in previous}
    extra.update(requires_isolated_a1_check=True,asset_id=asset['id'],library_catalog_id=asset['catalog_id'],
                 library_sha256=asset['sha256'],library_canonical_sha256=asset['canonical_sha256'],
                 library_provenance=dict(path=str(path),sha256=asset['sha256'],match='sha256',category=asset['group']))
    # The caller must run source_effects on this provisional level before use.
    level=provisional_level(choice)
    level['sfx_target_dbfs']=min(level['sfx_target_dbfs'],previous.get('sfx_target_dbfs',level['sfx_target_dbfs']))
    return _editorial_spec(choice,path,spot,family,strength,level,extra)


def _fit_in_mix(job, mix, variants, frames, *, on_speech=False, prefer_tone=False, narrative=False, attempts=None):
    reason=ValueError('没有适合这处混音余量的音效')
    best=None
    # Only these candidates share a fixed background. A later spot can contain
    # a newly placed effect, even when its record window is identical.
    @lru_cache(maxsize=8)
    def background(first,stop):
        return window(job,mix,first,stop)

    def fit(choice, ceiling=None):
        detail=choice['sfx_perception']
        return metered_effect_window(job,mix,choice['first'],choice['data'],total_frames=frames,
                                     perception=detail,attack_frame=choice['first']+choice['lead'],
                                     target_dbfs=detail['wav_peak_dbfs'] if ceiling is None else ceiling,
                                     on_speech=on_speech,background=background)

    # Sub-frame sample shifts cannot be represented by a native source trim.
    # Keep the measured attack, and try the next actual recording if needed.
    groups=([[variant] for variant in variants] if narrative else
            (variants[:1],variants[1:]) if prefer_tone and len(variants)>1 else (variants,))
    for options in groups:
        for path,choice in options:
            try:
                level=fit(choice)
            except ValueError as error:
                reason=error.with_traceback(None)
                if attempts is not None:
                    attempts.append(dict(path=str(path),stage='mix',result='rejected',reason=str(reason)[:160]))
                continue
            # Leave some margin for differences between decoder and native routing.
            peak=level['sfx_mix_peak_dbtp']
            # Compare loss against each recording's own ceiling. Sorting by
            # absolute peak would systematically prefer the loudest candidate.
            margin=level['sfx_peak_dbfs']-level['sfx_target_dbfs']
            contrast=(level.get('sfx_perception') or {}).get('attack_contrast') or {}
            risk=contrast.get('risk')
            if risk=='crowds_speech' and on_speech:
                # A loud cue can be under the bus limit and still drown out
                # the word it should underline. Trim the cue, never the voice.
                reduction=min(8.,max(0.,min(contrast['mid_delta_db']-3.,
                                              contrast['mid_dbfs']+24.)))
                ceiling=max(MIN_PERCEPTUAL_DBFS,round(level['sfx_peak_dbfs']-reduction,1))
                if ceiling<level['sfx_peak_dbfs']-.05:
                    try:
                        adjusted=fit(choice,ceiling)
                    except ValueError:
                        pass
                    else:
                        new=adjusted.get('sfx_perception',{}).get('attack_contrast',{})
                        if not new.get('risk') and adjusted['gain_db']<level['gain_db']:
                            adjusted['sfx_perception']['speech_trim_db']=round(level['gain_db']-adjusted['gain_db'],2)
                            level=adjusted
                            peak=level['sfx_mix_peak_dbtp']
                            margin=level['sfx_peak_dbfs']-level['sfx_target_dbfs']
                            contrast,risk=new,new.get('risk')
            if attempts is not None:
                attempts.append(dict(path=str(path),stage='mix',result='measured',
                                     mix_peak_dbtp=round(peak,3),target_margin_db=round(margin,3),
                                     attack_contrast=contrast))
            if not risk and peak<=BUS_HEADROOM_DBTP-.35 and margin>=-.11:
                return path,choice,level
            # A small change inside the solo target band is preferable to a
            # bus peak within a few hundredths of a dB of the native limit.
            grade=(peak<=BUS_HEADROOM_DBTP-.10,not risk,margin,
                   min(0.,contrast.get('mid_delta_db',0.)) if risk=='masked' else 0.,-peak)
            if best is None or grade>best[0]:
                best=grade,(path,choice,level)
        if (narrative or prefer_tone) and best and all(best[0][:2]) and best[0][2]>=-.6:
            return best[1]
    if best:
        path,choice,level=best[1]
        if not best[0][0] and level['sfx_peak_dbfs']>MIN_PERCEPTUAL_DBFS:
            try:
                softer=fit(choice,max(MIN_PERCEPTUAL_DBFS,round(level['sfx_peak_dbfs']-.5,1)))
            except ValueError:
                pass
            else:
                if softer['sfx_mix_peak_dbtp']<level['sfx_mix_peak_dbtp']:
                    return path,choice,softer
        return best[1]
    raise reason


def _fit_batches(job,mix,batches,frames,*,on_speech=False,prefer_tone=False,narrative=False,
                 diversify=False,attempts=None,errors=None,history_by_path=None,fallback=()):
    """Try fresh recordings first without sacrificing a clearly safer mix."""
    deferred=[]
    failure=ValueError('没有适合这处混音余量的音效')
    if fallback:
        # Preserve the safety, contrast and history checks used for fresh recordings.
        late=[pair for batch in batches for pair in batch if pair[0] in fallback]
        batches=[[pair for pair in batch if pair[0] not in fallback] for batch in batches]+[late]
        diversify=True
    batches=[batch for batch in batches if batch]
    for index,batch in enumerate(batches):
        try:
            result=_fit_in_mix(job,mix,batch,frames,on_speech=on_speech,prefer_tone=prefer_tone,
                               narrative=narrative,attempts=attempts)
        except ValueError as exc:
            failure=exc.with_traceback(None)
            if errors is not None:
                errors.append(str(failure))
            continue
        path,_,level=result
        risk=(level.get('sfx_perception') or {}).get('attack_contrast',{}).get('risk')
        if not diversify and not risk and not deferred:
            return result
        peak=level['sfx_mix_peak_dbtp']
        margin=level['sfx_peak_dbfs']-level['sfx_target_dbfs']
        safe=peak<=BUS_HEADROOM_DBTP-.10
        uses=(history_by_path or {}).get(path,{}).get('count',0)
        if not risk and safe and not uses and margin>=-.6:
            return result
        # Compare *measured* candidates on the same side of the native
        # reserve. One perceptual strength step (prepare_effect) per prior
        # use, capped at two steps, is a ranking cost only. Never adjust
        # gain or favour diversity when headroom is tight.
        repeat_cost=1.35*min(uses,2) if safe else 0.
        grade=(safe,not risk,margin-repeat_cost,-peak)
        deferred.append((grade,result))
        if attempts is not None:
            attempts.append(dict(path=str(path),stage='mix',result='deferred',previous_uses=uses,
                                 repeat_cost_db=repeat_cost, target_margin_db=round(margin,3),
                                 mix_peak_dbtp=round(peak,3),
                                 reason=('主击在混音里可能被遮住，比较同用途备选' if risk=='masked' else
                                         '主击可能抢对白，比较同用途备选' if risk else
                                         '比较混音余量、目标音量和邻近录音')))
    if deferred:
        # No acceptable fresh option was obvious. A verified repeat can
        # still win, especially if newer material has too little headroom.
        return max(deferred,key=lambda item:item[0])[1]
    raise failure


def _plain_location_cut(spot):
    """A change of setting without an emphatic time or action change."""
    if (spot.get('effect')!='visual_transition' or spot.get('family')!='whoosh' or
            spot.get('strength',2)!=1 or not spot.get('scene_change')):
        return False
    text=spot.get('proof','')+spot.get('reason','')
    # Preserve emphatic changes of time and action, even through silence.
    return not re.search(r'回忆|闪回|回到现实|噩梦|惊醒|巨响|爆炸|撞击|车祸|坠落|追逐|冲进|摔倒|紧急|遇险',text)


def _free_window(occupied,at,frames):
    # Both editable effects lanes may carry decay from distinct adjacent events.
    changes={0:0,frames:0}
    for first,stop in occupied:
        changes[first]=changes.get(first,0)+1
        changes[stop]=changes.get(stop,0)-1
    active=0
    lo,hi=0,frames
    bounds=sorted(changes)
    for first,stop in zip(bounds,bounds[1:]):
        active+=changes[first]
        if active>=2:
            if first<=at<stop:
                return at,at
            if stop<=at:
                lo=max(lo,stop)
            elif first>at:
                hi=min(hi,first)
    return lo,hi


def _same_foley(spot,event,family):
    if event['type'] not in IMPACT_FOLEY or family not in ('hit','drum','whoosh','whoosh_hit'):
        return False
    if abs(spot['frame']-event['record_frame'])<=2:
        return True
    evidence=event.get('evidence',{})
    bounds=evidence.get('shot_record_frames',())
    if (spot['line']!=event['line'] or spot['kind']!='picture' or not spot.get('source')
            or spot['source']!=evidence.get('source') or len(bounds)!=2 or not bounds[0]<=spot['frame']<bounds[1]):
        return False
    description=spot.get('proof','')+' '+spot['reason']
    prop=evidence.get('prop')
    return bool(re.search(FOLEY[event['type']][0],description) or
                prop and prop in description and re.search(r'踢|踹|砸|撞|摔|落地|碰翻|倒地',description))


def _music_attack(job,music,at,frames,family):
    """Only an actual accent in the selected, faded and leveled music can carry the beat."""
    if family not in IMPACTS or not any(a<=at<b for a,b in map(_bounds,music)):
        return
    first,stop=max(0,at-FPS),min(frames,at+FPS)
    pcm=window(job,music,first,stop)
    mono=resample_poly(pcm.mean(axis=1),1,6)
    hit=measured_accent(mono,first,at,family)
    if not hit:
        return
    onset=hit['record_frame'] if hit['feature']=='sustained_bass' else hit['peak_frame']
    if abs(onset-at)<=2 and hit['rms']>=max(.07,3.5*hit['floor_rms']):
        return dict(hit,origin='music')


def _closest_source(ordered,at,family,actual):
    """A nearby spoken hit cannot claim a prop chime or erase its recording identity."""
    return all(abs(actual-at)<=abs(actual-other['frame']) for other in ordered
               if family_of(other)==family or family in IMPACTS and family_of(other) in IMPACTS)


def _same_waveform(choice,at,earlier):
    """Catch a gain-adjusted copy even if it lost its filename and PCM digest."""
    reference=None
    for attack,lead,pcm in earlier:
        if abs(attack-at)>=REUSE_FRAMES:
            continue
        if reference is None:
            reference=resample_poly(choice['data'].mean(axis=1),1,6)
        proof=matching_accent(pcm,reference,(lead-choice['lead'])*8000//FPS,choice['lead']*8000//FPS,
                              search_s=.08)
        # A similar first thump alone does not identify a recording.
        if (proof and proof['matched'] and len(proof['correlations'])==2 and
                min(proof['correlations'])>=.95 and abs(proof['offsets_ms'][0]-proof['offsets_ms'][1])<=3):
            return True
    return False


def _asset_order(curated,bindings,family,strength,spot):
    if curated and 'in_ms' in curated[0]:
        from sfx_favorites import rank
        choices=rank(curated,family,spot,strength)
        requested=spot.get('model_asset_id') or spot.get('asset_id')
        nominal=next((r['label'] for r in curated if r['id']==requested),
                     choices[0]['label'] if choices else LABELS[family])
        paths=[r['path'] for r in choices[:6]]
        return nominal,paths,paths[3:]
    preferred=ranked_assets(curated,family,spot)
    paths=[item['path'] for item in preferred]
    known={row['path'] for row in curated}
    other=[p for p in preferred_assets(bindings,family,strength) if p not in known]
    warm=spot.get('asset_id')=='hit_dreamy3' and confirmed_joy(spot)
    if not warm and (not spot.get('script_link') or not paths):
        paths.extend(other)
    reserves=[item['path'] for item in replacement_assets(curated,family,spot) if item['path'] not in paths]
    if not warm and spot.get('script_link') and worth_retrying(spot) and family=='hit':
        # Same-family library hints are a shortlist, not proof. Every reserve
        # still goes through duration, waveform, tone and live mix checks.
        reserves.extend(p for p in other if p not in paths and p not in reserves)
    names=PALETTE[family]
    # Preserve the model's actual request even when it could not be bound.
    requested_id=spot.get('model_asset_id') or spot.get('asset_id')
    nominal=next((row['label'] for row in VARIANTS if row['id']==requested_id),None)
    nominal=nominal or next((row['label'] for row in curated if row['id']==requested_id),None)
    nominal=nominal or (preferred[0]['label'] if preferred else names[min(strength,len(names))-1])
    return nominal,paths+reserves,reserves


def _fallback_hits(variants,registered):
    """Use only verified identities on the final, already eligible shortlist."""
    fallback=set()
    for path,choice in variants:
        if registered is not None:
            # _verify_candidate already checked this pair and the local bytes.
            identities=registered[os.path.normcase(str(path))]
        else:
            # Local folders can contain renamed copies or unrelated namesakes.
            try:
                identities=(source_digest(path.resolve(strict=True),choice['state']),)
            except (OSError,ValueError,RuntimeError):
                # A preference alone must not disqualify an unverified choice.
                return set()
        if _LOW_PRIORITY_HIT in identities:
            fallback.add(path)
    return fallback if len(fallback)<len(variants) else set()


def _light_reply(spot, placed):
    """A short, already accented exchange does not need a second fallback hit."""
    if (spot.get('kind')!='speech' or spot.get('effect')!='key_line' or
            spot.get('strength')!=1 or spot.get('script_link') or
            worth_retrying(spot) or adverse_claim(spot) or financial_cost(spot)):
        return None
    # Proximity alone says nothing about whether the next line introduces
    # another decision. Omit only an echo or a short acknowledgment.
    from sfx_rhythm import _same_change
    reply=re.sub(r'[\s，。！、,.!…]+','',spot.get('proof') or spot.get('quote') or '')
    assent=re.fullmatch(r'(?:嗯+|好(?:的|啊|吧|呀)?|对|就是|也行|我知道了|我明白了|'
                        r'(?:这样|那|有你|陪我|你在|平安|没事|你平安|你没事)(?:就好|就行)(?:了)?)',reply)
    # A modest reply to an offer of support can answer the same promise
    # without repeating any words. Do not extend this to demands or debt.
    modest=re.fullmatch(r'(?:我|我们|妈|妈妈|爸|爸爸|奶奶|爷爷)?(?:不图|不求|不要)'
                        r'(?:你|你们)?(?:能|去)?(?:挣|赚|给|送)?(?:什么|那么多|很多|大)?(?:钱|礼物|富贵)',reply)
    for other in reversed(placed):
        if (other.get('kind')=='speech' and other.get('effect')=='key_line' and
                other.get('strength')==1 and family_of(other)=='hit' and
                0<spot['frame']-other['frame']<REUSE_FRAMES//2 and
                0<spot.get('line',0)-other.get('line',0)<=2 and
                not (spot.get('scene') and other.get('scene') and spot['scene']!=other['scene'])
                and (assent or _same_change(spot,other) or
                     (modest and spot.get('actor') and other.get('actor') and spot['actor']!=other['actor']
                      and re.search(r'养你|孝敬|挣钱给|赚钱给|给你买|照顾你', other.get('proof') or other.get('quote') or '')))):
            return other
    return None


def _finish_preference(receipt):
    """Explain the requested recording using actual checks, never guessed causes."""
    preferred=receipt.get('preferred_selection')
    if not isinstance(preferred,dict):
        return
    chosen=receipt.get('library_source')
    if chosen:
        preferred['selected_path']=str(chosen)
    if preferred.get('status')!='pending':
        return
    path=preferred.get('path')
    if chosen and os.path.normcase(os.path.abspath(str(chosen)))==os.path.normcase(os.path.abspath(str(path))):
        if receipt.get('status')=='pending_isolated_a1':
            preferred.update(status='pending_isolation',reason='模型首选通过素材检查，等待对白隔离后的混音复核')
        elif receipt.get('status')=='source_retained':
            preferred.update(status='source_retained',reason='已核实同期声或保留音轨中存在该录音')
        else:
            preferred.update(status='selected',reason='模型首选通过素材和混音核验')
        return
    rejected=next((row for row in receipt.get('excluded_variants',()) if row.get('path')==path),None)
    if rejected:
        preferred.update(status='rejected',stage=rejected.get('code','candidate'),reason=rejected.get('reason','候选未通过检查'))
        return
    attempted=[row for row in receipt.get('mix_attempts',()) if row.get('path')==path]
    failed=next((row for row in attempted if row.get('result')=='rejected'),None)
    if failed:
        preferred.update(status='rejected',stage='mix',reason=failed['reason'])
        return
    history=preferred.get('batch_history') or {}
    if chosen and path in receipt.get('deferred_recordings',()) and not attempted:
        preferred.update(status='deprioritized',stage='recording_preference',
                         reason='按录音偏好先试其他合适音效，模型首选仍可作为备选')
    elif chosen and history.get('count') and not attempted:
        preferred.update(status='deprioritized',stage='batch_history',
                         reason=('首段波形与批次历史相同，优先试其他候选' if history.get('match')=='recording_id_prefix'
                                 else '该录音在本批已用，优先试其他合适候选'))
    elif chosen and attempted:
        preferred.update(status='not_selected',stage='mix',reason='已计量该候选，另一候选的混音结果更合适')
    elif chosen:
        preferred.update(status='not_selected',stage='ordering',reason='按用途与候选次序选择了另一合适录音')
    else:
        preferred.update(status='not_selected',stage=receipt.get('reason_code','selection'),
                         reason=receipt.get('reason','该位置未完成音效选择'))


@dataclass
class _Candidate:
    spot: dict
    receipt: dict
    nominal: str
    reserves: list
    options: list
    on_speech: bool
    isolation: bool
    match: tuple | None
    already: dict | None
    nearby_speech: list


def _strength(spot,ordered):
    """Constrain a confirmed lead-in without guessing where the climax lies."""
    strength=spot.get('strength',spot.get('priority',2))
    link=spot.get('script_link') or {}
    if link.get('relation')=='setup' and link.get('episode')==link.get('other_episode'):
        for other in ordered:
            answer=other.get('script_link') or {}
            if (other['line']==link.get('other_line') and answer.get('relation')=='payoff' and
                    answer.get('other_line')==spot['line'] and answer.get('episode')==link.get('episode') and
                    answer.get('other_episode')==link.get('episode')):
                return 1
    if strength==3 and spot['effect']=='shock_line' and spot['kind']=='speech' and financial_cost(spot):
        return 2
    return strength


def render_editorial(job,work,spots,dialogue,tracks,existing,frames,report,*,cues=()):
    source_rows=[row for row in existing if row.get('status') in ('source_retained','pending_isolated_a1','added')
                 and 'record_frame' in row]
    effects=[row for row in tracks if row.get('role')=='sfx']
    occupied=[_bounds(row) for row in effects]
    tail=tail_protection(job,frames)
    protected=protected_ranges(job,frames,tail=tail)
    if tail:
        # Its edited clip still occupies A6, even over a silent introduction.
        occupied.append((tail['clip_start'],frames))
    permanent=existing_spans(job)
    heard=permanent+[track_span(row) for row in effects]
    for row in source_rows:
        if row['status']=='source_retained':
            first=row['record_frame']
            heard.append(Span(first,first,row.get('end_frame',first+6),family_of(row),
                              editorial=row.get('kind')=='accent'))
    retained=(report.get('retained_mix') or {}).get('reference')
    @lru_cache(maxsize=16)
    def retained_samples(start,stop):
        return window(job,[retained],start,stop,mono=True,rate=8000)

    def reused_recording(choice,at):
        # A previously rendered WAV can have a new filename, no library ID
        # and an older decay curve. Compare its actual attack in the retained
        # mix, never the unedited region of a source outside the timeline.
        if not retained:
            return False
        reference=None
        for prior in permanent:
            if abs(prior.attack-at)>=REUSE_FRAMES:
                continue
            start=max(0,prior.start)
            stop=min(frames,prior.stop,start+6*FPS)
            if stop-start<5:
                continue
            if reference is None:
                reference=resample_poly(choice['data'].mean(axis=1),1,6)
            proof=matching_accent(retained_samples(start,stop),reference,0,choice['lead']*8000//FPS,
                                  search_s=(stop-start+choice['lead'])/FPS)
            if proof and proof['matched']:
                return True
        return False

    speech=[[c['speech_start_frame'],c['speech_end_frame']] for c in cues
            if type(c.get('speech_start_frame')) is int and type(c.get('speech_end_frame')) is int]
    candidates=job.get('sfx_candidates') or ()
    if job.get('sfx_file') and not job.get('_favorite_sfx'):
        candidates=[dict(path=job['sfx_file'])]
    candidate_by_path={}
    conflicts=set()
    for row in candidates:
        if not isinstance(row,dict) or not isinstance(row.get('path'),(str,os.PathLike)) or not row['path']:
            continue
        path=Path(row['path'])
        previous=candidate_by_path.get(path)
        if previous and any(previous.get(key)!=row.get(key) for key in ('category','sha256','canonical_sha256')):
            conflicts.add(path)
        else:
            candidate_by_path[path]=row
    for path in conflicts:
        candidate_by_path.pop(path,None)
    candidates=list(candidate_by_path.values())
    registered_sources=(job.get('_virtual_audio') or {}).get('sfx')
    # Resolve known recordings from the same conflict-free candidates as the
    # ordinary palette; a duplicate path must not re-enter via a known hash.
    curated=bound_assets(dict(job,sfx_candidates=candidates))
    by_path={row['path']:row for row in curated}
    history=job.get('_batch_sfx_history')
    batch_index=history_index(history)
    if job.get('_favorite_sfx'):
        bindings={key:[item['path'] for item in curated if item['family']==key] for key in PALETTE}
    else:
        bindings=bind_palette(candidates,registered=registered_sources,curated=curated,
                              batch_offset=0 if batch_index else None)
    profiles_by_path={p:hearing_lookup(candidate_by_path.get(p,{}),registered_sources)[1]
                      for group in bindings.values() for p in group}
    acoustic_pool={} if job.get('_favorite_sfx') else local_pool(candidates,registered_sources)
    rendered,receipts,pending=[],[],[]
    waveforms=[]
    profiles={}
    eligibility={}
    durations={}
    verified={}
    def identified(span,path):
        # The virtual library has already established a local identity pair.
        # Once this particular file has been re-hashed, never confuse two
        # unrelated files merely because both happen to be called 001.wav.
        key=os.path.normcase(str(path))
        pair=registered_sources.get(key) if registered_sources is not None else None
        if not pair or key not in verified:
            return span
        keys={value for value in span.recording if not value.startswith('title:')}
        keys.update(('library_sha256:'+pair[0], 'canonical_sha256:'+pair[1]))
        return Span(span.attack,span.start,span.stop,span.family,frozenset(keys),span.beat,span.editorial)
    def source_provenance(path,family,actual):
        candidate=candidate_by_path.get(path,{})
        selected=by_path.get(path)
        if selected and selected.get('source_sha256',actual)!=actual:
            raise ValueError('已核验音效在选取期间发生变化')
        if registered_sources is not None and actual!=candidate.get('sha256'):
            raise ValueError('音效原文件摘要与已登记来源不一致')
        evidence=dict(path=str(path.resolve()),sha256=actual,
                      match=(selected.get('identity_proof','sha256') if selected else
                              palette_hint(candidate,family,registered=registered_sources)),category=candidate.get('category',''))
        catalog_use=candidate.get('_catalog_use')
        if isinstance(catalog_use,dict):
            # A catalog use is a retrieval hint, not proof of a recording or tone.
            evidence['catalog_use']={key:catalog_use[key] for key in ('category','subcategory','sfx_types')
                                     if isinstance(catalog_use.get(key),str)}
        if registered_sources is not None:
            evidence['canonical_sha256']=candidate['canonical_sha256']
        sound=profiles_by_path.get(path)
        if sound and sound.family==family:
            evidence['listening']=sound.evidence()
        return evidence
    music=[row for row in tracks if row.get('role')=='music']
    primaries={(row.get('id'),row['frame']) for row in spots}
    standby=[row for row in report.get('editorial_sound_spots',{}).get('standby',())
             if (row['blocked_by']['id'],row['blocked_by']['frame']) in primaries]
    ordered=sorted([*spots,*standby],key=lambda s:s['frame'])
    # First establish every sound that cannot move. Even a *later* sync
    # effect or a tone excluded from placement can already carry a beat.
    for spot in ordered:
        kind,at=spot['effect'],spot['frame']
        family=spot.get('family') or EVENT_FAMILIES[kind][0]
        strength=_strength(spot,ordered)
        on_speech=any(c.get('speech_start_frame',0)<=at<c.get('speech_end_frame',0) for c in cues)
        # A release placed at the exclusive end still shares the analysis
        # window with the final vowel. Keep speech rejection and gain limits.
        on_speech=on_speech or spot.get('spoken_end')==at
        receipt=dict(line=spot['line'],position='during' if spot['kind']=='speech' else 'before',
                     type=kind,kind='accent',record_frame=at,anchor_id=spot['id'],family=family,strength=strength,
                     beat=spot.get('beat',spot['id']),quote=spot.get('quote',''),
                     script_evidence=spot['reason'],model_asset_id=spot.get('asset_id'),status='skipped')
        receipts.append(receipt)
        if strength!=spot.get('strength',strength):
            receipt.update(proposed_strength=spot['strength'],
                           level_reason='已核实的铺垫留轻声' if strength==1 else '金额播报优先保证字音清晰')
        for key in ('focus_word','script_link','reaction_after','following_speech','model_anchor_id','model_picture_frame','model_anchor_frame',
                    'model_effect','model_asset_id','reclassified','blocked_by','turn_cue','action_change','reaction_in_gap'):
            if key in spot:
                receipt[key]=spot[key]
        physical=next((row for row in source_rows if _same_foley(spot,row,family)),None)
        same_hit=any(abs(at-row.get('attack_frame',_bounds(row)[0]))<=1 for row in effects)
        if physical or same_hit:
            receipt.update(reason='同一现场动作或已安排的音效已承担此次落点',
                           status='source_retained' if physical and physical['status']=='source_retained' else 'skipped',
                           reason_code='source_retained' if physical and physical['status']=='source_retained' else 'occupied')
            if physical:
                receipt['same_foley']=dict(type=physical['type'],frame=physical['record_frame'],
                                           status=physical['status'],evidence=physical.get('evidence'))
            continue
        first_free,last_free=_free_window(occupied,at,frames)
        # A picture reaction moved onto spoken information must release before
        # the reply. Shape the printed tail inside that window, never trim the WAV.
        next_word=spot.get('spoken_exchange',{}).get('next_word_frame')
        if job.get('_score_workspace') and type(next_word) is int:
            last_free=min(last_free,next_word-1)
        # An unconfirmed later candidate must never shorten an audible tail.
        # Only existing clips, verified source audio and the picture limit can block it.
        lo,hi=protected_window(protected,at,frames,family)
        if not lo<=at<hi:
            receipt.update(reason='落点位于片尾、原声或其他受保护区间',reason_code='protected')
            continue
        first_free,last_free=max(lo,first_free),min(hi,last_free)
        if not first_free<=at<last_free:
            receipt.update(reason='原有音效或已占用音轨需要保留',reason_code='occupied')
            continue
        pool=acoustic_pool.get(family)
        local_bindings=bindings
        if pool:
            # Search the approved family for this intent, preserving the
            # verified model pick and the source checks on every alternate.
            picked=scene_options(pool,spot,strength,at-first_free,last_free-at,by_path)
            profiles_by_path.update({path:pool[path] for path in picked})
            fixed=[p for p in bindings.get(family,()) if p not in pool or p in by_path]
            local_bindings={family:[*fixed,*picked]}
            receipt['acoustic_search']=dict(pool=len(pool),selected=len(picked),
                available_lead_frames=at-first_free,available_tail_frames=last_free-at,
                choices=[dict(sha256=candidate_by_path[p]['sha256'],**pool[p].evidence()) for p in picked])
        nominal,paths,reserves=_asset_order(curated,local_bindings,family,strength,spot)
        requested_id=spot.get('model_asset_id') or spot.get('asset_id')
        requested=next((item for item in curated if item['id']==requested_id),None)
        if requested_id:
            if requested is None:
                receipt['preferred_selection']=dict(asset_id=requested_id,filename=nominal,
                    status='unavailable_or_unverified',
                    reason='模型首选录音未在当前候选中完成完整身份核验')
            elif requested['path'] not in paths:
                receipt['preferred_selection']=dict(asset_id=requested_id,filename=nominal,
                    path=str(requested['path']),status='not_considered',
                    reason='用途或剧情约束未将该录音列入本次候选')
            else:
                receipt['preferred_selection']=dict(asset_id=requested_id,filename=nominal,
                    path=str(requested['path']),status='pending')
        if not paths:
            receipt.update(reason='没有与此用途相符的可用音效候选',reason_code='no_candidate')
            continue
        variants=[]
        references=[]
        withheld=[]
        for path in paths:
            try:
                _verify_candidate(job,path,candidate_by_path.get(path),verified)
                variant=by_path.get(path)
                needs_measurement=not variant or variant.get('measured_candidate')
                if needs_measurement:
                    if path not in durations:
                        durations[path]=_source_duration(job,path)
                    if not .12<=durations[path]<=6.:
                        withheld.append(dict(name=path.name,path=str(path),code='duration',
                                             reason='候选音效时长不适合独立短音效'))
                        continue
                if path not in profiles:
                    profiles[path]=(_approved_profile(job,path,variant) if job.get('_favorite_sfx')
                                    else _profile(job,path))
                if needs_measurement:
                    key=path,family
                    if key not in eligibility:
                        eligibility[key]=_untrusted_tone(profiles[path],family)
                    if eligibility[key]:
                        code,issue=eligibility[key]
                        withheld.append(dict(name=path.name,path=str(path),code=code,reason=issue))
                        continue
                choice=_excerpt(profiles[path],at,first_free,last_free,family,strength,asset=variant)
                if choice:
                    references.append((path,choice))
                    issue=unsuitable_tone(variant,spot,choice['sfx_perception'])
                    code='tone_mismatch'
                    if (tail and choice['stop']>tail['clip_start'] and
                            choice['stop']-choice['first']<choice['measured']['preferred_release_frames']):
                        issue='片尾静音段不足以放下完整重音和尾音'
                        code='tail_space'
                    if issue:
                        withheld.append(dict(name=path.name,path=str(path),code=code,reason=issue))
                    else:
                        variants.append((path,choice))
                else:
                    withheld.append(dict(name=path.name,path=str(path),code='tail_space',reason='空间不足以保留主击和自然尾音'))
                    # The timeline may already contain a shortened version
                    # of the unsuitable recording. It is evidence only.
                    reference=_excerpt(profiles[path],at,0,at+6*FPS,family,strength,asset=variant)
                    if reference:
                        references.append((path,reference))
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                withheld.append(dict(name=path.name,path=str(path),code='candidate_unavailable',reason='候选音效不可用：'+str(exc)[:110]))
        if withheld:
            receipt['excluded_variants']=withheld
        if not references:
            if withheld:
                receipt.update(reason=withheld[0]['reason'],reason_code=withheld[0]['code'])
            else:
                receipt.update(reason='没有与此用途相符的可用音效候选',reason_code='no_candidate')
            continue
        search_s=1.50 if family in IMPACTS else .80
        padding=math.ceil(search_s*FPS)+2
        lo=max(0,min(c['first'] for _,c in references)-padding)
        hi=min(frames,max(c['stop'] for _,c in references)+padding)
        try:
            original=window(job,dialogue,lo,hi,mono=True,rate=8000)
            isolation=any(row.get('voice_isolation',{}).get('enabled') and _bounds(row)[0]<at+3 and _bounds(row)[1]>at-3
                          for row in dialogue)
            match=None
            kept=retained_samples(lo,hi) if retained else None
            in_retained=False
            # Even a recording excluded from placement may already be audible
            # here. A different allowed variant must not cover that up.
            for path,choice in references:
                reference=resample_poly(choice['data'].mean(axis=1),1,6)
                if kept is not None:
                    proof=matching_accent(kept,reference,(choice['first']-lo)*8000//FPS,
                                          choice['lead']*8000//FPS,search_s=search_s)
                    if proof and proof['matched']:
                        match=(path,choice,proof)
                        in_retained=True
                        break
                proof=matching_accent(original,reference,(choice['first']-lo)*8000//FPS,
                                      choice['lead']*8000//FPS,search_s=search_s)
                if proof and proof['matched']:
                    actual=at+round(float(np.median(proof['offsets_ms']))*FPS/1000)
                    if _closest_source(ordered,at,family,actual):
                        match=(path,choice,proof)
                        break
            already=measured_accent(original,lo,at,family,speech=on_speech)
            nearby_speech=[pair for pair in speech if pair[0]<hi+3 and pair[1]>lo-3]
            if not already and family in IMPACTS and spot.get('script_link'):
                from audio_mix_preview import nearby_impact
                already=nearby_impact(original,lo,at)
            if spot.get('reaction_after'):
                # Word alignment can leave a brief gap before the last
                # syllable of a shout. It is speech, not a separate action.
                nearby_speech.append([spot['model_anchor_frame'],spot['reaction_after']])
            if not already:
                already=sync_action(original,lo,at,family,nearby_speech)
            if already and not _closest_source(ordered,at,family,already['peak_frame']):
                already=None
            if in_retained or not isolation and (match or already):
                receipt.update(status='source_retained',
                               reason='保留音轨中已核实同一录音' if in_retained else
                               '同期声已有清晰的动作起音，保留原有节奏' if not match and already.get('feature')=='existing_action'
                               else '同期声已实测到相同素材或相应的撞击／扫风',
                               evidence=match[2] if match else already,reason_code='source_retained')
                if match:
                    receipt['library_source']=str(match[0])
                    from local_evidence import fingerprint as file_fingerprint
                    _,digest,state=file_fingerprint(match[0])
                    if state!=match[1]['state']:
                        raise ValueError('音效原文件在复核时发生变化')
                    receipt['library_provenance']=source_provenance(match[0],family,digest)
                    span=identified(variant_span(match[1],spot,match[0],by_path.get(match[0])),match[0])
                    offset=round(float(np.median(match[2]['offsets_ms']))*FPS/1000)
                    heard.append(Span(at+offset,span.start+offset,span.stop+offset,family,span.recording,span.beat))
                    waveforms.append((at+offset,match[1]['lead'],resample_poly(match[1]['data'].mean(axis=1),1,6)))
                else:
                    heard.append(Span(already['peak_frame'],already['record_frame'],already['record_end_frame'],
                                      family,beat=receipt['beat']))
                continue
            if scored:=_music_attack(job,music,at,frames,family):
                receipt.update(status='source_retained',reason='配乐实际重音已落在该戏点，保留原有层次',
                               evidence=scored,reason_code='source_retained')
                heard.append(Span(scored['peak_frame'],scored['record_frame'],scored['record_end_frame'],
                                  family,beat=receipt['beat']))
                continue
            if not variants:
                receipt.update(reason=withheld[0]['reason'],reason_code=withheld[0]['code'])
                continue
            # Keep only coordinates, fades and measurement receipts while
            # waiting for the other spots. PCM is shared by source recording.
            for _,item in references:
                item.pop('data')
            pending.append(_Candidate(spot,receipt,nominal,reserves,variants,on_speech,isolation,
                                      match,already,nearby_speech))
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            receipt.update(status='skipped',reason='同期声或音轨预览无法完成：'+str(exc)[:120],
                           reason_code='preview_error')

    # A rejected placement reserves neither its recording nor its interval.
    # Compare salience first, then favor a beat with fewer usable recordings.
    def priority(item):
        rank,strength,earlier=placement_order(item.spot)
        available=len({choice['recording_id'] for path,choice in item.options
                       if not clash(identified(variant_span(choice,item.spot,path,by_path.get(path)),path),heard)})
        return rank,strength,-available,earlier

    placed=[spot for spot,receipt in zip(ordered,receipts)
            if receipt['status']=='source_retained' or receipt.get('same_foley')]
    for item in sorted(pending,key=priority,reverse=True):
        spot,receipt,reserves=item.spot,item.receipt,item.reserves
        on_speech,isolation,match=item.on_speech,item.isolation,item.match
        at,family,strength=spot['frame'],receipt['family'],receipt['strength']
        # Check all winners again. The original blocker may have failed
        # while a different reserve on the opposite side succeeded.
        conflict=next((other for other in placed if (spot.get('blocked_by') or other.get('blocked_by'))
                       and _duplicate(spot,other)),None)
        if conflict:
            receipt.update(reason=_duplicate(spot,conflict),kept_id=conflict['id'],kept_frame=conflict['frame'],
                           reason_code='conflict')
            continue
        first_free,last_free=_free_window(occupied,at,frames)
        variants=[]
        withheld=receipt.get('excluded_variants',[])
        for path,option in item.options:
            issue=clash(identified(variant_span(option,spot,path,by_path.get(path)),path),heard)
            code='conflict'
            if not issue and not first_free<=option['first']<option['stop']<=last_free:
                issue='可编辑音轨无法放下完整音效'
                code='tail_space'
            if not issue:
                choice=dict(option,data=selected_preview(profiles[path][0],option))
                try:
                    if reused_recording(choice,at):
                        issue='保留音轨附近已有同一录音，已核对实际波形'
                    elif _same_waveform(choice,at,waveforms):
                        issue='邻近已用同一录音，主击和余音两处波形吻合'
                except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                    issue='无法核对保留音轨：'+str(exc)[:100]
                    code='preview_error'
            if issue:
                withheld.append(dict(name=path.name,path=str(path),code=code,reason=issue))
            else:
                variants.append((path,choice))
        if withheld:
            receipt['excluded_variants']=withheld
        if not variants:
            receipt.update(reason=withheld[0]['reason'],reason_code=withheld[0].get('code','candidate_unavailable'))
            continue
        history_by_path={}
        batch_history=close_history(batch_index,history,at,REUSE_FRAMES)
        if batch_history:
            verified_variants=[]
            for path,choice in variants:
                try:
                    # Hash only the bounded, waveform-checked shortlist. A
                    # filename or an unverified index claim is never identity.
                    actual=source_digest(path.resolve(strict=True),choice['state'])
                    row=candidate_by_path.get(path,{})
                    known=by_path.get(path)
                    registered=(registered_sources is not None and
                                registered_sources.get(os.path.normcase(str(path))) ==
                                (actual,row.get('canonical_sha256')))
                    canonical=(row.get('canonical_sha256') if registered else
                               known.get('canonical_sha256') if known else None)
                    history_by_path[path]=match_history(
                        batch_history,path=path.resolve(),sha256=actual,
                        canonical_sha256=canonical,canonical_verified=bool(registered or known),
                        recording_id=choice.get('recording_id'))
                    verified_variants.append((path,choice))
                except (OSError,ValueError,RuntimeError) as exc:
                    withheld.append(dict(name=path.name,path=str(path),code='candidate_unavailable',
                                         reason='无法核验批次音效原件：'+str(exc)[:110]))
            variants=verified_variants
            if withheld:
                receipt['excluded_variants']=withheld
            if not variants:
                receipt.update(reason=withheld[0]['reason'],reason_code=withheld[0].get('code','candidate_unavailable'))
                continue
            preferred=receipt.get('preferred_selection') or {}
            preferred_path=Path(preferred['path']) if preferred.get('path') else None
            if preferred_path in history_by_path:
                preferred['batch_history']=dict(history_by_path[preferred_path])
            # Fewer earlier uses win only among otherwise suitable recordings;
            # source reuse stays available as a fallback.
            variants.sort(key=lambda pair:(bool(history_by_path[pair[0]]['count']),
                                            history_by_path[pair[0]]['count'],
                                            history_by_path[pair[0]]['last_index']
                                            if history_by_path[pair[0]]['last_index'] is not None else -1))
        if spot.get('script_link') and rendered and len(variants)>1:
            neighbor=min(rendered,key=lambda row:abs(row['attack_frame']-at))
            a,b=sorted((at,neighbor['attack_frame']))
            if b-a<REUSE_FRAMES and not any(a<row['frame']<b for row in spots):
                variants.sort(key=lambda pair:(bool(history_by_path.get(pair[0],{}).get('count')),
                                               pair[0] in reserves,str(pair[0])==neighbor.get('library_source')))
        fallback=set()
        if family=='hit' and len(variants)>1 and not job.get('sfx_file') and not (isolation and (match or item.already)):
            fallback=_fallback_hits(variants,registered_sources)
            if fallback:
                receipt['deferred_recordings']=[str(p) for p,_ in variants if p in fallback]
        attempts=[]
        try:
            extra={}
            if isolation:
                extra.update(requires_isolated_a1_check=True,accent_on_speech=on_speech,
                             accent_speech_ranges=item.nearby_speech)
                path,choice=variants[0]
                if path in fallback:
                    # Preview the available source only to choose a recording. Never
                    # carry this gain across isolation or bypass the pending check.
                    try:
                        path,choice,_=_fit_batches(job,[*dialogue,*tracks,*rendered],[variants],frames,
                                                  on_speech=on_speech,prefer_tone=True,
                                                  narrative=bool(spot.get('script_link')),fallback=fallback,
                                                  history_by_path=history_by_path,attempts=attempts)
                    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                        receipt['pre_isolation_mix_issue']=str(exc)[:120]
                if match:
                    found,reference,proof=match
                    extra['source_effect_match']=proof
                    if any(other==found for other,_ in variants):
                        path,choice=next(item for item in variants if item[0]==found)
                    else:
                        extra['isolation_match_reference']=dict(
                            path=str(found),source_in_s=reference['library_first'],first=reference['first'],
                            frames=reference['stop']-reference['first'],lead=reference['lead'],
                            recording_id=reference['recording_id'])
                if item.already:
                    extra['isolation_original_effect']=item.already
                level=provisional_level(choice)
            else:
                mix=[*dialogue,*tracks,*rendered]
                if _plain_location_cut(spot):
                    preview=variants[0][1]
                    peak=effect_peak(window(job,mix,preview['first'],preview['stop']))
                    if preview['sfx_perception']['wav_peak_dbfs']-peak>=7.5:
                        receipt.update(reason='安静换景保留呼吸和环境声，轻扫风会明显抢过原有混音',
                                       background_peak_dbfs=round(peak,3),reason_code='protected')
                        continue
                prefer_tone=(job.get('_favorite_sfx') or family=='hit' and (adverse_claim(spot) or financial_cost(spot)
                                                or spot.get('corroboration')=='visible_activation') or
                             any(spot.get(key) for key in ('award_response','identity_correction','total_observation','script_link')))
                primary=[pair for pair in variants if pair[0] not in reserves]
                backup=[pair for pair in variants if pair[0] in reserves]
                if batch_history:
                    # Compare candidates at the same reuse cost together.
                    # Otherwise one near-perfect repeat can hide a less-used
                    # option in the early exit of the mix meter.
                    batches=[[p for p in group if min(2,history_by_path[p[0]]['count'])==uses]
                             for uses in (0,1,2) for group in (primary,backup)]
                else:
                    batches=(primary,backup)
                failures=[]
                try:
                    path,choice,level=_fit_batches(job,mix,batches,frames,on_speech=on_speech,
                                                   prefer_tone=prefer_tone,narrative=bool(spot.get('script_link')),
                                                   diversify=bool(batch_history),attempts=attempts,errors=failures,
                                                   history_by_path=history_by_path,fallback=fallback)
                finally:
                    if failures:
                        receipt['primary_mix_issue']=failures[0][:120]
            selected=by_path.get(path)
            if selected:
                if selected.get('catalog_id') is not None:
                    extra['library_catalog_id']=selected['catalog_id']
                extra.update(asset_id=selected['id'],
                             library_sha256=selected.get('source_sha256',selected['sha256']),
                             library_canonical_sha256=selected.get('canonical_sha256',selected['sha256']))
            track=_editorial_spec(choice,path,spot,family,strength,level,extra)
            actual=track['sfx_source_version']['sha256']
            provenance=source_provenance(path,family,actual)
            track['library_sha256']=actual
            if registered_sources is not None:
                track['library_canonical_sha256']=provenance['canonical_sha256']
            track['library_provenance']=provenance
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            if attempts:
                receipt['mix_attempts']=attempts
            if isinstance(exc,MixHeadroomError):
                receipt.update(reason='混音余量不足，保留现有声音。'+str(exc)[:120],reason_code='mix_headroom')
            else:
                receipt.update(reason='同期声或音轨预览无法完成：'+str(exc)[:120],reason_code='preview_error')
            continue
        if attempts:
            receipt['mix_attempts']=attempts
        if (job.get('_score_workspace') and not job.get('sfx_file') and family=='hit'
                and not isolation and _LOW_PRIORITY_HIT in (actual,track.get('library_canonical_sha256'))
                and (earlier:=_light_reply(spot,placed))):
            receipt.update(reason='相邻对白已有轻击，后一句只剩低偏好录音，保留对白节奏',
                           reason_code='conflict',kept_id=earlier['id'],kept_frame=earlier['frame'])
            continue
        if batch_history:
            current=history_by_path[path]
            history_reason=('同期声存在素材匹配记录，等待隔离结果复核' if isolation and match else
                            '与上一条时间线末尾相距较近，优先考虑合适的另一录音' if not current['count'] else
                            '比较邻近录音和混音余量后，保留适合该处的录音')
            receipt['batch_selection']=dict(previous_uses=current['count'],match=current['match'],
                last_history_index=current['last_index'],
                reason=history_reason,
                evidence_note=('首段波形一致仅作避重线索，并非完整录音等价' if current['match']=='recording_id_prefix' else ''))
        rendered.append(track)
        placed.append(spot)
        heard.append(identified(track_span(track),path))
        waveforms.append((at,choice['lead'],resample_poly(choice['data'].mean(axis=1),1,6)))
        occupied.append((choice['first'],choice['stop']))
        receipt.update(status='pending_isolated_a1' if isolation else 'added',end_frame=choice['stop'],
                       library_source=str(path),display_name=track['display_name'],
                       recording_id=choice['recording_id'],
                       preferred_filename=item.nominal,
                       used_fallback=normalized_name(path.name)!=normalized_name(item.nominal),
                       used_reserve=path in reserves,reconsidered=bool(spot.get('blocked_by')),
                       effect_clip_start=choice['first'],attack_lead_frames=choice['lead'],
                       asset_id=track.get('asset_id'),library_catalog_id=track.get('library_catalog_id'),
                       asset_timing=choice['measured'],gain_db=track['gain_db'],sfx_peak_dbfs=track['sfx_peak_dbfs'],
                       sfx_target_dbfs=track['sfx_target_dbfs'],sfx_perception=track['sfx_perception'],
                       reason='按素材实测主击或扫风抵达点对齐',
                       reason_code='pending_isolation' if isolation else 'added',library_provenance=provenance)
    for receipt in receipts:
        _finish_preference(receipt)
    rendered.sort(key=lambda row:row['attack_frame'])
    promoted=[spot for spot,receipt in zip(ordered,receipts)
              if receipt.get('reconsidered') and (spot['id'],spot['frame']) not in primaries]
    if promoted:
        # Native timeline placement reads the original source frame from
        # this catalogue. Preserve the caller's list of primary nominations.
        catalogue=report['editorial_sound_spots']
        catalogue['events']=sorted([*spots,*promoted],key=lambda row:row['frame'])
        catalogue['standby']=[s for s in standby if s not in promoted]
        for spot in promoted:
            _count_density(catalogue,'accepted',spot['frame'])
    palette_details={}
    selected_sources={Path(row['path']):row['library_provenance'] for row in rendered}
    for family,paths in bindings.items():
        palette_details[family]=[]
        for path in paths:
            row=candidate_by_path.get(path,{})
            known=by_path.get(path)
            selected=selected_sources.get(path,{})
            checked=bool(known or selected or os.path.normcase(str(path)) in verified)
            palette_details[family].append(dict(path=str(path),category=row.get('category',''),
                match=known.get('identity_proof') if known else palette_hint(row,family,registered=registered_sources),
                identity_verified=checked,
                sha256=(known.get('source_sha256') if known else selected.get('sha256') or row.get('sha256')),
                canonical_sha256=(known.get('canonical_sha256') if known else
                                  row.get('canonical_sha256') if checked and registered_sources is not None else None)))
    report['editorial_sound_mix']={'events':receipts,'added':sum(item['status']=='added' for item in receipts),
                                  'reconsidered':sum(bool(item.get('reconsidered')) for item in receipts),
                                  'reserve_assets':sum(bool(item.get('used_reserve')) for item in receipts),
                                  'palette':{k:[str(p) for p in v] for k,v in bindings.items()},
                                  'palette_evidence':palette_details,
                                  'candidate_counts':dict(input=len(candidates),conflicting_paths=len(conflicts),
                                                          verified_recordings=len(curated),
                                                          by_family={k:len(v) for k,v in bindings.items()}),
                                  'status_counts':dict(Counter(item['status'] for item in receipts)),
                                  'reason_counts':dict(Counter(item.get('reason_code','other') for item in receipts)),
                                  'excluded_counts':dict(Counter(x.get('code','other') for item in receipts
                                                                 for x in item.get('excluded_variants',())))}
    if tail:
        report['editorial_sound_mix']['tail_protection']=tail
    return rendered,receipts
