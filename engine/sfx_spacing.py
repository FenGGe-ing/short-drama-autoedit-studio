"""Protect the audible span of a placed effect, including both sides of its attack."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

from sfx_rhythm import FPS, IMPACTS, IMPACT_FOLEY, family_of
from audio_track_contract import TAIL_FREEZE_FRAMES, TAIL_OVERLAY_FRAMES


# A nearby echo is distracting. Do not blacklist a fitting recording for
# an entire scene or episode. All identity and waveform checks share this gate.
REUSE_FRAMES = 12*FPS
_STEP = 48000//FPS


def prop_tap(samples,first,at,speech):
    """A short sync click in an 8 kHz dialogue gap can escape a full-frame RMS check."""
    if not speech:
        return
    step=8000//FPS
    x=np.asarray(samples).reshape(-1)
    n=len(x)//step
    if n<7:
        return
    blocks=x[:step*n].reshape(n,step//80,80)
    rms=np.sqrt(np.mean(blocks**2,axis=2))
    peaks=np.max(np.abs(blocks),axis=(1,2))
    times=first+np.arange(n)
    free=np.ones(n,dtype=bool)
    for a,b in speech:
        free&=(times<a-3)|(times>=b+3)
    for i in np.argsort(-peaks):
        if peaks[i]<.18:
            break
        if abs(times[i]-at)>12 or i<3 or i+3>=n or not free[i-3:i+4].all():
            continue
        body=float(rms[i].max())
        sides=np.r_[rms[i-3:i].ravel(),rms[i+1:i+4].ravel()]
        if (body>=.06 and body>=6*max(.005,float(np.median(sides))) and
                np.count_nonzero(sides>body*.6)<=1):
            center=int(times[i])
            return dict(feature='existing_action',origin='sync_tap',peak_frame=center,
                        record_frame=center-1,record_end_frame=center+3,rms_10ms=round(body,5),
                        peak=round(float(peaks[i]),5))


def sync_action(samples,first,at,family,speech):
    """Check the original or isolated mix before adding *any* dramatic accent.

    Keep the established per-family veto. A clear physical hit also competes
    with a psychological drop, and a short click can fall between RMS frames.
    Both tests require a real speech gap, regardless of the model's wording.
    """
    from audio_mix_preview import original_action

    if not speech or family not in IMPACTS | {'whoosh','ding','drop'}:
        return
    # A drop gets the shorter sweep look-around, not the heavy-hit radius.
    return (original_action(samples,first,at,'whoosh' if family=='drop' else family,speech)
            or prop_tap(samples,first,at,speech))


def _tail_onset(pcm,gain):
    """Report the audible rise separately from the conservative safe boundary."""
    signal=np.asarray(pcm)
    if (signal.shape!=(TAIL_OVERLAY_FRAMES*_STEP,2) or not np.isfinite(signal).all()
            or not math.isfinite(gain) or gain>0):
        raise ValueError('片尾采样或增益无法核对')
    # Channel peaks protect a brief click or one-sided sting. The loudest
    # block may be a later crescendo and cannot define the start.
    raw=np.max(np.abs(signal),axis=1)
    blocks=(raw*10**(gain/20)).reshape(-1,_STEP//4)
    rms=np.sqrt(np.mean(blocks**2,axis=1))
    heard=np.flatnonzero((rms>=10**(-62/20)) | (blocks.max(axis=1)>=10**(-50/20)))
    if not len(heard):
        raise ValueError('未确认片尾可闻起音')
    # Reclaim only complete frames of digital silence, with an extra frame
    # for decoder/trim uncertainty. Quiet fades remain entirely protected.
    first=int(np.flatnonzero(raw>1.e-6)[0])
    return dict(audible_onset_ms=int(heard[0])*10,crest_ms=int(np.argmax(rms))*10,
                silent_frames=first//_STEP,safe_frames=max(0,first//_STEP-1))


@lru_cache(maxsize=8)
def _tail_measurement(path,state,digest,ffmpeg,ffprobe,gain):
    from audio_mix_preview import source_pcm
    from local_evidence import file_state,fingerprint

    _,actual,_=fingerprint(path)
    if digest!=actual:
        raise ValueError('所选片尾已经更换')
    info=json.loads(subprocess.check_output([ffprobe,'-v','error','-show_entries',
                    'stream=codec_type,start_time,channels','-of','json',str(path)],
                    timeout=10,stderr=subprocess.PIPE))
    streams=info['streams']
    video=[s for s in streams if s.get('codec_type')=='video']
    audio=[s for s in streams if s.get('codec_type')=='audio']
    # Do not infer an offset from container duration or assume a downmix
    # if the template has several possible native routes.
    if (len(video)!=1 or len(audio)!=1 or audio[0].get('channels') not in (1,2)
            or any(float(s['start_time'])!=0 for s in video+audio)):
        raise ValueError('无法核对片尾声画的共同起点')
    pcm=source_pcm(dict(ffmpeg=ffmpeg),path,0,TAIL_OVERLAY_FRAMES/FPS,dual_mono=audio[0]['channels']==1)
    if state!=file_state(path):
        raise ValueError('片尾测量期间素材已改变')
    return _tail_onset(pcm,gain)


def tail_protection(job,frames):
    """Keep legacy and unmeasured endings at the original clip boundary."""
    selected=job.get('_selected_templates') or {}
    if not frames or not (job.get('tail_has_audio') or selected.get('tail_has_audio')):
        return None
    first=max(0,frames+TAIL_FREEZE_FRAMES-TAIL_OVERLAY_FRAMES)
    result=dict(clip_start=first,protected_start=first,status='clip_boundary')
    if not selected.get('tail_has_audio') or job.get('_score_workspace') or not first:
        return result
    try:
        from local_evidence import file_state

        source=Path(selected['tail_source']).resolve(strict=True)
        level=selected['tail_audio_level']
        if level['status']!='measured':
            return result
        measurement=_tail_measurement(source,file_state(source),selected['tail_sha256'],
                                      job['ffmpeg'],job['ffprobe'],float(level['gain_db']))
        result.update(measurement,status='measured',protected_start=first+measurement['safe_frames'])
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,subprocess.SubprocessError):
        result['reason']='片尾起音未核实，从片段起点保护原声'
    return result


def protected_ranges(job,frames=None,*,tail=None):
    """Half-open record intervals supplied by the timeline reader or the ending template."""
    ranges=[]
    for first,stop in job.get('_sfx_protected_ranges') or ():
        if 0<=first<stop:
            ranges.append((first,stop))
    if tail is None:
        tail=tail_protection(job,frames)
    if tail:
        # Allow the leading gap to extend into the freeze, while still
        # reserving the usual breath *before* the first possible sound.
        start=tail['protected_start']
        ranges.append((start,max(frames,start+1)))
    return ranges


def protected_window(ranges,at,frames,family):
    """Leave a little silence before a protected sting instead of cutting straight into it."""
    lo,hi=0,frames
    breath=12 if family in IMPACTS else 6
    for first,stop in ranges:
        if first-breath<=at<stop+breath:
            return at,at
        if stop<=at:
            lo=max(lo,stop+breath)
        elif first>at:
            hi=min(hi,first-breath)
    return lo,hi


def recording_id(raw):
    """Hash the same audible onset whether the decoder read two or six seconds."""
    samples=np.ascontiguousarray(raw,dtype='<f4')
    active=np.flatnonzero(np.max(np.abs(samples),axis=1)>.001)
    if len(active):
        samples=samples[active[0]:min(active[-1]+1,active[0]+48000)]
    return hashlib.sha256(samples.view('u1')).hexdigest()


def audible_bounds(data):
    """Find the rise and decay in 10 ms blocks after shaping, relative to the clip start."""
    blocks=data.reshape(-1,_STEP//4,data.shape[1])
    power=np.mean(np.square(blocks,dtype=np.float64),axis=(1,2))
    heard=np.flatnonzero(power>=max(1e-10,power.max()*1e-4))
    if not len(heard):
        return 0,len(data)//_STEP
    return int(heard[0])//4,int(heard[-1])//4+1


def _recordings(row):
    keys={key+':'+str(row[key]) for key in ('asset_id','library_sha256','recording_id') if row.get(key)}
    path=row.get('library_source') or row.get('path')
    if path:
        keys.add('path:'+str(Path(path)).casefold())
        stem=Path(path).stem
        if match:=re.fullmatch(r'(?:叙事|事件)音效_\d+_([0-9a-f]{16})',stem):
            keys.add('render:'+match[1])
        elif row.get('library_source'):
            keys.add('title:'+stem.casefold())
    # An existing native clip may only retain its editable display name.
    prefix,sep,title=(row.get('display_name') or '').partition('·')
    if sep and title.strip() and family_of({'display_name':prefix}):
        keys.add('title:'+title.strip().casefold())
    return frozenset(keys)


@dataclass(frozen=True)
class Span:
    attack: int
    start: int
    stop: int
    family: str
    recording: frozenset = frozenset()
    beat: str = ''
    editorial: bool = True


def track_span(row):
    first=round(row['record_start_s']*FPS)
    length=row.get('record_length_frames')
    if length is None:
        length=round((row['source_out_s']-row['source_in_s'])*FPS)
    timing=row.get('asset_timing') or {}
    begin,end=timing.get('audible_frames',(0,length))
    at=row.get('attack_frame',first)
    family=family_of(row)
    return Span(at,first+max(0,begin),first+min(end,length),family,_recordings(row),
                row.get('sfx_beat',''),row.get('sfx_editorial',row.get('event_type') not in IMPACT_FOLEY))


def existing_spans(job):
    return [track_span(row) for row in job.get('_sfx_existing_effects') or ()]


def variant_span(choice,spot,path,asset=None):
    timing=choice['measured']
    start,stop=timing['audible_frames']
    keys=_recordings(dict(library_source=str(path),recording_id=choice['recording_id'],
                         asset_id=(asset or {}).get('id'),library_sha256=(asset or {}).get('sha256')))
    return Span(spot['frame'],choice['first']+start,choice['first']+stop,family_of(spot),
                keys,spot.get('beat',''))


def clash(current,others):
    """Physical actions keep their own rhythm; a dramatic accent must respect both."""
    for prior in others:
        distance=abs(prior.attack-current.attack)
        if distance<REUSE_FRAMES and current.recording & prior.recording:
            return '邻近已用同一录音'
        if not (prior.editorial or current.editorial):
            continue
        if current.beat and current.beat==prior.beat:
            return '同一戏点已有声音'
        if distance<=2:
            return '同一落点已有原声或独立音效'
        # A retained physical impact need not be the nearest editorial hit.
        # Give it space on both sides even when a softer effect has no bass.
        if ((not prior.editorial and prior.family in IMPACTS or
             not current.editorial and current.family in IMPACTS) and distance<round(.5*FPS)):
            return '靠近现场动作声，保留同期声起音'
        heavy=prior.family in IMPACTS and current.family in IMPACTS
        if heavy and distance<(4*FPS if prior.editorial and current.editorial else 2*FPS):
            return '重击、重鼓或扫风重击起音太近'
        gap=max(current.start-prior.stop,prior.start-current.stop)
        if gap<(round(1.2*FPS) if heavy else 8):
            return '前后音效的可闻起音与尾音间隔不足'
    return ''
