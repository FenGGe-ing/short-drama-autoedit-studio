"""Raise the body of an editable score without riding the dialogue or baking media.

The original constant-gain pass and hot-mix guard supply a safe reference. Work
in positive dB relative to that reference. Every new ramp is a crossfade between
sample-aligned portions of the same file, on the existing two music tracks.
"""
import subprocess

import numpy as np
from scipy.signal import resample_poly

from audio_mix_preview import FPS, SAMPLES_PER_FRAME as STEP, _frame_range, effect_mix_window, effect_peak
from audio_track_contract import TAIL_FREEZE_FRAMES, TAIL_OVERLAY_FRAMES, _window, checked_transitions
from dialogue_loudness import native_gain_step
from music_gain import music_peak_envelope
from native.state import CancelledError, check_cancel
from score_headroom import _level_ramp

TARGET = -10.
_MUSIC_LIMIT = 10**(-3.6/20)
_MIX_LIMIT = 10**(-.55/20)
_MAX_LIFT = 14.


def _boost_room(dry, bed, want, other=None):
    """One dB allowance per picture frame. Include interpolation between samples.

    A protected original may already be hot. In that case forbid any further
    increase towards that rail. A cancellation on the opposite rail is safe.
    """
    count = len(bed)//STEP
    def peak(x):
        return np.abs(x.reshape(count, -1)).max(axis=1)
    raised = bed * 10**(want/20)
    risk = np.maximum(peak(dry+raised), peak(dry+bed)) > .58
    risk |= peak(raised if other is None else raised+other) > .39
    del raised
    result = np.full(count, want, dtype=float)
    if not risk.any():
        return result
    # Read neighbouring taps too, so frame boundaries are ordinary samples.
    # Only interpolate the frames close enough to affect the decision.
    pad = 16
    index = np.flatnonzero(risk)
    offsets = np.arange(-pad, STEP+pad)
    for first in range(0, len(index), 48):
        frames = index[first:first+48]
        pos = frames[:,None]*STEP+offsets
        def up(x):
            part = x[pos.clip(0, len(x)-1)]
            part[(pos<0)|(pos>=len(x))] = 0
            wave = resample_poly(part, 4, 1, axis=1)[:,4*pad:-4*pad]
            wave[:,::4] = part[:,pad:-pad]
            return wave
        sound, base = up(bed), up(dry)
        magnitude = np.maximum(np.abs(sound), 1e-8)
        direction = np.sign(sound)
        music_room = _MUSIC_LIMIT if other is None else _MUSIC_LIMIT-direction*up(other)
        room = np.minimum(music_room, _MIX_LIMIT-direction*base)
        ratio = np.min(room/magnitude, axis=(1,2))
        result[frames] = np.minimum(want, 20*np.log10(np.maximum(ratio,1.)))
    return result


def _steps(room, fade_in, fade_out, can_split):
    """Choose a few broad level changes, using the minimum safe gain per region.

    Merge the least useful neighbour first. Short peaks cost a short reduction,
    without making a cut at each beat. Ramps lie entirely in the louder region.
    """
    end = len(room)
    budget = min(8, 1+end//(6*FPS)) if can_split else 1
    if budget == 1:
        return [(0,end,native_gain_step(room.min()))]
    width = max(16, end//200)
    edges = [0, *range(fade_in+width, end-fade_out-width+1, width), end]
    seg = [(a,b,native_gain_step(room[a:b].min())) for a,b in zip(edges,edges[1:])]
    while len(seg)>1:
        def cost(i):
            a,b,g = seg[i]
            _,c,h = seg[i+1]
            return (abs(g-h)**2*(b-a if g>h else c-b), i)
        value,i = min(cost(i) for i in range(len(seg)-1))
        if len(seg)<=budget and value>=55:
            i = next((j for j in range(len(seg)-1) if abs(seg[j][2]-seg[j+1][2])<1.),None)
            if i is None:
                break
        left,right = seg[i:i+2]
        seg[i:i+2] = [(left[0],right[1],min(left[2],right[2]))]
    return seg


def _pieces(row, allowed, split, story_end):
    start,end = _frame_range(row)
    gain = float(row['gain_db'])
    if gain < -40. or gain >= 24.:
        return [row]
    fades = row['native_fades']
    fi,fo = fades['fade_in'],fades['fade_out']
    # Only the last clip can carry closing_fade. Keep preceding clips
    # completely inside the story even when the template has no audio.
    fo = max(fo,end-story_end)
    split = (split and row.get('source_fps', FPS)==FPS
             and not any(k in row for k in ('library_in_s','library_out_s','track'))
             and abs(row['source_out_s']-row['source_in_s']-(end-start)/FPS)<1e-6)
    steps = _steps(np.minimum(allowed,24.-gain),fi,fo,split)
    tail = dict(row,gain_db=round(gain+steps[0][2],1))
    pieces = []
    for left,right in zip(steps,steps[1:]):
        a,b,g = left
        _,c,h = right
        length = (b-a-(fi if a==0 else 0)) if g>h else (c-b-(fo if c==end-start else 0))
        width = min(max(10,round(3*abs(g-h))),22,(length-1)//2)
        edge = start+b
        first,last = (edge-width,edge) if g>h else (edge,edge+width)
        item,tail = _level_ramp(tail,first,last,end,round(g-h,1))
        # Independent scores must not accept a shortened same-source ramp.
        item['transition_out']['id'] = f"body-{row['score_cue']}-{first}"
        pieces.append(item)
    return [*pieces,tail]


def _meter(wave, cue):
    return music_peak_envelope(wave,fade_in_s=cue['fade_in_s'],fade_out_s=cue['fade_out_s'])


def _can_split(job):
    return (not job.get('_score_workspace') or
            (job.get('_score_tail_lanes') and job.get('_native_preview_music_fps')==FPS))


def _one(job, work, original, rows, cue, index, frames):
    start,end = (round(cue[key]*FPS) for key in ('start_s','end_s'))
    own = [r for r in rows if r['score_cue']==index]
    others = [r for r in rows if r['score_cue']!=index and
              _frame_range(r)[0]<end and _frame_range(r)[1]>start]
    if not own or min(_frame_range(r)[0] for r in own)!=start or max(_frame_range(r)[1] for r in own)!=end:
        raise ValueError('配乐分段与乐句范围不一致')
    wave = effect_mix_window(job,own,start,end)
    before = _meter(wave,cue)
    want = min(_MAX_LIFT,max(0.,TARGET-before['p50_dbfs']))
    info = dict(score_cue=index,before=before,after=before,status='unchanged')
    if want<.1:
        return own,info
    check_cancel(job,work)
    dry = effect_mix_window(job,original,start,end)
    neighbour = effect_mix_window(job,others,start,end) if others else None
    if neighbour is not None:
        dry += neighbour
    room = _boost_room(dry,wave,want,neighbour)
    # Existing local peak protection / loop joins may combine non-identical
    # phases. Keep both sides at their verified gains throughout the overlap.
    for left,right in zip(own,own[1:]):
        a,b = _frame_range(right)[0],_frame_range(left)[1]
        if b>a:
            room[a-start:b-start] = 0.
    # New edits may add a template after the analysed dialogue clock. Its
    # audio is not in this preview. Keep the original level across that tail.
    if not job.get('_score_workspace') and (job.get('_selected_templates') or {}).get('tail_has_audio',True):
        tail = frames+TAIL_FREEZE_FRAMES-TAIL_OVERLAY_FRAMES
        room[max(0,tail-start):] = 0.
    pieces = []
    for row in own:
        a,b = _frame_range(row)
        pieces.extend(_pieces(row,room[a-start:b-start],_can_split(job),frames))
    if pieces==own:
        info.update(status='headroom')
        return own,info
    checked_transitions([_window(r) for r in rows if r['score_cue']!=index]+
                        [_window(r) for r in pieces],'配乐')
    check_cancel(job,work)
    # Re-decode the final source offsets, including MP3 delay, original fades
    # and any new crossfades. Never assume that a seek reproduced identical PCM.
    changed = effect_mix_window(job,pieces,start,end)
    actual = _meter(changed,cue)
    base,trial = np.abs(dry+wave),np.abs(dry+changed)
    music = changed if neighbour is None else changed+neighbour
    if (np.any((trial>=1.-2**-22)&(base<1.-2**-22)) or
            np.any(trial>np.maximum(.976,base+.0001)) or
            np.max(np.abs(music))>_MUSIC_LIMIT+.005 or
            actual['p50_dbfs']<=before['p50_dbfs']+.04 or
            actual['p50_dbfs']>TARGET+1.5):
        info.update(status='guarded')
        return own,info
    info.update(status='balanced',after=actual,peak_dbfs=round(effect_peak(changed),3),
                mix_peak_dbfs=round(effect_peak(trial),3),gains_db=[r['gain_db'] for r in pieces])
    return pieces,info


def balance_score(job,work,original,music,frames,report):
    """Only refine new, verified original music before fitting SFX."""
    plan = report.get('music_plan') or {}
    if (not music or not job.get('ffmpeg') or not frames or not plan.get('cues')
            or plan.get('media_reference')!='original' or 'body_meter' in plan
            or any(r.get('music_reference')!='original' for r in music)):
        return
    result = dict(target_p50_dbfs=TARGET,window_s=.4,cues=[])
    rows = list(music)
    for i,cue in enumerate(plan['cues']):
        check_cancel(job,work)
        try:
            pieces,info = _one(job,work,original,rows,cue,i,frames)
        except CancelledError:
            raise
        except (KeyError,IndexError,TypeError,ArithmeticError,ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            result['cues'].append(dict(score_cue=i,status='unavailable',reason=str(exc)[:180]))
            report.setdefault('warnings',[]).append(f'配乐第 {i+1} 段未完成常态电平复测，保留原有增益。')
            continue
        result['cues'].append(info)
        if info['status']!='balanced':
            continue
        rows = sorted([r for r in rows if r['score_cue']!=i]+pieces,key=lambda r:r['record_start_s'])
        norm = cue['normalization']
        norm.update(reference_gain_db=norm['gain_db'],gain_db=pieces[0]['gain_db'],
                    clip_gain_db=pieces[0]['gain_db'],active_p85_after_dbfs=info['after']['p85_dbfs'],
                    active_p50_after_dbfs=info['after']['p50_dbfs'],clip_gains_db=info['gains_db'])
    music[:]=rows
    if any(r['status']=='balanced' for r in result['cues']):
        # Preserve the conservative starting mix as a diagnostic, not the
        # meter of the final gain plan. Transitions stay on the same clock.
        result['reference']={key:plan.pop(key) for key in ('normalization_target_active_p85_dbfs',
            'normalization_true_peak_ceiling_dbtp','mix_preview') if key in plan}
        for join in plan.get('transitions',()):
            if 'meter' in join:
                join['reference_meter']=join.pop('meter')
        plan['normalization_target_active_p50_dbfs']=TARGET
    plan['body_meter']=result
