"""Keep new music from overloading an already hot mix, without altering original sound.

Use the same source clocks and fades as the SFX preview. These are *sample*
estimates, not a measurement of a Resolve bus, limiter or plug-in.
"""
from copy import deepcopy
import math
from pathlib import Path
import subprocess

import numpy as np

from audio_mix_preview import FPS, SAMPLES_PER_FRAME as STEP, effect_mix_window, _frame_range
from native.state import check_cancel


# Shots and music changes never move. A small source slip is considered only
# on a single continuous, unaccented bed, with a complete retest afterwards.
_HANDLE = 5
_MARGIN = 10**(-.35/20)
_CLIP = 1-2**-22
_STEPS = (0., -.5, -1., -1.5, -2., -2.5, -3., -4., -5., -6.)
# Only an unpaired natural closing fade is eligible; this never moves the end.
_TAIL_MAX_FRAMES = round(1.4*FPS)
_TAIL_MAX_CUE_FRAMES = 90*FPS
_TAIL_SAMPLE_LIMIT = 10**(-.05/20)


def _db(x):
    return round(20*math.log10(max(float(x),1e-10)),3)


def _peaks(base, music, trim):
    result = base + music*10**(trim/20)
    before = abs(base)
    after = abs(result)
    # A protected original can already touch full scale. Do not demand
    # muting the music everywhere in order to "fix" that original.
    new = (after >= _CLIP) & (before < _CLIP)
    return (int(new.sum()), int((after >= _CLIP).sum()), float(after.max(initial=0.)))


def _read(job, work, original, music, frames):
    """Keep the sparse high points, plus neighboring music for the slip search."""
    blocks = []
    peak = 0.
    prior = 0.
    count = 0
    positions = {}
    # Bound the PCM working set on feature-length inputs as well.
    for start in range(0,frames,20*FPS):
        check_cancel(job,work)
        stop = min(frames,start+20*FPS)
        lo, hi = max(0,start-_HANDLE),min(frames,stop+_HANDLE)
        x = effect_mix_window(job, original, start,stop)
        y = effect_mix_window(job, music, lo,hi)
        offset = (start-lo)*STEP
        current = y[offset:offset+len(x)]
        peak = max(peak,float(np.max(abs(x+current),initial=0.)))
        prior = max(prior,float(np.max(abs(x),initial=0.)))
        # Calibrated beds peak at about -10 dB. Include all vulnerable
        # original samples and every actual near-overload, even for a
        # recording with unusual native decoder routing.
        i, ch = np.where((abs(x)>.64) | (abs(x+current)>.94))
        if not len(i):
            continue
        if len(i)>48000:
            # Very dense limiting is not a good candidate for phase-sensitive
            # changes. Keep all true overloads or report the dense input.
            mask = (abs(x[i,ch])>.90) | (abs(x[i,ch]+current[i,ch])>.91)
            i,ch = i[mask],ch[mask]
        count+=len(i)
        if count>480000:
            raise ValueError('原声持续接近满刻度，需检查现有混音电平')
        shifted = []
        for n in range(-_HANDLE,_HANDLE+1):
            pos = i+offset+n*STEP
            shifted.append(y[np.clip(pos,0,len(y)-1),ch])
        blocks.append((start*STEP+i,x[i,ch],np.stack(shifted,axis=1)))
        for t in np.unique(i[abs(x[i,ch]+current[i,ch])>=_CLIP]//STEP):
            positions[int(t)+start]=True
    if not blocks:
        return None
    at,x,y = [np.concatenate(values,axis=0) for values in zip(*blocks)]
    return dict(at=at,x=x,y=y,peak=peak,prior=prior,positions=sorted(positions))


def _candidate(row, cue, plan, rows):
    return (cue.get('score_kind') in ('suspense','neutral','warmth','aftermath','romance','menace')
            and _unanchored(row,cue,plan,rows))


def _unanchored(row, cue, plan, rows):
    if row.get('music_reference')!='original' or plan.get('single_requested_music'):
        return False
    if len(cue.get('library_passages',()))!=1 or any(
            r is not row and (r['score_cue']==row['score_cue'] or r['path']==row['path']) for r in rows):
        return False
    offer=cue.get('excerpt_selection') or {}
    if (offer.get('mode')!='measured_excerpt' or offer.get('bpm') or offer.get('bpm_confidence',0)>.45
            or offer.get('opening_pickup') or (offer.get('vocal_profile') or {}).get('vocal_activity')!='low'):
        return False
    for join in plan.get('transitions',()):
        if (join.get('measured_beat') or join.get('model_evidence')) and row['path'] in (
                join.get('from_source'),join.get('to_source')):
            return False
    return True


def _fade_envelope(row, positions, start, stop):
    """The preview's linear timeline fade at arbitrary sample positions."""
    fades=row.get('native_fades') or {}
    fade_in,fade_out=(int(fades.get(key,0)) for key in ('fade_in','fade_out'))
    position=positions-start*STEP
    envelope=np.ones(len(positions),dtype='float64')
    if fade_in:
        envelope*=np.clip(position/max(1,fade_in*STEP-1),0,1)
    if fade_out:
        remaining=(stop-start)*STEP-1-position
        envelope*=np.clip(remaining/max(1,fade_out*STEP-1),0,1)
    return envelope


def _at_risk(base, result):
    """Reserve part of the remaining headroom, up to 0.35 dB.

    Samples already near full scale are reviewed separately. One of them
    must not force a needless reduction of all other cues.
    """
    dry=abs(base)
    return bool(np.any((dry<_MARGIN) & (abs(result)>np.maximum(_MARGIN,1.-.30*(1.-dry)))))


def _grade(x, y, trim, slip=0):
    new, clipped, peak = _peaks(x,y,trim)
    result=abs(x+y*10**(trim/20))
    # A handful of samples already saturated in the reference must not
    # force the whole song down to the floor. Limit additional overshoot.
    fresh=float(np.max(result[abs(x)<_CLIP],initial=0.))
    exceed=round(max(0.,fresh-1.,peak-1.008),4)
    # A second, unrelated near-clip can be masked by a louder point already
    # present in the original. Reserve room for native decoder differences
    # wherever the original itself has that room.
    return (exceed>0 or new>0,exceed,new,_at_risk(x,result),fresh>.997,abs(trim)+abs(slip)*.4,abs(slip))


def _search(samples, rows, plan, can_slip):
    """Treat independent cues independently. Recheck the summed fades later."""
    at,x,y=(samples[k] for k in ('at','x','y'))
    trims={}
    offers=[]
    for cue_id,cue in enumerate(plan['cues']):
        indexes=[i for i,row in enumerate(rows) if row['score_cue']==cue_id]
        active=np.zeros(len(x),dtype=bool)
        for index in indexes:
            start,stop=_frame_range(rows[index])
            active |= (at>=start*STEP)&(at<stop*STEP)
        if not active.any():
            continue
        base=x[active]
        bed=y[active,_HANDLE]
        new,_,peak=_peaks(base,bed,0.)
        if not new and peak<=1.008:
            # Only reserve a little margin when it is the mix that is hot.
            if peak>_MARGIN and _at_risk(base,base+bed):
                g=next((t for t in _STEPS if not _at_risk(base,base+bed*10**(t/20))),-2.)
                trims[cue_id]=max(-2.,g)
            continue
        grade,trim=min((_grade(base,bed,t),t) for t in _STEPS)
        trims[cue_id]=trim
        if not can_slip or len(indexes)!=1 or not grade[0] and trim>=-2.:
            continue
        index=indexes[0]
        row=rows[index]
        if not _candidate(row,cue,plan,rows):
            continue
        start,stop=_frame_range(row)
        # Without an explicit fade, rows lacking a role can use a different
        # preview envelope; do not infer a source slip from those samples.
        if (row.get('native_fades') is None and 'role' not in row and
                (row.get('transition_in') or row.get('transition_out'))):
            continue
        position=at[active]
        envelope=_fade_envelope(row,position,start,stop)
        measured=cue['excerpt_selection'].get('analyzed_seconds',0.)
        for slip in range(-_HANDLE,_HANDLE+1):
            if (not slip or row['source_in_s']+slip/FPS<0
                    or row['source_out_s']+slip/FPS>measured):
                continue
            shifted_position=position+slip*STEP
            shifted_envelope=_fade_envelope(row,shifted_position,start,stop)
            # The neighboring mix is only attributable to this one row when
            # neither position overlaps another cue. Its audio already has a
            # timeline fade, so undo that envelope and apply the envelope at
            # the actual target. Avoid dividing by a nearly silent tail.
            mask=((position>=start*STEP)&(position<stop*STEP)&
                  (shifted_position>=start*STEP)&(shifted_position<stop*STEP)&
                  (envelope>=.5)&(shifted_envelope>=.5))
            for other in rows:
                if other is row:
                    continue
                other_start,other_stop=_frame_range(other)
                mask &= ~(((position>=other_start*STEP)&(position<other_stop*STEP))|
                          ((shifted_position>=other_start*STEP)&(shifted_position<other_stop*STEP)))
            if not np.any(mask & (abs(base+bed)>=_CLIP)):
                continue
            ratio=np.divide(envelope,shifted_envelope,out=np.zeros_like(envelope),where=mask)
            shifted=np.where(mask,y[active,_HANDLE+slip]*ratio,bed)
            best=min(_grade(base,shifted,t,slip) for t in _STEPS)
            if best<grade and (best[:3]<grade[:3] or best[-2]+.5<grade[-2]):
                offers.append((best[:3],best[-2]-grade[-2],abs(slip),index,slip))
    # One optional change, on the bed with the largest benefit. The full
    # decode, vocal, passage and crossfade measurements then run again.
    if offers:
        *_,index,slip=min(offers)
        return trims,index,slip
    return trims,None,0


def _slipped(job, work, plan, music, index, slip):
    from original_score import calibrate
    from music_vocal import vocal_profile
    rows=deepcopy(music)
    cues=deepcopy(plan['cues'])
    joins=deepcopy(plan.get('transitions',[]))
    row=rows[index]
    cue=cues[row['score_cue']]
    offer=cue['excerpt_selection']
    a=round(row['source_in_s']+slip/FPS,8)
    b=round(row['source_out_s']+slip/FPS,8)
    voice=vocal_profile(job,Path(row['path']),a,b-a,work)
    if voice.get('vocal_activity')!='low' or voice.get('prominent') is not False:
        return None
    offer.update(original_start_s=offer['start_s'],start_s=a,vocal_profile=voice,headroom_shift_frames=slip)
    cue['library_passages'][0].update(source_in_s=a,source_out_s=b)
    cue.update(library_source_in_s=a,library_source_out_s=b)
    row.update(source_in_s=a,source_out_s=b,library_source_in_s=a,library_source_out_s=b)
    for r in rows:
        r['gain_db']=0.
    calibrate(job,cues,rows,joins)
    return rows,cues,joins


def _apply(job, cues, rows, joins, trims):
    from original_score import _measure_window
    for i,trim in trims.items():
        if not trim:
            continue
        for row in rows:
            if row['score_cue']==i:
                row['gain_db']=round(row['gain_db']+trim,1)
        level=cues[i]['normalization']
        for k in ('clip_gain_db','gain_db','active_p85_after_dbfs'):
            if k in level:
                level[k]=round(level[k]+trim,3)
        level['mix_reserve_db']=-trim
    for join in joins:
        if join.get('kind')!='crossfade':
            continue
        pair=[r for r in rows if any((r.get(edge) or {}).get('id')==join['id']
                                    for edge in ('transition_in','transition_out'))]
        if not any(trims.get(r['score_cue']) for r in pair):
            continue
        if len(pair)!=2:
            raise ValueError('无法核对配乐交叉区间')
        first,last=join['start_frame'],join['end_frame']
        result=_measure_window(job,pair,first,last,None)['meter']
        join['meter']=dict(result,curve='linear_complementary',frames=last-first)


def _same_time(left,right):
    return (isinstance(left,(int,float)) and not isinstance(left,bool) and math.isfinite(left) and
            isinstance(right,(int,float)) and not isinstance(right,bool) and math.isfinite(right) and
            abs(left-right)<=1e-6)


def _tail_offer(data,rows,plan,frames,can_slip):
    """Predict a bounded closing-fade adjustment, never a final acceptance."""
    if not can_slip or data['prior']>=_CLIP:
        return None
    at,x,y=(data[k] for k in ('at','x','y'))
    bed=y[:,_HANDLE]
    clips=(abs(x)<_CLIP)&(abs(x+bed)>=_CLIP)
    if not clips.any():
        return None
    for index,row in enumerate(rows):
        cue_id=row['score_cue']
        cue=plan['cues'][cue_id]
        fade=row.get('native_fades') or {}
        closing=row.get('closing_fade')
        if (not isinstance(closing,dict) or set(closing)!={'start_frame','end_frame'} or
                cue.get('arc') not in ('steady','release') or
                row.get('transition_out') or row.get('closing_fade_reason') or
                cue.get('closing_fade_reason') or cue.get('native_fades')!=fade or
                cue.get('closing_fade')!=closing or not _candidate(row,cue,plan,rows)):
            continue
        first,last=_frame_range(row)
        old=fade.get('fade_out')
        lead=fade.get('fade_in')
        passage=cue['library_passages'][0] if len(cue['library_passages'])==1 else {}
        if (type(old) is not int or type(lead) is not int or old<1 or lead<0 or last!=frames or
                not _same_time(row.get('record_start_s'),first/FPS) or
                not _same_time(cue.get('start_s'),first/FPS) or
                not _same_time(cue.get('end_s'),last/FPS) or
                type(passage.get('start_frame')) is not int or type(passage.get('end_frame')) is not int or
                passage.get('start_frame')!=first or passage.get('end_frame')!=last or
                any(not _same_time(passage.get('source_'+side+'_s'),row.get('source_'+side+'_s')) or
                    not _same_time(cue.get('library_source_'+side+'_s'),row.get('source_'+side+'_s')) or
                    not _same_time(row.get('library_source_'+side+'_s'),row.get('source_'+side+'_s'))
                    for side in ('in','out')) or
                not _same_time(row['source_out_s']-row['source_in_s'],(last-first)/FPS) or
                closing.get('end_frame')!=last or closing.get('start_frame')!=last-old or
                round(float(row.get('fade_out_s',-1))*FPS)!=old or
                round(float(cue.get('fade_out_s',-1))*FPS)!=old):
            continue
        norm=cue.get('normalization') or {}
        previous=norm.get('active_p85_after_dbfs')
        if not isinstance(previous,(int,float)) or not math.isfinite(previous):
            continue
        length=last-first
        if length>_TAIL_MAX_CUE_FRAMES:
            continue
        # Keep the tail natural and bounded on every cue.  Do not move the
        # record cut, crossfade, source range or overall clip gain.
        limit=min(2*old,_TAIL_MAX_FRAMES,length-lead-1)
        if limit<=old or np.any(at[clips]<(last-limit)*STEP):
            continue
        old_env=_fade_envelope(row,at,first,last)
        first_safe=None
        for width in range(old+1,limit+1):
            if first_safe is not None and width>first_safe[0]+1:
                break
            affected=(at>=(last-width)*STEP)&(at<last*STEP)
            if np.any(clips & (~affected | (old_env<1e-6))):
                continue
            if any(other is not row and _frame_range(other)[0]<last and
                   _frame_range(other)[1]>last-width for other in rows):
                continue
            new_row=dict(row,native_fades=dict(fade,fade_out=width))
            new_env=_fade_envelope(new_row,at,first,last)
            ratio=np.divide(new_env,old_env,out=np.zeros_like(old_env),where=old_env>0)
            changed=np.where(affected,bed*ratio,bed)
            new,full,peak=_peaks(x,changed,0.)
            # Retain a little sample-peak room where the original permits it;
            # do not demand changing an original that is itself near 0 dBFS.
            if not new and not full and peak<=max(data['prior'],_TAIL_SAMPLE_LIMIT):
                clipped_peak=float(np.max(abs(x[clips]+changed[clips]),initial=0.))
                if first_safe is None:
                    first_safe=(width,peak,clipped_peak)
                else:
                    # A longer fade can weaken anti-phase cancellation at a
                    # different point. Prefer it only when the clipped points
                    # improve and the overall estimate does not get hotter.
                    chosen=width if peak<=first_safe[1]+1e-7 and clipped_peak<first_safe[2]-1e-7 else first_safe[0]
                    return index,old,chosen
        if first_safe is not None:
            return index,old,first_safe[0]
    return None


def _try_tail(job,work,original,rows,cues,joins,frames,plan,data,can_slip):
    try:
        offer=_tail_offer(data,rows,dict(plan,cues=cues),frames,can_slip)
    except Exception as exc:
        from native.state import CancelledError
        if isinstance(exc,CancelledError):
            raise
        return None
    if not offer:
        return None
    index,old,width=offer
    # A prediction cannot establish safety. Decode the whole sum again and
    # remeasure the active music level. Only the successful path costs more.
    try:
        trial_rows,trial_cues=deepcopy((rows,cues))
        row=trial_rows[index]
        cue=trial_cues[row['score_cue']]
        _,last=_frame_range(row)
        for target in (row,cue):
            target['native_fades']['fade_out']=width
            target['closing_fade']=dict(target['closing_fade'],start_frame=last-width,end_frame=last)
            target['fade_out_s']=width/FPS
        checked=_read(job,work,original,trial_rows,frames)
        if (not checked or _result(checked)[0] or _result(checked)[2] or
                _result(checked)[1]>max(data['prior'],_TAIL_SAMPLE_LIMIT)+1e-7):
            return None
        from audio_mix_preview import window
        from music_gain import music_peak_envelope
        first,last=_frame_range(row)
        measured=window(job,[row],first,last)
        envelope=music_peak_envelope(measured,fade_in_s=cue['fade_in_s'],fade_out_s=cue['fade_out_s'])
        p85=float(envelope['p85_dbfs'])
        norm=cue['normalization']
        previous=float(norm['active_p85_after_dbfs'])
        if not math.isfinite(p85) or p85<previous-.5:
            return None
        norm['headroom_tail_p85_before_dbfs']=previous
        norm['active_p85_after_dbfs']=round(p85,3)
        norm['headroom_tail_p85_basis']='active_windows_excluding_fades'
        return trial_rows,trial_cues,checked,dict(tail_score_cue=row['score_cue'],
                tail_fade_before_frames=old,tail_fade_after_frames=width,
                tail_max_attenuation_db=round(-20*math.log10((old*STEP-1)/(width*STEP-1)),3))
    except Exception as exc:
        from native.state import CancelledError
        if isinstance(exc,CancelledError):
            raise
        return None


def _hotspot(data):
    """Find one dense, brief cluster of already saturated original samples."""
    at,x,y=(data[k] for k in ('at','x','y'))
    dry=abs(x)
    added=(dry<_CLIP)&(abs(x+y[:,_HANDLE])>=_CLIP)
    if not added.any() or (dry[added]<.80).any():
        return None
    # Never turn a pair of distant peaks into a single long silence. A
    # separate mild peak can only be handled by a short complementary ramp.
    events=np.unique(at[added]//STEP)
    groups=np.split(events,np.flatnonzero(np.diff(events)>FPS//2)+1)
    if len(groups)>2:
        return None
    def count(group):
        return int(((dry>=_CLIP)&(at>=(group[0]-FPS//2)*STEP)&(at<(group[-1]+FPS//2+1)*STEP)).sum())
    primary=max(groups,key=count)
    lo,hi=int(primary[0]),int(primary[-1])
    # Include the entire local source transient plus one frame at each end.
    margin=FPS//2
    saturated=(dry>=_CLIP)&(at>=(lo-margin)*STEP)&(at<(hi+margin+1)*STEP)
    if int(saturated.sum())<20:
        return None
    first=min(lo,int(at[saturated].min()//STEP))-1
    last=max(hi,int(at[saturated].max()//STEP))+2
    # The safety frame on each side is padding, not part of the overload.
    # Bound the actual burst to 0.6 s. Never merge distant transients.
    if last-first-2<=round(.6*FPS):
        return first,last
    return None


def _gentle_reserve(data,clips,first,last,width):
    """One smaller, well separated overload in the same sustained passage.

    A 3 to 9 dB dip keeps the score audible here. Reject a second severe
    burst, a nearby cue edge or any need to change the rest of the bed.
    """
    at,x,y=(data[k] for k in ('at','x','y'))
    bed=y[:,_HANDLE]
    hot=(abs(x)<_CLIP)&(abs(x+bed)>=_CLIP)&((at<first*STEP)|(at>=last*STEP))
    if not hot.any():
        return None
    a,b=int(at[hot].min()//STEP)-1,int(at[hot].max()//STEP)+2
    if b-a>round(.6*FPS) or not (b+8*FPS<=first or last+8*FPS<=a):
        return None
    index=0 if b<first else 2
    row=clips[index]
    start,end=_frame_range(row)
    if a-width-start-row['native_fades']['fade_in']<FPS or end-b-width-row['native_fades']['fade_out']<FPS:
        return None
    part=(at>=(a-width)*STEP)&(at<(b+width)*STEP)
    weight=np.clip(np.minimum(at[part]-(a-width)*STEP,(b+width)*STEP-1-at[part])/(width*STEP-1),0.,1.)
    for drop in (3,6,9):
        trial=bed[part]*(1.-weight+weight*10**(-drop/20))
        new,_,peak=_peaks(x[part],trial,0.)
        if not new and peak<=1.005:
            before,quiet=_level_ramp(row,a-width,a,end,drop)
            quiet,after=_level_ramp(quiet,b,b+width,end,-drop)
            clips[index:index+1]=[before,quiet,after]
            return dict(start_frame=a,end_frame=b,ramp_frames=width,drop_db=drop)
    return None


def _editable_passage(row,cue,plan,music):
    """A single verified, unaccented source range with no prior internal edits."""
    start,end=_frame_range(row)
    if (row.get('role')!='music' or row.get('source_fps',FPS)!=FPS
            or cue.get('arc') not in ('steady','release') or not _unanchored(row,cue,plan,music)
            or cue['excerpt_selection']['vocal_profile'].get('prominent')
            or not -40.<float(row['gain_db'])<=30. or end-start>_TAIL_MAX_CUE_FRAMES
            or cue.get('native_fades')!=row['native_fades']
            or any(k in row for k in ('library_in_s','library_out_s'))):
        return False
    passage=cue['library_passages'][0]
    return (passage.get('start_frame')==start and passage.get('end_frame')==end
            and _same_time(row['record_start_s'],start/FPS)
            and _same_time(cue['start_s'],start/FPS) and _same_time(cue['end_s'],end/FPS)
            and _same_time(row['source_out_s']-row['source_in_s'],(end-start)/FPS)
            and all(_same_time(record[prefix+side+'_s'],row['source_'+side+'_s'])
                    for side in ('in','out') for record,prefix in (
                        (passage,'source_'),(cue,'library_source_'),(row,'library_source_'))))


def _source_at(row,frame):
    # A half-frame source is legal. A binary addition here could round down
    # on one side and up on the other when converted by native.clips.
    from fractions import Fraction
    start,_=_frame_range(row)
    return float(Fraction(str(row['source_in_s']))+Fraction(frame-start,FPS))


def _dip_clips(row,first,last,width):
    """Keep one passage, the same source clock and both external transitions.

    Three editable pieces let Resolve ease out and back in around a short,
    already saturated original. No gap, loop, baked media or source edit.
    """
    start,end=_frame_range(row)
    left,middle,right=(deepcopy(row) for _ in range(3))
    for clip,a,b in ((left,start,first),(middle,first,last),(right,last,end)):
        clip.update(record_start_s=a/FPS,record_length_frames=b-a)
        if a>start:
            clip.pop('transition_in',None)
            clip.pop('fade_in_s',None)
            clip['source_in_s']=clip['library_source_in_s']=_source_at(row,a)
        if b<end:
            for key in ('transition_out','fade_out_s','closing_fade','closing_fade_reason','ending_music'):
                clip.pop(key,None)
            clip['source_out_s']=clip['library_source_out_s']=_source_at(row,b)
    left['native_fades']['fade_out']=right['native_fades']['fade_in']=width
    middle.update(gain_db=-84.,native_fades=dict(fade_in=1,fade_out=1))
    return [left,middle,right]


def _try_dip(job,work,original,music,frames,plan,data):
    """Do not shift the source or trim the rest of the score to solve a local peak."""
    from audio_track_contract import checked_transitions, _window
    from music_gain import music_peak_envelope
    from native.state import CancelledError
    try:
        spot=_hotspot(data)
        if not spot:
            return None
        first,last=spot
        width=round(.6*FPS)
        # Keep the local fades clear of every transition, existing fade and
        # repeat. Do not infer a media clock for non-25 fps source clips.
        target=[(i,r) for i,r in enumerate(music) if _frame_range(r)[0]<last+width
                and _frame_range(r)[1]>first-width]
        if len(target)!=1:
            return None
        i,row=target[0]
        start,end=_frame_range(row)
        cue=plan['cues'][row['score_cue']]
        fades=row['native_fades']
        if (not _editable_passage(row,cue,plan,music)
                or first-width-start-fades['fade_in']<FPS or end-fades['fade_out']-last-width<FPS):
            return None
        previous=float(cue['normalization']['active_p85_after_dbfs'])
        clips=_dip_clips(row,first,last,width)
        center=clips[1]['gain_db']
        extra=_gentle_reserve(data,clips,first,last,width) if job.get('_score_tail_lanes') else None
        trial=music[:i]+clips+music[i+1:]
        checked_transitions([_window(r) for r in trial],'配乐')
        checked=_read(job,work,original,trial,frames)
        if not checked:
            return None
        added,peak,full=_result(checked)
        def regions(measure):
            t=measure['at']
            local=(t>=(first-width)*STEP)&(t<(last+width)*STEP)
            if extra:
                local |= (t>=(extra['start_frame']-width)*STEP)&(t<(extra['end_frame']+width)*STEP)
            level=abs(measure['x']+measure['y'][:,_HANDLE])
            return level[local].max(initial=0.),level[~local].max(initial=0.)
        local,other=regions(checked)
        # Fewer total clipped samples can conceal new overloads. Check the
        # local peak and all other regions independently, keeping the original
        # warning even after the newly introduced overloads are gone.
        if (added or full>int((abs(checked['x'])>=_CLIP).sum())
                or peak>float(data['peak'])+1e-7 or local>1.005
                or other>regions(data)[1]+1e-6):
            return None
        measured=effect_mix_window(job,clips,start,end)
        envelope=music_peak_envelope(measured,fade_in_s=cue['fade_in_s'],fade_out_s=cue['fade_out_s'])
        p85=float(envelope['p85_dbfs'])
        if not math.isfinite(p85) or not math.isfinite(previous) or p85<previous-.5:
            return None
        change=dict(score_cue=row['score_cue'],start_frame=first,end_frame=last,
                    ramp_frames=width,center_gain_db=center,
                    prior_added_samples=_result(data)[0],previous_p85_dbfs=previous)
        if extra:
            change['gentle_reserve']=extra
        cue['normalization'].update(local_peak_dip=change,active_p85_after_dbfs=round(p85,3))
        music[:]=trial
        return checked,change
    except CancelledError:
        raise
    except (KeyError,TypeError,ValueError,IndexError,ArithmeticError,OSError,RuntimeError,subprocess.SubprocessError):
        return None


def _level_ramp(row,first,last,end,drop_db):
    """Two sample-aligned portions of one recording, with complementary fades."""
    start,_=_frame_range(row)
    left,right=deepcopy(row),deepcopy(row)
    join=dict(id=f"reserve-{row['score_cue']}-{first}",kind='crossfade',
              start_frame=first,end_frame=last,anchor_frame=last)
    left.update(record_length_frames=last-start,source_out_s=_source_at(row,last),
                library_source_out_s=_source_at(row,last),transition_out=join)
    left['native_fades']['fade_out']=last-first
    for key in ('ending_music','closing_fade','closing_fade_reason','fade_out_s'):
        left.pop(key,None)
    right.update(record_start_s=first/FPS,record_length_frames=end-first,
                 source_in_s=_source_at(row,first),library_source_in_s=_source_at(row,first),transition_in=join,
                 gain_db=round(row['gain_db']-drop_db,1))
    right.pop('fade_in_s',None)
    right['native_fades']['fade_in']=last-first
    return [left,right]


def _try_end_layer(job,work,original,music,frames,plan,data):
    """Protect a short, still overloaded outro without silencing its last beat.

    The normal bounded fade is preferred. If it is insufficient and both
    music lanes are clear, ramp to a quieter copy on the same media clock.
    Both halves reference the original recording. Nothing is time stretched.
    """
    from audio_track_contract import checked_transitions, _window
    from music_gain import music_peak_envelope
    from native.state import CancelledError
    try:
        at,x,y=(data[k] for k in ('at','x','y'))
        bed=y[:,_HANDLE]
        hot=(abs(x)<_CLIP)&(abs(x+bed)>=_CLIP)
        if not hot.any() or at[hot].min()<(frames-_TAIL_MAX_FRAMES)*STEP:
            return None
        i=max(range(len(music)),key=lambda k:_frame_range(music[k])[1])
        row=music[i]
        cue=plan['cues'][row['score_cue']]
        start,end=_frame_range(row)
        fades=row['native_fades']
        tail=fades['fade_out']
        if (end!=frames or not _editable_passage(row,cue,plan,music)
                or row.get('transition_out') or row.get('closing_fade_reason') or cue.get('closing_fade_reason')
                or not isinstance(tail,int) or not 1<=tail<=_TAIL_MAX_FRAMES
                or row.get('closing_fade')!=dict(start_frame=end-tail,end_frame=end)
                or cue.get('closing_fade')!=row['closing_fade']
                or not _same_time(row.get('fade_out_s'),tail/FPS) or not _same_time(cue.get('fade_out_s'),tail/FPS)):
            return None
        last=min(int(at[hot].min()//STEP)-1,end-tail-1)
        first=last-round(.6*FPS)
        if (end-first>(end-start)//5 or first-start-fades['fade_in']<FPS
                or any(other is not row and _frame_range(other)[1]>first for other in music)):
            return None
        weight=np.clip((at-first*STEP)/((last-first)*STEP-1),0.,1.)
        ceiling=max(data['prior'],_TAIL_SAMPLE_LIMIT)
        changed=at>=first*STEP
        prior_outside=float(abs(x[~changed]+bed[~changed]).max(initial=0.))
        # A near-full but safe peak elsewhere must not force a deeper fade
        # (or prevent fixing the actual overload at the end of the cue).
        # Keep the full-song clipping check and compare both regions again.
        if prior_outside>=_CLIP:
            return None
        for drop in (3,6,9,12,15,18,21,24):
            trial_bed=bed*(1.-weight+weight*10**(-drop/20))
            if float(abs(x[changed]+trial_bed[changed]).max())<=ceiling:
                break
        else:
            return None
        clips=_level_ramp(row,first,last,end,drop)
        trial=music[:i]+clips+music[i+1:]
        checked_transitions([_window(r) for r in trial],'配乐')
        checked=_read(job,work,original,trial,frames)
        if not checked or _result(checked)[2]:
            return None
        inside=checked['at']>=first*STEP
        level=abs(checked['x']+checked['y'][:,_HANDLE])
        if (level[inside].max(initial=0.)>ceiling+1e-7
                or level[~inside].max(initial=0.)>prior_outside+1e-6):
            return None
        measured=effect_mix_window(job,clips,start,end)
        energy=music_peak_envelope(measured,fade_in_s=cue['fade_in_s'],fade_out_s=cue['fade_out_s'])
        p85=float(energy['p85_dbfs'])
        previous=float(cue['normalization']['active_p85_after_dbfs'])
        if not math.isfinite(p85) or not math.isfinite(previous) or p85<previous-.5:
            return None
        change=dict(score_cue=row['score_cue'],ramp_start_frame=first,ramp_end_frame=last,
                    end_frame=end,drop_db=drop,prior_added_samples=_result(data)[0],
                    previous_p85_dbfs=previous)
        cue['normalization'].update(tail_reserve=change,active_p85_after_dbfs=round(p85,3))
        music[:]=trial
        return checked,change
    except CancelledError:
        raise
    except (KeyError,TypeError,ValueError,IndexError,ArithmeticError,OSError,RuntimeError,subprocess.SubprocessError):
        return None


def _result(data):
    new,full,peak=_peaks(data['x'],data['y'][:,_HANDLE],0.)
    return (new,peak,full)


def _adjust(job,work,original,music,frames,plan,initial,can_slip):
    trims,index,slip=_search(initial,music,plan,can_slip)
    options=[]
    if index is not None:
        shifted=_slipped(job,work,plan,music,index,slip)
        if shifted:
            data=_read(job,work,original,shifted[0],frames)
            if data:
                shift_trims,_,_=_search(data,shifted[0],plan,False)
                cue=music[index]['score_cue']
                # The shifted but untrimmed waveform can have more overloads
                # than the original yet have none after the proposed trim.
                # Judge the complete candidate, not that intermediate state.
                options.append((shifted,shift_trims,dict(slip_frames=slip,score_cue=cue)))
    if any(trims.values()):
        options.append((deepcopy((music,plan['cues'],plan.get('transitions',[]))),trims,{}))
    winner=None
    before=_result(initial)
    for (rows,cues,joins),levels,change in options:
        _apply(job,cues,rows,joins,levels)
        # Recalibration after a slip can itself change clip gain. Bound the
        # total attenuation relative to the original plan, not just the
        # additional trim, so a safe peak cannot silently bury the music.
        if (len(rows)!=len(music) or any(float(after.get('gain_db',0.)) <
                float(before_row.get('gain_db',0.))+min(_STEPS)-.05
                for before_row,after in zip(music,rows))):
            continue
        data=_read(job,work,original,rows,frames)
        if not data:
            continue
        rescue=_try_tail(job,work,original,rows,cues,joins,frames,plan,data,can_slip)
        if rescue:
            rows,cues,data,tail_change=rescue
            change.update(tail_change)
        new,peak,full=_result(data)
        if (new>before[0] or peak>max(1.008 if initial['prior']>=_CLIP else 0.,before[1])+.0001
                or full>before[2]):
            continue
        rank=(new>0,new,round(max(0.,peak-1.008),5),sum(abs(t) for t in levels.values()))
        if not winner or rank<winner[0]:
            winner=rank,rows,cues,joins,data,levels,change
        if not new and peak<=1.008:
            break
    if winner:
        _,rows,cues,joins,data,levels,change=winner
        music[:]=rows
        plan.update(cues=cues,transitions=joins)
        change.update(cue_trim_db=[levels.get(i,0.) for i in range(len(cues))],
                      trim_db=min(levels.values(),default=0.))
        return data,change
    return initial,dict(trim_db=0.)


def protect_score(job, work, original, music, frames, report):
    plan=report.get('music_plan') or {}
    if (not original or not music or not frames or not job.get('ffmpeg') or
            plan.get('media_reference')!='original' or not plan.get('cues') or
            any(r.get('music_reference')!='original' for r in music)):
        return
    record=plan['mix_preview']=dict(method='pre_sfx_stereo_sample_preview_v1',original_unchanged=True)
    if job.get('_native_preview_music_fps'):
        record['music_source_clock_fps']=job['_native_preview_music_fps']
    try:
        data=_read(job,work,original,music,frames)
        if not data:
            record.update(status='below_guard')
            return
        record.update(before_dbfs=_db(data['peak']),source_dbfs=_db(data['prior']),
                      overload_frames=data['positions'][:25],source_full_scale_samples=int(
                          (abs(data['x'])>=_CLIP).sum()))
        if data['peak']<_MARGIN or (data['peak']<1. and data['prior']>=data['peak']
                and not _at_risk(data['x'],data['x']+data['y'][:,_HANDLE])):
            record.update(status='below_guard',after_dbfs=record['before_dbfs'])
            return
        info=report.get('score_evidence') or {}
        can_slip=(job.get('_score_workspace') and str(info.get('native_fps',25)) in ('25','25.0')
                  and info.get('audio_method')=='resolve_reference'
                  and not job.get('music_file') and data['peak']>=1.)
        data,change=_adjust(job,work,original,music,frames,plan,data,can_slip)
        if can_slip and data['prior']>=_CLIP and job.get('_native_preview_music_fps')==FPS:
            dip=_try_dip(job,work,original,music,frames,plan,data)
            if dip:
                data,change['local_peak_dip']=dip
        elif (can_slip and job.get('_score_tail_lanes') and job.get('_native_preview_music_fps')==FPS
              and data['prior']<_CLIP and _result(data)[0]):
            reserve=_try_end_layer(job,work,original,music,frames,plan,data)
            if reserve:
                data,change['tail_reserve']=reserve
        new,peak,full=_result(data)
        record.update(status='review' if full else 'checked',after_dbfs=_db(peak),
                      added_full_scale_samples=new,full_scale_samples=full,**change)
        if full:
            msg=('原声本身已触及满刻度，叠加预估未新增满刻度采样，建议核对原声峰值。'
                 if not new else '原声与配乐叠加预估仍触及满刻度，已保留原声，请复核混音电平。')
            report.setdefault('warnings',[]).append(msg)
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        record.update(status='unavailable',reason=str(exc)[:180])
        report.setdefault('warnings',[]).append('未能完整预估原声与配乐叠加电平，请复核混音。')
