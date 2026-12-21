"""Frame-accurate continuity checks and same-recording phrase joins for the score."""
import math
from pathlib import Path
import uuid

import numpy as np

from music_arrangement import FPS

SAMPLES_PER_FRAME = 48000 // FPS
MIN_PHRASE_FRAMES = 4 * FPS


def db(amplitude):
    return round(20*math.log10(max(float(amplitude),1e-12)),3)


def audible_passage(data):
    count = len(data)//SAMPLES_PER_FRAME
    if not count:
        raise ValueError('所选配乐不足一帧')
    blocks = data[:count*SAMPLES_PER_FRAME].reshape(count,SAMPLES_PER_FRAME,-1)
    rms = np.sqrt(np.mean(np.square(blocks,dtype=np.float64),axis=(1,2)))
    floor = max(10**(-68/20),float(np.quantile(rms,.9))*10**(-38/20))
    quiet = rms<floor
    breaks = np.flatnonzero(np.diff(np.r_[False,quiet,False])).reshape(-1,2)
    longest = max((int(b-a) for a,b in breaks),default=0)
    if quiet.all() or longest>=20 or any((a==0 or b==count) and b-a>3 for a,b in breaks):
        raise ValueError(f'所选配乐含静音或过低电平，最长 {longest} 帧')
    return dict(quiet_floor_dbfs=db(floor),longest_quiet_frames=longest,
                first_frames_rms_dbfs=db(np.sqrt(np.mean(rms[:5]**2))),
                last_frames_rms_dbfs=db(np.sqrt(np.mean(rms[-5:]**2))))


def _loop_points(data, bpm):
    count = len(data)//SAMPLES_PER_FRAME
    if count < MIN_PHRASE_FRAMES:
        raise ValueError('可用于接续的同曲乐句不足四秒')
    width = min(6,count//12)
    blocks = data.reshape(count,SAMPLES_PER_FRAME,-1)
    # Compare stereo energy and spectral shape on both sides of a prospective
    # join. A beat-based loop spans an integer number of four-beat groups.
    spectrum = np.abs(np.fft.rfft(blocks[:,::4,:]*np.hanning(SAMPLES_PER_FRAME//4)[None,:,None],axis=1))
    levels = np.stack([np.sqrt(np.mean(band**2,axis=(1,2))) for band in np.array_split(spectrum,8,axis=1)],axis=1)
    levels = np.log(levels+max(1e-8,float(np.max(levels))*.0005))
    metered = bpm and 40<=bpm<=200
    if metered:
        bar = 4*60/bpm*FPS
        periods = [round(n*bar) for n in range(1,int((count-width)/bar)+1)
                   if n*bar>=max(2*FPS,count*.50)]
    else:
        periods = []
    if not periods:
        metered = False
        periods = range(max(2*FPS,count*2//3),count-width+1,2)
    best = None
    for period in periods:
        for start in range(0,min(32,count-period-width)+1,2):
            exit_at = start+period
            error = float(np.mean(np.abs(levels[start:start+width]-levels[exit_at:exit_at+width])))
            a,b = blocks[start:start+width,::12],blocks[exit_at:exit_at+width,::12]
            corr = float(np.sum(a*b)/(np.sqrt(np.sum(a*a)*np.sum(b*b))+1e-12))
            cost = error + .30*max(0.,-corr) + .24*(1-period/count)
            if best is None or cost<best[0]:
                best = cost,start,exit_at
    if best is None:
        raise ValueError('未找到可接续的同曲乐句边界')
    _,start,exit_at = best
    return dict(start_frame=start,exit_frame=exit_at,overlap_frames=width,
                period_frames=exit_at-start,method='measured_four_beat_groups' if metered else 'spectral_phrase_join')


def extend_passage(data, duration, bpm=None):
    size = SAMPLES_PER_FRAME
    count = len(data)//size
    data = data[:count*size]
    if duration<=count:
        return data[:duration*size],None
    loop = _loop_points(data,bpm)
    start,leave,width = (loop[k]*size for k in ('start_frame','exit_frame','overlap_frames'))
    output = np.empty((duration*size,data.shape[1]),dtype=data.dtype)
    output[:leave] = data[:leave]
    ramp = np.linspace(0,1,width,dtype=data.dtype)[:,None]
    joined = data[leave:leave+width]*(1-ramp) + data[start:start+width]*ramp
    cycle = np.concatenate((joined,data[start+width:leave]))
    for at in range(leave,len(output),len(cycle)):
        take = min(len(cycle),len(output)-at)
        output[at:at+take] = cycle[:take]
    loop.update(source_passage_frames=count,rendered_frames=duration)
    return output,loop


def measured_accent(profile,start_s,source_offset,anchor,min_frame,max_frame):
    """Place the edit at an observed low-frequency attack near the dramatic anchor."""
    from music_features import _peaks, pulse_metrics

    series = np.asarray(profile.get('low_onset_series',[]),dtype=float)
    hop = profile.get('pulse_hop_seconds',.01)
    origin = profile.get('pulse_origin_seconds',.032)
    when = start_s+source_offset/FPS
    lo = max(0,math.floor((when-3.5-origin)/hop))
    hi = min(len(series),math.ceil((when+6.-origin)/hop))
    local = series[lo:hi]
    pulse = pulse_metrics(local,len(local)*hop,hop)
    if pulse['bpm'] is None or pulse['bpm_confidence']<.65:
        return None
    peaks = _peaks(local,hop)
    if not len(peaks):
        return None
    # A regular pulse alone gives a tempo but cannot identify an accented hit.
    strengths = local[peaks]
    median = float(np.median(strengths))
    threshold = max(.22,median*1.16,float(np.quantile(strengths,.75))*.92)
    hits = []
    for index in peaks:
        seconds = origin+(lo+index)*hop
        # Cropping at the beginning of the containing frame retains the attack.
        record = anchor+math.floor((seconds-when)*FPS+1e-7)
        if (min_frame<=record<=max_frame and abs(record-anchor)<=2 and abs(seconds-when)<=2/FPS+1e-8
                and local[index]>=threshold):
            hits.append((abs(seconds-when),-local[index],record,seconds))
    if not hits:
        return None
    _,strength,record,seconds = min(hits)
    return dict(frame=record,source_accent_s=round(seconds,5),source_anchor_s=round(when,5),
                offset_frames=record-anchor,accent_strength=round(-float(strength),5),
                median_pulse_strength=round(median,5),bpm=pulse['bpm'],bpm_confidence=pulse['bpm_confidence'])


def overlap_meter(outgoing,incoming,start,end,ffmpeg):
    import soundfile as sf
    from music_gain import measure_audio

    size = (end-start)*SAMPLES_PER_FRAME
    def read(row):
        offset = (round(row['source_in_s']*FPS)+start-round(row['start_s']*FPS))*SAMPLES_PER_FRAME
        with sf.SoundFile(row['path']) as audio:
            audio.seek(offset)
            data = audio.read(size,dtype='float64',always_2d=True)
        if len(data)!=size:
            raise ValueError('交叠源区间超出实测配乐 WAV')
        return data

    a,b = read(outgoing),read(incoming)
    ramp = np.linspace(0,1,size)[:,None]
    mixed = a*(1-ramp)+b*ramp
    mid = slice(size//3,max(size//3+1,2*size//3))
    def rms(data):
        return np.sqrt(np.mean(data*data))
    reference = max(rms(a[mid]),rms(b[mid]))
    inverted = False
    if rms(mixed[mid])<reference*.20 and rms((a*(1-ramp)-b*ramp)[mid])>reference*.55:
        # An inverted pair can null at the centre of the fade. Flip both channels
        # of this work copy, preserving its stereo image and single-track levels.
        target = Path(incoming['path'])
        staging = target.with_name(f'.极性_{uuid.uuid4().hex}.wav')
        try:
            with sf.SoundFile(target) as audio,sf.SoundFile(staging,'w',samplerate=audio.samplerate,
                    channels=audio.channels,format=audio.format,subtype=audio.subtype) as corrected:
                for chunk in audio.blocks(blocksize=48000,dtype='float64',always_2d=True):
                    corrected.write(-chunk)
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
        mixed = a*(1-ramp)-b*ramp
        inverted = True
    metered = measure_audio(mixed,ffmpeg=ffmpeg)
    return dict(frames=end-start,curve='linear_complementary',true_peak_dbtp=metered['true_peak_dbtp'],
                outgoing_rms_dbfs=db(rms(a)),incoming_rms_dbfs=db(rms(b)),midpoint_rms_dbfs=db(rms(mixed[mid])),
                reference_midpoint_dbfs=db(reference),incoming_polarity_inverted=inverted)
