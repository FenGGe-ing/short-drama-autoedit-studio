"""Bounded, inspectable acoustic measurements and music excerpt selection.

These are waveform descriptors, not a claim to recognize lyrics, instruments or
human musical emotion. Narrative labels and library descriptions stay separate.
"""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np


PROFILE_VERSION = 4
RATE = 8000
MAX_SECONDS = 900
PULSE_HOP = 80  # 10 ms at RATE; a low transient, not bass loudness, is measured.
PULSE_FRAME = 512
TARGETS = {
    '压迫威胁': (.22, .23, .65), '行动爆发': (.78, .56, .38),
    '紧张对峙': (.48, .39, .42), '悲伤失落': (.19, .25, .30),
    '悬念疑虑': (.32, .30, .48), '温情释然': (.23, .33, .27),
    '轻松喜悦': (.62, .58, .24), '暧昧心动': (.29, .31, .30),
    '坚定决断': (.63, .47, .42), '克制铺底': (.30, .32, .32),
}

RHYTHM_TARGETS = {
    '行动爆发': (.85, 145.), '紧张对峙': (.56, 112.),
    '坚定决断': (.60, 110.), '轻松喜悦': (.48, 115.),
    '压迫威胁': (.16, None), '悬念疑虑': (.25, None),
    '悲伤失落': (.12, None), '温情释然': (.16, None),
    '暧昧心动': (.20, None), '克制铺底': (.20, None),
}


def _spectral_frames(data):
    """Reuse one bounded FFT pass for the pulse, bands, and spectral motion."""
    count = max(0, 1 + (len(data) - PULSE_FRAME) // PULSE_HOP)
    window = np.hanning(PULSE_FRAME).astype(np.float32)
    frequencies = np.fft.rfftfreq(PULSE_FRAME, 1/RATE)
    masks = [(frequencies >= lo) & (frequencies < hi)
             for lo, hi in ((40, 250), (250, 1200), (1200, 4001), (500, 3500), (15, 250))]
    bands = np.ascontiguousarray(masks, dtype=np.float32).T
    centroid = (frequencies/(RATE/2)).astype(np.float32)
    rows = np.empty((count, 9), dtype=np.float32)
    previous = None
    for first in range(0, count, 2048):
        last = min(count, first+2048)
        section = data[first*PULSE_HOP:(last-1)*PULSE_HOP+PULSE_FRAME]
        frames = np.lib.stride_tricks.sliding_window_view(section,PULSE_FRAME)[::PULSE_HOP]
        energy = np.abs(np.fft.rfft(frames*window,axis=1))**2
        full = energy.sum(axis=1)
        normalized = energy/(full[:,None]+1e-14)
        amplitudes = np.sqrt(normalized)
        if previous is None:
            previous = np.repeat(amplitudes[:1],3,axis=0)
        rolling = np.concatenate((previous,amplitudes),axis=0)
        flux = np.maximum(0,rolling[3:]-rolling[:-3]).sum(axis=1)
        previous = rolling[-3:]
        entropy = -(normalized*np.log(normalized+1e-12)).sum(axis=1)/np.log(normalized.shape[1])
        rows[first:last,:5] = energy @ bands
        rows[first:last,5] = full
        rows[first:last,6] = normalized @ centroid
        rows[first:last,7] = flux
        rows[first:last,8] = entropy
    return rows


def _attacks(frames):
    bands = np.sqrt(frames[:,:3])
    full = np.sqrt(frames[:,5])
    if not len(full):
        return bands
    # A sustained bass tone has energy but needs a rapid rise to count as an attack.
    padded = np.pad(bands,((1,1),(0,0)),mode='edge')
    smooth = (padded[:-2]+padded[1:-1]+padded[2:])/3
    baseline = np.convolve(np.pad(full,(50,50),mode='edge'),np.ones(101)/101,mode='valid')
    floor = max(float(np.median(full))*.04,1e-8)
    rise = np.zeros_like(smooth)
    rise[3:] = np.maximum(0,smooth[3:]-smooth[:-3])
    return np.clip(rise/(baseline[:,None]+floor),0,3)


def low_onsets(data):
    """10 ms low-band attacks, normalized by local full-band energy."""
    return _attacks(_spectral_frames(np.asarray(data,dtype=np.float32)))[:,0]


def _peaks(values, hop_seconds, floor=.055):
    if len(values) < 3:
        return np.zeros(0,dtype=int)
    median = float(np.median(values))
    threshold = max(floor,median+4*float(np.median(np.abs(values-median))),float(np.quantile(values,.95))*.28)
    candidates = np.flatnonzero((values[1:-1]>=values[:-2]) & (values[1:-1]>values[2:])
                                & (values[1:-1]>threshold))+1
    # Visit stronger peaks first and suppress ripples belonging to the same hit.
    radius = max(1,round(.18/hop_seconds))-1
    blocked = np.zeros(len(values),dtype=bool)
    peaks = []
    for index in candidates[np.argsort(-values[candidates],kind='stable')]:
        if not blocked[index]:
            peaks.append(index)
            blocked[max(0,index-radius):index+radius+1] = True
    return np.array(sorted(peaks),dtype=int)


def pulse_metrics(onsets, seconds, hop_seconds=PULSE_HOP/RATE):
    """Measure an excerpt, not a whole-song tempo applied to every section.

    BPM denotes the observed low-frequency pulse repetition rate. Syncopation,
    half/double-time interpretation and drum identity are not inferred. A sparse
    or irregular sequence returns bpm=None rather than a fabricated fast tempo.
    """
    values=np.asarray(onsets,dtype=np.float64)
    result=dict(low_transient=0.,low_pulse_strength=0.,pulse_rate_hz=0.,
                bpm=None,bpm_confidence=0.,bpm_status='no_clear_low_frequency_pulse',pulse_count=0)
    if len(values)<3 or seconds<=0:
        return result
    result['low_transient']=round(float(np.mean(values)),5)
    median=float(np.median(values))
    peaks=_peaks(values,hop_seconds)
    if not len(peaks):
        return result
    amplitudes=values[peaks]
    strength=float(np.clip(np.median(amplitudes)/.42,0,1))
    result.update(low_pulse_strength=round(strength,5),pulse_rate_hz=round(len(peaks)/seconds,5),pulse_count=len(peaks))
    if seconds<4 or len(peaks)<5 or (peaks[-1]-peaks[0])*hop_seconds<3.5:
        result['bpm_status']='insufficient_pulse_observation'
        return result
    intervals=np.diff(peaks)*hop_seconds
    period=float(np.median(intervals))
    bpm=60/period
    if not 40<=bpm<=200:
        result['bpm_status']='pulse_rate_outside_supported_range'
        return result
    # Both consistent inter-attack times and envelope recurrence are required.
    variation=float(np.median(np.abs(intervals-period))/period)
    outliers=float(np.mean(np.abs(intervals-period)>.15*period))
    regularity=float(np.clip(1-4*variation-outliers,0,1))
    centered=np.maximum(0,values-median)
    lag=round(period/hop_seconds)
    correlations=[]
    for shift in range(max(1,lag-2),min(len(values)-1,lag+2)+1):
        a,b=centered[:-shift],centered[shift:]
        correlations.append(float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)))
    periodicity=max(correlations,default=0.)
    support=min(1.,(len(peaks)-1)/5)*min(1.,(peaks[-1]-peaks[0])*hop_seconds/5)
    confidence=float(np.clip(np.sqrt(max(0,regularity*periodicity))*support*min(1,strength/.45),0,1))
    result['bpm_confidence']=round(confidence,5)
    if confidence>=.65 and regularity>=.6 and periodicity>=.55:
        result.update(bpm=round(bpm,1),bpm_status='measured_low_frequency_pulse')
    else:
        result['bpm_status']='irregular_or_ambiguous_pulses'
    return result


def _excerpt_pulse(profile,start,length):
    series=profile.get('low_onset_series')
    if not isinstance(series,list):
        result=pulse_metrics([],length)
        result['bpm_status']='pulse_measurement_unavailable'
        return result
    hop=float(profile.get('pulse_hop_seconds',PULSE_HOP/RATE))
    origin=float(profile.get('pulse_origin_seconds',PULSE_FRAME/(2*RATE)))
    first=max(0,int(np.ceil((start-origin)/hop)))
    last=max(first,int(np.ceil((start+length-origin)/hop)))
    return pulse_metrics(series[first:last],length,hop)


def _window_levels(data):
    """Measure full half-seconds together, keeping the unpadded last window."""
    width = RATE//2
    full = len(data)//width*width

    def levels(samples):
        squares = samples**2
        energy = np.sqrt(squares.mean(axis=1))
        usable = squares[:,:squares.shape[1]//160*160]
        envelope = np.sqrt(usable.reshape(len(samples),-1,160).mean(axis=2))
        changes = np.abs(np.diff(envelope,axis=1)).mean(axis=1)
        for rms,change,level in zip(energy,changes,envelope.mean(axis=1)):
            yield float(rms),float(change/(level+1e-8))

    for start in range(0,full,width*128):
        yield from levels(data[start:min(full,start+width*128)].reshape(-1,width))
    if len(data)-full>=RATE//4:
        yield from levels(data[None,full:])


def _window_measurements(data, frames, attacks):
    """Half-second windows preserve changes in pulse, texture and dynamics."""
    hop = PULSE_HOP/RATE
    origin = PULSE_FRAME/(2*RATE)
    attack_size = np.sqrt(np.sum(attacks**2,axis=1))
    peaks = _peaks(attack_size,hop,floor=.07)
    # Give overlapping rises a little latitude before treating them as one accent.
    padded = np.pad(attacks,((2,2),(0,0)),mode='edge')
    layers = np.lib.stride_tricks.sliding_window_view(padded,5,axis=0).max(axis=-1)
    prominent = layers[peaks] > np.array((.12,.11,.10))
    # Require upper impact for a layered accent. Two moving bass voices by
    # themselves are common in underscore and dialogue music.
    layered = (prominent.sum(axis=1)>=2) & prominent[:,2]
    starts = np.arange(0,len(data)-RATE//4+1,RATE//2)
    times = starts/RATE
    durations = np.minimum(RATE//2,len(data)-starts)/RATE
    lower = np.maximum(0,np.ceil((times-origin)/hop).astype(np.intp))
    upper = np.minimum(len(frames),np.ceil((times+durations-origin)/hop).astype(np.intp))
    firsts,lasts = np.searchsorted(peaks,(lower,upper))
    # Frame counts differ at the edges. Never pad the bass distribution.
    bass_ratio = frames[:,4]/(frames[:,5]+1e-14)
    bass_floor = np.empty(len(times))
    widths = upper-lower
    for width in np.unique(widths):
        group = np.flatnonzero(widths==width)
        bins = lower[group,None]+np.arange(width)
        bass_floor[group] = np.quantile(bass_ratio[bins],.25,axis=1)

    rows = []
    for i,(energy,motion) in enumerate(_window_levels(data)):
        start,duration = float(times[i]),float(durations[i])
        lo,hi = lower[i],upper[i]
        spectrum = frames[lo:hi]
        weights, centroids, fluxes, entropies = spectrum[:,5:].T
        power = float(weights.sum())+1e-14
        band_power = spectrum[:,3:5].sum(axis=0)/power
        brightness = float(np.dot(centroids,weights)/power)
        entropy = float(np.dot(entropies,weights)/power)
        flux = float(fluxes.mean())
        activity = float(np.clip(motion*1.4+flux*.22+brightness*.35,0,1))
        pulse = attacks[lo:hi,0]
        left,right = firsts[i],lasts[i]
        selected_peaks = peaks[left:right]
        rows.append(dict(at=start, duration=duration, rms_db=round(20*np.log10(max(energy,1e-9)),3),
                         activity=round(activity,5), brightness=round(brightness,5),
                         bass=round(float(band_power[1]),5), speech_band=round(float(band_power[0]),5),
                         bass_floor=round(float(bass_floor[i]),5),
                         entropy=round(entropy,5), flux=round(flux,5),
                         attack_rate=round((right-left)/duration,5),
                         attack_strength=round(float(attack_size[selected_peaks].sum())/duration,5),
                         layered_rate=round(int(layered[left:right].sum())/duration,5),
                         low_motion=round(float(pulse.mean()),5)))
    return rows


def analysis_identity(job, path):
    from local_evidence import asset_identity
    return [PROFILE_VERSION, asset_identity(path), asset_identity(job['ffmpeg'])]


def analyze(job, path, work):
    from local_evidence import cache_path
    path = Path(path)
    identity = analysis_identity(job, path)
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
    cache = cache_path(job,'music-analysis',identity) or Path(work) / 'music_analysis' / (key + '.json')
    return _read_profile(Path(job['ffmpeg']),path,cache,json.dumps(identity,ensure_ascii=False))


def _embedded_labels(stderr):
    """Read the input tags FFmpeg already reports during the audio decode."""
    fields = {'title','artist','album','album_artist','genre','comment','description'}
    labels = {}
    for line in stderr.decode('utf-8',errors='replace').splitlines():
        if line.startswith(('Stream mapping:','Output #')):
            break
        key,_,value = line.partition(':')
        key = key.strip().casefold()
        if key in fields and value.strip():
            labels.setdefault(key,value.strip()[:256])
        elif key in ('lyrics','unsyncedlyrics','unsynced lyrics','uslt') and value.strip():
            labels['has_lyrics'] = True
    return labels


def _valid_profile(saved,identity):
    """An incomplete feature series cannot safely supply later excerpts or beats."""
    def number(value):
        return type(value) in (float,int) and math.isfinite(value)

    if not (isinstance(saved,dict) and saved.get('identity')==identity and saved.get('version')==PROFILE_VERSION
            and isinstance(saved.get('embedded_labels'),dict)
            and saved.get('pulse_hop_seconds')==PULSE_HOP/RATE
            and saved.get('pulse_origin_seconds')==PULSE_FRAME/(2*RATE)):
        return False
    length=saved.get('analyzed_seconds')
    rows=saved.get('windows')
    series=saved.get('low_onset_series')
    if not (number(length) and 1<=length<=MAX_SECONDS and isinstance(rows,list) and rows
            and isinstance(series,list) and abs(len(series)-(1+(length*RATE-PULSE_FRAME)//PULSE_HOP))<=1
            and all(number(v) and 0<=v<=3 for v in series)):
        return False
    columns=('rms_db','activity','brightness','bass','bass_floor','speech_band','entropy',
             'flux','attack_rate','attack_strength','layered_rate','low_motion')
    for index,row in enumerate(rows):
        if (not isinstance(row,dict) or row.get('at')!=index*.5 or not number(row.get('duration'))
                or not .25<=row['duration']<=.5 or index+1<len(rows) and row['duration']!=.5
                or not all(number(row.get(k)) for k in columns)):
            return False
    return -.001<=length-rows[-1]['at']-rows[-1]['duration']<=.251


@lru_cache(maxsize=12)
def _read_profile(ffmpeg,path,cache,identity_json):
    from local_evidence import asset_identity,cached_json,save
    identity = json.loads(identity_json)
    if cache.is_file():
        try:
            saved = cached_json(cache)
            if _valid_profile(saved,identity):
                return saved
        except (ValueError,OSError,TypeError,KeyError,OverflowError):
            pass
    command = [str(ffmpeg), '-hide_banner', '-nostats', '-v', 'info', '-nostdin', '-i', str(path), '-map', '0:a:0',
               '-t', str(MAX_SECONDS), '-ar', str(RATE), '-ac', '1', '-f', 'f32le', 'pipe:1']
    result = subprocess.run(command, capture_output=True, timeout=150)
    if result.returncode:
        raise ValueError('音乐分段分析无法解码')
    data = np.frombuffer(result.stdout, dtype='<f4')
    if len(data) < RATE or not np.isfinite(data).all() or np.max(np.abs(data)) < .001:
        raise ValueError('音乐分段分析没有可用信号')
    spectral = _spectral_frames(data)
    attacks = _attacks(spectral)
    rows = _window_measurements(data,spectral,attacks)
    saved = dict(identity=identity, version=PROFILE_VERSION, path=str(path),
                 analyzed_seconds=round(len(data)/RATE,3), truncated=len(data)>=RATE*MAX_SECONDS,
                 measurement='0.5 s spectral/envelope windows; 10 ms multiband attacks; excerpt-local confidence-gated low pulse; no instrument, vocal or emotion classifier',
                 embedded_labels=_embedded_labels(result.stderr),
                 windows=rows,low_onset_series=np.round(attacks[:,0].astype(float),5).tolist(),
                 pulse_hop_seconds=PULSE_HOP/RATE,pulse_origin_seconds=PULSE_FRAME/(2*RATE))
    cache.parent.mkdir(parents=True,exist_ok=True)
    if asset_identity(path)!=identity[1]:
        raise ValueError('音乐素材在读取期间发生变化')
    save(cache,saved)
    return saved


def select_excerpt(job, path, seconds, mood, dialogue_density, work):
    from local_evidence import cache_path,cached_json,save
    profile = analyze(job,path,work)
    cache=cache_path(job,'music-excerpts-v1',[profile['identity'],seconds,mood])
    saved=cached_json(cache)
    if isinstance(saved,dict) and saved.get('mode')=='measured_excerpt':
        return saved
    rows = profile['windows']
    available = profile['analyzed_seconds']
    length = min(float(seconds),available)
    if length <= 0:
        raise ValueError('配乐片段长度无效')
    last = max(0,available-length)
    starts = sorted({0.,round(last,3),*(r['at'] for r in rows if r['at']<=last and r['at']%2==0)})
    desired_activity, desired_brightness, desired_bass = TARGETS.get(mood,TARGETS['克制铺底'])
    desired_pulse,desired_bpm=RHYTHM_TARGETS.get(mood,RHYTHM_TARGETS['克制铺底'])
    candidates = []
    for start in starts:
        windows = [r for r in rows if start<=r['at']<start+length]
        if not windows:
            continue
        audible = [r for r in windows if r['rms_db']>-55]
        if len(audible)<max(1,len(windows)*.7):
            continue
        avg = {k:float(np.mean([r[k] for r in audible])) for k in ('activity','brightness','bass','speech_band','rms_db')}
        variation = float(np.std([r['rms_db'] for r in audible]))
        # Choose from the music and the dramatic beat. Pauses in speech must
        # not select a more aggressive excerpt or change the bed's level.
        score = (abs(avg['activity']-desired_activity)*1.8 + abs(avg['brightness']-desired_brightness)*.65
                 + abs(avg['bass']-desired_bass)*.25)
        pulse=_excerpt_pulse(profile,start,length)
        if mood=='行动爆发':
            score+=min(variation/12,1)*.15
        else:
            # A stable bed can be urgent without a new low-frequency accent
            # every few frames. Keep measured sustained action free to build.
            score+=min(variation/8,1.5)*.55
            excess=max(0.,pulse['pulse_rate_hz']-3.)
            score+=min(excess,2.)*.25
        pulse_weight=.85 if desired_bpm is not None else (.55 if mood=='压迫威胁' else .40)
        score+=abs(pulse['low_pulse_strength']-desired_pulse)*pulse_weight
        if mood=='紧张对峙':
            score+=max(0.,1.3-pulse['pulse_rate_hz'])*.5
        if desired_bpm is not None:
            # For a sustained dispute, prefer a steady pulse over irregular
            # accents, even if the latter match the requested overall energy.
            weight,unknown=(1.05,.52) if mood=='紧张对峙' else (.45,.14)
            tempo_penalty=(min(abs(pulse['bpm']-desired_bpm)/80,1)*weight
                           if pulse['bpm'] is not None else unknown)
            score+=tempo_penalty
        # Prefer a calmer source boundary when the other measurements are comparable.
        edge = windows[0]['rms_db']
        score += max(0,edge-avg['rms_db'])*.008
        features={k:round(v,5) for k,v in avg.items()}
        features.update({k:pulse[k] for k in ('low_transient','low_pulse_strength','pulse_rate_hz')})
        candidates.append(dict(start_s=round(start,3),duration_s=round(length,3),score=round(score,6),
                               features=features,bpm=pulse['bpm'],bpm_confidence=pulse['bpm_confidence'],
                               bpm_status=pulse['bpm_status'],pulse_count=pulse['pulse_count'],
                               dynamic_std_db=round(variation,3)))
    if not candidates:
        raise ValueError('未找到足够连续的可听音乐片段')
    chosen = min(candidates,key=lambda r:(r['score'],r['start_s']))
    result = dict(chosen, mode='measured_excerpt', candidate_windows=len(candidates),
                analyzed_seconds=available,analysis_truncated=profile['truncated'],
                targets=dict(activity=desired_activity,brightness=desired_brightness,bass=desired_bass,
                             low_pulse_strength=desired_pulse,low_frequency_pulse_bpm=desired_bpm),
                alternatives=sorted(candidates,key=lambda r:r['score'])[:3],
                limitation='低频瞬态与脉冲速度用于选段，BPM 仅在脉冲明确且规律时给出；不等同于识别鼓种、曲目主拍、人声或歌词，也不代表完成主观试听。')
    if cache:
        save(cache,result)
    return result
