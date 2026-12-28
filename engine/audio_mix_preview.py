"""Read short, sample-aligned mix windows without changing source clips."""

from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import correlate, resample_poly

from sfx_perception import (MAX_PERCEPTUAL_DBFS, MIN_PERCEPTUAL_DBFS, PERCEPTUAL_PROFILE,
                            contextual_target)

RATE=48000
FPS=25
SAMPLES_PER_FRAME=RATE//FPS
BUS_HEADROOM_DBTP=-.33
EFFECT_PEAK_DBFS=-3.
MIN_EFFECT_PEAK_DBFS=-5.
MAX_EFFECT_PEAK_DBFS=0.
SFX_PEAK_PROFILE='solo_sample_peak_v1'
EFFECT_MIX_GUARD_FRAMES=1
_OVERSAMPLE=8
_INTERPOLATION_MARGIN_SAMPLES=16
_MIN_CLIP_GAIN_DB=-100.
_MAX_CLIP_GAIN_DB=30.
_LEGACY_EFFECT_FLOOR_DBFS=-15.
_NATIVE_MIX_RESERVE_DB=.10


def source_pcm(job,path,start,seconds,*,rate=RATE,mono=False,dual_mono=False):
    settings=[job['ffmpeg'],'-v','error','-nostdin','-ss',f'{start:.8f}','-i',str(path),'-map','0:a:0','-vn',
              '-t',f'{seconds:.8f}']
    if dual_mono:
        settings+=['-af','pan=stereo|c0=c0|c1=c0']
    channels=1 if mono else 2
    settings+=['-ar',str(rate),'-ac',str(channels),'-f','f32le','pipe:1']
    raw=subprocess.check_output(settings,timeout=35)
    values=np.frombuffer(raw,dtype='<f4').reshape(-1,channels)
    if not np.isfinite(values).all():
        raise ValueError('混音预览声道存在无效采样')
    return values


def _frame_range(row):
    start=round(row['record_start_s']*FPS)
    length=row.get('record_length_frames')
    if length is None:
        length=round((row['source_out_s']-row['source_in_s'])*FPS)
    return start,start+length


def _clip_level(row, clip_start, clip_end, first, length, step, gain_db):
    fades = row.get('native_fades')
    if fades is None and 'role' not in row and (row.get('transition_in') or row.get('transition_out')):
        from audio_track_contract import _dialogue_fades
        fades = _dialogue_fades(row)
    fades = fades or {}
    fade_in, fade_out = int(fades.get('fade_in', 0)), int(fades.get('fade_out', 0))
    curved = 'gain_envelope' in row
    if not (curved or fade_in or fade_out):
        return 10 ** (gain_db / 20)
    offset = (first - clip_start) * step
    position = np.arange(offset, offset + length, dtype='float64')
    if curved:
        if __package__:
            from .music_envelope import gain_db_at
        else:
            from music_envelope import gain_db_at
        # Validate the complete curve once, then evaluate only this window.
        # The levels are absolute and the points are clip-local boundaries.
        # The old internal fades have already been combined in amplitude.
        gain_db_at(row, 0)
        points = row['gain_envelope']['points']
        envelope = np.interp(position, [p['frame'] * step for p in points],
                              [10 ** (p['gain_db'] / 20) for p in points])
    else:
        envelope = np.ones(length)
    if fade_in:
        envelope *= np.clip(position / max(1, fade_in * step - 1), 0, 1)
    if fade_out:
        remaining = (clip_end - clip_start) * step - 1 - position
        envelope *= np.clip(remaining / max(1, fade_out * step - 1), 0, 1)
    if not curved:
        envelope *= 10 ** (gain_db / 20)
    return envelope[:, None]


def stereo_pcm(data):
    """Copy mono to both Resolve bus channels at unity, or keep stereo as recorded."""
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[1] not in (1, 2):
        raise ValueError('混音预览需要单声道或立体声 PCM')
    return np.repeat(data, 2, axis=1) if data.shape[1] == 1 else data


def effect_preview(data, row):
    """Apply the same native fade to an in-memory candidate or its saved WAV."""
    frames = len(data) // SAMPLES_PER_FRAME
    level = _clip_level(row, 0, frames, 0, len(data), SAMPLES_PER_FRAME, 0.)
    return stereo_pcm(data) * level


@lru_cache(maxsize=12)
def _source_effect(path, state, ffmpeg, ffprobe, seconds):
    """Short prefixes only, keyed by recording revision. Keep the native media clock."""
    import soundfile as sf

    try:
        info = sf.info(path)
    except (OSError, RuntimeError):
        info = None
    if ffmpeg:
        job = dict(ffmpeg=ffmpeg, ffprobe=ffprobe)
        lead = _music_lead(job, path)
        pcm = source_pcm(job, path, 0., seconds, dual_mono=bool(info and info.channels == 1))
        if lead:
            pcm = np.pad(pcm, ((lead, 0), (0, 0)))[:round(seconds * RATE)]
    else:
        # A small, local PCM preview is also useful for saved WAV plans and tests.
        if info is None:
            raise ValueError('读取原音效需要 FFmpeg')
        data, rate = sf.read(path, frames=round(info.samplerate * seconds), dtype='float32', always_2d=True)
        pcm = stereo_pcm(data if rate == RATE else resample_poly(data, RATE, rate, axis=0))
    if not np.isfinite(pcm).all() or len(pcm) < SAMPLES_PER_FRAME:
        raise ValueError('音效原件没有可读取的音频区间')
    pcm.flags.writeable = False
    return pcm


def original_effect_pcm(job, path, seconds=6.):
    """Decode from the start so compressed files seek identically on both planning passes."""
    from local_evidence import file_state
    path = str(Path(path).resolve())
    return _source_effect(path, file_state(path), job.get('ffmpeg'), job.get('ffprobe'), seconds)


def effect_pcm(row, job=None):
    """Read the selected, routed and faded samples before editable clip gain."""
    import soundfile as sf

    first, stop = _frame_range(row)
    length = (stop - first) * SAMPLES_PER_FRAME
    source = round(row['source_in_s'] * RATE)
    if length <= 0 or source < 0:
        raise ValueError('待补音效的采样区间无效')
    if row.get('sfx_reference') == 'original':
        if (source < 0 or source % SAMPLES_PER_FRAME or
                round(row['source_out_s'] * RATE) != source + length):
            raise ValueError('音效原件与计划选择区间不符')
        raw = original_effect_pcm(job or {}, row['path'], max(6., (source + length) / RATE))
        data, rate = raw[source:source + length], RATE
    else:
        data, rate = sf.read(row['path'], start=source, frames=length, dtype='float32', always_2d=True)
    if rate != RATE or len(data) != length or not np.isfinite(data).all():
        raise ValueError('待补音效的采样区间不完整或格式无效')
    return effect_preview(data, row)


@lru_cache(maxsize=128)
def _encoded_music_lead(ffprobe, path, size, mtime_ns):
    """Samples present on the native music clock but skipped by FFmpeg.

    Cache the tiny first-packet probe, keyed by the file revision. Never infer
    a delay from a suffix alone or from an AAC packet with negative PTS.
    """
    try:
        command = [ffprobe, '-v', 'error', '-select_streams', 'a:0', '-read_intervals', '%+#1',
                   '-show_entries', 'stream=codec_name,sample_rate,start_pts,time_base:'
                   'packet=pts,duration,pos:packet_side_data=skip_samples', '-of', 'json', str(path)]
        result = json.loads(subprocess.check_output(command, stderr=subprocess.PIPE, timeout=8))
        stream, packet = result['streams'][0], result['packets'][0]
        hz = int(stream['sample_rate'])
        tick = Fraction(stream['time_base'])
        skipped = next((int(d['skip_samples']) for d in packet.get('side_data_list', ())
                        if 'skip_samples' in d), 0)
        if (tick <= 0 or int(packet['pts']) != 0 or not 0 < skipped <= hz / 10
                or int(stream['start_pts']) * tick * hz != skipped):
            return 0
        codec = stream['codec_name']
        if codec == 'mp3' and path.suffix.lower() == '.mp3':
            # Resolve counts the MP3 seek header as an extra frame. Require
            # both the header and the decoder's explicit gapless skip count.
            frame_samples = int(packet['duration']) * tick * hz
            pos = int(packet['pos'])
            if frame_samples not in (576, 1152) or not 0 < pos < size:
                return 0
            with path.open('rb') as handle:
                handle.seek(max(0, pos - 2048))
                prefix = handle.read(min(pos, 2048))
            tag = max(prefix.rfind(b'Info'), prefix.rfind(b'Xing'))
            # A text label in cover art or ID3 metadata isn't a seek header.
            # Layer III has half-length frames and shorter side information
            # on MPEG-2. Check the version, rate and frame length together.
            if frame_samples == 1152 and hz in (32000, 44100, 48000):
                headers, distances = (b'\xff\xfb', b'\xff\xfa'), (21, 36, 23, 38)
            elif frame_samples == 576 and hz in (16000, 22050, 24000):
                headers, distances = (b'\xff\xf3', b'\xff\xf2'), (13, 21, 15, 23)
            else:
                return 0
            if not any(tag >= n and prefix[tag - n:tag - n + 2] in headers for n in distances):
                return 0
            skipped += int(frame_samples)
        elif codec != 'aac' or path.suffix.lower() != '.m4a':
            return 0
        return round(skipped * RATE / hz)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        # Optional preview metadata must not prevent the ordinary decode or
        # replace the subsequent full native mix and solo measurements.
        return 0


def _music_lead(job, source):
    path = Path(source)
    if path.suffix.lower() not in ('.mp3', '.m4a'):
        return 0
    try:
        info = path.stat()
    except OSError:
        return 0
    probe = job.get('ffprobe')
    if not probe:
        if not job.get('ffmpeg'):
            return 0
        probe = Path(job['ffmpeg']).with_name('ffprobe.exe')
    return _encoded_music_lead(str(probe), path, info.st_size, info.st_mtime_ns)


def with_score_clock(job, report):
    """Use the proven 25 fps Resolve clock on standalone original music too."""
    info = report.get('score_evidence') or {}
    if (job.get('_score_workspace') and info.get('audio_method') == 'resolve_reference'
            and str(info.get('native_fps')) in ('25','25.0')):
        return dict(job, _native_preview_music_fps=FPS)
    return job


def _music_for_effect(job, row, local_frame, count, *, dual_mono, mono=False, rate=RATE):
    """Match native library_row coordinates without moving the score itself."""
    start = row['source_in_s']
    if not math.isfinite(start) or start < 0:
        raise ValueError('配乐预览起点无效')
    # New cuts use a 25 fps media clock. A score workspace can have another
    # clock, so do not guess its rounding if source facts are not available.
    fps = row.get('source_fps')
    if fps is None and 'gain_envelope' in row:
        fps = FPS  # compact_music requires a proven 25 fps source
    if fps is None:
        fps = job.get('_native_preview_music_fps') if job.get('_score_workspace') else FPS
    if type(fps) in (int, float) and math.isfinite(fps) and fps > 0:
        first = math.floor(Fraction(str(start)) * Fraction(str(fps)) + Fraction(1, 2))
        start = first / fps
    start += local_frame / FPS
    lead = _music_lead(job, row['path'])
    # Seek on an integral planning frame, then trim at 48 kHz. Asking the
    # source decoder for a fractional seek can round twice across sample rates.
    pre_roll = min(start, math.ceil(lead / SAMPLES_PER_FRAME) / FPS)
    data = source_pcm(job, row['path'], start - pre_roll, count / FPS + pre_roll,
                      rate=rate, mono=mono, dual_mono=dual_mono)
    trim = round(pre_roll * rate) - round(lead * rate / RATE)
    if trim < 0 and len(data):
        data = np.pad(data, ((-trim, 0), (0, 0)))
    return data[max(0, trim):max(0, trim) + count * (rate // FPS)]


def effect_mix_window(job, tracks, first, stop, **options):
    """Align newly referenced songs only in the background used to fit SFX."""
    tracks = list(tracks)
    if any(row.get('music_reference') == 'original' for row in tracks):
        options['align_music'] = True
    return window(job, tracks, first, stop, **options)


def window(job,tracks,first,stop,*,mono=False,rate=RATE,align_music=False):
    """Decode the same selected source offsets that Resolve was instructed to place."""
    step=rate//FPS
    result=np.zeros(((stop-first)*step,1 if mono else 2),dtype='float32')
    for row in tracks:
        lo,hi=_frame_range(row)
        a,b=max(first,lo),min(stop,hi)
        if a>=b or not row.get('has_audio',True):
            continue
        offset=(a-first)*step
        gain_db=float(row.get('gain_db',0))
        if rate==RATE and not mono and row.get('sfx_peak_profile') in (SFX_PEAK_PROFILE, PERCEPTUAL_PROFILE):
            # Use the same selected WAV samples and channel route as the solo meter.
            start=(a-lo)*step
            length=(b-a)*step
            signal=effect_pcm(row,job)[start:start+length]
            result[offset:offset+length]+=signal*10**(gain_db/20)
            continue
        mono_route=(row.get('native_route')=='mono_duplicated_to_stereo_without_attenuation' or
                    row.get('dialogue_normalization',{}).get('source_measurement',{}).get('channels')==1)
        if row.get('music_reference')=='original' and (
                'gain_envelope' in row or (align_music and not mono and rate==RATE)):
            signal=_music_for_effect(job,row,a-lo,b-a,dual_mono=not mono and mono_route,
                                     mono=mono,rate=rate)
        else:
            source_in=row['source_in_s']+(a-lo)/FPS
            signal=source_pcm(job,row['path'],source_in,(b-a)/FPS,rate=rate,mono=mono,dual_mono=not mono and mono_route)
        length=min((b-a)*step,len(signal))
        if length<=max(0,(b-a-1)*step):
            raise ValueError('无法读取完整的混音预览窗口')
        level=_clip_level(row,lo,hi,a,length,step,gain_db)
        result[offset:offset+length]+=signal[:length]*level
    return result


def matching_waveform(heard,reference,expected,*,sample_rate=8000,search_s=.20):
    """Fingerprint two separated parts, requiring one consistent placement."""
    heard=np.asarray(heard,dtype='float64').reshape(-1)
    reference=np.asarray(reference,dtype='float64').reshape(-1)
    length=min(round(.23*sample_rate),len(reference)//2)
    if length<round(.10*sample_rate):
        return None
    seek=round(search_s*sample_rate)
    chunks=[]
    for left,right in ((0,len(reference)//2),(len(reference)//2,len(reference))):
        possible=range(left,right-length+1,max(1,length//3))
        if not possible:
            continue
        start=max(possible,key=lambda at:float(np.linalg.norm(reference[at:at+length])))
        chunk=reference[start:start+length].copy()
        chunk-=chunk.mean()
        power=np.linalg.norm(chunk)
        if power<.004:
            continue
        target=expected+start
        lo=max(0,target-seek)
        hi=min(len(heard),target+length+seek)
        local=heard[lo:hi]
        if len(local)<length:
            continue
        sums=np.r_[0.,np.cumsum(local)]
        sums2=np.r_[0.,np.cumsum(local**2)]
        energy=sums2[length:]-sums2[:-length]-(sums[length:]-sums[:-length])**2/length
        matches=np.abs(correlate(local,chunk,mode='valid'))/(power*np.sqrt(np.maximum(energy,1e-8)))
        winner=int(np.argmax(matches))
        chunks.append((float(matches[winner]),lo+winner-target))
    if not chunks:
        return None
    consistent=(len(chunks)==2 and abs(chunks[0][1]-chunks[1][1])<=.018*sample_rate and
                min(pair[0] for pair in chunks)>=.61)
    single=len(chunks)==1 and chunks[0][0]>=.86
    return dict(matched=consistent or single,
                correlations=[round(pair[0],4) for pair in chunks],
                offsets_ms=[round(pair[1]/sample_rate*1000,2) for pair in chunks])


def matching_accent(heard,reference,expected,attack,*,search_s=.44):
    """Also recognize a hand-trimmed effect whose tail ends before the reference tail."""
    result=matching_waveform(heard,reference,expected,search_s=search_s)
    if result and result['matched']:
        return result
    lo=max(0,attack-2240)
    hi=min(len(reference),attack+3360)
    if hi-lo>=2000 and hi-lo<len(reference):
        center=matching_waveform(heard,reference[lo:hi],expected+lo,search_s=search_s)
        if center and center['matched'] and len(center['correlations'])==2:
            return dict(center,part='主击或扫风抵达区间')
    return result


def _voiced_attack(samples,start):
    """Check for a periodic vowel at 8 kHz before declaring a low-frequency impact."""
    x=samples[start:start+400]
    if len(x)<320:
        return False
    x=x-x.mean()
    # Check both periodicity and voiced harmonics. A single resonating drum
    # tone can be very periodic, but lacks the harmonic stack of a vowel.
    lags=np.arange(32,94)
    ac=np.correlate(x,x,'full')[len(x)-1:]
    energy=np.r_[0.,np.cumsum(x*x)]
    correlation=ac[lags]/np.sqrt(np.maximum(energy[len(x)-lags]*(energy[-1]-energy[lags]),1e-12))
    peak=int(np.argmax(correlation))
    if correlation[peak]<.60:
        return False
    frequency=8000/lags[peak]
    power=np.abs(np.fft.rfft(x*np.hanning(len(x)),n=1024))**2
    bins=np.fft.rfftfreq(1024,1/8000)
    total=power.sum()+1e-12
    if power[bins<80].sum()>.22*total:
        return False
    partials=[power[np.abs(bins-n*frequency)<24].sum()/total for n in range(1,5)]
    return partials[0]>.10 and sum(partials[1:])>.025 and sum(partials)>.52


def _sustained_bass(samples,first_frame,at,speech):
    """A bass swell can arrive after a consonant, without a sharp waveform onset."""
    from scipy.signal import butter,sosfilt
    step=8000//FPS
    blocks=samples[:len(samples)//step*step]
    if len(blocks)<21*step:
        return None
    low=sosfilt(butter(4,88,fs=8000,btype='low',output='sos'),blocks)
    power=np.mean(blocks.reshape(-1,step)**2,axis=1)
    bass=np.mean(low.reshape(-1,step)**2,axis=1)
    target=at-first_frame
    # Require a large rise, three sustained 120 ms blocks and a dominant
    # low band. A lone vowel, a sharp plosive or a steady bed does not qualify.
    for i in range(max(9,target-4),min(len(bass)-8,target+7)):
        floor=max(float(np.median(bass[max(0,i-16):i-2])),1e-9)
        body=bass[i:i+9].reshape(3,3).mean(axis=1)
        if (body.min()<max(.04**2,12*floor) or not np.all(body>.32*power[i:i+9].reshape(3,3).mean(axis=1))
                or np.count_nonzero(bass[i:i+9]>.04**2)<7):
            continue
        end=i+9
        while end<min(len(bass),i+FPS) and bass[end]>max(.02**2,3*floor):
            end+=1
        peak=i+int(np.argmax(bass[i:end]))
        return dict(feature='sustained_bass',record_frame=first_frame+i,record_end_frame=first_frame+end,
                    peak_frame=first_frame+peak,rms=round(float(np.sqrt(bass[peak])),5),
                    floor_rms=round(float(np.sqrt(floor)),5),speech=bool(speech))
    return None


def measured_accent(mono, first_frame, at, family, *, speech=False):
    """Find a local bass impact or a rising, unpitched sweep in the selected original sound."""
    if family not in ('drum','hit','whoosh','whoosh_hit'):
        return None
    samples=np.asarray(mono,dtype='float64').reshape(-1)
    if family in ('drum','hit','whoosh_hit'):
        low=_sustained_bass(samples,first_frame,at,speech)
        if low:
            return low
    hop,size=80,240                        # 10 ms steps at 8 kHz
    if len(samples)<size+12*hop:
        return None
    blocks=np.lib.stride_tricks.sliding_window_view(samples,size)[::hop]
    power=np.abs(np.fft.rfft(blocks*np.hanning(size),n=256,axis=1))**2
    bins=np.fft.rfftfreq(256,1/8000)
    total=power.sum(axis=1)+1e-12
    bass=power[:,(bins>=35)&(bins<230)].sum(axis=1)/total
    noisy=power[:,(bins>=650)&(bins<3700)]
    flat=np.exp(np.mean(np.log(noisy+1e-11),axis=1))/(noisy.mean(axis=1)+1e-11)
    rms=np.sqrt(np.mean(blocks**2,axis=1))
    high=np.sqrt(noisy.sum(axis=1))/size
    origin=(at-first_frame)*4
    for i in sorted(range(max(6,origin-12),min(len(rms)-5,origin+13)),key=lambda t:abs(t-origin)):
        floor=float(np.median(rms[max(0,i-22):i-3]))
        if rms[i]<max(.013,floor*1.8):
            continue
        feature=None
        if family in ('whoosh','whoosh_hit') and i>=14 and i+10<len(rms):
            crest=float(np.mean(high[i:i+3]))
            rise=[float(high[i-a:i-a+3].mean()) for a in (14,9,5)]
            # A fricative can be loud and broadband. The gradual rise and fall,
            # and extra noise requirement inside dialogue, distinguish a pass-by.
            if (crest>max(.006,3*rise[0]) and rise[0]<rise[1]<rise[2]<crest
                    and np.mean(high[i+7:i+11])<.68*crest
                    and np.median(flat[i-5:i+4])>(.31 if speech else .20)):
                feature='sweep'
        if not feature and family in ('drum','hit','whoosh_hit'):
            early=float(np.max(rms[max(0,i-5):i-2]))
            bass_tone=np.median(bass[i:i+4])>(.68 if speech else .48)
            spectral_attack=flat[i]>(.32 if speech else .18) and rms[i]>max(.035,3.*early)
            if (rms[i]>max(.024,2.7*floor,1.65*early) and (bass_tone or spectral_attack)
                    and (not speech or bass_tone and np.mean(bass[i:i+5])>.70 and rms[i]>max(.04,3.5*floor))):
                if speech and _voiced_attack(samples,i*hop):
                    continue
                feature='impact'
        if feature:
            center=first_frame+round((i+1.5)/4)
            start=max(first_frame,center-(4 if feature=='sweep' else 1))
            stop=min(first_frame+len(samples)//320,center+7)
            return dict(feature=feature,record_frame=start,record_end_frame=stop,peak_frame=center,
                        rms=round(float(rms[i]),5),floor_rms=round(floor,5),speech=bool(speech))
    return None


def nearby_impact(mono,first_frame,at):
    """Check for a strong bass event already carrying this beat just before or after speech."""
    from scipy.signal import butter,sosfilt
    data=np.asarray(mono,dtype='float64').reshape(-1)
    step=8000//FPS
    size=len(data)//step
    if size<12:
        return None
    bass=sosfilt(butter(4,90,fs=8000,btype='low',output='sos'),data[:size*step])
    rms=np.sqrt(np.mean(bass.reshape(-1,step)**2,axis=1))
    if np.count_nonzero(rms>=.045)<5 or rms.max()<.075:
        return None
    for offset in (-6,6,-12,12,-18,18,-24,24,-30,30):
        if not first_frame+3<=at+offset<first_frame+size-3:
            continue
        hit=measured_accent(data,first_frame,at+offset,'hit',speech=True)
        if not hit or abs(hit['peak_frame']-at)>33:
            continue
        center=hit['peak_frame']-first_frame
        band=rms[max(0,center-5):center+6]
        if len(band)>=6 and float(band.max())>=.075 and np.count_nonzero(band>=.045)>=5:
            return dict(hit,nearby_original=True)
    return None


def original_action(mono,first_frame,at,family,speech):
    """A loud sync action in a verified speech gap can already carry this turn.

    This is a collision check, not a claim to identify the source recording.
    Do not classify a sustained music bed or an unaligned voice as a new hit.
    """
    if not speech or family not in ('whoosh','whoosh_hit','hit','drum','ding'):
        return None
    step=8000//FPS
    data=np.asarray(mono,dtype='float64').reshape(-1)
    n=len(data)//step
    if n<6:
        return None
    blocks=data[:n*step].reshape(-1,step)
    rms=np.sqrt(np.mean(blocks**2,axis=1))
    times=first_frame+np.arange(n)
    allowed=np.ones(n,dtype=bool)
    for a,b in speech:
        allowed&=(times<a-3)|(times>=b+3)
    radius=12 if family=='ding' else 22 if family=='whoosh' else 30
    # Require a clean approach and a clearly louder action, not merely a
    # single loud sample. A short electronic tap can stand in for a ding.
    for peak in np.argsort(-rms):
        if not allowed[peak] or abs(times[peak]-at)>radius:
            continue
        tap=family=='ding'
        if rms[peak]<(.055 if tap else .13):
            break
        lo=max(0,peak-7)
        floor=rms[lo:peak][allowed[lo:peak]]
        if len(floor)<3 or rms[peak]<max(.014,float(np.min(floor)))*5:
            continue
        left,right=max(0,peak-2),min(n,peak+3)
        strong=allowed[left:right] & (rms[left:right]>.080)
        if not tap and np.count_nonzero(strong)<2:
            continue
        center=int(times[peak])
        return dict(feature='existing_action',peak_frame=center,
                    record_frame=max(first_frame,center-2),record_end_frame=min(first_frame+n,center+7),
                    rms=round(float(rms[peak]),5),speech=False)
    return None


def safe_accent_gain(base,effect,*,nominal_db=0.):
    """Find the largest editable constant effect gain that fits the rendered bus budget."""
    cap=10**(BUS_HEADROOM_DBTP/20)
    effect=resample_poly(np.asarray(effect,dtype='float32'),4,1,axis=0)*10**(nominal_db/20)
    base=resample_poly(np.asarray(base,dtype='float32'),4,1,axis=0)
    if base.shape!=effect.shape:
        raise ValueError('音效与混音预览采样区间不一致')
    relevant=np.abs(effect)>.000001
    available=(cap-np.sign(effect[relevant])*base[relevant])/np.abs(effect[relevant])
    ratio=min(1.,float(np.min(available))) if len(available) else 0.
    gain=nominal_db+20*math.log10(max(ratio,.00001))
    return math.floor(gain*10)/10


def effect_peak(data):
    return _amplitude_db(_sample_peak(data))


def _sample_peak(data):
    return float(np.max(np.abs(data), initial=0.))


def _amplitude_db(amplitude):
    return 20 * math.log10(max(1e-12, amplitude))


def _oversampled(data):
    expanded = resample_poly(data, _OVERSAMPLE, 1, axis=0)
    expanded[::_OVERSAMPLE] = data
    return expanded


def _legacy_effect_gain(base, effect, before, target_dbfs):
    gain = safe_accent_gain(base, effect, nominal_db=min(30., target_dbfs - before))
    peak = before + gain
    if peak < _LEGACY_EFFECT_FLOOR_DBFS - 1e-5:
        raise ValueError('该处混音空间不足以让音效达到 -15 dBFS')
    return dict(gain_db=gain, sfx_peak_dbfs=round(peak, 3))


class MixHeadroomError(ValueError):
    """The preview was measured, but no permitted gain fits this mix."""


def _budget_effect_gain(base, effect, before, target_dbfs, peak_region, current_gain_db=None,
                        *, native_proposal=False, profile=SFX_PEAK_PROFILE):
    perceptual = profile == PERCEPTUAL_PROFILE
    if perceptual:
        # The chosen level is a ceiling. Neither bus headroom nor a second
        # pass over Resolve's output is a reason to turn up a quiet effect.
        min_gain = max(_MIN_CLIP_GAIN_DB, -70. - before)
        max_gain = min(_MAX_CLIP_GAIN_DB, target_dbfs - before)
        # One PCM24 code of quantization must not cost a further 0.1 dB
        # and a second render whenever an already valid WAV is read back.
        if current_gain_db is not None and max_gain < current_gain_db <= _MAX_CLIP_GAIN_DB:
            if 10 ** ((before + current_gain_db) / 20) <= 10 ** (target_dbfs / 20) + 2 ** -23:
                max_gain = current_gain_db
        max_gain = min(max_gain, current_gain_db if current_gain_db is not None else 0.)
        if min_gain > max_gain:
            raise ValueError('音效听感上限与可用片段增益不匹配')
    else:
        min_gain = max(_MIN_CLIP_GAIN_DB, MIN_EFFECT_PEAK_DBFS - before)
        max_gain = min(_MAX_CLIP_GAIN_DB, MAX_EFFECT_PEAK_DBFS - before)
        if min_gain > max_gain:
            raise ValueError(f'素材淡化及声道路由后峰值 {before:.2f} dBFS，原生增益 '
                             f'{_MIN_CLIP_GAIN_DB:g} 至 +{_MAX_CLIP_GAIN_DB:g} dB 内无法达到 -5 至 0 dBFS')

    cap = 10 ** (BUS_HEADROOM_DBTP / 20)
    base = _oversampled(base)[peak_region]
    effect = _oversampled(effect)[peak_region]
    relevant = np.abs(effect) > 1e-12
    fixed_peak = _sample_peak(base[~relevant])
    if fixed_peak > cap and not native_proposal:
        raise MixHeadroomError(f'音效未覆盖处的混音真峰为 {_amplitude_db(fixed_peak):.2f} dBTP，'
                         f'已超过 {BUS_HEADROOM_DBTP:.2f} dBTP 上限')
    # Adjacent native solos share interpolation context. An overload where
    # this solo contributes nothing can only be corrected by a different clip.
    # Keep it in the report and require a full mix retest for any changed gain.
    unaffected_overload = fixed_peak > cap
    if unaffected_overload:
        unaffected_peak_dbtp = _amplitude_db(fixed_peak)
        fixed_peak = 0.

    # Each oversampled channel requires -cap <= base + effect * ratio <= cap.
    # Intersect all intervals, including the lower bound in case of cancellation.
    # Boolean indexing makes independent copies. Reuse them for both the
    # interval calculation and the peak checks, without keeping two 8x buses.
    magnitudes = effect[relevant]
    directed_base = base[relevant]
    del base, effect, relevant
    directed_base *= np.sign(magnitudes)
    np.abs(magnitudes, out=magnitudes)

    def mix_peak(gain):
        value = _sample_peak(directed_base + magnitudes * 10 ** (gain / 20))
        return _amplitude_db(max(fixed_peak, value))

    def admissible_ticks(limit):
        lower_ratio = float(np.max((-limit - directed_base) / magnitudes))
        upper_ratio = float(np.min((limit - directed_base) / magnitudes))
        lower_gain = max(min_gain, _amplitude_db(lower_ratio))
        upper_gain = min(max_gain, _amplitude_db(upper_ratio))
        # Resolve applies editable gain in 0.1 dB increments.
        return math.ceil(10 * lower_gain - 1e-9), math.floor(10 * upper_gain + 1e-9)

    low_tick, high_tick = admissible_ticks(cap)
    if low_tick > high_tick:
        if perceptual:
            raise MixHeadroomError(f'没有同时满足音效上限 {target_dbfs:g} dBFS 和混音真峰 '
                             f'{BUS_HEADROOM_DBTP:.2f} dBTP 的可用增益')
        candidate_dbtp = mix_peak(min_gain)
        raise ValueError(f'音效单独峰值需为 -5 至 0 dBFS，当前可用增益下从 '
                         f'{before + min_gain:.2f} dBFS 起的混音真峰为 {candidate_dbtp:.2f} dBTP，'
                         f'没有可满足 {BUS_HEADROOM_DBTP:.2f} dBTP 上限的 0.1 dB 档位')

    target_tick = round(10 * (target_dbfs - before))
    gain = min(high_tick, max(low_tick, target_tick)) / 10
    mixed_peak = mix_peak(gain)
    # When a gain change is needed, prefer one tenth dB of bus margin.
    # Reuse the interpolation and never relax the hard bounds or move
    # away from the target past an already valid current gain.
    preferred = BUS_HEADROOM_DBTP - _NATIVE_MIX_RESERVE_DB
    if (current_gain_db is not None and abs(gain - current_gain_db) >= .02
            and mixed_peak > preferred and fixed_peak <= 10 ** (preferred / 20)):
        low, high = admissible_ticks(10 ** (preferred / 20))
        if low <= high:
            safer = min(high, max(low, target_tick)) / 10
            if min(gain, safer) <= current_gain_db <= max(gain, safer):
                safer = current_gain_db
            gain = safer
            mixed_peak = mix_peak(gain)
    if mixed_peak > BUS_HEADROOM_DBTP + 1e-8:
        raise ValueError(f'音效套用原生增益 {gain:.1f} dB 后混音真峰为 {mixed_peak:.2f} dBTP，'
                         f'超过 {BUS_HEADROOM_DBTP:.2f} dBTP 上限')
    receipt = dict(gain_db=gain, sfx_peak_profile=profile, sfx_target_dbfs=target_dbfs,
                   sfx_source_peak_dbfs=round(before, 3), sfx_peak_dbfs=round(before + gain, 3),
                   sfx_mix_peak_dbtp=round(mixed_peak, 3), sfx_mix_ceiling_dbtp=BUS_HEADROOM_DBTP)
    if unaffected_overload:
        receipt.update(sfx_affected_peak_dbtp=receipt['sfx_mix_peak_dbtp'], sfx_mix_peak_dbtp=None,
                       sfx_unaffected_peak_dbtp=round(unaffected_peak_dbtp, 3),
                       sfx_current_gain_fits=current_gain_db is not None
                       and low_tick <= current_gain_db * 10 <= high_tick)
    return receipt


def metered_effect_gain(base, effect, *, target_dbfs=EFFECT_PEAK_DBFS, profile=SFX_PEAK_PROFILE,
                       return_receipt=False, effect_offset=None, current_gain_db=None, native_proposal=False):
    """Choose gain for routed, faded SFX. Only native proposals have a mandatory bus retest."""
    base = np.asarray(base, dtype='float64')
    effect = np.asarray(effect, dtype='float64')
    if base.ndim == 1:
        base = base[:, None]
    if effect.ndim == 1:
        effect = effect[:, None]
    if base.ndim != 2 or effect.ndim != 2 or base.shape[1] != effect.shape[1]:
        raise ValueError('音效与混音预览的声道不一致')
    if not np.isfinite(base).all() or not np.isfinite(effect).all():
        raise ValueError('音效或混音预览包含无效采样')
    before = effect_peak(effect)
    if before < -70.:
        raise ValueError(f'音效淡化和路由后没有可用峰值（{before:.2f} dBFS）')
    region_start, region_end = 0, len(base)
    if effect_offset is not None:
        if type(effect_offset) is not int or effect_offset < 0:
            raise ValueError('音效与混音预览采样区间不一致')
        effect_end = effect_offset + len(effect)
        after = len(base) - effect_end
        if after < 0:
            raise ValueError('音效与混音预览采样区间不一致')
        effect = np.pad(effect, ((effect_offset, after), (0, 0)))
        # The guard supplies interpolation context on clip edges. Only count peaks
        # close enough to the effect to avoid a zero-padding artifact at the guard edge.
        region_start = max(0, effect_offset - _INTERPOLATION_MARGIN_SAMPLES)
        region_end = min(len(base), effect_end + _INTERPOLATION_MARGIN_SAMPLES)
    if base.shape != effect.shape:
        raise ValueError('音效与混音预览采样区间不一致')
    if type(target_dbfs) not in (int, float) or not math.isfinite(target_dbfs):
        raise ValueError('音效峰值目标需要有效的 dBFS 数值')
    if profile is None:
        # Saved pre-profile plans carry their old target and must remain replayable.
        receipt = _legacy_effect_gain(base, effect, before, target_dbfs)
    elif ((profile == SFX_PEAK_PROFILE and MIN_EFFECT_PEAK_DBFS <= target_dbfs <= MAX_EFFECT_PEAK_DBFS)
          or (profile == PERCEPTUAL_PROFILE and MIN_PERCEPTUAL_DBFS <= target_dbfs <= MAX_PERCEPTUAL_DBFS)):
        peak_region = slice(region_start * _OVERSAMPLE, region_end * _OVERSAMPLE)
        receipt = _budget_effect_gain(base, effect, before, target_dbfs, peak_region, current_gain_db,
                                      native_proposal=native_proposal, profile=profile)
    else:
        raise ValueError('音效峰值规范或目标无效')
    return receipt if return_receipt else (receipt['gain_db'], receipt['sfx_peak_dbfs'])


def metered_effect_window(job, tracks, first_frame, effect, *, target_dbfs=EFFECT_PEAK_DBFS, total_frames=None,
                          background=None, perception=None, attack_frame=None, on_speech=False, first_available=0):
    """Include neighboring mix samples so intersample peaks at clip edges are covered."""
    frame_count, partial = divmod(len(effect), SAMPLES_PER_FRAME)
    end_frame = first_frame + frame_count
    if not frame_count or partial or first_frame < first_available or total_frames is not None and end_frame > total_frames:
        raise ValueError('音效未对齐有效的混音预览区间')
    first = max(first_available, first_frame - EFFECT_MIX_GUARD_FRAMES)
    stop = end_frame + EFFECT_MIX_GUARD_FRAMES
    if total_frames is not None:
        stop = min(total_frames, stop)
    def read(lo, hi):
        return effect_mix_window(job, tracks, lo, hi) if background is None else background(lo, hi)

    profile = SFX_PEAK_PROFILE
    if perception is not None:
        # Reuse one decode for the context and the much smaller true-peak
        # check. Neighboring speech must not change the bus check interval.
        profile = PERCEPTUAL_PROFILE
        attack = first_frame if attack_frame is None else attack_frame
        lo = max(first_available, attack - FPS)
        hi = attack + FPS if total_frames is None else min(total_frames, attack + FPS)
        begin, end = min(first, lo), max(stop, hi)
        try:
            signal = read(begin, end)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            # A missing adjacent recording must not veto a valid placement.
            if (begin, end) == (first, stop):
                raise
            begin, lo, hi = first, first, stop
            signal = read(first, stop)
        context = signal[(lo - begin) * SAMPLES_PER_FRAME:(hi - begin) * SAMPLES_PER_FRAME]
        adaptive, perception = contextual_target(perception, context, on_speech)
        target_dbfs = min(target_dbfs, adaptive)
        base = signal[(first - begin) * SAMPLES_PER_FRAME:(stop - begin) * SAMPLES_PER_FRAME]
    else:
        base = read(first, stop)
    offset = (first_frame - first) * SAMPLES_PER_FRAME
    nominal = perception.get('nominal_clip_gain_db', 0.) if perception else 0.
    receipt = metered_effect_gain(base, effect, target_dbfs=target_dbfs, profile=profile,
                                  return_receipt=True, effect_offset=offset, current_gain_db=nominal)
    if perception is not None:
        from sfx_perception import attack_contrast
        contrast = attack_contrast(effect, base[offset:offset+len(effect)],
                                   (attack-first_frame)*SAMPLES_PER_FRAME, receipt['gain_db'], on_speech)
        receipt['sfx_perception'] = dict(perception, attack_contrast=contrast)
    return receipt
