"""BS.1770 loudness/true-peak measurement and linked constant gain only.

FFmpeg loudnorm is used solely as a meter: only its input_* measurements are
consumed and its processed output is discarded. No limiter, compressor, dialogue
envelope, beat rearrangement or time-dependent gain is applied to saved audio.
"""
import json
import math
import os
import re
import shutil
import subprocess

import numpy as np


RATE=48000
TARGET_LKFS=-28.
TARGET_TRUE_PEAK_DBTP=-15.
TRUE_PEAK_ROUNDING_MARGIN_DB=.01
MUSIC_METER_PEAK_DBTP=-10.
MUSIC_ACTIVE_PEAK_DBFS=-10.45
MUSIC_METER_WINDOW_S=.40


def db(value):
    return float(20*np.log10(max(float(value),1e-12)))


def levels(data):
    data=np.asarray(data,dtype=np.float64)
    peak=float(np.max(np.abs(data))) if data.size else 0.
    rms=float(np.sqrt(np.mean(data**2))) if data.size else 0.
    return dict(sample_peak_dbfs=round(db(peak),5),rms_dbfs=round(db(rms),5),
                crest_factor_db=round(db(peak)-db(rms),5),
                channel_sample_peaks_dbfs=[round(db(np.max(np.abs(data[:,c]))),5) for c in range(data.shape[1])],
                samples=len(data),channels=data.shape[1],over_full_scale_samples=int(np.count_nonzero(np.abs(data)>1)))


def original_reference(job,segments,frames,gain_db=-1.5):
    """Decode exactly the original timeline windows; never modify their signal."""
    data=np.zeros((int(frames)*1920,2),dtype=np.float64)
    sources=[]
    for spec in segments:
        if not spec.get('has_audio',True):
            continue
        start=round(float(spec['record_start_s'])*RATE)
        count=int(spec['record_length_frames'])*1920
        if start<0 or count<1 or start+count>len(data):
            raise ValueError('原声参考区间超出时间线')
        command=[job['ffmpeg'],'-v','error','-nostdin','-ss',str(spec['source_in_s']),'-i',str(spec['path']),
                 '-map','0:a:0','-t',str(count/RATE),'-ar',str(RATE),'-ac','2','-f','f32le','pipe:1']
        result=subprocess.run(command,capture_output=True,timeout=120)
        if result.returncode:
            raise ValueError('无法读取配乐避峰所需的原声参考：'+str(spec['path']))
        wave=np.frombuffer(result.stdout,dtype='<f4')
        if len(wave)%2 or not np.isfinite(wave).all():
            raise ValueError('原声参考音频格式无效')
        wave=wave.reshape(-1,2)
        length=min(count,len(wave))
        if length<count-1920:
            raise ValueError('原声参考实际音频短于计划区间')
        requested=spec.get('gain_db',spec.get('original_gain_db',gain_db))
        gain=float(gain_db if requested is None else requested)
        if not math.isfinite(gain):
            raise ValueError('原声参考增益无效')
        data[start:start+length]+=wave[:length]*10**(gain/20)
        sources.append(dict(path=spec['path'],source_in_s=spec['source_in_s'],
                            record_start_s=spec['record_start_s'],frames=count//1920,gain_db=gain))
    return data,dict(status='decoded_original_windows',sources=sources,levels=levels(data))


def _finite(value):
    try:
        number=float(value)
        return number if math.isfinite(number) else None
    except (TypeError,ValueError):
        return None


def _meter(ffmpeg,inputs,*,payload=None,sample_rate=None,channels=None,channel_layout=None,pre_filters=()):
    ffmpeg=ffmpeg or os.environ.get('FFMPEG_PATH') or shutil.which('ffmpeg')
    if not ffmpeg: raise ValueError('缺少响度计量所需的 FFmpeg')
    filters=[*pre_filters,'astats=metadata=0:reset=0','aresample=192000',
             'loudnorm=I=-16:TP=-1:LRA=11:print_format=json']
    command=[str(ffmpeg),'-hide_banner','-nostdin',*inputs,'-map','0:a:0','-vn',
        '-af',','.join(filters),
        '-f','null','-']
    run=subprocess.run(command,input=payload,capture_output=True,timeout=180)
    text=run.stderr.decode('utf8',errors='replace')
    if run.returncode: raise ValueError('音频响度计量失败：'+text[-800:])
    try:
        raw=json.loads(text[text.rfind('{'):text.rfind('}')+1])
        integrated=_finite(raw['input_i']);true_peak=_finite(raw['input_tp'])
        count=int(re.findall(r'Number of samples:\s*(\d+)',text)[-1])
        sample_peak=_finite(re.findall(r'Peak level dB:\s*([^\s]+)',text)[-1])
        rms=_finite(re.findall(r'RMS level dB:\s*([^\s]+)',text)[-1])
        description=re.search(r'Audio:.*?(\d+) Hz,\s*([^,\r\n]+)',text)
        rate=int(sample_rate or description.group(1))
        channels=channels or max(map(int,re.findall(r'Channel:\s*(\d+)',text)))
        source_layout=description.group(2).strip() if description else str(channels)+' channels'
        layout=channel_layout or source_layout
    except (KeyError,ValueError,IndexError,AttributeError) as exc:
        raise ValueError('无法读取完整的响度与真峰测量结果') from exc
    duration=count/rate
    status=('silence' if true_peak is None else 'too_short' if duration<.4 else
            'below_gate' if integrated is None or integrated<=-70 else 'measured')
    return dict(status=status,valid=status=='measured',integrated_lkfs=integrated,true_peak_dbtp=true_peak,
        sample_peak_dbfs=sample_peak,rms_dbfs=rms,loudness_range_lu=_finite(raw['input_lra']),
        absolute_relative_gate_threshold_lkfs=_finite(raw['input_thresh']),
        duration_s=duration,samples=count,sample_rate=rate,channels=channels,channel_layout=layout,
        source_channel_layout=source_layout,
        method='ffmpeg_loudnorm_input_bs1770_gated_and_192k_true_peak',
        measurement_only=True,loudness_unit='LKFS (numerically equivalent to LUFS)',
        true_peak_report_resolution_db=.01)


def measure_file(ffmpeg,path,start_s=0.,duration_s=None,*,mono_to_stereo=False):
    """Keep source channels by default; optionally meter Resolve's dual-mono route.

    The explicit route copies mono to both channels at unity, not FFmpeg's
    standard mono-to-stereo conversion with its different channel coefficients.
    """
    if type(mono_to_stereo) is not bool: raise ValueError('单声道复制选项须为布尔值')
    start_s=float(start_s)
    if not math.isfinite(start_s) or start_s<0: raise ValueError('计量起点无效')
    inputs=['-ss',str(start_s)]
    if duration_s is not None:
        duration_s=float(duration_s)
        if not math.isfinite(duration_s) or duration_s<=0: raise ValueError('计量时长无效')
        inputs+=['-t',str(duration_s)]
    inputs+=['-i',str(path)]
    result=_meter(ffmpeg,inputs,
        pre_filters=['pan=stereo|c0=c0|c1=c0'] if mono_to_stereo else [],
        channel_layout='stereo' if mono_to_stereo else None)
    if mono_to_stereo and not re.fullmatch(r'mono|1 channels(?: \([^)]+\))?',result['source_channel_layout']):
        raise ValueError('仅单声道源可使用等电平双声道复制计量')
    result.update(path=str(path),source_start_s=start_s,requested_duration_s=duration_s,
                  mono_to_stereo=mono_to_stereo)
    return result


def _wave(data):
    data=np.asarray(data,dtype=np.float64)
    if data.ndim==1: data=data[:,None]
    if data.ndim!=2 or data.shape[1] not in (1,2) or not len(data) or not np.isfinite(data).all():
        raise ValueError('响度归一化须为非空、有限的单声道或立体声音频')
    return data


def measure_audio(data,*,ffmpeg=None,sample_rate=RATE):
    data=_wave(data)
    if not isinstance(sample_rate,int) or sample_rate<8000: raise ValueError('采样率无效')
    result=_meter(ffmpeg,['-f','f64le','-ar',str(sample_rate),'-ac',str(data.shape[1]),'-i','pipe:0'],
        payload=data.astype('<f8',copy=False).tobytes(),sample_rate=sample_rate,channels=data.shape[1],
        channel_layout='mono' if data.shape[1]==1 else 'stereo')
    result.update(levels(data))
    return result


def constant_gain(measurement,target_lkfs,true_peak_dbtp,max_boost_db=None):
    """Choose one gain, prioritizing true peak; caller may supply a real SDK limit."""
    target_lkfs=float(target_lkfs);true_peak_dbtp=float(true_peak_dbtp)
    if not math.isfinite(target_lkfs) or not math.isfinite(true_peak_dbtp):
        raise ValueError('响度/真峰目标无效')
    if max_boost_db is not None and (not math.isfinite(float(max_boost_db)) or float(max_boost_db)<0):
        raise ValueError('增益接口上限无效')
    peak=_finite(measurement.get('true_peak_dbtp'));loudness=_finite(measurement.get('integrated_lkfs'))
    diagnostics=[]
    peak_gain=true_peak_dbtp-peak-TRUE_PEAK_ROUNDING_MARGIN_DB if peak is not None else None
    valid=measurement.get('valid',False) and loudness is not None and peak is not None
    requested=target_lkfs-loudness if valid else None
    if not valid:
        gain=min(0.,peak_gain) if peak_gain is not None else 0.
        status=measurement.get('status','unmeasurable')
        diagnostics.append('静音、门限以下或不足400毫秒的区间不作响度提升；保留信号，仅在需要时按真峰上限恒定衰减。')
    else:
        gain=min(requested,peak_gain,float(max_boost_db) if max_boost_db is not None else math.inf)
        status='target_reached' if abs(gain-requested)<.05 else ('peak_limited' if gain==peak_gain else 'gain_limit')
        if status=='peak_limited':
            diagnostics.append('受真峰上限约束，恒定增益无法同时达到指定响度；优先真峰上限，未压缩动态。')
        elif status=='gain_limit':
            diagnostics.append('受调用接口的增益上限约束，未达到指定响度；未增加动态处理。')
    return dict(status=status,normalization_gain_db=float(gain),gain_db=float(gain),
        target_lkfs=target_lkfs,target_true_peak_dbtp=true_peak_dbtp,
        requested_loudness_gain_db=requested,true_peak_allowed_gain_db=peak_gain,
        max_boost_db=max_boost_db,true_peak_rounding_margin_db=TRUE_PEAK_ROUNDING_MARGIN_DB,
        predicted_integrated_lkfs=loudness+gain if loudness is not None else None,
        predicted_true_peak_dbtp=peak+gain if peak is not None else None,
        linked_channels=True,constant_gain=True,dynamic_processing=False,diagnostics=diagnostics)


def normalize_constant(data,*,ffmpeg=None,target_lkfs,true_peak_dbtp,sample_rate=RATE,max_boost_db=None):
    data=_wave(data)
    before=measure_audio(data,ffmpeg=ffmpeg,sample_rate=sample_rate)
    receipt=constant_gain(before,target_lkfs,true_peak_dbtp,max_boost_db)
    output=data*10**(receipt['gain_db']/20)
    after=measure_audio(output,ffmpeg=ffmpeg,sample_rate=sample_rate)
    # A meter rounds true peak to 0.01 dB. If necessary correct the SINGLE gain,
    # then reapply to the untouched source; never use a sample-varying envelope.
    if after['true_peak_dbtp'] is not None and after['true_peak_dbtp']>true_peak_dbtp:
        correction=true_peak_dbtp-after['true_peak_dbtp']-TRUE_PEAK_ROUNDING_MARGIN_DB
        receipt['gain_db']+=correction;receipt['normalization_gain_db']=receipt['gain_db']
        output=data*10**(receipt['gain_db']/20)
        after=measure_audio(output,ffmpeg=ffmpeg,sample_rate=sample_rate)
    receipt.update(before=before,after=after,normalization_order='boundary_fades_then_linked_constant_gain',
        clip_gain_db=0.,dialogue_dependent_processing=False,linked_stereo=data.shape[1]==2)
    return output,receipt


def finalize_music(data,original=None,*,ffmpeg=None):
    """Compatibility argument original is deliberately ignored, even if malformed."""
    output,receipt=normalize_constant(data,ffmpeg=ffmpeg,target_lkfs=TARGET_LKFS,
                                     true_peak_dbtp=TARGET_TRUE_PEAK_DBTP)
    receipt['music']=receipt['after']
    return output,receipt


def music_peak_envelope(data, *, fade_in_s=0., fade_out_s=0.):
    """Read typical peak meter excursions during the usable body of the cue."""
    signal=_wave(data)
    first=min(len(signal)//3,round(RATE*fade_in_s))
    last=len(signal)-min(len(signal)//3,round(RATE*fade_out_s))
    body=np.max(np.abs(signal[first:last]),axis=1)
    counts=round(RATE*MUSIC_METER_WINDOW_S)
    if len(body)>=counts:
        peaks=np.max(body[:len(body)//counts*counts].reshape(-1,counts),axis=1)
    else:
        peaks=np.array([np.max(body)])
    active=peaks[peaks>=max(.000018,float(np.quantile(peaks,.95))*.10)]
    if not len(active):
        raise ValueError('该配乐选段没有可用的活动电平')
    return dict(p50_dbfs=round(db(np.quantile(active,.50)),3),
                p85_dbfs=round(db(np.quantile(active,.85,method='lower')),3),window_s=MUSIC_METER_WINDOW_S,
                active_windows=len(active),total_windows=len(peaks))


def finalize_metered_music(data, *, ffmpeg, fade_in_s, fade_out_s):
    """Move normal music peaks towards -10 dBFS, preserving fades and stereo position."""
    signal=_wave(data)
    before=music_peak_envelope(signal,fade_in_s=fade_in_s,fade_out_s=fade_out_s)
    gain=min(24.,MUSIC_ACTIVE_PEAK_DBFS-before['p85_dbfs'])
    adjusted=signal*10**(gain/20)
    limit=10**((MUSIC_METER_PEAK_DBTP-.16)/20)
    limited=bool(np.max(np.abs(adjusted))>limit)
    if limited:
        filters=f'alimiter=limit={limit:.8f}:attack=5:release=65:level=0:latency=1'
        command=[str(ffmpeg),'-v','error','-f','f32le','-ar',str(RATE),'-ac',str(signal.shape[1]),'-i','pipe:0',
                 '-af',filters,'-f','f32le','pipe:1']
        run=subprocess.run(command,input=adjusted.astype('<f4').tobytes(),capture_output=True,check=True,timeout=120)
        pcm=np.frombuffer(run.stdout,dtype='<f4')
        if pcm.size!=signal.size or not np.isfinite(pcm).all():
            raise ValueError('配乐峰值控制改变了音频长度或产生无效采样')
        adjusted=pcm.reshape(signal.shape).astype('float64')
    after=measure_audio(adjusted,ffmpeg=ffmpeg)
    trim=0.
    if after['true_peak_dbtp'] is not None and after['true_peak_dbtp']>MUSIC_METER_PEAK_DBTP-.01:
        trim=MUSIC_METER_PEAK_DBTP-.02-after['true_peak_dbtp']
        adjusted*=10**(trim/20)
        after=measure_audio(adjusted,ffmpeg=ffmpeg)
    envelope=music_peak_envelope(adjusted,fade_in_s=fade_in_s,fade_out_s=fade_out_s)
    return adjusted,dict(mode='active_peak_meter',target_active_p85_dbfs=MUSIC_ACTIVE_PEAK_DBFS,
                         target_true_peak_dbtp=MUSIC_METER_PEAK_DBTP,active_peak_before=before,
                         active_peak_after=envelope,before=levels(signal),after=after,music=after,
                         gain_db=gain+trim,pre_limiter_gain_db=gain,true_peak_trim_db=trim,
                         dynamic_processing=limited,linked_stereo=signal.shape[1]==2,clip_gain_db=0.,
                         dialogue_dependent_processing=False,diagnostics=[])
