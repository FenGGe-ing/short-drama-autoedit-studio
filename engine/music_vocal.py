"""Bounded offline MDX check for foreground vocals in a proposed music cue."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from threading import Lock

import numpy as np

from local_evidence import asset_identity, cache_path, cached_json, save


VERSION = 1
WINDOW_SECONDS = 4.
_SESSION_LOCK = Lock()


@dataclass(frozen=True)
class ModelFormat:
    fft: int
    bins: int
    frames: int
    hop: int
    sr: int
    gain: float
    zero_bins: int

    @property
    def chunk_samples(self):
        return self.hop*(self.frames-1)


def _model_format(model,shape):
    """Use the same MDX packing parameters as the Resolve subtitle tool."""
    if len(shape) != 4 or shape[1] != 4 or (isinstance(shape[0],int) and shape[0] != 1):
        raise ValueError('音乐人声模型必须接收单条 MDX 四通道复频谱。')
    sidecar = model.with_suffix('.json')
    labels = json.loads(sidecar.read_text(encoding='utf-8-sig')) if sidecar.is_file() else {}
    if not isinstance(labels,dict) or str(labels.get('primary_stem','Vocals')).casefold() != 'vocals':
        raise ValueError('音乐人声模型须提供 Vocals 人声输出。')
    default_fft,default_bins,default_gain = (6144,2048,1.035) if shape[2] == 2048 else (7680,3072,1.009)
    order = int(labels.get('mdx_dim_t_set',8))
    if not 1<=order<=10:
        raise ValueError('音乐人声模型的频谱时域参数无效。')
    default_frames = 2**order
    spec = ModelFormat(int(labels.get('n_fft',labels.get('mdx_n_fft_scale_set',default_fft))),
                       int(labels.get('dim_f',labels.get('mdx_dim_f_set',default_bins))),
                       int(labels.get('dim_t',shape[3] if isinstance(shape[3],int) else default_frames)),
                       int(labels.get('hop_length',1024)),int(labels.get('sample_rate',44100)),
                       float(labels.get('compensate',default_gain)),int(labels.get('zero_bins',3)))
    if (not 2<=spec.fft<=16384 or spec.fft%2 or not 0<spec.bins<=spec.fft//2+1 or not 0<spec.hop<=spec.fft//2
            or spec.chunk_samples-spec.fft < round(WINDOW_SECONDS*spec.sr)
            or not 0<=spec.zero_bins<spec.bins or not 8000<=spec.sr<=96000 or not 1<spec.frames<=1024
            or not math.isfinite(spec.gain) or spec.gain <= 0
            or (isinstance(shape[2],int) and shape[2]!=spec.bins)
            or (isinstance(shape[3],int) and shape[3]!=spec.frames)):
        raise ValueError('音乐人声模型参数与四秒复核窗口不兼容。')
    return spec


@lru_cache(maxsize=2)
def _session(model,identity):
    try:
        import onnxruntime as ort
    except (ImportError,OSError) as error:
        raise RuntimeError('该运行时缺少本地 ONNX Runtime。') from error
    options = ort.SessionOptions()
    # Reuse the model, but release the large MDX work buffers between calls.
    # Keeping ORT's CPU arena pins several GiB throughout the next edit pass.
    options.enable_cpu_mem_arena = False
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    options.add_session_config_entry('session.inter_op.allow_spinning', '0')
    options.intra_op_num_threads = min(4,os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
    except Exception as error:
        raise RuntimeError('无法启动本地 CPU 音乐人声模型。') from error
    inputs = session.get_inputs()
    if len(inputs)!=1 or session.get_providers()!=['CPUExecutionProvider']:
        raise ValueError('音乐人声模型输入或运行设备与配置不符。')
    spec = _model_format(model,inputs[0].shape)
    window = np.hanning(spec.fft+1)[:-1].astype(np.float32)
    return session,inputs[0].name,spec,window


def _decode(ffmpeg,path,start_s,duration_s,rate):
    command = [str(ffmpeg),'-v','error','-nostats','-nostdin','-ss',f'{start_s:.8f}','-i',str(path),
               '-map','0:a:0','-t',f'{duration_s:.8f}','-ar',str(rate),'-ac','2','-f','f32le','pipe:1']
    result = subprocess.run(command,capture_output=True,timeout=25,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:
        raise ValueError('无法解码供人声核对的音乐片段。')
    data = np.frombuffer(result.stdout,dtype='<f4')
    if data.size%2 or not np.isfinite(data).all():
        raise ValueError('音乐片段包含无效的双声道样本。')
    return data.reshape(-1,2).T


def _predict(pcm,model):
    """Rebuild just the target window. No stems are exported or used for mixing."""
    session,input_name,spec,window = model
    trim = spec.fft//2
    chunk = np.zeros((2,spec.chunk_samples),dtype=np.float32)
    chunk[:,trim:trim+pcm.shape[-1]] = pcm
    padded = np.pad(chunk,((0,0),(trim,trim)),mode='reflect')
    frames = np.lib.stride_tricks.sliding_window_view(padded,spec.fft,axis=-1)[:,::spec.hop]
    spectrum = np.fft.rfft(frames*window,axis=-1)[:,:,:spec.bins].transpose(0,2,1)
    packed = np.empty((1,4,spec.bins,spec.frames),dtype=np.float32)
    packed[0,0::2] = spectrum.real
    packed[0,1::2] = spectrum.imag
    packed[:,:,:spec.zero_bins] = 0
    try:
        separated = session.run(None,{input_name:packed})[0]
    except Exception as error:
        raise RuntimeError('本地音乐人声模型未完成推理。') from error
    if separated.shape != packed.shape or not np.isfinite(separated).all():
        raise ValueError('音乐人声模型输出频谱无效。')
    bands = np.zeros((2,spec.frames,spec.fft//2+1),dtype=np.complex64)
    bands.real[:,:,:spec.bins] = separated[0,0::2].transpose(0,2,1)
    bands.imag[:,:,:spec.bins] = separated[0,1::2].transpose(0,2,1)
    inverse = np.fft.irfft(bands,n=spec.fft,axis=-1)*window
    wave = np.zeros((2,spec.chunk_samples+spec.fft),dtype=np.float32)
    weights = np.zeros(wave.shape[1],dtype=np.float32)
    window_power = window*window
    for index in range(spec.frames):
        left = index*spec.hop
        right = left+spec.fft
        wave[:,left:right] += inverse[:,index]
        weights[left:right] += window_power
    support = slice(2*trim,2*trim+pcm.shape[-1])
    return np.clip(wave[:,support]*spec.gain/weights[support],-1.,1.)


def _relative_db(voice,mix):
    return 10*np.log10(np.maximum(1e-14,voice/np.maximum(mix,1e-14)))


def _empty_window():
    return dict(vocal_activity='unavailable',relative_db=None,frame_relative_db=[],active_bins=0,strong_bins=0)


def _measure_window(pcm,vocals,rate):
    edge = min(rate//4,pcm.shape[-1]//12)
    hop = rate//2
    blocks = (pcm.shape[-1]-2*edge)//hop
    if blocks<2:
        return _empty_window()
    support = slice(edge,edge+blocks*hop)
    mix_power = np.mean(pcm[:,support].reshape(2,blocks,hop)**2,axis=(0,2))
    vocal_power = np.mean(vocals[:,support].reshape(2,blocks,hop)**2,axis=(0,2))
    audible = mix_power >= max(1e-7,float(mix_power.max())*.004)
    active = int(audible.sum())
    if not active:
        return _empty_window()
    frame_ratio = _relative_db(vocal_power,mix_power)
    overall = float(_relative_db(vocal_power[audible].sum(),mix_power[audible].sum()))
    strong_bins = audible & (frame_ratio>=-11.5)
    strong = int(strong_bins.sum())
    sustained = strong>=3 or np.any(strong_bins[:-1] & strong_bins[1:])
    if sustained and overall>=-13.5:
        activity = 'prominent'
    elif overall>=-24. or np.any(audible & (frame_ratio>=-17.)):
        activity = 'possible'
    else:
        activity = 'low'
    return dict(vocal_activity=activity,relative_db=round(overall,2),
                frame_relative_db=[round(float(value),2) if heard else None for value,heard in zip(frame_ratio,audible)],
                active_bins=active,strong_bins=strong)


def _probe_windows(duration):
    width = min(WINDOW_SECONDS,duration)
    span = duration-width
    if span <= .35:
        return [(span/2,width)]
    if duration <= 12:
        return [(min(.15,span/4),width),(span-.10,width)]
    return [(span*.23,width),(span*.78,width)]


def _unavailable(reason):
    return dict(vocal_activity='unavailable',prominent=False,relative_db=None,windows=[],reason=reason)


def vocal_profile(job,source,start_s,duration_s,work):
    """Check up to two bounded intervals from the cue's original stereo recording."""
    if not math.isfinite(start_s) or not math.isfinite(duration_s) or start_s<0 or duration_s<1.25:
        return _unavailable('拟用音乐太短或源位置无效。')
    root = job.get('model_root')
    explicit_model = job.get('music_vocal_model')
    if not explicit_model and not root:
        return _unavailable('未配置本地音乐人声模型。')
    path = Path(source)
    model = Path(explicit_model) if explicit_model else Path(root)/'models'/'music-vocals.onnx'
    if not model.is_file():
        return _unavailable('本地音乐人声模型不在便携包中。')
    sidecar = model.with_suffix('.json')
    try:
        ffmpeg = Path(job['ffmpeg'])
        model_ids = [asset_identity(model),asset_identity(sidecar) if sidecar.is_file() else None]
        source_id = asset_identity(path)
        identity = [VERSION,source_id,asset_identity(ffmpeg),model_ids,round(float(start_s),8),round(float(duration_s),8)]
        serialized = json.dumps(identity,ensure_ascii=False)
        cache = cache_path(job,'music-vocals',identity)
        if cache is None:
            cache = Path(work)/'music_vocal'/(hashlib.sha256(serialized.encode('utf-8')).hexdigest()+'.json')
        saved = cached_json(cache)
        if isinstance(saved,dict) and saved.get('identity') == identity:
            result = saved.get('result')
            if isinstance(result,dict) and result.get('windows'):
                return result
        with _SESSION_LOCK:
            runtime = _session(model,json.dumps(model_ids,ensure_ascii=False))
        rate = runtime[2].sr
        windows = []
        for offset,width in _probe_windows(duration_s):
            position = start_s+offset
            pcm = _decode(ffmpeg,path,position,width,rate)
            if pcm.shape[-1] < rate*1.25 or float(np.max(np.abs(pcm))) < .0006:
                reading = _empty_window()
            else:
                reading = _measure_window(pcm,_predict(pcm,runtime),rate)
            windows.append(dict(reading,start_s=round(position,5),duration_s=round(pcm.shape[-1]/rate,5)))
            if reading['vocal_activity'] == 'prominent':
                break
        audible = [row for row in windows if row['relative_db'] is not None]
        if not audible:
            return dict(_unavailable('抽测窗口没有连续的可听音乐。'),windows=windows)
        strongest = max(audible,key=lambda row:row['relative_db'])
        prominent = any(row['vocal_activity']=='prominent' for row in audible)
        possible = any(row['vocal_activity']=='possible' for row in audible)
        activity = 'prominent' if prominent else ('possible' if possible else 'low')
        reason = {'prominent':'抽测到持续且占比较高的预测人声。',
                  'possible':'抽测有人声迹象，仍可能包括类似人声的配器。',
                  'low':'抽测窗口的预测人声能量较低。'}[activity]
        result = dict(vocal_activity=activity,prominent=prominent,relative_db=strongest['relative_db'],
                      windows=windows,reason=reason,method='mdx_cpu_window_energy')
        after = [asset_identity(model),asset_identity(sidecar) if sidecar.is_file() else None]
        if asset_identity(path)!=source_id or after!=model_ids:
            return _unavailable('人声核对时发现素材或模型发生变化。')
        cache.parent.mkdir(parents=True,exist_ok=True)
        save(cache,dict(identity=identity,result=result))
        return result
    except (KeyError,TypeError,OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        return _unavailable(f'音乐人声核对未完成：{str(error)[:160]}')
