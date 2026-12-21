"""Offline UVR MDX-Net vocal inference with matching STFT and PCM reconstruction."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from ..config import MODELS_DIR

_CPU = "CPUExecutionProvider"
_CUDA = "CUDAExecutionProvider"


@dataclass(frozen=True)
class _ModelFormat:
    n_fft: int
    dim_f: int
    dim_t: int
    hop: int
    sample_rate: int
    compensate: float
    zero_bins: int


def _format_for(model_path: Path, shape: list) -> _ModelFormat:
    if len(shape) != 4 or (isinstance(shape[1], int) and shape[1] != 4):
        raise ValueError("ONNX 输入必须采用 MDX-Net 的 N×4×频率×时间格式。")
    if isinstance(shape[0], int) and shape[0] != 1:
        raise ValueError("人声分离 ONNX 模型必须支持单条分块推理。")
    sidecar = model_path.with_suffix(".json")
    settings = {}
    if sidecar.is_file():
        try:
            settings = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"无法读取人声分离模型参数 {sidecar.name}。") from exc
        if not isinstance(settings, dict):
            raise ValueError("人声分离模型参数必须为 JSON 对象。")
    if str(settings.get("primary_stem", "Vocals")).casefold() != "vocals":
        raise ValueError("人声分离模型必须输出 Vocals 人声轨。")

    # Standard 44.1 kHz UVR models. A sidecar can describe other vocal MDX-Net weights.
    legacy_shape = shape[2] == 2048
    default_fft, default_freq = (6144, 2048) if legacy_shape else (7680, 3072)
    gain = 1.021 if "voc_ft" in model_path.stem.casefold() else (1.035 if legacy_shape else 1.009)
    dim_f = settings.get("dim_f", settings.get("mdx_dim_f_set", shape[2] if isinstance(shape[2], int) else default_freq))
    dim_t = settings.get("dim_t", shape[3] if isinstance(shape[3], int) else 256)
    if "mdx_dim_t_set" in settings and "dim_t" not in settings:
        dim_t = 2 ** int(settings["mdx_dim_t_set"])
    spec = _ModelFormat(
        n_fft=int(settings.get("n_fft", settings.get("mdx_n_fft_scale_set", default_fft))),
        dim_f=int(dim_f),
        dim_t=int(dim_t),
        hop=int(settings.get("hop_length", 1024)),
        sample_rate=int(settings.get("sample_rate", 44100)),
        compensate=float(settings.get("compensate", gain)),
        zero_bins=int(settings.get("zero_bins", 3)),
    )
    if (
        spec.n_fft < 2 or spec.n_fft % 2 != 0
        or not 0 < spec.dim_f <= spec.n_fft // 2 + 1
        or not 0 < spec.hop <= spec.n_fft // 2
        or spec.hop * (spec.dim_t - 1) <= spec.n_fft
        or not 0 <= spec.zero_bins < spec.dim_f
        or spec.sample_rate <= 0 or not math.isfinite(spec.compensate) or spec.compensate <= 0
        or (isinstance(shape[2], int) and shape[2] != spec.dim_f)
        or (isinstance(shape[3], int) and shape[3] != spec.dim_t)
    ):
        raise ValueError("人声分离的 STFT 参数无效或与 ONNX 输入形状不匹配。")
    return spec


def _stft_block(chunk, spec: _ModelFormat, window):
    import numpy as np
    from scipy.fft import rfft

    trim = spec.n_fft // 2
    padded = np.pad(chunk, ((0, 0), (trim, trim)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, spec.n_fft, axis=-1)[:, ::spec.hop]
    spectrum = rfft(frames * window, axis=-1).transpose(0, 2, 1)[:, :spec.dim_f]
    packed = np.empty((1, 4, spec.dim_f, spec.dim_t), dtype=np.float32)
    packed[0, 0::2] = spectrum.real
    packed[0, 1::2] = spectrum.imag
    packed[:, :, :spec.zero_bins] = 0
    return packed


def _istft_block(packed, spec: _ModelFormat, window):
    import numpy as np
    from scipy.fft import irfft

    if packed.shape != (1, 4, spec.dim_f, spec.dim_t):
        raise ValueError("ONNX 人声模型输出与 MDX-Net 频谱形状不匹配。")
    spectrum = np.zeros((2, spec.dim_t, spec.n_fft // 2 + 1), dtype=np.complex64)
    spectrum.real[:, :, :spec.dim_f] = packed[0, 0::2].transpose(0, 2, 1)
    spectrum.imag[:, :, :spec.dim_f] = packed[0, 1::2].transpose(0, 2, 1)
    frames = irfft(spectrum, n=spec.n_fft, axis=-1) * window
    length = spec.hop * (spec.dim_t - 1)
    wave = np.zeros((2, length + spec.n_fft), dtype=np.float32)
    weight = np.zeros(wave.shape[-1], dtype=np.float32)
    window_power = window * window
    for index in range(spec.dim_t):
        start = index * spec.hop
        end = start + spec.n_fft
        wave[:, start:end] += frames[:, index]
        weight[start:end] += window_power
    trim = spec.n_fft // 2
    return wave[:, trim:-trim] / weight[trim:-trim]


def _predict_stereo(pcm, session, input_name: str, spec: _ModelFormat):
    import numpy as np

    trim = spec.n_fft // 2
    chunk_size = spec.hop * (spec.dim_t - 1)
    payload = chunk_size - 2 * trim
    overlap = min(chunk_size // 4, payload // 2)
    stride = payload - overlap
    window = np.hanning(spec.n_fft + 1)[:-1].astype(np.float32)

    length = pcm.shape[-1]
    output = np.zeros_like(pcm)
    weights = np.zeros(length, dtype=np.float32)
    ramp = np.linspace(0, 1, overlap, endpoint=False, dtype=np.float32)
    for offset in range(0, max(1, length - payload + stride), stride):
        source_start = max(0, offset - trim)
        source_end = min(length, offset - trim + chunk_size)
        left = source_start - (offset - trim)
        chunk = np.zeros((2, chunk_size), dtype=np.float32)
        chunk[:, left : left + source_end - source_start] = pcm[:, source_start:source_end]
        packed = _stft_block(chunk, spec, window)
        model_output = session.run(None, {input_name: packed})[0]
        size = min(payload, length - offset)
        wave = _istft_block(model_output, spec, window)[:, trim : trim + size]
        blend = np.ones(size, dtype=np.float32)
        if overlap and offset:
            blend[:overlap] = ramp
        if overlap and offset + size < length:
            blend[-overlap:] = 1 - ramp
        output[:, offset : offset + size] += wave * blend
        weights[offset : offset + size] += blend
    output *= spec.compensate / weights
    if not np.isfinite(output).all():
        raise ValueError("人声分离输出含无效样本。")
    return output


def _resample(pcm, from_hz: int, to_hz: int):
    from scipy.signal import resample_poly

    if from_hz == to_hz:
        return pcm
    factor = math.gcd(from_hz, to_hz)
    return resample_poly(pcm, to_hz // factor, from_hz // factor, axis=-1)


def _run_model(pcm, sr: int, model_path: Path, ort, providers):
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    provider = session.get_providers()[0]
    try:
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise ValueError("人声分离 ONNX 模型必须包含一个频谱输入。")
        spec = _format_for(model_path, inputs[0].shape)
        separated = _predict_stereo(_resample(pcm, sr, spec.sample_rate), session, inputs[0].name, spec)
        return _resample(separated, spec.sample_rate, sr), provider
    finally:
        del session


def separate_vocals_pcm(
    pcm_f32, sr: int, model_path: str | Path | None = None, *, prefer_gpu: bool = True,
    return_provider: bool = False,
):
    """Separate local vocal PCM, preserving the source channels, sample rate, and exact length."""
    import numpy as np

    original = np.asarray(pcm_f32, dtype=np.float32)
    if sr <= 0 or int(sr) != sr:
        raise ValueError("人声分离需要有效的整数采样率。")
    sr = int(sr)
    transpose = original.ndim == 2 and original.shape[0] not in {1, 2}
    if original.ndim == 1:
        pcm = original[np.newaxis, :]
    else:
        pcm = original.T if transpose else original
    if pcm.ndim != 2 or pcm.shape[0] not in {1, 2}:
        raise ValueError("人声分离需要单声道或双声道 PCM。")
    if not pcm.shape[-1]:
        return (original.copy(), None) if return_provider else original.copy()
    if not np.isfinite(pcm).all():
        raise ValueError("人声分离音频含无效样本。")

    model = Path(model_path or MODELS_DIR / "vocal_sep.onnx").expanduser()
    if not model.is_file():
        raise FileNotFoundError(f"未找到离线人声分离模型 {model.name}。")
    mono = pcm.shape[0] == 1
    stereo = np.repeat(pcm, 2, axis=0) if mono else np.ascontiguousarray(pcm)

    if prefer_gpu:
        try:
            import torch  # noqa: F401  Preload the portable CUDA and cuDNN DLLs for ONNX Runtime.
        except (ImportError, OSError):
            pass
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise RuntimeError("当前 Python 环境缺少可用的 ONNX Runtime。") from exc

    gpu = prefer_gpu and _CUDA in ort.get_available_providers()
    result = None
    if gpu:
        try:
            result = _run_model(stereo, sr, model, ort, [(_CUDA, {"cudnn_conv_algo_search": "HEURISTIC"}), _CPU])
        except (ValueError, FileNotFoundError):
            raise
        except Exception:
            # CUDA provider initialization or execution may fail even if compiled into ORT.
            pass
    output, provider = result if result is not None else _run_model(stereo, sr, model, ort, [_CPU])
    output = np.clip(output[:, :pcm.shape[-1]], -1.0, 1.0)
    if mono:
        output = output.mean(axis=0, keepdims=True)
    if original.ndim == 1:
        output = output[0]
    elif transpose:
        output = output.T
    output = np.ascontiguousarray(output, dtype=np.float32)
    return (output, provider) if return_provider else output
