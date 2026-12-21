"""Lazy offline ASR and forced aligner pool with exclusive accelerator ownership."""

from __future__ import annotations

import gc
import importlib.util
import logging
import threading
from functools import cache
from pathlib import Path
from typing import Any

from ..config import BUNDLE_ROOT, MODELS_DIR, RUNTIME_DIR, AppConfig
from ..engines.asr_verify_tool import LANG_TO_QWEN, UnifiedASREngine
from .crisp_asr import ALIGNER_GGUF, ASR_GGUF, CrispAsrEngine, cuda_device, runtime_ready
from .vocal_separator import separate_vocals_pcm

_ASR_HZ = 16000
_MIN_ASR_SAMPLES = _ASR_HZ // 10
_MAX_NATIVE_SEGMENT = 35 * _ASR_HZ


def _model_path(configured: str, default: str) -> Path:
    if not configured:
        return MODELS_DIR / default
    path = Path(configured).expanduser()
    return path if path.is_absolute() else BUNDLE_ROOT / path


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@cache
def _runtime_status(use_gguf: bool = False) -> dict[str, Any]:
    cuda_available = False
    cuda_name = None
    memory_total_mib = None
    torch_error = None
    torch_available = False
    if use_gguf:
        torch_available = _has_module("torch")
        cuda_available, cuda_name, memory_total_mib = cuda_device()
    else:
        try:
            import torch

            torch_available = True
            cuda_available = torch.cuda.is_available()
            if cuda_available:
                cuda_name = torch.cuda.get_device_name(0)
                memory_total_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024))
        except (ImportError, OSError, RuntimeError) as exc:
            torch_error = str(exc)
            cuda_available = False

    onnx_available = False
    onnx_providers = ()
    onnx_error = None
    try:
        import onnxruntime

        onnx_providers = tuple(onnxruntime.get_available_providers())
        onnx_available = "CPUExecutionProvider" in onnx_providers
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        onnx_error = str(exc)
    return {
        "torch_available": torch_available,
        "torch_error": torch_error,
        "cuda_available": cuda_available,
        "cuda_name": cuda_name,
        "memory_total_mib": memory_total_mib,
        "qwen_available": _has_module("qwen_asr"),
        "onnx_available": onnx_available,
        "onnx_providers": onnx_providers,
        "onnx_error": onnx_error,
    }


def _cuda_problem(exc: Exception) -> bool:
    message = str(exc).casefold()
    return any(marker in message for marker in ("cuda", "cudnn", "cublas", "gpu", "nvrtc", "out of memory"))


def _empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except (ImportError, OSError, RuntimeError):
        pass


def _mono_pcm(pcm_f32):
    import numpy as np

    pcm = np.asarray(pcm_f32, dtype=np.float32)
    if pcm.ndim != 1 or not np.isfinite(pcm).all():
        raise ValueError("Qwen 语音模型需要有效的 16 kHz 单声道 PCM。")
    return np.ascontiguousarray(pcm)


def _empty_transcription(language: str) -> dict[str, Any]:
    return {"asr_text": "", "language": language, "asr_tokens": [], "aligned_tokens": []}


def _native_batch_limits(device: str) -> tuple[int, int]:
    """Choose a conservative batch size and padded-audio budget for the loaded models."""
    if not device.startswith("cuda"):
        return 1, 0
    try:
        import torch

        free, _ = torch.cuda.mem_get_info(device)
        cached = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    except (ImportError, OSError, RuntimeError):
        return 1, 0
    available_mib = (free + cached) // (1024 * 1024)
    for count, headroom_mib, padded_seconds in ((4, 3584, 96), (3, 2560, 72), (2, 1536, 56)):
        if available_mib >= headroom_mib:
            return count, padded_seconds * _ASR_HZ
    return 1, 0


class ModelPool:
    """Maintain one reusable Qwen engine and release it before loading UVR."""

    def __init__(self, config: AppConfig):
        self.asr_model = _model_path(config.qwen_asr_model, "Qwen3-ASR-0.6B")
        self.aligner_model = _model_path(config.qwen_aligner_model, "Qwen3-ForcedAligner-0.6B")
        bundled_asr = _model_path(config.qwen_asr_model, ASR_GGUF)
        bundled_aligner = _model_path(config.qwen_aligner_model, ALIGNER_GGUF)
        self._uses_gguf = bundled_asr.suffix.lower() == bundled_aligner.suffix.lower() == ".gguf" and (
            bool(config.qwen_asr_model or config.qwen_aligner_model)
            or (bundled_asr.is_file() and bundled_aligner.is_file())
        )
        if self._uses_gguf:
            self.asr_model, self.aligner_model = bundled_asr, bundled_aligner
        self._crisp_runtime = RUNTIME_DIR / "crispasr"
        self.vocal_model = _model_path(config.vocal_sep_model, "vocal_sep.onnx")
        self.device_preference = str(config.asr_device).lower().strip()
        if self.device_preference == "cuda:0":
            self.device_preference = "cuda"
        if self.device_preference not in {"auto", "cuda", "cpu"}:
            raise ValueError("识别设备必须为 auto、cuda 或 cpu。")
        self.idle_seconds = max(0, float(config.model_idle_unload_sec))
        self._lock = threading.RLock()
        self._timer: threading.Timer | None = None
        self._engine: UnifiedASREngine | CrispAsrEngine | None = None
        self._busy: str | None = None
        self._cpu_fallback: str | None = None
        self._vocal_provider: str | None = None
        self._last_error: str | None = None

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _release_locked(self) -> None:
        self._cancel_timer_locked()
        engine = self._engine
        self._engine = None
        if isinstance(engine, CrispAsrEngine):
            engine.close()
        elif engine is not None:
            was_cuda = engine.resolved_device.startswith("cuda")
            del engine
            gc.collect()
            if was_cuda:
                _empty_cuda_cache()

    def _release_idle(self) -> None:
        with self._lock:
            if self._timer is threading.current_thread():
                self._release_locked()

    def _schedule_unload_locked(self) -> None:
        if self.idle_seconds > 0 and self._engine is not None:
            self._timer = threading.Timer(self.idle_seconds, self._release_idle)
            self._timer.daemon = True
            self._timer.start()

    def release(self) -> None:
        """Release all resident weights and permit GPU selection on the next run."""
        with self._lock:
            self._release_locked()
            self._cpu_fallback = None

    def _ensure_locked(self, align_only: bool, device: str) -> UnifiedASREngine | CrispAsrEngine:
        if self._engine is not None and (self._uses_gguf or align_only or not self._engine.align_only):
            return self._engine
        if self._uses_gguf:
            if not self.aligner_model.is_file():
                raise FileNotFoundError("未找到本地 Qwen3-ForcedAligner Q8 权重。")
            if not align_only and not self.asr_model.is_file():
                raise FileNotFoundError("未找到本地 Qwen3-ASR Q8 权重。")
            if not runtime_ready(self._crisp_runtime):
                raise FileNotFoundError("CrispASR 运行文件不完整，请重新应用字幕工具更新。")
            if device == "auto":
                device = "cuda" if cuda_device()[0] else "cpu"
            self._engine = CrispAsrEngine(self._crisp_runtime, self.asr_model, self.aligner_model, device)
            return self._engine
        if not (self.aligner_model / "config.json").is_file():
            raise FileNotFoundError("未找到本地 Qwen3-ForcedAligner-0.6B 模型。")
        if not align_only and not (self.asr_model / "config.json").is_file():
            raise FileNotFoundError("未找到本地 Qwen3-ASR-0.6B 模型。")
        self._release_locked()
        engine = UnifiedASREngine(
            backend="qwen-asr",
            device=device,
            qwen_asr_model=str(self.asr_model),
            qwen_aligner_model=str(self.aligner_model),
            align_only=align_only,
        )
        if engine.model is not None and hasattr(engine.model, "max_inference_batch_size"):
            # Keep long transcripts in bounded batches when the aligner shares the card.
            engine.model.max_inference_batch_size = 1
        self._engine = engine
        return engine

    def _with_asr(self, operation, *, align_only: bool):
        with self._lock:
            self._cancel_timer_locked()
            self._busy = "align" if align_only else "transcribe"
            self._last_error = None
            retry = None
            try:
                device = "cpu" if self._cpu_fallback else self.device_preference
                try:
                    return operation(self._ensure_locked(align_only, device))
                except Exception as exc:
                    if device == "cpu" or not _cuda_problem(exc):
                        if self._uses_gguf and isinstance(exc, RuntimeError):
                            self._release_locked()
                            self._cpu_fallback = None
                        self._last_error = str(exc)
                        raise
                    retry = str(exc)
                self._release_locked()
                if not self._uses_gguf:
                    gc.collect()
                    _empty_cuda_cache()
                logging.getLogger(__name__).warning("%s 尝试回退至 CPU。", retry)
                try:
                    result = operation(self._ensure_locked(align_only, "cpu"))
                except Exception as exc:
                    if self._uses_gguf and isinstance(exc, RuntimeError):
                        self._release_locked()
                    self._last_error = str(exc)
                    raise
                self._cpu_fallback = retry
                return result
            finally:
                self._busy = None
                self._schedule_unload_locked()

    def transcribe(self, pcm_f32, language: str = "Chinese", context: str = "") -> dict[str, Any]:
        """Run speech recognition with Qwen's forced-aligned timestamps."""
        pcm = _mono_pcm(pcm_f32)
        if pcm.size < _MIN_ASR_SAMPLES:
            return _empty_transcription(language)
        return self._with_asr(lambda engine: engine.infer(pcm, language=language, context=context), align_only=False)

    def transcribe_segments(self, chunks, language: str = "Chinese", context: str = "") -> list[dict[str, Any]]:
        """Transcribe supplied mono slices in order, with local timestamps for each slice."""
        segments = [_mono_pcm(chunk) for chunk in chunks]
        active = [index for index, pcm in enumerate(segments) if pcm.size >= _MIN_ASR_SAMPLES]
        if not active:
            return [_empty_transcription(language) for _ in segments]

        def run(engine: UnifiedASREngine | CrispAsrEngine):
            results = [_empty_transcription(language) for _ in segments]
            if isinstance(engine, CrispAsrEngine):
                recognized = engine.infer_many([segments[index] for index in active], language, context)
                for index, result in zip(active, recognized):
                    results[index] = result
                return results
            capacity, max_padded_samples = _native_batch_limits(engine.resolved_device)
            order = sorted(active, key=lambda index: segments[index].size) if capacity > 1 else active
            cursor = 0
            while cursor < len(order):
                count = min(capacity, len(order) - cursor)
                first = order[cursor]
                shortest = segments[first].size
                while count > 1:
                    longest = segments[order[cursor + count - 1]].size
                    if (
                        longest <= _MAX_NATIVE_SEGMENT
                        and longest * count <= max_padded_samples
                        and longest <= 1.75 * shortest
                    ):
                        break
                    count -= 1
                if count == 1:
                    results[first] = engine.infer(segments[first], language=language, context=context)
                    cursor += 1
                    continue
                group = order[cursor : cursor + count]
                try:
                    batch = engine.infer_batch([segments[index] for index in group], language=language, context=context)
                    if len(batch) != count:
                        raise RuntimeError("Qwen batch did not return a result for every submitted slice")
                except Exception as exc:
                    cuda_failure = _cuda_problem(exc)
                    capacity = count - 1 if cuda_failure else 1
                else:
                    for index, result in zip(group, batch):
                        results[index] = result
                    cursor += count
                    continue
                if cuda_failure:
                    gc.collect()
                    _empty_cuda_cache()
            return results

        return self._with_asr(run, align_only=False)

    def align(self, pcm_f32, text: str, language: str = "Chinese") -> list[dict[str, Any]]:
        """Force-align supplied text directly against the 16 kHz PCM buffer."""
        pcm = _mono_pcm(pcm_f32)
        if not text.strip() or pcm.size < _MIN_ASR_SAMPLES:
            return []
        lang = LANG_TO_QWEN.get((language or "Chinese").strip().lower(), language or "Chinese")

        def run(engine: UnifiedASREngine | CrispAsrEngine):
            if isinstance(engine, CrispAsrEngine):
                return engine.align(pcm, text)
            aligner = engine.aligner_only_model if engine.align_only else engine.model.forced_aligner
            result = aligner.align(audio=(pcm, _ASR_HZ), text=text, language=lang)
            return [
                {"text": item.text, "start_sec": round(float(item.start_time), 3), "end_sec": round(float(item.end_time), 3)}
                for item in result[0].items
            ]

        return self._with_asr(run, align_only=True)

    def separate(self, pcm_f32, sr: int = 16000):
        """Run UVR to completion before any Qwen model can acquire the accelerator."""
        with self._lock:
            self._busy = "separate"
            self._last_error = None
            try:
                if not self.vocal_model.is_file():
                    raise FileNotFoundError("未找到离线人声分离模型 vocal_sep.onnx。")
                self._release_locked()
                vocals, provider = separate_vocals_pcm(pcm_f32, sr, self.vocal_model, return_provider=True)
                self._vocal_provider = provider
                return vocals
            except Exception as exc:
                self._last_error = str(exc)
                raise
            finally:
                self._busy = None
                if self._engine is None:
                    _empty_cuda_cache()

    def health(self) -> dict[str, Any]:
        """Report configured local assets and runtime without loading model weights."""
        runtime = _runtime_status(self._uses_gguf)
        engine = self._engine
        if self._uses_gguf:
            has_asr = self.asr_model.is_file()
            has_aligner = self.aligner_model.is_file()
            qwen_ready = runtime_ready(self._crisp_runtime)
        else:
            has_asr = (self.asr_model / "config.json").is_file()
            has_aligner = (self.aligner_model / "config.json").is_file()
            qwen_ready = runtime["torch_available"] and runtime["qwen_available"]
        has_vocal = self.vocal_model.is_file()
        cuda_selected = runtime["cuda_available"] and self.device_preference != "cpu" and not self._cpu_fallback
        device = engine.resolved_device if engine else ("cuda:0" if cuda_selected else "cpu")
        memory_allocated_mib = None
        if runtime["cuda_available"] and not self._uses_gguf:
            import torch

            memory_allocated_mib = round(torch.cuda.memory_allocated(0) / (1024 * 1024))
        cuda_load_fallback = getattr(engine, "cuda_fallback_reason", None)
        return {
            **runtime,
            "device": device,
            "device_requested": self.device_preference,
            "asr_backend": "crispasr" if self._uses_gguf else "qwen-asr",
            "asr_quantization": "Q8" if self._uses_gguf else None,
            "asr_model": str(self.asr_model),
            "aligner_model": str(self.aligner_model),
            "vocal_model": str(self.vocal_model),
            "asr_available": qwen_ready and has_asr and has_aligner,
            "aligner_available": qwen_ready and has_aligner,
            "vocal_separator_available": runtime["onnx_available"] and has_vocal,
            "loaded": engine is not None,
            "memory_allocated_mib": memory_allocated_mib,
            "align_only": bool(engine and engine.align_only),
            "busy": self._busy,
            "vocal_provider": self._vocal_provider,
            "cpu_fallback_reason": self._cpu_fallback or cuda_load_fallback,
            "last_error": self._last_error,
        }
