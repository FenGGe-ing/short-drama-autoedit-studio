"""Run the bundled Qwen GGUF pair through an isolated native inference process."""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import sys
from functools import cache
from pathlib import Path

from ..engines.asr_verify_tool import LANG_TO_ISO
from .linebreak_engine import clean_subtitle_text


ASR_GGUF = "qwen3-asr-0.6b-q8_0.gguf"
ALIGNER_GGUF = "qwen3-forced-aligner-0.6b-q8_0.gguf"
_RUNTIME_FILES = (
    "crispasr.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll",
    "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll",
    "python/crispasr/__init__.py", "python/crispasr/_binding.py",
    "python/crispasr/_session_extra.py", "python/crispasr/_utilities.py",
)
_SAMPLE_RATE = 16000
_WINDOW_SECONDS = 30
_DUAL_MODEL_VRAM = 3 * 1024 ** 3


def runtime_ready(root: Path) -> bool:
    return os.name == "nt" and all((root / name).is_file() for name in _RUNTIME_FILES)


@cache
def cuda_device() -> tuple[bool, str | None, int | None]:
    """Inspect the NVIDIA driver without loading a CUDA runtime into the tool itself."""
    if os.name != "nt":
        return False, None, None
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)  # System32 only
        count = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
            return False, None, None
        name = ctypes.create_string_buffer(256)
        total = ctypes.c_size_t()
        label = None if driver.cuDeviceGetName(name, len(name), 0) else name.value.decode(errors="replace")
        memory = None if driver.cuDeviceTotalMem_v2(ctypes.byref(total), 0) else round(total.value / (1024 * 1024))
        return True, label, memory
    except (AttributeError, OSError):
        return False, None, None


class _NativeQwen:
    def __init__(self, root: Path, asr: Path, aligner: Path, device: str):
        sys.path.insert(0, str(root / "python"))
        import crispasr

        self.api = crispasr
        self.lib = str(root / "crispasr.dll")
        self.asr_path = str(asr)
        self.align_path = str(aligner)
        self.use_gpu = device == "cuda"
        self.stage_models = not self.use_gpu
        self.session = None
        self.context = ""
        os.environ["CRISPASR_QWEN3_HOTWORDS_AS_CONTEXT"] = "1"
        if self.use_gpu:
            cuda = ctypes.CDLL(str(root / "ggml-cuda.dll"))
            get_count = cuda.ggml_backend_cuda_get_device_count
            get_count.argtypes, get_count.restype = [], ctypes.c_int
            if get_count() < 1:
                raise RuntimeError("CUDA 运行库未找到可用的 NVIDIA 设备。")
            # The pair uses about 2.7 GiB of VRAM including its model caches.
            get_memory = cuda.ggml_backend_cuda_get_device_memory
            get_memory.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
            get_memory.restype = None
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            get_memory(0, ctypes.byref(free), ctypes.byref(total))
            self.stage_models = free.value < _DUAL_MODEL_VRAM
        self.api.set_gpu_backend(device, lib_path=self.lib)

    def align(self, pcm, text: str, offset: float = 0.0) -> list[dict]:
        words = self.api.align_words(self.align_path, text, pcm, t_offset=offset, lib_path=self.lib)
        if not words:
            raise RuntimeError("Qwen Q8 对齐器未返回字词时码。")
        return [{"text": word.text, "start_sec": word.start, "end_sec": word.end} for word in words]

    def _transcribe(self, pcm, language: str, context: str):
        if self.session is None:
            self.session = self.api.Session(self.asr_path, lib_path=self.lib, backend="qwen3",
                                            use_gpu=self.use_gpu)
            # Normal pipeline slices are already at most 30 seconds. Let the native
            # runtime split only the longer whole-audio fallback at quiet points.
            self.session.set_autochunk(True, chunk_seconds=_WINDOW_SECONDS)
        if context != self.context:
            self.session.set_hotwords(context)
            self.context = context
        code = (language or "").strip().lower() or "zh"
        return self.session.transcribe(pcm, language=LANG_TO_ISO.get(code, code))

    def _aligned_result(self, pcm, language: str, parts) -> dict:
        text = "".join(part.text for part in parts).strip()
        tokens = []
        if clean_subtitle_text(text):
            if pcm.size <= _WINDOW_SECONDS * _SAMPLE_RATE:
                tokens = self.align(pcm, text)
            else:
                for part in parts:
                    if clean_subtitle_text(part.text):
                        first = round(part.start * _SAMPLE_RATE)
                        last = round(part.end * _SAMPLE_RATE)
                        tokens.extend(self.align(pcm[first:last], part.text.strip(), first / _SAMPLE_RATE))
        return {"asr_text": text, "language": language, "asr_tokens": tokens, "aligned_tokens": tokens}

    def infer_many(self, segments, language: str, context: str) -> list[dict]:
        if not self.stage_models:
            return [self._aligned_result(pcm, language, self._transcribe(pcm, language, context)) for pcm in segments]
        self.api.free_aligner_cache(lib_path=self.lib)
        try:
            transcriptions = [self._transcribe(pcm, language, context) for pcm in segments]
        finally:
            self._close_session()
        return [self._aligned_result(pcm, language, parts) for pcm, parts in zip(segments, transcriptions)]

    def _close_session(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None
        self.context = ""

    def close(self) -> None:
        self._close_session()
        self.api.free_aligner_cache(lib_path=self.lib)


def _native_worker(link, root: Path, asr: Path, aligner: Path, device: str) -> None:
    with link:
        try:
            if device == "cpu":
                # The Windows copy-on-write GGUF mapping can exhaust committed memory.
                os.environ["CRISPASR_GGUF_MMAP"] = "0"
            with os.add_dll_directory(str(root)):
                native = _NativeQwen(root, asr, aligner, device)
                try:
                    link.send(("ok", None))
                    while True:
                        operation, arguments = link.recv()
                        try:
                            result = native.align(*arguments) if operation == "align" else native.infer_many(*arguments)
                        except ValueError as exc:
                            link.send(("input", str(exc)))
                        except (OSError, RuntimeError) as exc:
                            link.send(("runtime", str(exc)))
                        else:
                            link.send(("ok", result))
                finally:
                    native.close()
        except (EOFError, BrokenPipeError):
            pass
        except (ImportError, OSError, RuntimeError) as exc:
            try:
                link.send(("runtime", str(exc)))
            except OSError:
                pass


class CrispAsrEngine:
    """Keep the CUDA 12.6 DLLs separate from the optional ONNX/PyTorch stack."""

    def __init__(self, root: Path, asr: Path, aligner: Path, device: str):
        self.resolved_device = "cuda:0" if device == "cuda" else "cpu"
        self.align_only = True  # recognition is loaded only on the first inference call
        context = multiprocessing.get_context("spawn")
        self._link, child_link = context.Pipe()
        self._process = context.Process(target=_native_worker, args=(child_link, root, asr, aligner, device), daemon=True)
        try:
            try:
                self._process.start()
            finally:
                child_link.close()
            if not self._link.poll(30):
                raise RuntimeError(f"Qwen Q8 {self.resolved_device} 推理进程启动超时。")
            self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        try:
            status, result = self._link.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"Qwen Q8 {self.resolved_device} 推理进程已退出。") from exc
        if status == "input":
            raise ValueError(result)
        if status != "ok":
            raise RuntimeError(f"Qwen Q8 {self.resolved_device} 推理失败：{result}")
        return result

    def _call(self, operation: str, *arguments):
        try:
            self._link.send((operation, arguments))
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"Qwen Q8 {self.resolved_device} 推理进程已退出。") from exc
        return self._receive()

    def infer(self, pcm, language: str = "Chinese", context: str = "") -> dict:
        return self.infer_many([pcm], language, context)[0]

    def infer_many(self, segments, language: str, context: str) -> list[dict]:
        result = self._call("infer", segments, language, context)
        self.align_only = False
        return result

    def align(self, pcm, text: str) -> list[dict]:
        return self._call("align", pcm, text)

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        self._process = None
        self._link.close()
        if process.pid is not None:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join()
        process.close()
