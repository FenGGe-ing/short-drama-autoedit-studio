"""Session-only reuse of Qwen's raw responses. Never retain PCM, cues or drafts."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import threading

from .linebreak_engine import clean_subtitle_text


_MAX_RECORDS = 768
_MAX_BYTES = 16 * 1024 * 1024
_MAX_PASS_BYTES = 2 * 1024 * 1024
_UNAVAILABLE = (AttributeError, KeyError, OSError, TypeError, ValueError, OverflowError)


def _digest(data):
    return hashlib.sha256(json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")).digest()


def _script_input(lines):
    def section(rows):
        if rows is None:
            return None
        return list(rows), getattr(rows, "speakers", ()), getattr(rows, "hotwords", ())

    return (section(lines), getattr(lines, "selection", None),
            section(getattr(lines, "previous", None)), section(getattr(lines, "following", None)))


def _weights(path):
    # Include tokenizers and model settings. Unfamiliar layouts opt out.
    files = {}
    for item in path.iterdir():
        if item.is_symlink() or not item.is_file():
            raise ValueError("unrecognized model layout")
        stat = item.stat()
        files[item.name] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if not {"config.json", "model.safetensors"} <= files.keys():
        raise ValueError("model files unavailable")
    return str(path.resolve(strict=True)), files


def _model_key(pool, cfg):
    if pool._uses_gguf or pool.device_preference not in {"auto", "cuda", "cpu"}:
        raise ValueError("unsupported backend")
    return _digest((id(pool), pool.device_preference, cfg.asr_device, cfg.qwen_asr_model,
                    cfg.qwen_aligner_model, _weights(pool.asr_model), _weights(pool.aligner_model)))


def _device(pool):
    with pool._lock:
        if pool._cpu_fallback or pool._last_error or pool._busy:
            raise ValueError("recognition unavailable")
        engine = pool._engine
        if engine is None:
            return None  # Normal idle unload does not discard a completed recognition.
        if (engine.backend != "qwen-asr" or engine.cuda_fallback_reason
                or engine.resolved_device not in {"cpu", "cuda:0"}):
            raise ValueError("unsupported backend or device fallback")
        return engine.resolved_device


def _audio_key(pcm):
    import numpy as np

    if (not isinstance(pcm, np.ndarray) or pcm.dtype != np.float32 or pcm.ndim != 1
            or not pcm.size or not pcm.flags.c_contiguous or not np.isfinite(pcm).all()):
        raise ValueError("unsupported PCM")
    return hashlib.sha256(pcm).hexdigest()


def _valid_tokens(tokens, text, samples):
    if not isinstance(tokens, list) or not tokens or not isinstance(text, str) or not clean_subtitle_text(text):
        return False
    previous = 0
    duration = samples / 16000
    spans_audio = False
    for token in tokens:
        start, end = token["start_sec"], token["end_sec"]
        # Qwen3's aligner places boundaries on an 80 ms grid.
        if (not isinstance(token["text"], str) or not previous <= start <= end <= duration + .080001
                or not math.isfinite(end)):
            return False
        spans_audio |= start < min(end, duration)
        previous = start
    return spans_audio and clean_subtitle_text("".join(t["text"] for t in tokens)) == clean_subtitle_text(text)


def _complete(method, result, chunks, text):
    if method == "align":
        return _valid_tokens(result, text, len(chunks[0]))
    rows = result if method == "transcribe_segments" else [result]
    return isinstance(rows, list) and len(rows) == len(chunks) and all(
        _valid_tokens(r["asr_tokens"], r["asr_text"], len(chunk)) for r, chunk in zip(rows, chunks)
    )


class RecognitionCache:
    """Bounded LRU owned by one workspace pipeline, independent of the GPU unload timer."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items = OrderedDict()
        self._bytes = 0
        self._model = self._device = None

    def begin(self, pool, cfg, identity, script_lines):
        try:
            model = _model_key(pool, cfg)
            device = _device(pool)
            namespace = _digest((model.hex(), identity, _script_input(script_lines)))
        except _UNAVAILABLE:
            return None
        with self._lock:
            if self._model != model:
                # A loaded engine may still hold weights that were replaced on disk.
                if self._model is not None and device is not None:
                    return None
                self._items.clear()
                self._bytes = 0
                self._model, self._device = model, None
            if device and self._device and self._device != device:
                return None
        return _RecognitionPass(self, pool, cfg, model, namespace)

    def read(self, key, device):
        with self._lock:
            if device and self._device != device:
                return None
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        return None

    def store(self, model, device, records):
        with self._lock:
            if self._model != model or not device or (self._device and self._device != device):
                return
            self._device = device
            for key, value in records.items():
                self._bytes -= len(self._items.pop(key, b""))
                self._items[key] = value
                self._bytes += len(value)
                while self._bytes > _MAX_BYTES or len(self._items) > _MAX_RECORDS:
                    self._bytes -= len(self._items.popitem(last=False)[1])


class _RecognitionPass:
    """Stage successful calls until the complete draft exists. Keep independent probes independent."""

    def __init__(self, cache, pool, cfg, model, namespace):
        self.cache, self.pool, self.cfg = cache, pool, cfg
        self.model, self.namespace = model, namespace
        self.pending = {}
        self.calls = self.hits = self.size = 0

    def transcribe(self, pcm_f32, language="Chinese", context=""):
        return self._request("transcribe", pcm_f32, language, context=context)

    def transcribe_segments(self, chunks, language="Chinese", context=""):
        return self._request("transcribe_segments", chunks, language, context=context)

    def align(self, pcm_f32, text, language="Chinese"):
        return self._request("align", pcm_f32, language, text=text)

    def _request(self, method, pcm, language, **params):
        self.calls += 1
        chunks = pcm if method == "transcribe_segments" else [pcm]
        text = params.get("text")
        try:
            # Each batch is a unit. Never merge, reorder or re-batch individual probes.
            if not isinstance(chunks, (list, tuple)) or not chunks:
                raise ValueError("unrecognized input")
            key = self.namespace + _digest((self.calls, method, language, params, [_audio_key(c) for c in chunks]))
            data = self.cache.read(key, _device(self.pool))
            if data is not None:
                result = json.loads(data)
                if _complete(method, result, chunks, text):
                    self.hits += 1
                    return result
        except _UNAVAILABLE:
            key = None

        result = getattr(self.pool, method)(pcm, language=language, **params)
        if key is not None:
            try:
                if _complete(method, result, chunks, text) and _device(self.pool):
                    data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
                    if self.size + len(data) <= _MAX_PASS_BYTES and len(self.pending) < _MAX_RECORDS:
                        self.pending[key] = data
                        self.size += len(data)
            except _UNAVAILABLE:
                pass
        return result

    def commit(self):
        try:
            if self.pending and _model_key(self.pool, self.cfg) == self.model:
                self.cache.store(self.model, _device(self.pool), self.pending)
        except _UNAVAILABLE:
            pass
