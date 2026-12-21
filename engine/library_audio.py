"""Offline, bounded-memory audio evidence for the virtual media library.

``pcm_sha256`` is an exact digest, not a perceptual fingerprint.  Version 1
hashes a domain marker, the decoded stream's sample rate and channel count,
and *all* interleaved f64le samples in the order returned by FFmpeg.  There is
no resampling or channel remix.  Comparisons must also retain/check the
reported format and layout.  Different FFmpeg decoders or lossy encodings
can produce different PCM even when two recordings sound similar.

``fingerprint`` is a small sampled energy/zero-crossing sketch.  It is only a
search hint and MUST NOT establish identity or cause automatic deduplication.
It is not Chromaprint, speech recognition, music emotion, or a music classifier.
This module imports only the Python standard library and never writes media.
"""

from __future__ import annotations

from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import time


PCM_ALGORITHM = 'sha256-pcm-f64le-rate-channels-v1'
FINGERPRINT_ALGORITHM = 'sampled-energy-zcr-projection-64-v1'
FEATURE_ALGORITHM = 'sampled-pcm-level-zcr-v1'
_DOMAIN = b'virtual-library-pcm-f64le-v1\0'
_CHUNK_BYTES = 64 * 1024
_POLL_S = 0.1
_PROBE_TIMEOUT_S = 30.0
_NO_OUTPUT_TIMEOUT_S = 60.0


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('音频分析已取消')


def _start_process(command, **kwargs):
    """Never invoke a shell or open a visible console on Windows."""
    if os.name == 'nt':
        kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, **kwargs)
    except OSError as error:
        raise ValueError('无法启动音频分析工具') from error


def _kill_process(process):
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


def _probe(path, ffprobe, cancel):
    command = [str(ffprobe), '-v', 'error', '-protocol_whitelist', 'file,pipe',
               '-select_streams', 'a:0', '-show_entries',
               'stream=sample_rate,channels,channel_layout', '-of', 'json', str(path)]
    _check_cancel(cancel)
    process = _start_process(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + _PROBE_TIMEOUT_S
    try:
        while True:
            _check_cancel(cancel)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError('读取音频信息超时')
            try:
                output, _ = process.communicate(timeout=min(_POLL_S, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        _check_cancel(cancel)
        if process.returncode:
            raise ValueError('无法读取音频信息')
        try:
            stream = json.loads(output.decode('utf-8'))['streams'][0]
            rate = int(stream['sample_rate'])
            channels = int(stream['channels'])
            layout = str(stream.get('channel_layout') or '')
        except (ValueError, TypeError, KeyError, IndexError, UnicodeError) as error:
            raise ValueError('文件没有可用的音频流') from error
        if not (1 <= rate <= 768000 and 1 <= channels <= 64):
            raise ValueError('音频采样率或声道数不可用')
        return rate, channels, layout
    finally:
        _kill_process(process)


def _dbfs(value):
    return None if value <= 0.0 else 20.0 * math.log10(value)


class _Evidence:
    """Accumulate the full digest and a bounded, sampled feature sketch."""

    def __init__(self, rate, channels):
        self.rate = rate
        self.channels = channels
        self.frame_bytes = channels * 8
        self.digest = hashlib.sha256()
        self.digest.update(_DOMAIN)
        self.digest.update(struct.pack('<II', rate, channels))
        self.tail = b''
        self.frames = 0
        self.stride = max(1, rate // 4000)
        self.sampled = 0
        self.square_sum = 0.0
        self.peak = 0.0
        self.window_index = 0
        self.window_count = 0
        self.window_square = 0.0
        self.window_crossings = 0
        self.window_previous = None
        self.windows = 0
        self.silent_samples = 0
        self.crossings = 0
        self.crossing_intervals = 0
        # Histogram of 1-second RMS levels, clipped to [-120, +20] dBFS.
        self.histogram = [0] * 141
        self.projections = [0.0] * 64

    def feed(self, raw):
        raw = self.tail + raw
        size = len(raw) - len(raw) % self.frame_bytes
        self.tail = raw[size:]
        if not size:
            return
        data = raw[:size]
        self.digest.update(data)
        values = array('d')
        if values.itemsize != 8:
            raise ValueError('此 Python 不支持 64 位音频样本')
        values.frombytes(data)
        if sys.byteorder != 'little':
            values.byteswap()
        frame_count = size // self.frame_bytes
        first = (-self.frames) % self.stride
        for frame in range(first, frame_count, self.stride):
            absolute_frame = self.frames + frame
            window = absolute_frame // self.rate
            if window != self.window_index:
                self._finish_window()
                self.window_index = window
            base = frame * self.channels
            power = 0.0
            for channel in range(self.channels):
                value = values[base + channel]
                if not math.isfinite(value) or abs(value) > 1_000_000:
                    raise ValueError('音频包含无效采样值')
                power += value * value
                self.peak = max(self.peak, abs(value))
            power /= self.channels
            self.square_sum += power
            self.window_square += power
            self.sampled += 1
            self.window_count += 1
            # Crossing rate is deliberately described as sampled channel 0,
            # not pitch or speech detection.
            current = values[base]
            previous = self.window_previous
            if previous is not None and ((previous < 0 <= current) or (previous >= 0 > current)):
                self.window_crossings += 1
            self.window_previous = current
        self.frames += frame_count

    def _finish_window(self):
        if not self.window_count:
            return
        rms = math.sqrt(self.window_square / self.window_count)
        db = _dbfs(rms)
        level = -120.0 if db is None else max(-120.0, min(20.0, db))
        self.histogram[int(math.floor(level)) + 120] += self.window_count
        if level < -50.0:
            self.silent_samples += self.window_count
        intervals = max(0, self.window_count - 1)
        crossing_rate = self.window_crossings / intervals if intervals else 0.0
        self.crossings += self.window_crossings
        self.crossing_intervals += intervals

        # Random projections keep a fixed 64-bit approximate sketch.  Nearby
        # sketches are not proof of equivalence, especially on short/silent clips.
        seed = hashlib.blake2b(struct.pack('<Q', self.window_index), digest_size=16,
                               person=b'vl-audio-fp-v1').digest()
        energy_signs, crossing_signs = struct.unpack('<QQ', seed)
        energy = max(0.0, min(1.0, (level + 72.0) / 72.0))
        for bit in range(64):
            energy_threshold = ((bit * 13) % 17) / 16.0
            crossing_threshold = ((bit * 7) % 17) / 16.0
            esign = 1.0 if (energy_signs >> bit) & 1 else -1.0
            zsign = 1.0 if (crossing_signs >> bit) & 1 else -1.0
            self.projections[bit] += (esign * (energy - energy_threshold)
                                      + zsign * (crossing_rate - crossing_threshold))
        self.windows += 1
        self.window_count = 0
        self.window_square = 0.0
        self.window_crossings = 0
        self.window_previous = None

    def _percentile(self, fraction):
        target = max(1, math.ceil(self.sampled * fraction))
        count = 0
        for index, weight in enumerate(self.histogram):
            count += weight
            if count >= target:
                return index - 120
        return 20

    def finish(self):
        if self.tail or not self.frames or not self.sampled:
            raise ValueError('音频没有完整的解码采样')
        self._finish_window()
        fingerprint = sum(1 << bit for bit, value in enumerate(self.projections) if value >= 0.0)
        rms = math.sqrt(self.square_sum / self.sampled)
        dynamic = (self._percentile(0.95) - self._percentile(0.10)) if self.windows >= 2 else None
        return {
            'duration_s': self.frames / self.rate,
            'sample_rate': self.rate,
            'channels': self.channels,
            'pcm_sha256': self.digest.hexdigest(),
            'pcm_sha256_algorithm': PCM_ALGORITHM,
            'fingerprint': f'{fingerprint:016x}',
            'fingerprint_algorithm': FINGERPRINT_ALGORITHM,
            'features': {
                'algorithm': FEATURE_ALGORITHM,
                'sampled_frames': self.sampled,
                'sampled_rate_hz': self.rate / self.stride,
                'window_s': 1.0,
                'window_count': self.windows,
                'rms_dbfs': _dbfs(rms),
                'sampled_peak_dbfs': _dbfs(self.peak),
                'silence_ratio': self.silent_samples / self.sampled,
                'dynamic_range_db': dynamic,
                'sampled_channel0_zero_crossing_rate': (
                    self.crossings / self.crossing_intervals if self.crossing_intervals else None),
            },
            # Signal length/level alone cannot reliably tell music from speech
            # or a short effect.  Explicit roots and human review remain decisive.
            'kind_hint': 'unknown',
        }


def _decode(path, ffmpeg, evidence, cancel):
    command = [str(ffmpeg), '-hide_banner', '-v', 'error', '-xerror', '-nostdin',
               '-protocol_whitelist', 'file,pipe', '-threads', '1', '-i', str(path),
               '-map', '0:a:0', '-vn', '-sn', '-dn', '-c:a', 'pcm_f64le',
               '-f', 'f64le', 'pipe:1']
    _check_cancel(cancel)
    process = _start_process(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    chunks = queue.Queue(maxsize=4)
    stopped = threading.Event()
    finished = threading.Event()
    read_errors = []

    def pump():
        try:
            while not stopped.is_set():
                chunk = process.stdout.read(_CHUNK_BYTES)
                if not chunk:
                    break
                while not stopped.is_set():
                    try:
                        chunks.put(chunk, timeout=_POLL_S)
                        break
                    except queue.Full:
                        continue
        except (OSError, ValueError) as error:
            if not stopped.is_set():
                read_errors.append(error)
        finally:
            finished.set()

    reader = threading.Thread(target=pump, name='library-audio-reader', daemon=True)
    reader.start()
    last_output = time.monotonic()
    try:
        while not finished.is_set() or not chunks.empty():
            _check_cancel(cancel)
            try:
                chunk = chunks.get(timeout=_POLL_S)
            except queue.Empty:
                if time.monotonic() - last_output > _NO_OUTPUT_TIMEOUT_S:
                    raise ValueError('音频解码长时间没有输出')
                continue
            last_output = time.monotonic()
            evidence.feed(chunk)
        _check_cancel(cancel)
        if read_errors:
            raise ValueError('读取解码音频失败') from read_errors[0]
        try:
            code = process.wait(timeout=3)
        except subprocess.TimeoutExpired as error:
            raise ValueError('音频解码进程未正常退出') from error
        if code:
            raise ValueError('音频解码失败或文件损坏')
    finally:
        stopped.set()
        _kill_process(process)
        reader.join(timeout=3)
        if not reader.is_alive():
            process.stdout.close()


def _file_signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def analyze_audio(path, *, ffmpeg, ffprobe, cancel=None):
    """Decode the first audio stream once and return JSON-safe local evidence.

    ``cancel`` is an optional no-argument callable.  Cancellation raises
    ``InterruptedError`` and kills this call's own child process.  Invalid,
    unreadable, changed or unsupported input raises ``ValueError``.
    """
    _check_cancel(cancel)
    source = Path(path)
    try:
        if not source.is_file():
            raise ValueError('音频文件不存在或不可读取')
        before = _file_signature(source)
    except OSError as error:
        raise ValueError('音频文件不存在或不可读取') from error
    rate, channels, layout = _probe(source, ffprobe, cancel)
    evidence = _Evidence(rate, channels)
    _decode(source, ffmpeg, evidence, cancel)
    _check_cancel(cancel)
    try:
        after = _file_signature(source)
    except OSError as error:
        raise ValueError('分析期间音频文件已失联') from error
    if before != after:
        raise ValueError('分析期间音频文件发生变化')
    result = evidence.finish()
    result['channel_layout'] = layout
    return result
