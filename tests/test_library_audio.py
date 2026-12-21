"""Focused offline tests with generated audio, never a user's media library."""

from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest
from unittest.mock import patch
import wave


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import library_audio


FFMPEG = os.environ.get('LIBRARY_AUDIO_TEST_FFMPEG') or shutil.which('ffmpeg')
FFPROBE = os.environ.get('LIBRARY_AUDIO_TEST_FFPROBE') or shutil.which('ffprobe')
ROOT = os.environ.get('LIBRARY_AUDIO_TEST_ROOT')


def _command(*args):
    options = {'stdin': subprocess.DEVNULL, 'stdout': subprocess.DEVNULL,
               'stderr': subprocess.PIPE, 'check': True}
    if os.name == 'nt':
        options['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    subprocess.run([str(arg) for arg in args], **options)


def _wave(path, frequency=440, seconds=3, rate=16000, channels=1):
    samples = array('h')
    for index in range(int(seconds * rate)):
        left = int(10000 * math.sin(2 * math.pi * frequency * index / rate))
        samples.append(left)
        if channels == 2:
            samples.append(int(7000 * math.sin(2 * math.pi * frequency * index / rate)))
    if sys.byteorder != 'little':
        samples.byteswap()
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(FFMPEG and FFPROBE, 'set FFMPEG/FFPROBE test paths')
class AudioEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if ROOT:
            Path(ROOT).mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT)))

    def analyze(self, path, cancel=None):
        return library_audio.analyze_audio(path, ffmpeg=FFMPEG, ffprobe=FFPROBE, cancel=cancel)

    def test_lossless_reencoding_and_tags_keep_pcm_identity(self):
        source = self.folder / '原始.wav'
        one = self.folder / 'metadata-a.flac'
        two = self.folder / 'metadata-b.flac'
        _wave(source, channels=2)
        original_sha = _sha(source)
        for path, title in ((one, 'one'), (two, 'two')):
            _command(FFMPEG, '-v', 'error', '-nostdin', '-i', source, '-map_metadata', '-1',
                     '-metadata', f'title={title}', '-c:a', 'flac', '-y', path)
        self.assertNotEqual(_sha(one), _sha(two))
        base, a, b = (self.analyze(p) for p in (source, one, two))
        self.assertEqual(_sha(source), original_sha)
        self.assertEqual(base['pcm_sha256'], a['pcm_sha256'])
        self.assertEqual(a['pcm_sha256'], b['pcm_sha256'])
        self.assertEqual(base['fingerprint'], a['fingerprint'])
        self.assertEqual(base['sample_rate'], 16000)
        self.assertEqual(base['channels'], 2)
        self.assertEqual(base['duration_s'], 3.0)
        self.assertEqual(base['kind_hint'], 'unknown')
        self.assertEqual(base['pcm_sha256_algorithm'], library_audio.PCM_ALGORITHM)
        json.dumps(base, allow_nan=False)

    def test_same_name_different_audio_and_lossy_encode_are_not_pcm_identity(self):
        (self.folder / 'a').mkdir()
        (self.folder / 'b').mkdir()
        first = self.folder / 'a' / '同名.wav'
        second = self.folder / 'b' / '同名.wav'
        mp3 = self.folder / 'lossy.mp3'
        _wave(first, frequency=440)
        _wave(second, frequency=630)
        _command(FFMPEG, '-v', 'error', '-nostdin', '-i', first, '-c:a', 'libmp3lame',
                 '-b:a', '128k', '-y', mp3)
        a, b, c = (self.analyze(p) for p in (first, second, mp3))
        self.assertNotEqual(a['pcm_sha256'], b['pcm_sha256'])
        self.assertNotEqual(a['pcm_sha256'], c['pcm_sha256'])
        self.assertNotEqual(a['fingerprint'], b['fingerprint'])
        distance = (int(a['fingerprint'], 16) ^ int(c['fingerprint'], 16)).bit_count()
        print(f'lossy reference-only fingerprint Hamming distance: {distance}/64')

    def test_shortened_and_sped_up_versions_are_not_pcm_identity(self):
        source = self.folder / 'source.wav'
        short = self.folder / 'short.wav'
        faster = self.folder / 'faster.wav'
        _wave(source, frequency=523, seconds=4)
        _command(FFMPEG, '-v', 'error', '-nostdin', '-i', source, '-t', '1.5',
                 '-c:a', 'pcm_s16le', '-y', short)
        _command(FFMPEG, '-v', 'error', '-nostdin', '-i', source, '-af', 'atempo=1.1',
                 '-c:a', 'pcm_s16le', '-y', faster)
        results = [self.analyze(p) for p in (source, short, faster)]
        self.assertEqual(len({row['pcm_sha256'] for row in results}), 3)
        self.assertAlmostEqual(results[1]['duration_s'], 1.5, places=4)
        self.assertLess(results[2]['duration_s'], results[0]['duration_s'])

    def test_instrumental_and_synthetic_added_voice_layer_are_distinct(self):
        instrumental = self.folder / 'instrumental.wav'
        layered = self.folder / 'layered.wav'
        _wave(instrumental, frequency=440, seconds=3)
        with wave.open(str(instrumental), 'rb') as inp:
            samples = array('h')
            samples.frombytes(inp.readframes(inp.getnframes()))
        if sys.byteorder != 'little':
            samples.byteswap()
        for index, sample in enumerate(samples):
            # Synthetic second layer exercises identity, not voice recognition.
            samples[index] = sample + int(2500 * math.sin(2 * math.pi * 730 * index / 16000))
        if sys.byteorder != 'little':
            samples.byteswap()
        with wave.open(str(layered), 'wb') as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(samples.tobytes())
        base, variant = self.analyze(instrumental), self.analyze(layered)
        self.assertNotEqual(base['pcm_sha256'], variant['pcm_sha256'])
        self.assertEqual(base['kind_hint'], 'unknown')
        self.assertEqual(variant['kind_hint'], 'unknown')

    def test_sample_rate_and_channel_count_are_part_of_digest(self):
        raw = struct.pack('<' + 'h' * 8000, *([1234, -1234] * 4000))
        paths = []
        for index, (rate, channels) in enumerate(((8000, 1), (16000, 1), (8000, 2))):
            path = self.folder / f'{index}.wav'
            with wave.open(str(path), 'wb') as out:
                out.setnchannels(channels)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(raw)
            paths.append(path)
        results = [self.analyze(p) for p in paths]
        self.assertEqual(len({row['pcm_sha256'] for row in results}), 3)
        self.assertEqual([(r['sample_rate'], r['channels']) for r in results],
                         [(8000, 1), (16000, 1), (8000, 2)])

    def test_full_pcm_digest_and_channel_order(self):
        source = self.folder / 'ordered.wav'
        changed_tail = self.folder / 'tail.wav'
        swapped = self.folder / 'swapped.wav'
        _wave(source, frequency=391, seconds=2, channels=2)
        with wave.open(str(source), 'rb') as inp:
            samples = array('h')
            samples.frombytes(inp.readframes(inp.getnframes()))
        if sys.byteorder != 'little':
            samples.byteswap()

        def save(path, values):
            payload = array('h', values)
            if sys.byteorder != 'little':
                payload.byteswap()
            with wave.open(str(path), 'wb') as out:
                out.setnchannels(2)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(payload.tobytes())

        tail = array('h', samples)
        tail[-2] = 30000
        save(changed_tail, tail)
        channels_swapped = array('h')
        for index in range(0, len(samples), 2):
            channels_swapped.extend((samples[index + 1], samples[index]))
        save(swapped, channels_swapped)

        # Independently construct FFmpeg's exact s16 -> f64 scaling and the
        # documented version header, including every decoded channel sample.
        floats = array('d', (sample / 32768.0 for sample in samples))
        if sys.byteorder != 'little':
            floats.byteswap()
        expected = hashlib.sha256(b'virtual-library-pcm-f64le-v1\0'
                                  + struct.pack('<II', 16000, 2)
                                  + floats.tobytes()).hexdigest()
        base, last, reverse = (self.analyze(p) for p in (source, changed_tail, swapped))
        self.assertEqual(base['pcm_sha256'], expected)
        self.assertEqual(len({base['pcm_sha256'], last['pcm_sha256'], reverse['pcm_sha256']}), 3)

    def test_silent_bad_missing_and_tool_failure(self):
        silence = self.folder / 'silence.wav'
        with wave.open(str(silence), 'wb') as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(b'\0\0' * 16000)
        result = self.analyze(silence)
        self.assertEqual(result['features']['silence_ratio'], 1.0)
        self.assertIsNone(result['features']['rms_dbfs'])
        json.dumps(result, allow_nan=False)
        bad = self.folder / 'bad.wav'
        bad.write_bytes(b'not an audio file')
        for path in (bad, self.folder / 'missing.wav'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.analyze(path)
        with self.assertRaises(ValueError):
            library_audio.analyze_audio(silence, ffmpeg='does-not-exist', ffprobe=FFPROBE)

    def test_cancellation_kills_started_decoder(self):
        source = self.folder / 'cancel.wav'
        _wave(source, seconds=3)
        children = []
        actual = library_audio._start_process

        def start(command, **kwargs):
            child = actual(command, **kwargs)
            children.append((Path(command[0]).name.casefold(), child))
            return child

        def cancelled():
            return any(name == Path(FFMPEG).name.casefold() for name, _ in children)

        with patch.object(library_audio, '_start_process', side_effect=start):
            with self.assertRaises(InterruptedError):
                self.analyze(source, cancel=cancelled)
        self.assertTrue(cancelled())
        self.assertTrue(all(child.poll() is not None for _, child in children))

    def test_file_changed_during_decode_is_rejected(self):
        source = self.folder / 'changed.wav'
        _wave(source)
        actual = library_audio._decode

        def mutate(path, ffmpeg, evidence, cancel):
            actual(path, ffmpeg, evidence, cancel)
            info = path.stat()
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))

        with patch.object(library_audio, '_decode', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, '发生变化'):
                self.analyze(source)

    def test_three_minute_audio_streams_with_bounded_python_memory(self):
        source = self.folder / 'three-minutes.wav'
        _command(FFMPEG, '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
                 'sine=frequency=440:sample_rate=16000:duration=180',
                 '-c:a', 'pcm_s16le', '-y', source)
        tracemalloc.start()
        start = time.perf_counter()
        try:
            result = self.analyze(source)
            seconds = time.perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertAlmostEqual(result['duration_s'], 180.0, places=4)
        self.assertEqual(result['features']['window_count'], 180)
        self.assertLess(peak, 16 * 1024 * 1024)
        print(f'180 s source: {seconds:.2f} s; Python traced peak: {peak / 1024 / 1024:.2f} MiB')


if __name__ == '__main__':
    unittest.main()
