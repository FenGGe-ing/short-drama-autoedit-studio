"""Small, offline evidence-cache checks. No models, user media or Resolve."""
import base64
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import local_evidence as evidence
import material_delivery
import shot_continuity as shots


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / 'source.mp4'
        self.path.write_bytes(b'first')
        self.job = dict(media=self.root, ffprobe=sys.executable, ffmpeg=sys.executable)

    def test_duplicate_paths_hash_once_but_always_hash_a_new_gather(self):
        self.job['media_files'] = [self.path, self.path]
        with patch.object(evidence, 'fingerprint', wraps=evidence.fingerprint) as digest, \
                patch.object(evidence, 'probe_source', side_effect=lambda job, entry, root: entry[1]):
            before = evidence.gather(self.job, self.root)
            self.path.write_bytes(b'other')
            after = evidence.gather(self.job, self.root)
        self.assertEqual(2, digest.call_count)
        self.assertNotEqual(before, after)

    def test_invalid_probe_and_truncated_wav_only_rebuild_the_broken_layer(self):
        entry = evidence.fingerprint(self.path)
        folder = self.root / entry[1]
        folder.mkdir()
        tools = [evidence.asset_identity(sys.executable)] * 2
        evidence.save(folder / 'probe_v1.json', dict(tools=tools, fps='0/0', sound=True, frames=25))
        streams = [dict(codec_type='video', r_frame_rate='25', avg_frame_rate='25', nb_frames='25',
                        width=64, height=48), dict(codec_type='audio')]

        def decode(command, **_):
            with wave.open(str(command[-1]), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', ''))
                wav.writeframes(bytes(32000))

        with patch.object(evidence.subprocess, 'check_output', return_value=json.dumps(dict(streams=streams))) as probe, \
                patch.object(evidence.subprocess, 'run', side_effect=decode) as audio:
            row = evidence.probe_source(self.job, entry, self.root)
            original = row['wav'].read_bytes()
            row['wav'].write_bytes(original[:-2])
            for _ in range(2):
                self.assertEqual(row, evidence.probe_source(self.job, entry, self.root))
            self.assertEqual(original, row['wav'].read_bytes())
            self.assertEqual((1, 2), (probe.call_count, audio.call_count))

    def test_valid_silent_result_is_distinct_from_bad_timestamps_or_truncated_json(self):
        rows = []
        for i, value in enumerate(('[', 'null', '[["词", 1, 0]]', '[["词", 0, 2]]', '[]', '[["词", 0, 1]]')):
            cache = self.root / str(i)
            cache.mkdir()
            (cache / 'speech_v1.json').write_text(value, encoding='utf-8')
            rows.append(dict(cache=cache, wav=self.path, duration=1))

        def recognize(missing, root, *, force_cpu):
            self.assertEqual(rows[:4], missing)
            for row in missing:
                row['units'] = [['新', 0, .5]]

        with patch.object(evidence, 'recognize', side_effect=recognize) as repair:
            evidence.speech(rows, self.root)
        repair.assert_called_once()
        self.assertEqual([row['units'] for row in rows], [[['新', 0, .5]]] * 4 + [[], [['词', 0, 1]]])

    def test_model_swap_invalidates_only_the_affected_evidence(self):
        manifest, weights = [], []
        for name, revision in evidence._SPEECH_MODELS:
            path = self.root / 'asr' / 'models' / name / 'model.safetensors'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'old')
            weights.append(path)
            manifest.append(dict(repo='Qwen/' + name, revision=revision,
                                 files=[dict(file=path.name, bytes=3)]))
        evidence.save(self.root / 'model-sources.json', manifest)
        row = dict(cache=self.root, wav=self.path, duration=1.)
        speech = self.root / 'speech_v1.json'
        transcript = self.root / 'asr_v1.json'
        units = [['好', 0., 1.]]
        windows = [dict(first=0, last=16000, text='好')]
        evidence.save(speech, units)
        evidence.save(transcript, windows)
        with patch.object(evidence, 'recognize', side_effect=AssertionError('valid legacy cache')):
            evidence.speech([row], self.root)
        self.assertEqual(row['units'], units)
        models = evidence._speech_models(self.root)
        evidence._save_speech(speech, units, models)
        evidence._save_speech(transcript, windows, models[:1])
        self.assertEqual(evidence._speech_units(row, models), units)
        other = self.root / 'different-source'
        other.mkdir()
        for path in (speech, speech.with_suffix('.identity.json')):
            (other / path.name).write_bytes(path.read_bytes())
        self.assertIsNone(evidence._speech_units(dict(row, cache=other), models))
        for path in reversed(weights):
            path.write_bytes(b'new')
            when = path.stat().st_mtime_ns + 10**9
            os.utime(path, ns=(when, when))
            changed = evidence._speech_models(self.root)
            self.assertIsNone(evidence._speech_units(row, changed))
            expected = windows if path == weights[1] else None
            self.assertEqual(evidence._transcript_windows(transcript, 16000, changed), expected)
        # A result paired with a different writer's stamp cannot be reused.
        evidence.save(speech, [['错', 0., 1.]])
        self.assertIsNone(evidence._speech_units(row, models))

    def test_transcript_windows_must_cover_audio_exactly_in_order(self):
        path = self.root / 'asr_v1.json'
        models = evidence._speech_models(self.root)
        first = dict(first=0, last=15, text='话')
        second = dict(first=15, last=40, text='')
        for invalid in ([], [first], [first, dict(second, first=14)], [first, dict(second, text=None)],
                        [first, dict(second, last=41)], [first, dict(second, first=16)]):
            evidence._save_speech(path, invalid, models[:1])
            self.assertIsNone(evidence._transcript_windows(path, 40, models))
        evidence._save_speech(path, [first, second], models[:1])
        self.assertEqual(evidence._transcript_windows(path, 40, models), [first, second])

    def test_retry_uses_valid_transcript_without_loading_the_recognizer(self):
        path = self.root / 'source.wav'
        with wave.open(str(path), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', ''))
            wav.writeframes(np.full(16000, 1000, dtype='<i2').tobytes())
        row = dict(path=str(self.path), wav=path, cache=self.root, duration=1.)
        torch = SimpleNamespace(set_num_threads=Mock(), bfloat16='bf16', inference_mode=nullcontext)
        asr, align = Mock(), Mock()
        asr.from_pretrained.return_value.transcribe.return_value = [SimpleNamespace(text='你好')]
        word = SimpleNamespace(text='你好', start_time=.1, end_time=.9)
        align.from_pretrained.return_value.align.return_value = [SimpleNamespace(items=[word])]
        qwen = SimpleNamespace(Qwen3ASRModel=asr, Qwen3ForcedAligner=align)
        with patch.dict(sys.modules, torch=torch, qwen_asr=qwen), patch.object(evidence.gc, 'collect'):
            evidence.speech([row], self.root, force_cpu=True)
            (self.root / 'speech_v1.json').write_text('null', encoding='utf-8')
            evidence.speech([row], self.root, force_cpu=True)
            evidence.speech([row], self.root, force_cpu=True)
        self.assertEqual(row['units'], [['你', .1, .9], ['好', .1, .9]])
        self.assertEqual((asr.from_pretrained.call_count, align.from_pretrained.call_count), (1, 2))

    def test_visual_decisions_validate_on_read_and_do_not_repeat_decoding_on_hit(self):
        row = dict(path=str(self.path), cache=self.root, fps=25, n=50, duration=2)
        valid = dict(start='tight', end='normal', silent_use='drop', note='空镜')
        send = Mock(return_value=dict(choices=[dict(message=dict(content=json.dumps(dict(valid, review=[]))), finish_reason='stop')]))

        @contextmanager
        def fake_model(*args):
            yield send

        job = dict(self.job, model_root=self.root, model_profile={'model':'fake'}, _planning_cpu=True)
        with patch.object(evidence, 'task_model', fake_model), patch.object(evidence, 'model_identity', return_value='fake'), \
                patch.object(evidence, 'montage', return_value=b'frames') as montage:
            evidence.visual(job, [row], 'script', self.root, [])
            cache = next(self.root.glob('vision_*.json'))
            evidence.save(cache, dict(valid, start='bad'))
            for _ in range(2):
                evidence.visual(job, [row], 'script', self.root, [])
                self.assertEqual(row['visual'], valid)
        self.assertEqual((2, 2), (send.call_count, montage.call_count))

    def test_model_cache_rejects_choices_that_do_not_match_the_requested_schema(self):
        def answer(value):
            return dict(choices=[dict(finish_reason='stop', message=dict(content=json.dumps(value)))])

        schema = dict(type='object', required=['cut'], properties=dict(cut=dict(type='integer')))
        payload = dict(response_format=dict(type='json_schema', json_schema=dict(name='test', schema=schema)))
        job = dict(model_root=self.root, evidence_cache=str(self.root / 'media'))
        route = '/v1/chat/completions'
        path = evidence.cache_path(job, 'model-requests-v2', ['fake', route, payload])
        evidence.save(path, answer(dict(cut='invalid')))
        send = Mock(side_effect=[answer({}), answer(dict(cut=5))])

        @contextmanager
        def fake_host(*args, **kwargs):
            yield send

        with patch.object(evidence, 'vision_session', fake_host), patch.object(evidence, 'model_identity', return_value='fake'), \
                evidence.task_model(job, self.root, False) as request:
            self.assertEqual(request(route, payload), answer({}))
            self.assertEqual(request(route, payload), answer(dict(cut=5)))
            self.assertEqual(request(route, payload), answer(dict(cut=5)))
        self.assertEqual(send.call_count, 2)

    def test_scan_rejects_wrong_source_and_malformed_cut_without_redecoding_valid_cache(self):
        row = dict(path=self.path, cache=self.root, fps=25, n=20, hash='a' * 64)
        grid = np.zeros((row['n'], shots._SIGNATURE_SIZE), dtype=np.uint8)
        with patch.object(shots, '_decode_signatures', return_value=(grid, None)) as decode:
            first = shots.scan_source(sys.executable, row)
            self.assertEqual(shots.scan_source(sys.executable, row), first)
            path = self.root / f'shot_continuity_v{shots.SCHEMA_VERSION}.json'
            for bad in (dict(_source_key='b' * 64), dict(cuts=[{}]), dict(spans=[{}]), dict(anomalies=[None]),
                        dict(spans=[dict(first['spans'][0], in_frame=0.)]), dict(frame_count=20.)):
                evidence.save(path, dict(first, **bad))
                self.assertEqual(shots.scan_source(sys.executable, row), first)
        self.assertEqual(decode.call_count, 7)

    def test_join_reuses_only_matching_frame_windows_and_returns_independent_receipts(self):
        def source(name, value):
            data = bytes([value]) * (20 * shots._SIGNATURE_SIZE)
            return dict(_source_key=name, _signature=base64.b64encode(zlib.compress(data)).decode(),
                        source_fps='25', frame_count=20)

        a, b = source('a', 12), source('b', 190)
        with patch.object(shots, '_distances', wraps=shots._distances) as measure:
            first = shots.join_evidence(a, 10, b, 10)
            count = measure.call_count
            first['kind'] = 'modified'
            self.assertEqual(shots.join_evidence(a, 10, b, 10)['kind'], 'natural_cut')
            self.assertEqual(count, measure.call_count)
        self.assertEqual(shots.join_evidence(a, 10, source('b', 12), 10)['kind'], 'compatible')
        self.assertEqual(shots.join_evidence(a, 10, a, 10)['kind'], 'source_contiguous')

    def test_montage_matches_first_video_stream_and_checks_for_source_changes(self):
        runtime = Path(os.environ.get('AUTOEDIT_TEST_RUNTIME', Path(__file__).resolve().parents[1] / 'runtime'))
        ffmpeg, ffprobe = runtime / 'ffmpeg.exe', runtime / 'ffprobe.exe'
        if not ffmpeg.exists() or not ffprobe.exists():
            self.skipTest('requires portable FFmpeg')
        from PIL import Image
        from io import BytesIO
        media = self.root / 'two.mkv'
        subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'color=red:s=48x64:r=25:d=1',
                        '-f', 'lavfi', '-i', 'color=blue:s=96x128:r=25:d=1', '-map', '0:v', '-map', '1:v',
                        '-disposition:v:0', '0', '-disposition:v:1', 'default', '-c:v', 'ffv1', media],
                       check=True, capture_output=True)
        row = evidence.probe_source(dict(ffmpeg=ffmpeg, ffprobe=ffprobe), evidence.fingerprint(media), self.root)
        self.assertEqual((row['size'], row['n']), ([48, 64], 25))
        sheet = evidence.montage(row, ffmpeg, [(0, 'W')])
        with Image.open(BytesIO(sheet)) as image:
            red, _, blue = image.getpixel((100, 120))
            self.assertGreater(red, blue)
        media.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '素材发生变化'):
            evidence.montage(row, ffmpeg, [(0, 'W')])

    def test_delivery_counts_only_the_selected_video_packets_in_a_single_probe(self):
        baseline = dict(width=64, height=48, start=250, end=252)
        video = dict(index=1, codec_type='video', codec_name='h264', width=64, height=48,
                     duration_ts=2, time_base='1/25', avg_frame_rate='25/1', bit_rate='90000')
        audio = dict(index=0, codec_type='audio', codec_name='aac', sample_rate='48000')
        packets = [dict(stream_index=0, size='1000'), dict(stream_index=1, size='300'),
                   dict(stream_index=1, size='500'), dict(stream_index=2, size='999')]
        info = dict(streams=[audio, video], packets=packets)
        with patch.object(material_delivery, '_run', return_value=json.dumps(info)) as probe:
            receipt = material_delivery._video_receipt('probe', self.path, baseline)
            probe.assert_called_once()
        self.assertEqual(receipt, dict(frames=2, bitrate=80000, packet_bitrate=80000, stream_bitrate=90000))
        packets.pop(1)
        with patch.object(material_delivery, '_run', return_value=json.dumps(info)):
            with self.assertRaisesRegex(RuntimeError, '视频帧数不符'):
                material_delivery._video_receipt('probe', self.path, baseline)


if __name__ == '__main__':
    unittest.main()
