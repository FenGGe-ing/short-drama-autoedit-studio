"""Exercise the solo SFX level and the headroom of the summed stereo bus."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))

import audio_mix_preview as preview
from audio_mix_preview import (BUS_HEADROOM_DBTP, EFFECT_PEAK_DBFS, RATE, SAMPLES_PER_FRAME,
                               SFX_PEAK_PROFILE, effect_pcm, effect_peak,
                               metered_effect_gain, metered_effect_window)
from isolation_sound import resolve_isolated_effects


class SfxMusicClockTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = dict(ffmpeg='ffmpeg', ffprobe='ffprobe')
        self.song = dict(role='music', music_reference='original', record_start_s=0.,
                         record_length_frames=125, source_in_s=31.54, source_out_s=36.54,
                         path=str(self.root / 'song.mp3'), gain_db=0.)
        Path(self.song['path']).write_bytes(b'\xff\xfb\xd0\x00' + bytes(32) + b'Info' + bytes(2048))

    @staticmethod
    def probe(codec='mp3', hz=44100, skip=1105, pts=0, start_pts=None, duration=1152):
        return json.dumps(dict(streams=[dict(codec_name=codec, sample_rate=str(hz), time_base=f'1/{hz}',
                                             start_pts=skip if start_pts is None else start_pts)],
                               packets=[dict(pts=pts, pos='835', duration=duration,
                                             side_data_list=[dict(skip_samples=skip)])])).encode()

    @staticmethod
    def ramp(job, path, start, seconds, *, rate, mono, dual_mono):
        values = np.arange(round(seconds * rate), dtype='float32') + round(start * rate) + 1
        return np.repeat(values[:, None], 1 if mono else 2, axis=1)

    def test_only_sfx_background_rounds_half_up_and_applies_lead_once(self):
        untouched = self.song.copy()
        with patch.object(preview, 'source_pcm', side_effect=self.ramp), \
                patch.object(subprocess, 'check_output', return_value=self.probe()) as ffprobe:
            raw = preview.window(self.job, [self.song], 0, 8)
            whole = preview.effect_mix_window(self.job, [self.song], 0, 8)
            part = preview.effect_mix_window(self.job, [self.song], 3, 7)
        self.assertEqual(raw[0, 0], round(31.54 * RATE) + 1)
        self.assertEqual(whole[0, 0], 789 * SAMPLES_PER_FRAME - 2457 + 1)
        np.testing.assert_array_equal(part, whole[3 * SAMPLES_PER_FRAME:7 * SAMPLES_PER_FRAME])
        self.assertEqual(self.song, untouched)
        ffprobe.assert_called_once()

    def test_preroll_at_file_start_is_zero_filled_without_delaying_fades(self):
        song = dict(self.song, source_in_s=0., source_out_s=5., native_fades=dict(fade_in=3, fade_out=0))
        with patch.object(preview, 'source_pcm', side_effect=self.ramp), \
                patch.object(subprocess, 'check_output', return_value=self.probe(hz=48000)):
            whole = preview.effect_mix_window(self.job, [song], 0, 8)
            for first in (1, 2, 3):
                part = preview.effect_mix_window(self.job, [song], first, 8)
                np.testing.assert_array_equal(part, whole[first * SAMPLES_PER_FRAME:])
        self.assertEqual(whole.shape, (8 * SAMPLES_PER_FRAME, 2))
        self.assertFalse(whole[:2257].any())
        self.assertAlmostEqual(whole[2257, 0], 2257 / (3 * SAMPLES_PER_FRAME - 1), places=6)

    def test_short_fractional_source_in_does_not_repeat_the_decoder_lead(self):
        song = dict(self.song, source_in_s=1 / 24, source_fps=24.)
        job = dict(self.job, _score_workspace=True)
        with patch.object(preview, 'source_pcm', side_effect=self.ramp), \
                patch.object(subprocess, 'check_output', return_value=self.probe(hz=48000)):
            whole = preview.effect_mix_window(job, [song], 0, 4)
            part = preview.effect_mix_window(job, [song], 1, 4)
        self.assertFalse(whole[:257].any())
        self.assertEqual(whole[257, 0], 1.)
        np.testing.assert_array_equal(part, whole[SAMPLES_PER_FRAME:])

    def test_retained_pcm_dialogue_and_unknown_workspace_clock_keep_offsets(self):
        retained = dict(self.song, music_reference=None)
        dialogue = dict(retained, role='dialogue', source_fps=23.976)
        wav = dict(self.song, path=str(self.root / 'original.wav'))
        with patch.object(preview, 'source_pcm', side_effect=self.ramp), \
                patch.object(subprocess, 'check_output', side_effect=AssertionError('unexpected probe')):
            for source in (retained, dialogue):
                data = preview.effect_mix_window(self.job, [source], 0, 2)
                self.assertEqual(data[0, 0], round(31.54 * RATE) + 1)
            workspace = dict(self.job, _score_workspace=True)
            data = preview.effect_mix_window(workspace, [wav], 0, 2)
            self.assertEqual(data[0, 0], round(31.54 * RATE) + 1)
            data = preview.effect_mix_window(workspace, [dict(wav, source_fps=24.)], 0, 2)
            self.assertEqual(data[0, 0], 757 * 2000 + 1)
            data = preview.effect_mix_window(self.job, [wav], 0, 2)
            self.assertEqual(data[0, 0], 789 * SAMPLES_PER_FRAME + 1)
            mono = preview.effect_mix_window(self.job, [self.song], 0, 2, mono=True, rate=8000)
            self.assertEqual(mono[0, 0], round(31.54 * 8000) + 1)

    def test_m4a_only_positive_stream_start_matching_skip_is_compensated(self):
        for index, (pts, start, skip, expected) in enumerate((
                (-2048, 0, 2048, 0), (0, 2624, 2624, 2856), (0, 1024, 2048, 0))):
            path = self.root / f'song-{index}.m4a'
            path.write_bytes(bytes(2048))
            packet = self.probe('aac', skip=skip, pts=pts, start_pts=start, duration=1024)
            with self.subTest(index=index), patch.object(subprocess, 'check_output', return_value=packet):
                self.assertEqual(preview._music_lead(self.job, path), expected)

    def test_probe_failure_invalid_packet_or_missing_seek_header_adds_no_delay(self):
        path = Path(self.song['path'])
        for index, response in enumerate((b'{', b'{}', self.probe(skip=0), self.probe(start_pts=2),
                                          self.probe(duration=99), subprocess.TimeoutExpired('ffprobe', 8))):
            variant = self.root / f'broken{index}.mp3'
            variant.write_bytes(path.read_bytes())
            with self.subTest(index=index), patch.object(subprocess, 'check_output', side_effect=[response]):
                self.assertEqual(preview._music_lead(self.job, variant), 0)
        with patch.object(subprocess, 'check_output', return_value=self.probe()) as ffprobe:
            self.assertEqual(preview._music_lead(self.job, path), 2457)
            path.write_bytes(b'ID3 artist Info' + bytes(2049))
            self.assertEqual(preview._music_lead(self.job, path), 0)
            self.assertEqual(ffprobe.call_count, 2)


class SfxPeakBudgetTests(unittest.TestCase):
    def test_default_target_measures_the_louder_channel_of_the_effect(self):
        phase = 2 * np.pi * 500 * np.arange(4800) / RATE
        effect = np.column_stack((.16 * np.sin(phase), .32 * np.sin(phase)))
        base = np.zeros_like(effect)

        receipt = metered_effect_gain(base, effect, return_receipt=True)

        scaled = effect * 10 ** (receipt['gain_db'] / 20)
        self.assertAlmostEqual(effect_peak(scaled), EFFECT_PEAK_DBFS, delta=.05)
        self.assertAlmostEqual(receipt['sfx_peak_dbfs'], effect_peak(scaled), places=3)
        self.assertAlmostEqual(receipt['sfx_source_peak_dbfs'], effect_peak(effect), places=3)
        self.assertEqual(receipt['sfx_target_dbfs'], EFFECT_PEAK_DBFS)
        self.assertEqual(receipt['sfx_peak_profile'], SFX_PEAK_PROFILE)
        self.assertEqual(metered_effect_gain(base, effect), (receipt['gain_db'], receipt['sfx_peak_dbfs']))
        _, floor = metered_effect_gain(base, effect, target_dbfs=-5.)
        self.assertGreaterEqual(floor, -5.)
        self.assertLess(floor, -4.9)

    def test_combined_bus_lowers_only_sfx_and_keeps_it_above_the_floor(self):
        phase = 2 * np.pi * 500 * np.arange(4800) / RATE
        tone = np.sin(phase)
        base = np.column_stack((.34 * tone, .18 * tone))
        effect = np.column_stack((.32 * tone, .09 * tone))
        original_base = base.copy()
        original_effect = effect.copy()

        receipt = metered_effect_gain(base, effect, return_receipt=True)

        self.assertGreaterEqual(receipt['sfx_peak_dbfs'], -5)
        self.assertLess(receipt['sfx_peak_dbfs'], -3.9)
        self.assertLessEqual(receipt['sfx_mix_peak_dbtp'], BUS_HEADROOM_DBTP)
        np.testing.assert_array_equal(base, original_base)
        np.testing.assert_array_equal(effect, original_effect)

    def test_intersample_peaks_can_make_even_the_minimum_sfx_level_unsafe(self):
        phase = np.pi / 4 + (np.pi / 2) * np.arange(4800)
        tone = np.cos(phase)
        effect = .50 * tone
        base = .35 * tone
        floor_ratio = 10 ** ((-5 - effect_peak(effect)) / 20)
        self.assertLess(effect_peak(base + floor_ratio * effect), BUS_HEADROOM_DBTP)

        with self.assertRaisesRegex(ValueError, r'-5 至 0 dBFS.*混音真峰为 [0-9.]+ dBTP'):
            metered_effect_gain(base, effect)

    def test_window_renders_real_neighboring_samples_for_intersample_checks(self):
        effect = np.zeros((SAMPLES_PER_FRAME, 2))
        effect[SAMPLES_PER_FRAME // 2, 0] = .5
        tracks = [dict(path='source.wav')]
        preview = np.zeros((3 * SAMPLES_PER_FRAME, 2))
        preview[100, 1] = .98

        with patch('audio_mix_preview.window', return_value=preview) as render:
            receipt = metered_effect_window({}, tracks, 5, effect, total_frames=10)

        render.assert_called_once_with({}, tracks, 4, 7)
        self.assertAlmostEqual(receipt['sfx_peak_dbfs'], -3., delta=.05)

    def test_first_gain_budget_and_native_readback_choose_the_same_guarded_tick(self):
        effect = np.zeros((SAMPLES_PER_FRAME, 2))
        effect[SAMPLES_PER_FRAME // 2, 0] = 10 ** (-3 / 20)
        background = np.zeros_like(effect)
        background[SAMPLES_PER_FRAME // 2, 0] = .31
        plan = metered_effect_window({}, [], 0, effect, total_frames=1,
                                     background=lambda first, stop: background)
        native = metered_effect_gain(background, effect, current_gain_db=plan['gain_db'], return_receipt=True)
        self.assertEqual(plan['gain_db'], native['gain_db'])
        self.assertLessEqual(plan['sfx_mix_peak_dbtp'], -.43)
        self.assertGreaterEqual(plan['sfx_peak_dbfs'], -5.)

    def test_isolation_reloads_a_trimmed_mono_clip_and_preserves_legacy_targets(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            effect = work / 'dry.wav'
            isolated = work / 'isolated.wav'
            wave = np.zeros(10 * SAMPLES_PER_FRAME)
            wave[0] = .99
            wave[SAMPLES_PER_FRAME] = .95
            wave[3 * SAMPLES_PER_FRAME] = -.25
            sf.write(effect, wave, RATE, subtype='PCM_24')
            sf.write(isolated, np.zeros(RATE), RATE, subtype='PCM_24')
            row = dict(path=str(effect), role='sfx', record_start_s=.32, source_in_s=.04,
                       source_out_s=.28, native_fades=dict(fade_in=1, fade_out=1),
                       requires_isolated_a1_check=True)
            current = dict(row, sfx_peak_profile=SFX_PEAK_PROFILE)
            legacy = dict(row, sfx_target_dbfs=-12.)

            routed = effect_pcm(current)
            self.assertAlmostEqual(effect_peak(routed), -12.0412, places=3)
            self.assertEqual(routed[0].tolist(), [0., 0.])
            np.testing.assert_array_equal(routed[:, 0], routed[:, 1])
            self.assertEqual(resolve_isolated_effects({}, work, dict(audio=[legacy]), isolated), {0})
            self.assertAlmostEqual(legacy['sfx_peak_dbfs'], -12., delta=.1)
            self.assertNotIn('sfx_peak_profile', legacy)
            self.assertEqual(resolve_isolated_effects({}, work, dict(audio=[current]), isolated), {0})
            self.assertAlmostEqual(current['sfx_peak_dbfs'], -3., delta=.05)
            audit = json.loads((work / '隔离后音效核对.json').read_text(encoding='utf8'))['events'][0]
            self.assertEqual(audit['sfx_mix_peak_dbtp'], current['sfx_mix_peak_dbtp'])

    def test_isolation_holds_effect_if_the_real_source_stem_leaves_no_room(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            effect = work / 'dry.wav'
            isolated = work / 'isolated.wav'
            wave = np.zeros(6 * SAMPLES_PER_FRAME)
            wave[3 * SAMPLES_PER_FRAME] = .54
            phase = 2 * np.pi * 220 * (np.arange(RATE) - 11 * SAMPLES_PER_FRAME) / RATE
            stem = .70 * np.cos(phase)
            sf.write(effect, wave, RATE, subtype='PCM_24')
            sf.write(isolated, stem, RATE, subtype='PCM_24')
            row = dict(path=str(effect), role='sfx', record_start_s=.32, source_in_s=0.,
                       source_out_s=.24, requires_isolated_a1_check=True, sfx_peak_profile=SFX_PEAK_PROFILE)

            self.assertEqual(resolve_isolated_effects({}, work, dict(audio=[row]), isolated), set())

            audit = json.loads((work / '隔离后音效核对.json').read_text(encoding='utf8'))['events'][0]
            self.assertEqual(audit['status'], 'held')
            self.assertIn('混音真峰', audit['reason'])
            self.assertNotIn('gain_db', row)

    def test_isolation_meters_pending_effects_with_the_already_accepted_effects(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            effect = work / 'dry.wav'
            isolated = work / 'isolated.wav'
            wave = np.zeros(6 * SAMPLES_PER_FRAME)
            wave[3 * SAMPLES_PER_FRAME] = .30
            sf.write(effect, wave, RATE, subtype='PCM_24')
            sf.write(isolated, np.zeros(RATE), RATE, subtype='PCM_24')
            row = dict(path=str(effect), role='sfx', record_start_s=.32, source_in_s=0.,
                       source_out_s=.24, requires_isolated_a1_check=True, sfx_peak_profile=SFX_PEAK_PROFILE)

            kept = resolve_isolated_effects({}, work, dict(audio=[dict(row), dict(row)]), isolated)

            self.assertEqual(kept, {0})
            audit = json.loads((work / '隔离后音效核对.json').read_text(encoding='utf8'))['events']
            self.assertEqual([item['status'] for item in audit], ['added', 'held'])
            self.assertIn('混音真峰', audit[1]['reason'])


if __name__ == '__main__':
    unittest.main()
