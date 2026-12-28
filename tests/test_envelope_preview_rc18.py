"""Synthetic samples only. Exercise the compact score through the SFX preview."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import audio_mix_preview as preview
from music_envelope import compact_music, gain_db_at


STEP = preview.SAMPLES_PER_FRAME


def song():
    common = dict(path='curve.flac', library_source='curve.flac', music_reference='original',
                  role='music', score_cue=0)
    edge = dict(id='body-0-120', kind='crossfade', start_frame=120, end_frame=132, anchor_frame=132)
    return [
        dict(common, track=3, source_in_s=12.5, source_out_s=13.78,
             library_source_in_s=12.5, library_source_out_s=13.78, record_start_s=4.,
             record_length_frames=32, gain_db=-8., native_fades=dict(fade_in=3, fade_out=12),
             transition_out=edge),
        dict(common, track=4, source_in_s=13.3, source_out_s=14.5,
             library_source_in_s=13.3, library_source_out_s=14.5, record_start_s=4.8,
             record_length_frames=30, gain_db=-2., native_fades=dict(fade_in=12, fade_out=4),
             transition_in=dict(edge)),
    ]


def constant(job, path, start, seconds, *, rate, mono, dual_mono):
    return np.ones((round(seconds * rate), 1 if mono else 2), dtype='float32')


def sequence(job, path, start, seconds, *, rate, mono, dual_mono):
    values = (round(start*rate) + np.arange(round(seconds*rate))) % 1009 / 1024.
    return values[:, None] if mono else np.column_stack((values, -values))


class EnvelopePreview(unittest.TestCase):
    def setUp(self):
        self.original = song()
        self.item, = compact_music(self.original)

    def test_midpoint_and_plateaux_use_absolute_amplitude_on_the_clip_clock(self):
        with patch.object(preview, 'source_pcm', side_effect=constant):
            signal = preview.effect_mix_window({}, [self.item], 119, 134)
        for frame in (19, 20, 22.75, 26, 29, 32, 33):
            sample = round((frame - 19) * STEP)
            expected = 10**(gain_db_at(self.item, frame)/20)
            np.testing.assert_allclose(signal[sample], expected, atol=1e-7)
        self.assertNotAlmostEqual(signal[7*STEP, 0], 10**(-5/20), places=3)

    def test_outer_fades_and_disjoint_windows_reconstruct_the_full_mix(self):
        before = deepcopy(self.item)
        with patch.object(preview, 'source_pcm', side_effect=constant):
            whole = preview.window({}, [self.item], 98, 152)
            cuts = (98, 101, 120, 124, 131, 136, 148, 152)
            parts = [preview.window({}, [self.item], a, b) for a, b in zip(cuts, cuts[1:])]
        np.testing.assert_array_equal(whole, np.concatenate(parts))
        self.assertFalse(whole[:2*STEP+1].any())
        self.assertFalse(whole[-2*STEP-1:].any())
        self.assertAlmostEqual(whole[3*STEP,0], 10**(-8/20)*STEP/(3*STEP-1), places=6)
        self.assertAlmostEqual(whole[-3*STEP-1,0], 10**(-2/20)*STEP/(4*STEP-1), places=6)
        self.assertEqual(before, self.item)

    def test_original_clock_lead_and_partial_reads_at_both_preview_rates(self):
        for rate, mono in ((48000, False), (8000, True)):
            with self.subTest(rate=rate), patch.object(preview, '_music_lead', return_value=2257), \
                    patch.object(preview, 'source_pcm', side_effect=sequence):
                whole = preview.window({}, [self.item], 100, 150, rate=rate, mono=mono)
                part = preview.effect_mix_window({}, [self.item], 123, 141, rate=rate, mono=mono)
                step = rate//25
                np.testing.assert_array_equal(whole[23*step:41*step], part)
                # 12.50 s begins on source frame 313 after native half-up rounding.
                expected = ((313+23)*step-round(2257*rate/48000)) % 1009 / 1024.
                self.assertAlmostEqual(part[0,0], expected*10**(gain_db_at(self.item,23)/20), places=6)
                if not mono:
                    np.testing.assert_array_equal(part[:, 0], -part[:, 1])

    def test_crossfade_matches_old_two_track_sum_within_one_sample_of_the_ramp(self):
        with patch.object(preview, 'source_pcm', side_effect=sequence):
            old = preview.effect_mix_window({}, self.original, 98, 152)
            joined = preview.effect_mix_window({}, [self.item], 98, 152)
        # Legacy fades land on the last sample of the overlap. A frame-clock
        # envelope reaches the next plateau on the following frame boundary.
        tolerance = abs(10**(-2/20)-10**(-8/20))/(12*STEP) + 2e-7
        np.testing.assert_allclose(joined, old, atol=tolerance, rtol=0)
        np.testing.assert_array_equal(joined[:22*STEP], old[:22*STEP])
        np.testing.assert_array_equal(joined[34*STEP:], old[34*STEP:])

    def test_guarded_effect_meter_uses_the_new_level_and_keeps_the_original_shape(self):
        effect = np.full((STEP, 2), .4)
        with patch.object(preview, 'source_pcm', side_effect=constant), \
                patch.object(preview, 'metered_effect_gain', return_value={}) as meter:
            preview.metered_effect_window({}, [self.item], 135, effect)
            base = meter.call_args.args[0]
            self.assertEqual(base.shape, (3*STEP, 2))
            np.testing.assert_allclose(base, 10**(-2/20), atol=1e-7)
            self.assertEqual(meter.call_args.kwargs['effect_offset'], STEP)

    def test_changing_an_envelope_cannot_reuse_a_previous_gain(self):
        changed = deepcopy(self.item)
        for p in changed['gain_envelope']['points'][-2:]:
            p['gain_db'] = -5.
        with patch.object(preview, 'source_pcm', side_effect=constant):
            a, b = [preview.window({}, [row], 136, 138)[0,0] for row in (self.item, changed)]
        self.assertAlmostEqual(a/b, 10**(3/20), places=6)

    def test_two_ramps_and_a_trimmed_decode_use_original_positions(self):
        item = deepcopy(self.item)
        levels = [(0,-8.), (8,-8.), (16,1.), (23,1.), (39,-7.), (50,-7.)]
        item['gain_envelope']['points'] = [dict(frame=f, gain_db=g) for f,g in levels]
        def trimmed(*args, **kwargs):
            return constant(*args, **kwargs)[:-137]
        with patch.object(preview, 'source_pcm', side_effect=trimmed):
            actual = preview.effect_mix_window({}, [item], 110, 133)
        self.assertFalse(actual[-137:].any())
        for i in (0, 2*STEP, 6*STEP, 12*STEP, 14*STEP, 22*STEP+47, len(actual)-138):
            frame = 10 + i / STEP
            expected = 10**(gain_db_at(item, frame)/20)
            np.testing.assert_allclose(actual[i], expected, atol=1e-7)

    def test_true_peak_budget_matches_legacy_after_ramp_and_differs_from_first_level(self):
        effect = np.full((STEP, 2), .4)
        effect[:128] *= np.linspace(0., 1., 128)[:, None]
        effect[-128:] = effect[:128][::-1].copy()
        fixed = dict(self.item)
        fixed.pop('gain_envelope')
        def background(*args, **kwargs):
            return .4 * constant(*args, **kwargs)
        with patch.object(preview, 'source_pcm', side_effect=background):
            split, joined, old = [preview.metered_effect_window({}, rows, 135, effect)
                                  for rows in (self.original, [self.item], [fixed])]
        self.assertEqual(split, joined)
        self.assertLess(joined['gain_db'], old['gain_db'])
        self.assertLessEqual(joined['sfx_mix_peak_dbtp'], preview.BUS_HEADROOM_DBTP)

    def test_broken_curve_is_rejected_even_when_bad_points_are_outside_the_window(self):
        with patch.object(preview, 'source_pcm', side_effect=constant):
            for change in ({'frame': 49}, {'gain_db': float('nan')}):
                bad = deepcopy(self.item)
                bad['gain_envelope']['points'][-1].update(change)
                with self.assertRaises(ValueError):
                    preview.window({}, [bad], 110, 111)

    def test_old_gain_stays_scalar_and_unaligned_preview_stays_on_raw_source(self):
        plain = dict(self.original[0], native_fades=dict(fade_in=0, fade_out=0))
        self.assertEqual(preview._clip_level(plain,100,132,120,STEP,STEP,-8.), 10**(-8/20))
        with patch.object(preview, 'source_pcm', side_effect=sequence) as decode:
            preview.window({}, [plain], 100, 102)
            self.assertEqual(decode.call_args.args[2], 12.5)
            preview.effect_mix_window({}, [plain], 100, 102)
            self.assertEqual(decode.call_args.args[2], 313/25)


if __name__ == '__main__':
    unittest.main()
