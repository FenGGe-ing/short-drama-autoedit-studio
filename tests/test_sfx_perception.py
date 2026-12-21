"""New effects use a per-recording ceiling even when labels and peaks agree."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from audio_mix_preview import (BUS_HEADROOM_DBTP, PERCEPTUAL_PROFILE, RATE, SAMPLES_PER_FRAME,
                               effect_peak, metered_effect_gain, metered_effect_window)
from sfx_perception import prepare_effect, momentary_lufs


def tone(hz, decay=0.):
    t = np.arange(RATE) / RATE
    x = np.sin(2 * np.pi * hz * t) * np.exp(-decay * t)
    return np.column_stack((x, -x)) / np.max(np.abs(x))


class EffectLevelTests(unittest.TestCase):
    def test_stereo_reference_and_a_short_signal_padded_to_400ms(self):
        x = tone(1000) * 10 ** (-23 / 20)
        self.assertAlmostEqual(float(momentary_lufs(x).max()), -23., delta=.1)
        self.assertAlmostEqual(float(momentary_lufs(x[:RATE // 5]).max()), -26., delta=.1)

    def test_dark_and_bright_hits_with_identical_peaks_differ_even_in_antiphase(self):
        bass, dark = prepare_effect(tone(80, 24.), 'hit')
        self.assertGreater(dark['low_fraction'], .95)
        self.assertGreater(effect_peak(bass), -6.)
        for hz in (3100, 7150):
            x = tone(hz, 24.)
            copy = x.copy()
            y, d = prepare_effect(x, 'hit')
            self.assertTrue(np.array_equal(x, copy))
            self.assertEqual(y.shape, x.shape)
            self.assertLess(effect_peak(y), effect_peak(bass) - 4.)
            self.assertGreater(d['burst_fraction'], .9)
            self.assertAlmostEqual(effect_peak(y), d['wav_peak_dbfs'], places=4)
            self.assertEqual(prepare_effect(.03*x, 'hit')[1]['wav_peak_dbfs'], d['wav_peak_dbfs'])
            self.assertEqual(prepare_effect(x[:, :1], 'hit')[1]['wav_peak_dbfs'], d['wav_peak_dbfs'])

    def test_long_ring_and_short_tick_are_not_equally_loud_at_one_peak(self):
        _, ring = prepare_effect(tone(3400), 'hit')
        _, tick = prepare_effect(tone(3400, 45.), 'hit')
        self.assertLess(ring['wav_peak_dbfs'], tick['wav_peak_dbfs'] - 3.)
        self.assertLessEqual(ring['wav_max_momentary_lufs'], ring['loudness_limit_lufs']+.051)

    def test_frequency_band_edges_are_not_a_volume_switch(self):
        for hz in (2000, 10000):
            levels = [prepare_effect(tone(f, 30.), 'hit')[1]['wav_peak_dbfs'] for f in (hz-80,hz+80)]
            self.assertLess(abs(levels[1]-levels[0]), .6)
            self.assertLess(max(levels), -9.)

    def test_mixed_hit_keeps_the_low_component_and_ignores_a_quiet_bright_tail(self):
        bass, bright = tone(100), tone(3500)
        x = bass + .65*bright
        y, d = prepare_effect(x, 'hit')
        self.assertGreater(d['band_cut_db'], .5)
        fft = np.abs(np.fft.rfft(y[:, 0]))
        self.assertLess(fft[3500]/fft[100], .60)
        self.assertEqual(y[-1,0], 0.)
        x = tone(100, 25.)
        x[RATE//2:] += .001*bright[RATE//2:]
        _, d = prepare_effect(x, 'hit')
        self.assertEqual(d['band_cut_db'], 0.)
        self.assertLess(d['brightness'], .1)

    def test_speech_and_quiet_context_use_the_same_ceiling_without_new_decode(self):
        pcm, detail = prepare_effect(tone(6500, 25.), 'hit')
        calls = []
        def place(level, speech):
            def bed(start, stop):
                calls.append((start, stop))
                return level*np.tile(tone(450), (2, 1))
            return metered_effect_window({}, [], 25, pcm, background=bed, perception=detail,
                                         on_speech=speech, attack_frame=30, total_frames=75)
        plain = place(.2, False)
        spoken = place(.2, True)
        quiet = place(0., False)
        self.assertEqual(calls, [(5,55)]*3)
        self.assertLess(spoken['sfx_peak_dbfs'], plain['sfx_peak_dbfs'])
        self.assertLess(quiet['sfx_peak_dbfs'], spoken['sfx_peak_dbfs'])
        self.assertEqual(plain['sfx_peak_profile'], PERCEPTUAL_PROFILE)
        self.assertLessEqual(plain['sfx_peak_dbfs'], detail['wav_peak_dbfs'])

    def test_profile_never_boosts_quiet_pcm_and_reduces_further_for_bus_headroom(self):
        pcm = .1*tone(850)[:SAMPLES_PER_FRAME*3]
        for native in (False, True):
            receipt = metered_effect_gain(pcm*0, pcm, target_dbfs=-12., profile=PERCEPTUAL_PROFILE,
                                          return_receipt=True, native_proposal=native, current_gain_db=-1.2)
            self.assertEqual(receipt['gain_db'], -1.2)
        receipt = metered_effect_gain(9*pcm, pcm, target_dbfs=-12.,
                                      profile=PERCEPTUAL_PROFILE, return_receipt=True)
        self.assertLess(receipt['gain_db'], 0.)
        self.assertLessEqual(receipt['sfx_mix_peak_dbtp'], BUS_HEADROOM_DBTP)

    def test_quiet_original_uses_a_single_editable_gain_instead_of_baked_eq(self):
        source = .025 * (tone(95, 20.) + .75 * tone(3600, 20.))
        dry = source.copy()
        pcm, detail = prepare_effect(source, 'hit', original=True)
        np.testing.assert_array_equal(pcm, dry)
        self.assertEqual(detail['band_cut_db'], 0.)
        self.assertGreater(detail['brightness_reserve_db'], 0.)
        receipt = metered_effect_window({}, [], 0, pcm, total_frames=25, perception=detail)
        self.assertGreater(receipt['gain_db'], 0.)
        self.assertLessEqual(receipt['gain_db'], 30.)
        self.assertAlmostEqual(effect_peak(source)+receipt['gain_db'],receipt['sfx_target_dbfs'],delta=.101)
        self.assertAlmostEqual(effect_peak(source)+receipt['gain_db'],receipt['sfx_peak_dbfs'],delta=.001)
        native = metered_effect_gain(np.zeros_like(pcm), pcm, profile=PERCEPTUAL_PROFILE,
                                     current_gain_db=receipt['gain_db'], target_dbfs=receipt['sfx_target_dbfs'],
                                     native_proposal=True, return_receipt=True)
        self.assertEqual(receipt['gain_db'],native['gain_db'])

    def test_invalid_or_silent_material_has_no_fallback_to_full_scale(self):
        for x in (np.zeros((RATE, 2)), np.full((RATE, 2), np.nan)):
            with self.assertRaises(ValueError):
                prepare_effect(x, 'ding')
        for cap in (-2., -31., float('nan'), True):
            with self.assertRaises(ValueError):
                metered_effect_gain(np.zeros((RATE,2)), tone(70), profile=PERCEPTUAL_PROFILE, target_dbfs=cap)


if __name__ == '__main__':
    unittest.main()
