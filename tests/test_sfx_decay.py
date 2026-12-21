import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))

from sfx_decay import native_tail_fade, shape_decay


RATE = 48000
STEP = RATE // 25


def _samples(seconds):
    return round(seconds * RATE)


def _sustain(anchor=.12):
    t = np.arange(RATE) / RATE
    signal = np.column_stack((.30 * np.cos(2 * np.pi * 53 * (t - anchor)),
                              .36 * np.cos(2 * np.pi * 71 * (t - anchor))))
    signal[_samples(anchor)] = (.55, -.8)
    return signal


class SfxDecayTests(unittest.TestCase):
    def decay(self, pcm, anchor, preferred, maximum):
        return shape_decay(pcm, sample_rate=RATE, anchor_sample=_samples(anchor),
                           preferred_samples=_samples(preferred), max_samples=_samples(maximum),
                           frame_samples=STEP)

    def test_long_tail_checks_absolute_louder_channel_before_quiet_ending(self):
        pcm = np.zeros((72 * STEP, 2))
        pcm[2 * STEP, 0] = .7
        def measure(data=pcm, protected=4 * STEP):
            return native_tail_fade(data, sample_rate=RATE, frame_samples=STEP, protected_until=protected)
        pcm[-RATE - 1, 0] = .15
        pcm[-RATE, 1] = .1
        self.assertEqual(measure()['fade_out_frames'], 0)
        pcm[-_samples(.92), 1] = .1046
        self.assertAlmostEqual(measure()['peak_dbfs'], -19.61, delta=.01)
        self.assertEqual(measure()['fade_out_frames'], 35)
        self.assertEqual(measure(protected=45 * STEP + 1)['fade_out_frames'], 26)
        self.assertEqual(measure(protected=60 * STEP)['fade_out_frames'], 0)
        self.assertIsNone(measure(pcm[-49 * STEP:]))
        self.assertEqual(measure(pcm[-50 * STEP:])['fade_out_frames'], 35)

    def test_editable_original_has_a_single_native_tail_and_retains_handles(self):
        from tempfile import TemporaryDirectory
        import soundfile as sf
        from audio_mix_preview import effect_pcm, original_effect_pcm
        from local_evidence import file_state
        from original_effect import select, reference
        pcm = np.zeros((120 * STEP, 2))
        pcm[12 * STEP, 0] = .7
        pcm[81 * STEP, 1] = .15
        pcm[82 * STEP - _samples(.7), 0] = .08
        pcm[95 * STEP, 1] = .25
        with TemporaryDirectory() as folder:
            path = Path(folder)/'hit.wav'
            sf.write(path,pcm,RATE,subtype='PCM_24')
            raw = original_effect_pcm({},path)
            selection = select(raw, state=file_state(path), identity='x', begin=10*STEP,
                               anchor=12*STEP, first=0, requested=72, available=72, family='hit', lead=2)
            row = reference(path,selection)
            self.assertEqual(row['native_fades'], dict(fade_in=0,fade_out=35))
            self.assertEqual(row['path'],str(path))
            self.assertEqual((row['source_in_s'],row['source_out_s']),(10/25,82/25))
            self.assertAlmostEqual(selection['data'][-_samples(.7), 0], .04, places=4)
            self.assertAlmostEqual(np.abs(selection['data']).max(), .7, places=5)
            np.testing.assert_allclose(effect_pcm(row), selection['data'], atol=2e-7)
            self.assertAlmostEqual(sf.read(path)[0][95*STEP,1],.25,places=5)

    def test_quiet_natural_reverb_only_gets_a_short_closing_fade(self):
        t = np.arange(RATE) / RATE
        mono = np.cos(2 * np.pi * 61 * (t - .08)) * np.exp(-15 * np.abs(t - .08))
        pcm = np.column_stack((.5 * mono, -.77 * mono)).astype(np.float32)
        dry = pcm.copy()
        pcm.flags.writeable = False

        data, tail = self.decay(pcm, .08, .56, .8)

        self.assertEqual(tail['mode'], 'natural')
        self.assertEqual(tail['fade_samples'], _samples(.008))
        self.assertEqual(tail['extension_samples'], 0)
        self.assertEqual(len(data), _samples(.56))
        self.assertEqual(data.dtype, np.float64)
        self.assertTrue(data.flags.writeable)
        self.assertFalse(np.shares_memory(data, pcm))
        np.testing.assert_array_equal(data[:tail['fade_start_sample']], pcm[:tail['fade_start_sample']])
        np.testing.assert_array_equal(data[-1], [0, 0])
        np.testing.assert_array_equal(pcm, dry)

    def test_loud_stereo_tail_keeps_crest_and_leaves_a_quiet_native_trim_boundary(self):
        pcm = _sustain()

        data, tail = self.decay(pcm, .12, .68, .68)

        self.assertEqual(tail['mode'], 'shaped')
        self.assertEqual(tail['extension_samples'], 0)
        self.assertEqual(tail['guard_samples'], _samples(.060))
        self.assertGreater(tail['source_guard_peak_relative_db'], -10)
        self.assertLessEqual(tail['rendered_guard_peak_relative_db'], -44)
        self.assertGreater(tail['fade_samples'], _samples(.19))
        np.testing.assert_array_equal(data[:tail['fade_start_sample']], pcm[:tail['fade_start_sample']])
        self.assertEqual(np.abs(data).max(), .8)
        np.testing.assert_allclose(data[:, 0] * pcm[:len(data), 1], data[:, 1] * pcm[:len(data), 0], atol=1e-15)
        lost_samples = _samples(.016) + math.ceil(RATE / (24000 / 1001))
        peak_before_native_cut = np.abs(data[-lost_samples - 1]).max()
        self.assertLessEqual(peak_before_native_cut, .8 * 10 ** (-44 / 20))
        np.testing.assert_array_equal(data[-1], [0, 0])

    def test_natural_ending_extends_only_by_whole_frames(self):
        t = np.arange(RATE) / RATE
        envelope = np.exp(-16 * np.maximum(0, t - .08))
        mono = .5 * envelope * np.sin(2 * np.pi * 105 * t)
        pcm = np.column_stack((mono, -mono))

        data, tail = self.decay(pcm, .08, .4, .665)

        self.assertEqual(tail['mode'], 'natural')
        self.assertEqual(len(data) % STEP, 0)
        self.assertLessEqual(len(data), _samples(.665))
        self.assertGreater(tail['extension_samples'], 0)
        self.assertEqual(tail['extension_samples'], len(data) - _samples(.4))
        np.testing.assert_array_equal(data[:_samples(.4)], pcm[:_samples(.4)])

    def test_loud_tail_extends_when_window_allows_and_rejects_unsafe_cut(self):
        pcm = _sustain(.04)

        self.assertIsNone(self.decay(pcm, .04, .2, .239))
        data, tail = self.decay(pcm, .04, .2, .439)

        self.assertGreater(tail['extension_samples'], 0)
        self.assertEqual(len(data) % STEP, 0)
        self.assertLessEqual(len(data), _samples(.439))
        self.assertGreaterEqual(tail['fade_start_sample'], tail['protected_until_sample'])
        self.assertLessEqual(tail['rendered_guard_peak_relative_db'], -44)

    def test_short_foley_that_already_ends_naturally_fits_three_frames(self):
        t = np.arange(RATE) / RATE
        onset = _samples(.016)
        mono = np.zeros(RATE)
        mono[onset:] = .7 * np.exp(-135 * (t[onset:] - t[onset])) * np.cos(2 * np.pi * 205 * t[onset:])
        pcm = np.column_stack((mono, mono))

        data, tail = self.decay(pcm, .016, .12, .12)

        self.assertEqual(tail['mode'], 'natural')
        self.assertEqual(len(data), 3 * STEP)
        np.testing.assert_array_equal(data[:_samples(.1)], pcm[:_samples(.1)])

    def test_late_part_of_the_measured_crest_is_never_tapered(self):
        pcm = _sustain()
        late_crest = _samples(.187)
        pcm[late_crest, 0] = .94

        data, tail = self.decay(pcm, .12, .44, .44)

        self.assertGreaterEqual(tail['fade_start_sample'], late_crest + _samples(.045))
        self.assertEqual(data[late_crest, 0], .94)
        self.assertEqual(json.loads(json.dumps(tail)), tail)

    def test_refuses_window_that_ends_before_the_main_hit(self):
        self.assertIsNone(self.decay(_sustain(.24), .24, .2, .24))

    def test_repeating_echo_before_a_quiet_guard_gets_a_long_release(self):
        # Same time pattern as an echo that peaks before the old short fade.
        pcm=_sustain(.10)*.04
        pcm[_samples(.10),0]=.8
        for delay in (.34,.73):
            i=_samples(delay)
            pcm[i:i+120,1]=.16
        dry=pcm.copy()
        data,tail=self.decay(pcm,.10,1.,1.)
        self.assertEqual(tail['release'],'hot')
        self.assertLessEqual(tail['source_guard_peak_relative_db'],-30.)
        self.assertGreaterEqual(tail['fade_samples'],_samples(.54))
        self.assertGreaterEqual(tail['fade_start_sample'],tail['protected_until_sample'])
        self.assertLessEqual(tail['rendered_tail_peak_relative_db'],-25.)
        self.assertLessEqual(tail['rendered_guard_peak_relative_db'],-44.)
        self.assertLess(np.max(abs(data[-_samples(.30):])),.8*10**(-25/20))
        self.assertLess(np.max(abs(data[-_samples(.12):])),.8*10**(-38/20))
        np.testing.assert_array_equal(data[:_samples(.3)],pcm[:_samples(.3)])
        np.testing.assert_array_equal(pcm,dry)
        self.assertEqual(len(data),len(pcm))

    def test_sustained_tail_below_peak_threshold_is_detected_in_quieter_stereo_channel(self):
        pcm=np.zeros((RATE,2))
        pcm[_samples(.11),0]=.9
        pcm[_samples(.20):,1]=.065*np.cos(2*np.pi*271*np.arange(_samples(.8))/RATE)
        data,tail=self.decay(pcm,.11,1.,1.)
        self.assertLess(tail['tail_peak_relative_db'],-20.)
        self.assertGreater(tail['tail_rms_relative_db'],-30.)
        self.assertEqual(tail['release'],'hot')
        self.assertLessEqual(tail['rendered_tail_peak_relative_db'],-25.)
        self.assertEqual(data[_samples(.11),0],.9)

    def test_silence_padded_abrupt_edge_is_not_mistaken_for_a_natural_tail(self):
        pcm=_sustain()
        pcm[_samples(.88):]=0.
        data,tail=self.decay(pcm,.12,1.,1.)
        self.assertEqual(tail['release'],'padded_edge')
        self.assertEqual(tail['fade_end_sample'],_samples(.88))
        self.assertLessEqual(tail['rendered_tail_peak_relative_db'],-25.)
        np.testing.assert_array_equal(data[_samples(.88)-1:],0.)
        self.assertEqual(np.max(abs(data)),.8)

    def test_no_change_to_a_soft_tail_with_neither_warning(self):
        pcm=_sustain()
        pcm[_samples(.29):]*=.025
        data,tail=self.decay(pcm,.12,1.,1.)
        self.assertEqual(tail['release'],'normal')
        self.assertLess(tail['fade_samples'],_samples(.25))
        np.testing.assert_array_equal(pcm[:_samples(.75)],data[:_samples(.75)])


class OriginalReleaseTests(unittest.TestCase):
    @staticmethod
    def ring(rate):
        t = np.arange(4*RATE)/RATE
        voice = np.where(t<.2, 0., .6*np.exp(-rate*(t-.2))*np.cos(2*np.pi*150*t))
        return np.column_stack((voice, -voice))

    def excerpt(self, pcm, room=200, family='hit'):
        from editorial_audio import _excerpt, _measure
        profile = pcm, dict(_measure(pcm),state=(),recording_id='test')
        return _excerpt(profile,100,0,100+room,family,2,asset=dict(id='example',seconds=1.))

    def test_same_catalogue_duration_follows_real_ring_and_keeps_attack(self):
        fast = self.excerpt(self.ring(2.5))
        slow = self.excerpt(self.ring(1.1))
        self.assertLess(fast['stop'],slow['stop'])
        self.assertGreater(fast['stop']-100,25)
        self.assertGreater(slow['stop']-100,60)
        self.assertEqual(fast['first'],slow['first'])
        for choice in (fast,slow):
            self.assertEqual(choice['first']+choice['lead'],100)
            self.assertGreater(choice['native_fades']['fade_out'],0)
            self.assertGreater(choice['stop']-choice['native_fades']['fade_out'],100+20)
            self.assertEqual(abs(choice['data'][-1]).max(),0)
            self.assertGreater(np.max(abs(choice['data'][25*STEP:])), .01)

    def test_soft_stereo_echo_survives_a_short_dip_but_second_hit_does_not(self):
        from original_effect import release_span
        pcm = np.zeros((120*STEP,2))
        pcm[:10*STEP,0] = .6
        pcm[14*STEP:41*STEP,1] = .05
        pcm[41*STEP:,0] = .8
        target,limit = release_span(pcm,begin=0,anchor=0,nominal=25)
        self.assertGreater(target,35)
        self.assertLessEqual(target,limit)
        self.assertLessEqual(limit,41)

    def test_no_silent_extension_or_reopening_after_dry_end(self):
        pcm = self.ring(7)
        pcm[16*STEP:] = 0
        pcm[50*STEP:65*STEP,1] = .8
        choice = self.excerpt(pcm, family='whoosh')
        self.assertLessEqual(round(choice['library_first']*25)+len(choice['data'])//STEP,18)

    def test_protected_edge_still_bounds_loud_tail_and_fade(self):
        choice = self.excerpt(self.ring(.8),room=22)
        self.assertEqual(choice['stop'],122)
        self.assertGreater(choice['native_fades']['fade_out'],0)
        self.assertLessEqual(choice['native_fades']['fade_out'],11)
        self.assertEqual(abs(choice['data'][-1]).max(),0)

    def test_foley_and_script_accents_use_source_reverb_within_available_room(self):
        from tempfile import TemporaryDirectory
        import soundfile as sf
        from sound_events import _action_effect
        with TemporaryDirectory() as folder:
            path = Path(folder)/'tone.wav'
            sf.write(path,self.ring(1.1),RATE)
            for event,nominal in [('door_slam',25),('reveal',16)]:
                row,choice = _action_effect({},path,40,nominal,available=55,event_type=event,occupied=[])
                self.assertEqual(row['record_length_frames'],55)
                self.assertEqual(row['attack_frame'],40)
                self.assertEqual(row['sfx_reference'],'original')
                self.assertEqual(choice['stop'],95)


if __name__ == '__main__':
    unittest.main()
