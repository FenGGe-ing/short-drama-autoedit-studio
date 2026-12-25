"""Dialogue-aware levels, editable joins, phase protection and the two entry points."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
import audio_mix_preview as preview
from audio_track_contract import checked_transitions, _window
import music_balance as balance
import music_dialogue as speech


def tone(seconds, hz, peak):
    t = np.arange(round(seconds*48000))/48000
    return np.repeat((peak*np.sin(2*np.pi*hz*t))[:, None], 2, axis=1).astype('float32')


def timing(a, b):
    return dict(speech_start_frame=a, speech_end_frame=b, evidence='asr')


class SpeechRequests(unittest.TestCase):
    def setUp(self):
        self.song = tone(12., 1850, .22)
        self.voice = tone(12., 1950, .10)
        self.cue = dict(fade_in_s=0., fade_out_s=0.)

    def request(self, cues, start=0):
        return speech.gain_request(self.song, self.voice, cues, start, self.cue,
                                   balance._meter(self.song, self.cue))

    def test_verified_speech_needs_more_room_with_overlapping_timbre(self):
        crowded, detail = self.request([timing(40, 340)], start=40)
        self.assertEqual(detail['mode'], 'speech')
        self.assertLess(crowded.max(), -6.)
        self.song = tone(12., 200, .22)
        piano, sparse = self.request([timing(40, 340)], start=40)
        self.assertGreater(sparse['presence_at_target_db'], 20.)
        self.assertGreater(piano.min(), crowded.max()+4.)
        self.assertLess(piano.max(), 0.)

    def test_no_anchors_unmatched_caption_or_silence_uses_body(self):
        hold = dict(start_s=0., end_s=12., evidence='caption_only')
        for cues in ([], [hold], [dict(timing(0, 300), evidence='caption_only')],
                     [timing(-4, 100), timing(1, 1), timing(False, 80), timing(300, 400)]):
            with self.subTest(cues=cues):
                requested, detail = self.request(cues)
                self.assertEqual(detail['mode'], 'body')
                self.assertAlmostEqual(requested.mean()+20*np.log10(.22), -15., places=2)
        self.voice.fill(0.)
        self.assertEqual(self.request([timing(0, 300)])[1]['mode'], 'body')

    def test_short_pause_holds_and_long_pause_recovers_smoothly(self):
        request, detail = self.request([timing(0, 68), timing(83, 150), timing(240, 300)])
        self.assertEqual(detail['mode'], 'speech')
        self.assertAlmostEqual(request[75], request[40], delta=.05)
        self.assertGreater(request[195], request[125]+2.5)
        self.assertLessEqual(request[195], request[125]+3.01)
        self.assertLess(np.max(abs(np.diff(request))), .4)
        self.assertLess(request[240], request[195]-2.5)
        caption = dict(start_s=6., end_s=9.6, evidence='caption_only')
        held, guarded = self.request([timing(0, 68), timing(83, 150), caption, timing(240, 300)])
        self.assertEqual(guarded['speech_windows'], detail['speech_windows'])
        self.assertAlmostEqual(held[195], held[125], delta=.05)

    def test_sparse_notes_do_not_get_a_large_lift_from_their_decays(self):
        self.song = tone(12., 240, .045)
        for start in (0, 4, 8):
            self.song[start*48000:(start+1)*48000] *= 4.
        meter = balance._meter(self.song, self.cue)
        self.assertGreater(meter['p85_dbfs'] - meter['p50_dbfs'], 10.)
        wanted, _ = self.request([])
        self.assertLessEqual(wanted.max()+meter['p85_dbfs'], -9.99)
        self.assertGreater(wanted.min(), 0.)

    def test_analysis_blocks_do_not_reset_filter_state_or_cancel_stereo(self):
        from scipy.signal import sosfilt
        wave = self.voice.copy()
        wave[:, 1] *= -1.
        for sos in (speech._K, speech._PRESENCE):
            filtered = sosfilt(sos, wave, axis=0)
            power = np.sum(filtered.reshape(-1, 9600)**2, axis=1)/4800
            expected = 10*np.log10(np.convolve(power, [.25]*4, 'valid'))
            if sos is speech._K:
                expected -= .691
            np.testing.assert_allclose(speech._levels(wave, sos), expected, atol=1e-6)


class EditableGain(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.job = dict(ffmpeg='memory', _selected_templates={'tail_has_audio': False})
        self.frames = 400
        clip = dict(record_start_s=0., record_length_frames=400, gain_db=0.,
                    source_in_s=0., source_out_s=16.)
        self.song = dict(clip, role='music', music_reference='original', score_cue=0,
                         path='music', library_source='music', library_source_in_s=0.,
                         library_source_out_s=16., library_sha256='unchanged',
                         native_fades=dict(fade_in=0, fade_out=0))
        self.voice = dict(clip, path='source')
        self.kept = dict(clip, path='kept', role='music')
        self.rows = [self.song]
        self.cue = dict(start_s=0., end_s=16., fade_in_s=0., fade_out_s=0.,
                        normalization=dict(gain_db=0., clip_gain_db=0.), dialogue_duck_db=0.)
        self.plan = dict(media_reference='original', cues=[self.cue], transitions=[],
                         mix_preview={'status':'checked'}, dialogue_dependent_processing=False)
        self.report = dict(music_plan=self.plan, warnings=[])
        self.files = dict(music=tone(16., 1800, .32), source=tone(16., 1700, .09),
                          kept=tone(16., 900, .23))

        def decode(job, path, start, seconds, **kw):
            a = round(48000*start)
            return self.files[path][a:a+round(48000*seconds)]

        reader = patch.object(preview, 'source_pcm', side_effect=decode)
        reader.start()
        self.addCleanup(reader.stop)

    def apply(self, cues=(), other=()):
        balance.balance_score(self.job, self.work, [self.voice, *other], self.rows, self.frames,
                              self.report, cues=cues, dialogue=[self.voice])
        return self.plan['body_meter']['cues'][0]

    def test_loud_original_can_be_lowered_and_receipts_agree(self):
        info = self.apply()
        self.assertEqual(info['status'], 'balanced')
        self.assertLess(self.rows[0]['gain_db'], -5.)
        self.assertAlmostEqual(info['after']['p50_dbfs'], -15., delta=.1)
        self.assertEqual(self.cue['normalization']['clip_gains_db'], info['gains_db'])
        self.assertEqual(self.cue['normalization']['active_p50_after_dbfs'], info['after']['p50_dbfs'])
        self.assertEqual(self.plan['body_meter']['reference']['mix_preview'], {'status': 'checked'})
        saved = copy.deepcopy((self.rows, self.report))
        self.apply([timing(0, 400)])
        self.assertEqual(saved, (self.rows, self.report))

    def test_retained_audio_is_in_guard_but_not_in_speech_measurement(self):
        anchors = [timing(0, 400)]
        voice = self.files['source'].copy()
        expected = self.apply(anchors)
        self.rows = [self.song]
        self.plan.pop('body_meter')
        self.cue['normalization'] = {'gain_db':0.}
        with patch.object(balance, '_gain_bounds', wraps=balance._gain_bounds) as guard:
            trial = self.apply(anchors, [self.kept])
        np.testing.assert_allclose(guard.call_args.args[0], voice+self.files['kept'], atol=1e-7)
        self.assertEqual(trial['balance'], expected['balance'])
        self.assertEqual(trial['gains_db'], expected['gains_db'])
        self.assertTrue(self.plan['dialogue_dependent_processing'])
        self.assertNotIn('dialogue_duck_db', self.cue)
        np.testing.assert_array_equal(voice, self.files['source'])

    def test_opposing_stereo_peaks_are_not_uncovered_by_attenuation(self):
        self.files['music'][:] = [[-.30, .30]]
        self.files['source'][:] = 0
        edge = 200*balance.STEP
        self.files['source'][edge:edge+balance.STEP] = np.hanning(balance.STEP)[:, None] * [1.18, -1.18]
        result = self.apply()
        self.assertEqual(result['status'], 'balanced')
        self.assertEqual(len(self.rows), 3)
        self.assertLess(self.rows[0]['gain_db'], -4.)
        self.assertGreater(self.rows[1]['gain_db'], -2.1)
        mix = preview.effect_mix_window(self.job, [self.voice, *self.rows], 0, 400)
        self.assertLess(abs(mix).max(), .95)
        self.assertGreater(abs(self.files['source'] + self.files['music']*.5).max(), 1.)

    def test_downward_change_keeps_template_at_the_reference_gain(self):
        self.job['_selected_templates']['tail_has_audio'] = True
        self.frames -= 32
        self.song['native_fades']['fade_out'] = 18
        self.cue['fade_out_s'] = .72
        self.song.update(closing_fade=dict(start_frame=382, end_frame=400), ending_music=True)
        tail = self.frames-23
        expected = preview.effect_mix_window(self.job, [self.song], tail, 400)
        result = self.apply([timing(0, 365)])
        self.assertEqual(result['status'], 'balanced')
        self.assertLess(self.rows[0]['gain_db'], -5.)
        self.assertEqual(self.rows[-1]['gain_db'], 0.)
        self.assertEqual(self.rows[-1]['closing_fade'], self.song['closing_fade'])
        self.assertTrue(all(preview._frame_range(r)[1] <= tail for r in self.rows[:-1]))
        actual = preview.effect_mix_window(self.job, self.rows, tail, 400)
        np.testing.assert_array_equal(actual, expected)

    def test_short_outro_can_return_to_a_pinned_reference_without_freezing_speech(self):
        self.frames = 125
        self.job['_selected_templates']['tail_has_audio'] = True
        self.song.update(record_length_frames=157, source_out_s=6.28, library_source_out_s=6.28,
                         native_fades=dict(fade_in=30, fade_out=18))
        self.cue.update(end_s=6.28, fade_in_s=1.2, fade_out_s=.72)
        self.apply([timing(35, 104)])
        self.assertEqual(len(self.rows), 2)
        self.assertLess(self.rows[0]['gain_db'], -4.)
        self.assertLessEqual(preview._frame_range(self.rows[0])[1], self.frames-23)
        self.assertEqual(self.rows[-1]['gain_db'], 0.)
        checked_transitions([_window(r) for r in self.rows], '配乐')

    def test_locked_lane_or_unconfirmed_clock_keeps_one_gain(self):
        self.job.update(_score_workspace=True, _native_preview_music_fps=30, _score_tail_lanes=True)
        self.files['source'][8*48000:] *= 5.
        self.apply([timing(0, 190), timing(210, 400)])
        self.assertEqual(len(self.rows), 1)
        self.assertLess(self.rows[0]['gain_db'], 0.)
        self.assertNotIn('transition_out', self.rows[0])

    def test_crossfades_keep_source_clock_and_lanes_on_both_sides_of_zero(self):
        self.job.update(_score_workspace=True, _native_preview_music_fps=25, _score_tail_lanes=True)
        self.files['music'] *= .53
        self.files['source'][7*48000:] *= 5.
        result = self.apply([timing(0, 170), timing(181, 400)])
        self.assertEqual(result['status'], 'balanced')
        self.assertLess(self.rows[0]['gain_db'], 0.)
        self.assertGreater(self.rows[-1]['gain_db'], 0.)
        self.assertIn(len(self.rows), (2, 3))
        joins = checked_transitions([_window(r) for r in self.rows], '配乐')
        self.assertEqual(len(joins), len(self.rows)-1)
        for join, first, second in joins:
            self.assertTrue(join['id'].startswith('body-'))
            self.assertEqual(first['source_out_s'], first['end_frame']/25)
            self.assertEqual(second['source_in_s'], second['start_frame']/25)
            self.assertEqual(second['library_sha256'], self.song['library_sha256'])

    def test_reseek_regression_cannot_replace_safe_reference(self):
        origin = copy.deepcopy(self.rows)
        def read(job, rows, a, b):
            got = preview.effect_mix_window(job, rows, a, b)
            if rows and rows[0]['path'] == 'music' and rows != origin:
                got[len(got)//2, 1] = 1.2
            return got
        with patch.object(balance, 'effect_mix_window', side_effect=read):
            self.assertEqual(self.apply()['status'], 'guarded')
        self.assertEqual(self.rows, origin)
        self.assertTrue(self.report['warnings'])
        self.assertNotIn('reference_gain_db', self.cue['normalization'])

    def test_cancellation_between_cues_does_not_publish_partial_gains(self):
        self.plan['cues'].append(copy.deepcopy(self.cue))
        before = copy.deepcopy((self.rows, self.report))
        one = balance._one
        def cancel_second(*args):
            if args[5] == 1:
                raise balance.CancelledError('stop')
            pieces, info = one(*args)
            self.assertEqual(info['status'], 'balanced')
            return pieces, info
        with patch.object(balance, '_one', side_effect=cancel_second):
            with self.assertRaises(balance.CancelledError):
                self.apply()
        self.assertEqual(before, (self.rows, self.report))

    def test_sfx_only_never_enters_music_pass(self):
        from cut_decisions import sound
        anchor = [timing(0, 300)]
        existing = [self.kept]
        with (patch('sfx_favorites.for_planning', side_effect=lambda j, r:j),
              patch('sfx_favorites.verify_output'), patch('library_selection.bind_originals'),
              patch('music_arrangement.observed_picture', return_value=[]),
              patch('sound_spotting.plan_editorial', return_value=[]),
              patch('sound_events.render_events', return_value=[]) as events,
              patch('editorial_audio.render_editorial', return_value=([], [])),
              patch('sfx_guide.placement_density', return_value={}),
              patch('music_balance.balance_score', side_effect=AssertionError),
              patch('score_headroom.protect_score', side_effect=AssertionError),
              patch('music_score.render_music', side_effect=AssertionError)):
            report = dict(warnings=[], sound_events=dict(events=[]))
            result = sound(self.job, self.work, [], anchor, self.frames, report,
                           dialogue_segments=[self.voice], include_music=False, existing_mix=existing)
        self.assertEqual(result, [])
        self.assertEqual(events.call_args.kwargs['mix_tracks'], existing)
        self.assertNotIn('music_plan', report)
