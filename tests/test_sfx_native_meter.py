from contextlib import contextmanager
from fractions import Fraction
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf


ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE / 'resolve_components' / 'scripts')]

import sfx_native_meter as meter
from audio_mix_preview import _oversampled
from native.isolated_audio import IsolatedAudioRecoveryError
from native.state import CancelledError


class NativeEffectMeterTests(unittest.TestCase):
    def setUp(self):
        self.first = 90000
        self.frames = 75
        self.fps = Fraction(25)
        self.tracks = {1: [], 2: [], 3: []}
        self.signals = {}
        self.calls = []
        self.queue = {'protected-render': {'JobId': 'protected-render'}}
        self.timeline = Mock()
        self.timeline.GetUniqueId.return_value = 'timeline'
        self.timeline.GetStartFrame.return_value = self.first
        self.timeline.GetEndFrame.return_value = self.first + self.frames
        self.timeline.GetSetting.return_value = '25'
        self.timeline.GetTrackCount.return_value = len(self.tracks)
        self.timeline.GetIsTrackEnabled.return_value = True
        self.timeline.GetItemListInTrack.side_effect = lambda kind, track: self.tracks[track]
        self.project = Mock()
        self.project.GetCurrentTimeline.return_value = self.timeline
        self.project.GetRenderJobList.side_effect = lambda: list(self.queue.values())
        self.project.IsRenderingInProgress.return_value = False
        self.render_final = lambda signal, selected: signal

    def sample(self, frame):
        return round(frame * meter.RATE / self.fps)

    def item(self, uid, track, first, count, amplitude, *, new=True, target=-3.):
        item = Mock()
        item.GetUniqueId.return_value = uid
        item.GetClipEnabled.return_value = True
        item.GetStart.return_value = self.first + first
        item.GetEnd.return_value = self.first + first + count
        item.GetProperty.return_value = 0.

        def set_gain(key, value):
            self.assertEqual(key, 'AudioVolume')
            item.GetProperty.return_value = value
            return True

        item.SetProperty.side_effect = set_gain
        self.tracks[track].append(item)
        first_sample, end_sample = self.sample(first), self.sample(first + count)
        phase = np.arange(end_sample - first_sample) * 2 * np.pi / 48
        waveform = np.sin(phase) * np.hanning(len(phase))
        signal = np.zeros((self.sample(self.frames), 2))
        signal[first_sample:end_sample] = (amplitude * waveform / max(waveform))[:, None]
        self.signals[uid] = (item, signal)
        row = dict(track=track, at=first, duration=count, gain_db=0.)
        spec = dict(gain_db=0., sfx_target_dbfs=target)
        if new:
            spec['sfx_peak_profile'] = meter.SFX_PEAK_PROFILE
        return item, row, spec

    def perceptual(self, uid, first, amplitude, target):
        item, row, spec = self.item(uid, 2, first, 6, amplitude, target=target)
        spec['sfx_peak_profile'] = meter.PERCEPTUAL_PROFILE
        return item, row, spec

    @contextmanager
    def delivery(self, app, project, timeline, guard, cancel, *, refresh=False, restore_start=False):
        guard()
        cancel()
        self.assertIs(project, self.project)
        self.assertIs(timeline, self.timeline)
        self.assertTrue(refresh)
        self.assertFalse(restore_start)
        yield guard, self.queue

    def render(self, project, timeline, work, guard, **settings):
        guard()
        settings['cancel']()
        self.assertEqual(settings['span'], (0, self.frames))
        self.assertEqual(settings['frame_rate'], self.fps)
        self.assertFalse(settings['require_isolation'])
        self.assertIs(settings['render_queue'], self.queue)
        selected = settings.get('source_item_uids')
        self.calls.append((settings['source_tracks'], selected))
        signal = np.zeros((self.sample(self.frames), 2))
        for uid, (item, waveform) in self.signals.items():
            if selected is None or uid in selected:
                signal += waveform * 10 ** (item.GetProperty('AudioVolume') / 20)
        path = work / 'capture.wav'
        signal = self.render_final(signal, selected)
        sf.write(path, np.clip(signal, -1., meter._PCM24_POSITIVE_LIMIT), meter.RATE, subtype='PCM_24')
        return path

    def levels(self, ffmpeg, path):
        signal, _ = sf.read(path, dtype='float64')
        return dict(samples=len(signal), sample_peak_dbfs=meter._peak(signal),
                    true_peak_dbtp=meter._peak(_oversampled(signal)), method='oversampled-test-meter')

    def calibrate(self, items):
        with TemporaryDirectory() as directory, patch.object(meter, '_delivery', self.delivery), \
                patch.object(meter, 'render_isolated_a1', self.render), patch.object(meter, 'measure_file', self.levels):
            report = meter.calibrate(Mock(), self.project, self.timeline, {}, directory, items, lambda: None, lambda: None)
            if report['status'] != 'no_new_sfx':
                stored = json.loads((Path(directory) / meter.REPORT_NAME).read_text(encoding='utf8'))
                self.assertEqual(stored, report)
            return report

    def test_measures_grouped_effects_and_keeps_tail_and_old_effect_out_of_solo(self):
        first = self.item('first', 2, 10, 6, .48)
        second = self.item('second', 3, 38, 6, .70795)
        original = self.item('original', 1, 10, 6, .1, new=False)
        tail = self.item('tail', 2, 62, 9, .55, new=False)
        old = self.item('old', 2, 25, 4, .25, new=False)
        report = self.calibrate([first, second, old])
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(self.calls, [((1, 2, 3), None), ((2, 3), {'first', 'second'})] * 2)
        self.assertEqual(report['gain_changes'], 1)
        self.assertEqual(first[1]['gain_db'], first[2]['gain_db'])
        self.assertAlmostEqual(first[2]['sfx_native_peak_dbfs'], -3., delta=.07)
        self.assertLess(report['final_mix']['true_peak_dbtp'], -.33)
        for item, _, _ in (original, second, tail, old):
            item.SetProperty.assert_not_called()

    def test_perceptual_quiet_signals_keep_their_gain_on_first_pass_and_retry(self):
        bell = self.perceptual('bell', 7, .03, -14.5)
        bell[2]['sfx_perception'] = dict(family='ding', brightness=.7)
        quiet = self.perceptual('quiet', 31, .001, -30.)
        exact = self.perceptual('exact', 57, 10**(-30/20), -30.)
        with patch.object(meter, 'metered_effect_gain') as solve:
            for _ in range(2):
                report = self.calibrate([bell, quiet, exact])
                self.assertEqual(report['status'], 'verified')
                self.assertEqual(report['profile'], meter.PERCEPTUAL_PROFILE)
                self.assertNotIn('target_range_dbfs', report)
                self.assertEqual(report['perceptual_ceiling_range_dbfs'], [-30., -3.])
                self.assertEqual(report['gain_changes'], 0)
                self.assertEqual(report['retained_measurement'], 'initial')
                self.assertEqual(report['events'][0]['sfx_perception'], bell[2]['sfx_perception'])
                for event in report['events']:
                    self.assertEqual(event['target_semantics'], 'ceiling')
                    self.assertEqual(event['status'], 'within_ceiling')
                    self.assertNotIn('proposal', event)
            solve.assert_not_called()
        self.assertEqual(len(self.calls), 4)
        for item, row, spec in (bell, quiet, exact):
            item.SetProperty.assert_not_called()
            self.assertEqual(row['metered_gain_db'], 0.)
            self.assertEqual(spec['gain_db'], 0.)

    def test_mixed_plans_apply_their_own_rules_and_recheck_only_after_a_change(self):
        old = self.item('old', 3, 7, 6, .45)
        sharp = self.perceptual('sharp', 31, .8, -13.25)
        soft = self.perceptual('soft', 57, .05, -12.)
        sharp[0].GetProperty.return_value = sharp[1]['gain_db'] = sharp[2]['gain_db'] = -2.
        report = self.calibrate([old, sharp, soft])
        self.assertEqual(report['profile'], 'mixed')
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['gain_changes'], 2)
        self.assertEqual(report['events'][0]['sfx_peak_profile'], meter.SFX_PEAK_PROFILE)
        self.assertEqual(report['events'][1]['sfx_peak_profile'], meter.PERCEPTUAL_PROFILE)
        self.assertAlmostEqual(old[2]['sfx_native_peak_dbfs'], -3., delta=.07)
        self.assertGreater(old[1]['gain_db'], 0.)
        self.assertLess(sharp[1]['gain_db'], -2.)
        self.assertTrue(-13.36 <= sharp[2]['sfx_native_peak_dbfs'] <= -13.25)
        self.assertEqual(sharp[1]['metered_gain_db'], sharp[2]['gain_db'])
        soft[0].SetProperty.assert_not_called()
        self.assertEqual(len(self.calls), 4)
        retry = self.calibrate([old, sharp, soft])
        self.assertEqual(retry['status'], 'verified')
        self.assertEqual(retry['gain_changes'], 0)
        self.assertEqual(len(self.calls), 6)

    def test_perceptual_missing_or_invalid_ceiling_never_defaults_to_legacy(self):
        effect = self.perceptual('bad', 12, .1, -12.)
        for target in (None, True, '-12', float('nan'), float('inf'), -30.01, -2.99, 'missing'):
            with self.subTest(target=target):
                if target == 'missing':
                    effect[2].pop('sfx_target_dbfs')
                else:
                    effect[2]['sfx_target_dbfs'] = target
                with self.assertRaisesRegex(RuntimeError, '听感峰值上限'):
                    self.calibrate([effect])
        self.assertFalse(self.calls)
        effect[0].SetProperty.assert_not_called()

    def test_quiet_perceptual_effect_can_still_be_cut_for_a_clipped_bus(self):
        effect = self.perceptual('hit', 12, .25, -8.)
        self.item('dialogue', 1, 12, 6, .79, new=False)
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'verified')
        self.assertGreater(report['initial_mix']['full_scale_sample_values'], 0)
        self.assertEqual(report['final_mix']['full_scale_sample_values'], 0)
        self.assertLessEqual(report['final_mix']['true_peak_dbtp'], meter.BUS_HEADROOM_DBTP)
        self.assertLessEqual(effect[1]['gain_db'], -6.)
        event = report['events'][0]
        self.assertEqual(event['sfx_target_dbfs'], -8.)
        self.assertIsNone(event['proposal']['expected_window_true_peak_dbtp'])
        self.assertNotIn('下限', event['proposal_reason'])
        self.assertEqual(len(self.calls), 4)

    def test_solo_clipping_with_phase_cancellation_still_requires_a_conservative_cut(self):
        effect = self.perceptual('hit', 12, 1.2, -9.)
        self.item('opposite', 1, 12, 6, -.52, new=False)
        report = self.calibrate([effect])
        event = report['events'][0]
        self.assertEqual(report['initial_mix']['full_scale_sample_values'], 0)
        self.assertGreater(event['initial']['full_scale_sample_values'], 0)
        self.assertIn('独奏', event['proposal_reason'])
        self.assertIsNone(event['proposal']['expected_window_true_peak_dbtp'])
        self.assertEqual(event['final']['full_scale_sample_values'], 0)
        self.assertLessEqual(event['final']['sample_peak_dbfs'], -9.)
        self.assertEqual(report['status'], 'verified')

    def test_perceptual_effect_can_make_room_for_true_peak_without_full_scale_samples(self):
        effect = self.perceptual('hit', 12, .2, -10.)
        self.item('dialogue', 1, 12, 6, .78, new=False)
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['initial_mix']['full_scale_sample_values'], 0)
        self.assertGreater(report['initial_mix']['true_peak_dbtp'], meter.BUS_HEADROOM_DBTP)
        self.assertLessEqual(report['final_mix']['true_peak_dbtp'], meter.BUS_HEADROOM_DBTP)
        self.assertLess(effect[1]['gain_db'], 0.)
        self.assertEqual(len(self.calls), 4)

    def test_unrelated_peak_on_another_channel_does_not_raise_a_quiet_effect(self):
        effect = self.perceptual('bell', 12, .1, -10.)
        self.item('dialogue', 1, 12, 6, .99, new=False)
        self.signals['bell'][1][:, 1] = 0
        self.signals['dialogue'][1][:, 0] = 0
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'needs_review')
        self.assertEqual(report['events'][0]['status'], 'within_ceiling')
        self.assertNotIn('最低可用档位', report['review_issues'][0]['note'])
        self.assertEqual(len(self.calls), 2)
        effect[0].SetProperty.assert_not_called()

    def test_perceptual_missing_signal_is_reported_without_the_legacy_floor(self):
        silent = self.perceptual('silent', 7, 0., -8.)
        noise = self.perceptual('noise', 31, .00001, -17.)
        report = self.calibrate([silent, noise])
        self.assertEqual(report['status'], 'needs_review')
        self.assertNotIn('−5', report['reason'])
        self.assertEqual(len(report['review_issues']), 2)
        self.assertIn('本条上限 -17 dBFS', report['review_issues'][1]['note'])
        self.assertIn('未测到可用信号', report['review_issues'][1]['note'])
        self.assertEqual(len(self.calls), 2)
        for item, _, _ in (silent, noise):
            item.SetProperty.assert_not_called()

    def test_attempted_gain_respects_sample_alignment_and_protects_mix(self):
        effect = self.item('new', 2, 12, 7, .55)
        self.item('dialogue', 1, 12, 7, .31, new=False)
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'verified')
        event = report['events'][0]
        self.assertEqual(event['status'], 'target_limited')
        self.assertTrue(-5. <= event['final']['sample_peak_dbfs'] < -3.2)
        self.assertLessEqual(report['final_mix']['true_peak_dbtp'], meter.BUS_HEADROOM_DBTP)
        self.assertEqual(report['final_mix']['full_scale_sample_values'], 0)

    def test_overlapping_effects_are_soloed_separately_at_fractional_fps(self):
        self.fps = Fraction(30000, 1001)
        self.timeline.GetSetting.return_value = '29.97 DF'
        first = self.item('left', 2, 11, 6, .4)
        second = self.item('right', 3, 12, 6, .45)
        self.signals['left'][1][:, 1] = 0
        self.signals['right'][1][:, 0] = 0
        report = self.calibrate([first, second])
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(self.calls, [((2, 3), None), ((2,), {'left'}), ((3,), {'right'})] * 2)
        self.assertEqual(report['final_mix']['samples'], self.sample(self.frames))
        for event in report['events']:
            self.assertAlmostEqual(event['final']['sample_peak_dbfs'], -3., delta=.07)

    def test_can_repair_clipping_at_effect_using_one_actual_verification_pass(self):
        effect = self.item('new', 2, 12, 7, .86)
        self.item('dialogue', 1, 12, 7, .34, new=False)
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'verified')
        self.assertGreater(report['initial_mix']['full_scale_sample_values'], 0)
        self.assertEqual(report['final_mix']['full_scale_sample_values'], 0)
        self.assertLessEqual(report['final_mix']['true_peak_dbtp'], meter.BUS_HEADROOM_DBTP)
        self.assertEqual(len(self.calls), 4)

    def test_one_gain_change_can_absorb_small_bus_drift_without_a_third_pass(self):
        effect = self.item('new', 2, 12, 7, .55)
        self.item('dialogue', 1, 12, 7, .31, new=False)

        def drift(signal, selected):
            if selected is None and effect[0].GetProperty('AudioVolume') > 0:
                return signal * 10 ** (.06 / 20)
            return signal

        self.render_final = drift
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['gain_changes'], 1)
        self.assertEqual(len(self.calls), 4)
        event = report['events'][0]
        self.assertLessEqual(event['proposal']['expected_window_true_peak_dbtp'], -.43)
        self.assertLessEqual(report['final_mix']['true_peak_dbtp'], -.33)
        self.assertGreaterEqual(event['final']['sample_peak_dbfs'], -5.)

    def test_valid_near_ceiling_without_gain_change_does_not_trigger_a_retest(self):
        effect = self.item('new', 2, 12, 7, 10 ** (-3 / 20))
        self.item('dialogue', 1, 12, 7, .249, new=False)
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['gain_changes'], 0)
        self.assertGreater(report['final_mix']['true_peak_dbtp'], -.43)
        self.assertEqual(len(self.calls), 2)
        effect[0].SetProperty.assert_not_called()

    def test_only_hard_ceiling_feasible_preserves_solo_floor(self):
        effect = self.item('new', 2, 12, 7, .4)
        self.item('dialogue', 1, 12, 7, .396, new=False)
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['gain_changes'], 1)
        self.assertGreater(report['final_mix']['true_peak_dbtp'], -.43)
        self.assertLessEqual(report['final_mix']['true_peak_dbtp'], -.33)
        self.assertGreaterEqual(report['events'][0]['final']['sample_peak_dbfs'], -5.)

    def test_clipped_sum_cannot_certify_a_floor_limited_mix_and_keeps_marker(self):
        effect = self.item('impact', 2, 12, 7, 0.)
        self.item('dialogue', 1, 12, 7, 0., new=False)
        solo, source = (self.signals[key][1] for key in ('impact', 'dialogue'))
        solo[self.sample(13), 1] = np.ceil(10 ** (-3 / 20) * 2 ** 23) / 2 ** 23
        solo[self.sample(16), 1] = .26726484
        source[self.sample(16), 1] = .75708508
        report = self.calibrate([effect])
        event = report['events'][0]
        self.assertIsNone(event['proposal']['expected_window_true_peak_dbtp'])
        self.assertLess(event['proposal']['clipped_input_estimate_dbtp'], -.33)
        self.assertEqual(event['final']['sample_peak_dbfs'], -5.)
        self.assertEqual(report['status'], 'needs_review')
        self.assertEqual(report['retained_measurement'], 'verification')
        self.assertEqual(report['final_mix']['full_scale_sample_values'], 0)
        self.assertGreater(report['final_mix']['true_peak_dbtp'], -.33)
        self.assertEqual(report['review_issues'][0]['frame'], 16)
        self.assertIn('最低可用档位', report['review_issues'][0]['note'])
        self.assertEqual(len(self.calls), 4)

    def test_worse_verification_restores_initial_gain_and_reports_remaining_solo_issue(self):
        effect = self.item('new', 2, 12, 7, .45)

        def dynamic_bus(signal, selected):
            if selected is None and effect[0].GetProperty('AudioVolume') > .1:
                signal *= 2
            return signal

        self.render_final = dynamic_bus
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'needs_review')
        self.assertEqual(report['reverted_gain_changes'], 1)
        self.assertEqual(report['retained_measurement'], 'initial')
        self.assertEqual(report['final_mix'], report['initial_mix'])
        self.assertGreater(report['verification_mix']['full_scale_sample_values'], 0)
        self.assertEqual(effect[0].GetProperty('AudioVolume'), 0.)
        self.assertEqual(effect[1]['gain_db'], 0.)
        self.assertEqual(effect[2]['sfx_native_peak_dbfs'], report['events'][0]['initial']['sample_peak_dbfs'])
        self.assertEqual(report['review_issues'][0]['title'], '音效独奏峰值待复核')

    def test_partial_improvement_keeps_verified_gain_and_marks_the_clipped_frame(self):
        effect = self.item('new', 2, 12, 7, 10**(-3/20))
        effect[2]['display_name'] = '重击 · 10 Essential Hit 10'

        def render_with_bus_clips(signal, selected):
            if selected is None:
                count = 3 if effect[0].GetProperty('AudioVolume') < 0 else 17
                start = self.sample(13)
                signal[start:start+count, 1] = 1.
            return signal

        def proposal(events, *args):
            event = events[0]
            event.receipt['proposal'] = {'expected_sample_peak_dbfs': -4.9}
            return [(event, -1.9)]

        self.render_final = render_with_bus_clips
        with patch.object(meter, '_gain_proposals', side_effect=proposal):
            report = self.calibrate([effect])
        self.assertEqual(report['status'], 'needs_review')
        self.assertEqual(report['initial_mix']['full_scale_sample_values'], 17)
        self.assertEqual(report['final_mix']['full_scale_sample_values'], 3)
        self.assertEqual(report['retained_measurement'], 'verification')
        self.assertEqual(report['gain_changes'], 1)
        self.assertAlmostEqual(effect[2]['sfx_native_peak_dbfs'], -4.9, places=4)
        self.assertEqual(effect[1]['metered_gain_db'], -1.9)
        self.assertEqual(report['review_issues'][0]['frame'], 13)
        self.assertIn('A2 重击 · 10 Essential Hit 10', report['review_issues'][0]['note'])

    def test_true_peak_overage_is_reviewable_with_no_clipped_samples(self):
        effect = self.item('new', 2, 12, 7, .98)
        with patch.object(meter, '_gain_proposals', return_value=[]):
            report = self.calibrate([effect])
        self.assertEqual(report['status'], 'needs_review')
        self.assertEqual(report['final_mix']['full_scale_sample_values'], 0)
        self.assertGreater(report['final_mix']['true_peak_dbtp'], meter.BUS_HEADROOM_DBTP)
        self.assertEqual(report['review_issues'][0]['title'], '全混音峰值超出余量')

    def test_silent_solo_is_a_located_review_issue(self):
        effect = self.item('silent', 2, 12, 7, 0.)
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'needs_review')
        self.assertIsNone(effect[2]['sfx_native_peak_dbfs'])
        self.assertEqual(report['review_issues'][0]['frame'], 12)
        self.assertIn('未测到可用信号', report['review_issues'][0]['note'])

    def test_missing_measurement_preset_can_be_reviewed_without_writing_gain(self):
        effect = self.item('new', 2, 12, 7, .45)
        self.project.LoadRenderPreset.return_value = False
        report = self.calibrate([effect])
        self.assertEqual(report['status'], 'unverified')
        self.assertIn('无法载入达芬奇音频渲染预设', report['reason'])
        self.assertEqual(self.calls, [])
        effect[0].SetProperty.assert_not_called()

    def test_native_clip_write_error_stays_hard(self):
        effect = self.item('new', 2, 12, 7, .45)
        with patch.object(meter, 'apply_audio_gain', side_effect=[RuntimeError('增益写入失败'), None]):
            with self.assertRaisesRegex(RuntimeError, '增益写入失败'):
                self.calibrate([effect])
        self.assertEqual(effect[1]['gain_db'], 0.)

    def test_cancellation_during_verification_restores_gain(self):
        effect = self.item('new', 2, 12, 7, .45)

        def interrupt(signal, selected):
            if effect[0].GetProperty('AudioVolume') > .1:
                raise CancelledError('cancelled during second render')
            return signal

        self.render_final = interrupt
        with self.assertRaises(CancelledError):
            self.calibrate([effect])
        self.assertEqual(effect[0].GetProperty('AudioVolume'), 0.)
        self.assertEqual(effect[1]['gain_db'], 0.)

    def test_delivery_recovery_error_rolls_back_even_after_safe_mix_verification(self):
        effect = self.item('new', 2, 12, 7, .45)
        delivery = self.delivery

        @contextmanager
        def failed_cleanup(*args, **kwargs):
            with delivery(*args, **kwargs) as context:
                yield context
                raise IsolatedAudioRecoveryError('渲染队列与提取前不符')

        with patch.object(self, 'delivery', failed_cleanup):
            with self.assertRaisesRegex(IsolatedAudioRecoveryError, '渲染队列'):
                self.calibrate([effect])
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(effect[0].GetProperty('AudioVolume'), 0.)
        self.assertEqual(effect[1]['gain_db'], 0.)

    def test_legacy_only_does_not_render(self):
        report = self.calibrate([self.item('old', 2, 12, 7, .15, new=False)])
        self.assertEqual(report, dict(status='no_new_sfx', events=[]))
        self.assertEqual(self.calls, [])
