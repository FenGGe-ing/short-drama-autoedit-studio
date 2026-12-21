"""Short stereo regressions for independent peaks inside overlapping render guards."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sfx_native_meter as fixture
from audio_mix_preview import BUS_HEADROOM_DBTP, metered_effect_gain


class IndependentPeakTests(unittest.TestCase):
    def setUp(self):
        # Reuse the existing PCM24 render simulator, without opening a project.
        self.scene = fixture.NativeEffectMeterTests()
        self.scene.setUp()
        self.addCleanup(self.scene.doCleanups)

    def test_both_clipped_attacks_in_neighboring_guards_are_corrected(self):
        scene = self.scene
        left = scene.item('first', 2, 10, 4, .85)
        right = scene.item('second', 2, 15, 4, .85)
        scene.item('speech-a', 1, 10, 4, .34, new=False)
        scene.item('speech-b', 1, 15, 4, .34, new=False)
        report = scene.calibrate([left, right])
        self.assertGreater(report['initial_mix']['full_scale_sample_values'], 0)
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['gain_changes'], 2)
        self.assertEqual(report['final_mix']['full_scale_sample_values'], 0)
        self.assertLessEqual(report['final_mix']['true_peak_dbtp'], BUS_HEADROOM_DBTP)
        self.assertEqual(len(scene.calls), 6)  # original and verification, no extra render cycle
        for event in report['events']:
            self.assertGreaterEqual(event['final']['sample_peak_dbfs'], -5.)
            self.assertIsNone(event['proposal']['expected_window_true_peak_dbtp'])
        self.assertIn('unaffected_peak_dbtp', report['events'][0]['proposal'])

    def test_channel_disjoint_overloads_are_corrected_without_clipping(self):
        scene = self.scene
        items = []
        for ch, name in enumerate(('left', 'right')):
            items.append(scene.item(name, ch + 2, 12, 5, .64))
            scene.item('bed-' + name, 1, 12, 5, .34, new=False)
            for key in (name, 'bed-' + name):
                scene.signals[key][1][:, 1 - ch] = 0.
        report = scene.calibrate(items)
        self.assertGreater(report['initial_mix']['true_peak_dbtp'], BUS_HEADROOM_DBTP)
        self.assertEqual(report['initial_mix']['full_scale_sample_values'], 0)
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['gain_changes'], 2)
        self.assertLessEqual(report['final_mix']['true_peak_dbtp'], BUS_HEADROOM_DBTP)
        proposal = report['events'][0]['proposal']
        self.assertIsNone(proposal['expected_window_true_peak_dbtp'])
        self.assertLessEqual(proposal['expected_affected_true_peak_dbtp'], BUS_HEADROOM_DBTP)
        self.assertGreater(proposal['unaffected_peak_dbtp'], BUS_HEADROOM_DBTP)

    def test_unrelated_clipping_does_not_turn_down_a_safe_event_or_get_certified(self):
        scene = self.scene
        # In range but below the nominal target. Trying to turn it up would
        # force a redundant full render and rollback for the unrelated clip.
        event = scene.item('safe', 2, 10, 4, 10 ** (-4 / 20))
        original = scene.item('old', 1, 15, 4, 1.2, new=False)
        report = scene.calibrate([event])
        self.assertEqual(report['status'], 'needs_review')
        self.assertGreater(report['final_mix']['full_scale_sample_values'], 0)
        self.assertEqual(report['gain_changes'], 0)
        self.assertEqual(len(scene.calls), 2)
        event[0].SetProperty.assert_not_called()
        original[0].SetProperty.assert_not_called()

    def test_an_unrelated_peak_does_not_excuse_an_unsafe_active_sample(self):
        base = np.zeros((1024, 2))
        effect = np.zeros_like(base)
        base[320, 0] = .98
        base[320, 1] = .5
        effect[320, 1] = .6
        with self.assertRaisesRegex(ValueError, '没有可满足'):
            metered_effect_gain(base, effect, native_proposal=True, return_receipt=True)

    def test_new_placement_still_rejects_an_overload_in_a_silent_channel(self):
        base = np.zeros((1024, 2))
        effect = np.zeros_like(base)
        base[320, 0] = .98
        effect[320, 1] = .6
        with self.assertRaisesRegex(ValueError, '音效未覆盖处'):
            metered_effect_gain(base, effect, current_gain_db=0.)


if __name__ == '__main__':
    unittest.main()
