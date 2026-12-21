"""Only a measured hard drop after speech can receive a standalone source ending."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
import wave

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]/'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE/'resolve_components/scripts')]
from audio_track_contract import expected_names, new_plan
from audio_mix_preview import _clip_level
from native import clips
from native.state import native_audio_plan
from score_evidence import _audio_spec, _direct, RecordClock
from source_cut_fades import soften_cuts


class CutFadeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = []
        self.cuts = []
        for position, value in enumerate((8000, 40)):
            path = Path(temp.name)/f'{position}.wav'
            with wave.open(str(path), 'wb') as out:
                out.setparams((1, 2, 16000, 0, 'NONE', ''))
                out.writeframes(np.full(32000, value, dtype='<i2').tobytes())
            self.raw.append(dict(path=str(path), wav=path, units=[('字', .18, .6)]))
            self.cuts.append(dict(path=str(path), source_in_s=0., source_out_s=1., has_audio=True,
                                  record_start_s=float(position), record_length_frames=25, gain_db=-1.))

    def test_measured_drop_is_editable_but_does_not_move_clip_or_change_gain(self):
        before = deepcopy(self.cuts)
        report = {}
        soften_cuts(self.cuts, self.raw, report)
        self.assertEqual(report['source_cut_fades'][0]['cut_frame'], 25)
        self.assertEqual(self.cuts[0], dict(before[0], source_cut_fade_out=3,
                                            native_fades=dict(fade_in=0, fade_out=3)))
        self.assertEqual(self.cuts[1], before[1])
        plan = new_plan(dict(segments=before, dialogue_segments=self.cuts, audio=[], timeline_frames=50), False)
        self.assertEqual(new_plan(plan, False), plan)
        facts = {clips.file_key(s['path']): dict(start=0, out=50, fps=25) for s in before}
        rows, _, _, _ = clips.add_rows(plan, facts)
        evidence = native_audio_plan(rows)
        self.assertEqual(evidence['transitions'], [])
        self.assertEqual([r['track_index'] for r in evidence['items']], [1, 1])
        self.assertEqual(evidence['items'][0]['native_fades'], dict(fade_in=0, fade_out=3))
        level = _clip_level(self.cuts[0], 0, 25, 21, 4*1920, 1920, 0.)[:, 0]
        self.assertEqual((level[0], level[1920], level[-1]), (1., 1., 0.))
        self.assertTrue(np.all(np.diff(level) <= 0))

    def test_word_guard_even_at_the_end_of_a_clip(self):
        for word_end, expected in [(.99, 0), (1.01, 0), (.9, 0), (.86, 1), (.81, 2), (.78, 3)]:
            raw = [dict(self.raw[0], units=[('呀', .72, word_end)]), self.raw[1]]
            cuts = deepcopy(self.cuts)
            soften_cuts(cuts, raw, {})
            self.assertEqual(cuts[0].get('source_cut_fade_out', 0), expected)

    def test_a_decaying_audible_tail_gets_only_a_short_finish(self):
        from unittest.mock import patch
        for after, expected in [(-49., 2), (-38., 0)]:
            cuts = deepcopy(self.cuts)
            with patch('source_cut_fades._levels', side_effect=[np.array([-24., -29., -34.]),
                                                               np.array([after, after])]):
                soften_cuts(cuts, self.raw, {})
            self.assertEqual(cuts[0].get('source_cut_fade_out', 0), expected)

    def test_already_quiet_continuous_or_uncertain_audio_is_untouched(self):
        for first, second, raw in [
            ({}, {}, self.raw[:1]),
            ({}, {}, [dict(self.raw[0], wav=self.raw[1]['wav']), self.raw[1]]),
            ({}, {}, [self.raw[0], dict(self.raw[1], wav=self.raw[0]['wav'])]),
            (dict(voice_isolation={'enabled': True}), {}, self.raw),
            (dict(native_fades={'fade_in': 2, 'fade_out': 0}), {}, self.raw),
            ({}, dict(transition_in={'kind': 'crossfade'}), self.raw),
            ({}, dict(record_start_s=1.4), self.raw),
            ({}, dict(path=self.cuts[0]['path'],source_in_s=1.), self.raw),
            ({}, {}, [dict(self.raw[0], wav='missing.wav'), self.raw[1]]),
            ({}, {}, [dict(self.raw[0], units=[('不完整',1.)]), self.raw[1]]),
        ]:
            cuts = [dict(self.cuts[0], **first), dict(self.cuts[1], **second)]
            before = deepcopy(cuts)
            soften_cuts(cuts, raw, {})
            self.assertEqual(cuts, before)

    def test_unverified_or_mismatched_single_sided_fade_is_rejected(self):
        soften_cuts(self.cuts, self.raw, {})
        for mark, fade in [(None, 2), (4, 4), (2, 1), (True, 1), (0, 0), (1, -1)]:
            row = dict(self.cuts[0], source_cut_fade_out=mark, native_fades=dict(fade_in=0,fade_out=fade))
            if mark is None:
                del row['source_cut_fade_out']
            with self.assertRaises(ValueError):
                new_plan(dict(dialogue_segments=[row]), False)
        plan = new_plan(dict(dialogue_segments=self.cuts), False)
        plan['dialogue_segments'][0]['native_fades']['fade_out'] = 0
        with self.assertRaises(ValueError):
            expected_names(plan, False)

    def test_rescoring_reads_only_reproducible_fade_without_a_reference_render(self):
        clock = RecordClock(120, 200, Fraction(25))
        item = dict(path=self.raw[0]['path'], uid='a', start=125, end=150, speed=100,
                    source=dict(start=0, out=50, fps=25, media_kind='video'), source_in=0, source_out=24,
                    gain=-1, fades=dict(fade_in=0, fade_out=3))
        direct = _direct(item, clock, picture=False)
        self.assertIsNotNone(direct)
        spec = _audio_spec(item, clock, direct)
        self.assertEqual(spec['native_fades'], item['fades'])
        for change in (dict(fades=dict(fade_in=0, fade_out=4)),dict(fades=dict(fade_in=1, fade_out=2)),
                       dict(transitions=True),dict(start=119, end=144),dict(isolation={'enabled': True})):
            self.assertIsNone(_direct(dict(item, **change), clock, picture=False))


if __name__ == '__main__':
    unittest.main()
