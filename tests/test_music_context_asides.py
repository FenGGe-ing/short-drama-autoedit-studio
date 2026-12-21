"""A playful explanation can change the score without adding a musical entrance."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
from music_arrangement import continuous_windows
from music_sections import LABELS, score_resolved_asides


def section(start, stop, kind, line):
    return dict(start_frame=start, end_frame=stop, trigger_line=line, kind=kind, score_kind=kind,
                intensity=1, scene='花园', score=True, carry=False, phase='', decision_source='local_model',
                reason='情境判断')


class ResolvedAsideTests(unittest.TestCase):
    def setUp(self):
        self.rows = [section(0, 480, 'light', 1), section(480, 800, 'warmth', 2),
                     section(800, 1380, 'suspense', 3), section(1380, 1450, 'warmth', 7),
                     section(1450, 1620, 'light', 8)]
        turns = [('甲（轻松）', '去散步吧', ''), ('乙（宠溺）', '闭上眼睛', ''),
                 ('甲OS（困惑）', '他藏了什么', ''), ('乙（含笑）', '给你的', '乙捧出一束花。'),
                 ('甲（惊喜）', '你自己种的', ''), ('乙（轻松）', '院子里还有一片', ''),
                 ('乙（亲切）', '陪我去看看吧', ''), ('甲OS（打趣）', '还挺会讨人开心', '')]
        self.lines = [dict(scene='花园', speaker=s, text=t, action_before=a) for s, t, a in turns]
        self.cues = [dict(line=i+1, text=turns[i][1], start_s=at/25, end_s=(at+36)/25)
                     for i, at in enumerate((20, 480, 800, 882, 980, 1125, 1380, 1450))]

    def plan(self, *, reject=False, marker=False):
        windows = continuous_windows(self.rows, self.cues, 32, [dict(frame=800)] if marker else [])
        original = deepcopy((windows, self.rows))
        score_resolved_asides(windows, self.rows, self.lines, self.cues, [])
        if reject:
            self.assertEqual((windows, self.rows), original)
        return windows, original[0]

    def test_explained_thought_changes_only_the_intended_window_and_preserves_the_cut(self):
        windows, previous = self.plan()
        self.assertEqual([w['kind'] for w in previous], ['light', 'warmth', 'suspense'])
        self.assertEqual([w['kind'] for w in windows], ['light', 'warmth', 'light'])
        self.assertEqual(previous[:-1], windows[:-1])
        for key in ('start_frame', 'render_start', 'end_frame', 'render_end', 'trigger_line', 'section_indexes'):
            self.assertEqual(windows[-1][key], previous[-1][key])
        self.assertEqual(self.rows[2]['kind'], 'suspense')
        self.assertEqual(self.rows[2]['score_kind'], 'light')
        self.assertEqual(self.rows[2]['score_label'], LABELS['light'])
        self.assertEqual(windows[-1]['score_label'], LABELS['light'])
        self.assertEqual(self.rows[2]['reason'], '情境判断')
        self.assertEqual(windows[-1]['reason'], self.rows[2]['score_reason'])
        self.assertEqual([(s['kind'], s['narrative_kind']) for s in windows[-1]['section_shape']],
                         [('warmth','warmth'), ('light','suspense'), ('warmth','warmth'), ('light','light')])

    def test_real_threat_private_investigation_or_false_smile_remain_tense(self):
        for words, action in [('再敢开口就别怪我不客气', '乙捧出一束花。'), ('先别惊动他们', '乙打开抽屉。'),
                              ('慢慢看', '乙递过一张偷拍照片。'), ('别动', '乙掏出一把刀。'),
                              ('喜欢吗', '乙掩饰眼底的寒意，取出礼盒。')]:
            with self.subTest(words=words):
                self.cues[3]['text'] = words
                self.lines[3]['action_before'] = action
                self.plan(reject=True)

    def test_requires_a_concrete_answer_sustained_warmth_and_reciprocal_resolution(self):
        for index, override in [(2, dict(speaker='甲（困惑）')), (3, dict(action_before='走近。')),
                                (3, dict(speaker='乙（严肃）')), (5, dict(speaker='乙（平静）')),
                                (7, dict(speaker='乙OS（打趣）')), (7, dict(speaker='甲OS（沉思）')),
                                (7, dict(scene='街道'))]:
            with self.subTest(index=index, override=override):
                original = self.lines[index]
                self.lines[index] = dict(original, **override)
                self.plan(reject=True)
                self.lines[index] = original
        self.cues[3]['evidence'] = 'caption_only'
        self.plan(reject=True)

    def test_grounded_stakes_stronger_tension_and_marked_entrances_are_protected(self):
        self.plan(reject=True, marker=True)
        for index, override in [(2, dict(phase='undercurrent')), (2, dict(intensity=2)),
                                (2, dict(decision_source='retained_evidence')), (1, dict(scene='室外')),
                                (3, dict(kind='menace', score_kind='menace')), (4, dict(score=False))]:
            with self.subTest(index=index, override=override):
                original = self.rows[index]
                self.rows[index] = dict(original, **override)
                self.plan(reject=True)
                self.rows[index] = original


if __name__ == '__main__':
    unittest.main()
