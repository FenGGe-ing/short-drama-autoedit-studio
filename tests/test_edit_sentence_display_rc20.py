"""Word clocks, cue width and natural Chinese boundaries in the automatic editor."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from subtitle_language.linebreak_engine import segment_timed_tokens, visual_char_len


def layout(text, intervals, marks=None, **options):
    tokens = [dict(text=c, start_sec=a / 25, end_sec=b / 25)
              for c, (a, b) in zip(text, intervals, strict=True)]
    args = dict(script_layout=True, max_visual_chars=11, sentence_breaks=marks,
                preferred_breaks=marks or (), timeline_frames=intervals[-1][1])
    rows = segment_timed_tokens(tokens, 25, **{**args, **options})
    return [(r["text"], r["start_frame"], r["end_frame"]) for r in rows]


class TimedDisplay(unittest.TestCase):
    def enumeration(self, left="别再自己垫付费用", label="第四", after="明天先把这些账目算清",
                    gap=8, breath=6, **options):
        text = left + label + after
        a, b = len(left), len(left + label)
        start = [3 * i + gap * (i >= a) + breath * (i >= b) for i in range(len(text))]
        return layout(text, [(t, t + 3) for t in start], {a: 2, b: 3}, **options)

    def test_honour_a_sentence_stop_when_template_reflow_strands_an_ordinal(self):
        for left, label, right in [("不许动不动就掏钱", "第三", "要是陆氏的药再出问题"),
                                   ("别再自己垫付费用", "第四", "明天先把这些账目算清")]:
            with self.subTest(label=label):
                self.assertEqual(self.enumeration(left, label, right),
                                 [(left, 0, 24), (label, 31, 44), (right, 44, 74)])
                self.assertEqual(self.enumeration(left, label, right, max_visual_chars=12),
                                 [(left, 0, 24), (label + right, 32, 74)])
                self.assertEqual(self.enumeration(left, label, right, editorial=True),
                                 [(left + label, 0, 44), (right, 44, 74)])

    def test_no_new_orphan_when_intervals_or_word_boundaries_disagree(self):
        for options in (dict(hotwords=["用第四"]), dict(atomic_boundaries=[8]),
                        dict(script_layout=False), dict(min_frames=16), dict(gap=4),
                        dict(breath=3), dict(label="现在")):
            with self.subTest(options=options):
                rows = self.enumeration(**options)
                self.assertTrue(all(visual_char_len(text) >= 3 for text, _, _ in rows))

    def test_true_pause_with_a_shared_syllable_respects_minimum_and_outer_frames(self):
        text = "今天应该有人在门口等车等会儿镜头往下挪谁的手"
        times = [(i * 2, i * 2 + 2) for i in range(11)]
        times += [(22, 24), (26, 28), (26, 28), (34, 36), (36, 38), (38, 40),
                  (40, 44), (44, 48), (50, 54), (54, 56), (56, 58)]
        options = dict(marks={11: 2, 14: 2, 19: 2}, atomic_boundaries=[13])
        self.assertEqual(layout(text, times, **options), [
            ("今天应该有人在门口等车", 0, 22), ("等会儿", 22, 35), ("镜头往下挪谁的手", 35, 58)])
        self.assertEqual(layout(text, times, min_frames=14, **options)[-1],
                         ("等会儿镜头往下挪谁的手", 22, 58))

    def each(self, noun="条", **options):
        points = (0, 2, 4, 8, 12, 16, 18, 22, 24, 26, 30, 34, 36)
        return layout("我要是说每一" + noun + "都不合适呢", list(zip(points, points[1:])), **options)

    def test_keep_quantifier_together_before_predicate(self):
        for noun in "条本张位件户天步":
            with self.subTest(noun=noun):
                self.assertEqual(self.each(noun), [("我要是说每一" + noun, 0, 22), ("都不合适呢", 22, 36)])
                self.assertEqual(len(self.each(noun, max_visual_chars=12)), 1)

    def test_each_defers_to_acoustic_or_lexical_evidence_and_editorial_mode(self):
        for options in (dict(editorial=True), dict(script_layout=False),
                        dict(atomic_boundaries=[7]), dict(preferred_breaks=[5]),
                        dict(min_frames=15), dict(speech_islands=[(0., .83), (.87, 1.44)])):
            with self.subTest(options=options):
                self.assertEqual(self.each(**options), [("我要是说每", 0, 16), ("一条都不合适呢", 16, 36)])


if __name__ == "__main__":
    unittest.main()
