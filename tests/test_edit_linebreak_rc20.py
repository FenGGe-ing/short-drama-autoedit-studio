"""Offline tests for the automatic editor's own caption and speech paths."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import subtitle_timeline as timeline
from subtitle_language.linebreak_engine import segment_timed_tokens, visual_char_len
from subtitle_language.script_display import _script


def timed(text, step=4, gap_at=None, gap=0):
    rows = []
    for i, ch in enumerate(text):
        start = i * step + (gap if gap_at is not None and i >= gap_at else 0)
        rows.append(dict(text=ch, start_sec=start / 25, end_sec=(start + step) / 25))
    return rows


class EditLineBreak(unittest.TestCase):
    question = "您最后拿到手里的一共是多少钱"

    def layout(self, tokens, width=9, **kw):
        cues = segment_timed_tokens(tokens, 25, max_visual_chars=width, **kw)
        self.assertEqual("".join(c["text"] for c in cues), "".join(t["text"] for t in tokens))
        self.assertTrue(all(0 <= c["start_frame"] < c["end_frame"] and
                            0 < visual_char_len(c["text"]) <= width for c in cues))
        self.assertTrue(all(a["end_frame"] <= b["start_frame"] for a, b in zip(cues, cues[1:])))
        return [c["text"] for c in cues]

    def test_observed_word_clock_moves_only_the_shared_display_frame(self):
        times = (4.32, 4.4, 4.48, 4.64, 4.72, 4.8, 5.04, 5.12, 5.2, 5.28, 5.36, 5.52, 5.6, 5.68, 5.92)
        chars = tuple(timeline.Character(ch, a, b, i, i) for i, (ch, a, b) in
                      enumerate(zip(self.question, times[:-1], times[1:], strict=True)))
        u = timeline.Utterance(2, chars, {}, (), tuple(self.question), script_layout=True)
        cut = dict(path="sample", source_in_s=0., record_start_s=26.04, record_length_frames=451)
        args = (u, (103, 154), cut, [(4.31, 5.9)], 25, ())
        for width in (11, 12):
            with self.subTest(width=width):
                display = timeline._segment(*args, width)
                stable = timeline._segment(*args, width, editorial=True)
                self.assertEqual([(c["start_s"], c["end_s"], c["text"]) for c in display], [
                    (30.32, 31.24, "您最后拿到手里的"), (31.24, 32.08, "一共是多少钱")])
                self.assertEqual([(c["start_s"], c["end_s"], c["text"]) for c in stable], [
                    (30.32, 31.56, "您最后拿到手里的一共是"), (31.56, 32.08, "多少钱")])
                self.assertEqual([c["source_seconds"] for c in display], [[4.32, 5.2], [5.2, 5.92]])
                self.assertEqual(display[0]["speech_end_frame"], 781)
                self.assertEqual(display[1]["speech_start_frame"], 781)
                self.assertTrue(all(c["line"] == 2 and c["source"] == "sample" for c in display))

    def test_complete_quantity_predicates_at_narrow_width(self):
        for action, amount in [
            ("这周收到的", "总共有几张票"), ("今天卖掉的", "总计是多少元"),
            ("今年运来的", "合计有多少箱"), ("他最后留下的", "究竟是几份"),
            ("你们实际发放的", "一共多少份"), ("刚才送到院里的", "统共有多少箱"),
            ("昨晚实际交付的", "一共是四百三十元"), ("您最后收到的", "一共是12345元"),
        ]:
            text = action + amount
            with self.subTest(text=text):
                locks = _script(text)[3]
                self.assertEqual(self.layout(timed(text), atomic_boundaries=locks,
                                             script_layout=True, timeline_frames=4 * len(text)),
                                 [action, amount])

    def test_no_blanket_permission_to_end_on_possessive_particle(self):
        for text in ("最新印刷的总计一栏写错了三个字", "我编写的累计数据只有三页",
                     "那个仓库里的合计数量加错了", "这是你赶着写的总计三栏"):
            with self.subTest(text=text):
                self.assertFalse(any(c.endswith("的") for c in self.layout(timed(text))))

    def test_spoken_breaks_and_explicit_boundaries_win(self):
        for gap in (4, 14):
            cues = segment_timed_tokens(timed(self.question, gap_at=11, gap=gap), 25, max_visual_chars=12)
            self.assertEqual([c["text"] for c in cues], ["您最后拿到手里的一共是", "多少钱"])
            if gap == 14:
                self.assertEqual(cues[1]["start_frame"] - cues[0]["end_frame"], 14)
        for options in (dict(hotwords=["里的一共"]), dict(atomic_boundaries=iter([8])),
                        dict(sentence_breaks={11: 3}, script_layout=True), dict(preferred_breaks=[11]),
                        dict(speech_islands=[(0., 1.23), (1.31, 2.24)])):
            with self.subTest(options=options):
                self.assertEqual(self.layout(timed(self.question), **options),
                                 ["您最后拿到", "手里的一共是多少钱"])

    def test_interpolated_zero_or_overlapping_time_cannot_create_a_boundary(self):
        for index, duration in ((7, 0), (8, 0), (7, .2)):
            rows = timed(self.question)
            rows[index]["end_sec"] = rows[index]["start_sec"] + duration
            self.assertEqual(self.layout(rows), ["您最后拿到", "手里的一共是多少钱"])
        self.assertEqual(self.layout([dict(text=self.question, start_sec=0., end_sec=2.24)]),
                         ["您最后拿到", "手里的一共是多少钱"])

    def test_no_new_cue_short_flash_or_wider_line(self):
        self.assertEqual(self.layout(timed(self.question), width=14), [self.question])
        self.assertEqual(self.layout(timed(self.question), width=7),
                         ["您最后拿到", "手里的一共是", "多少钱"])
        self.assertEqual(self.layout(timed("您买的一共是三件衣服"), timeline_frames=40),
                         ["您买的一共是", "三件衣服"])
        rows = timed("这周收到的总共有几张票")
        self.assertEqual(self.layout(rows, min_frames=21), ["这周收到的总共有", "几张票"])

    def test_quantities_and_phone_numbers_remain_indivisible(self):
        for action, digits in (("我刚才告诉您的号码是", "13912345678"),
                               ("我刚才给你报的号码是", "幺三九二零八"),
                               ("这批货一共要付", "一百九十三万三千两百元")):
            text = action + digits
            with self.subTest(digits=digits):
                self.assertTrue(any(digits in s for s in self.layout(
                    timed(text), width=11, atomic_boundaries=_script(text)[3], script_layout=True)))

    def test_spoken_digit_needs_number_context_room_and_a_free_boundary(self):
        text = "我刚才给你报的号码是幺三九二零八"
        unchanged = ["我刚才给你报的号码是幺", "三九二零八"]
        for options in (dict(editorial=True), dict(atomic_boundaries=[10]), dict(sentence_breaks={11: 3})):
            self.assertEqual(self.layout(timed(text), width=11, **options), unchanged)
        self.assertEqual(self.layout(timed(text, gap_at=11, gap=14), width=11), unchanged)
        self.assertEqual(self.layout(timed(text + "七六五四〇一"), width=11),
                         [unchanged[0], unchanged[1] + "七六五四〇一"])
        self.assertEqual(self.layout(timed("他告诉我说他家老幺三天前走了"), width=11),
                         ["他告诉我说他家老幺", "三天前走了"])


if __name__ == "__main__":
    unittest.main()
