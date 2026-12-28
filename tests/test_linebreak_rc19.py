"""Text and frame-only regressions for the portable subtitle segmenter."""

from itertools import accumulate
from pathlib import Path
from random import Random
import sys
from types import ModuleType
import unittest


# Keep the repository copy isolated from resolve_kit imported by other suites.
_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"
for _name, _subdir in (("_rc19_breaks", ""), ("_rc19_breaks.core", "core"), ("_rc19_breaks.engines", "engines")):
    _package = sys.modules[_name] = ModuleType(_name)
    _package.__path__ = [str(_base / _subdir)]

from _rc19_breaks.core.linebreak_engine import clean_subtitle_text, segment_timed_tokens, visual_char_len


def timed(text, step=4, fps=25, first=0):
    return [dict(text=ch, start_sec=(first + i * step) / fps, end_sec=(first + (i + 1) * step) / fps)
            for i, ch in enumerate(text)]


class LinebreakRC19(unittest.TestCase):
    def check(self, tokens, *, frames=None, width=9, fps=25, turns=(), **kwargs):
        if frames is None:
            frames = round(tokens[-1]["end_sec"] * fps) + 13
        rows = segment_timed_tokens(
            tokens, fps, speaker_breaks=turns, max_visual_chars=width, timeline_frames=frames, **kwargs,
        )
        text = "".join(clean_subtitle_text(t["text"]) for t in tokens)
        self.assertEqual("".join(r["text"] for r in rows), text)
        self.assertTrue(all(0 <= r["start_frame"] < r["end_frame"] <= frames for r in rows))
        self.assertTrue(all(a["end_frame"] <= b["start_frame"] for a, b in zip(rows, rows[1:])))
        self.assertTrue(all(0 < visual_char_len(r["text"]) <= width for r in rows))
        cuts = set(accumulate(len(r["text"]) for r in rows))
        self.assertTrue({i for i in turns if type(i) is int and 0 < i < len(text)} <= cuts)
        return rows

    def test_verified_speaker_break_wins_over_hotword_and_bad_times(self):
        a, b = "你咋知道的", "我知道咋了"
        t = timed(a + b)
        t[len(a)]["end_sec"] = t[len(a)]["start_sec"]
        rows = self.check(t, turns=[0, True, -1, 5.5, "5", len(a), len(a + b)], hotwords=["的我"])
        self.assertEqual([r["text"] for r in rows], [a, b])
        self.assertEqual(rows[1]["start_frame"], 20)

    def test_turns_do_not_lose_short_replies_or_move_punctuation(self):
        t = timed("好！谁去？我去。", step=2)
        rows = self.check(t, turns=[1, 3], frames=15)
        self.assertEqual([r["text"] for r in rows], ["好", "谁去", "我去"])
        rows = self.check(timed("好我们走吧"), sentence_ends=[1])
        self.assertEqual([r["text"] for r in rows], ["好我们走吧"])

    def test_never_project_a_short_timing_hole_across_real_silence(self):
        t = timed("说完") + timed("了", first=23) + timed("你来吧", first=29)
        t[2]["end_sec"] = t[2]["start_sec"]
        for islands, together in [
            ([(0, .96), (1.16, 1.64)], True),
            ([(0, .35), (.40, .6), (.68, .76), (.8, .96), (1.16, 1.64)], True),
            ([(0, .32), (.92, .96), (1.16, 1.64)], False),
        ]:
            with self.subTest(islands=islands):
                rows = self.check(t, turns=[3], speech_islands=islands)
                self.assertEqual(rows[0]["text"], "说完了" if together else "说完")
        t.insert(2, {"text": "||[PAUSE]||"})
        self.assertEqual(self.check(t, turns=[3], speech_islands=[(0, .96)])[0]["text"], "说完")

    def test_zero_time_at_exclusive_end_uses_preceding_silence(self):
        t = timed("别客气") + [dict(text="好", start_sec=2., end_sec=2.)]
        rows = self.check(t, frames=50, turns=[3])
        self.assertEqual(rows[-1], {"text": "好", "start_frame": 37, "end_frame": 50})

    def test_long_syllable_cannot_invent_pause_at_its_onset(self):
        t = timed("请你下来")
        t[2]["end_sec"] = t[2]["start_sec"]
        t[3].update(start_sec=t[2]["start_sec"], end_sec=2.8)
        rows = self.check(t, speech_islands=[(0., .45), (.6, .9), (1.6, 2.8)])
        self.assertEqual([r["text"] for r in rows], ["请你下来"])

    def test_sentence_end_and_phrases_survive_fast_reading(self):
        text = "听说你昨晚跟媳妇散了你出海"
        rows = self.check(timed(text), sentence_ends=[10])
        self.assertEqual([r["text"] for r in rows], ["听说你昨晚", "跟媳妇散了", "你出海"])
        self.assertTrue(all(r["end_frame"] - r["start_frame"] >= 13 for r in rows))

    def test_sentence_can_borrow_a_quiet_frame_without_stranding_a_classifier(self):
        first = "你猜怎么着"
        second = "赶明儿就能娶个天仙回来"
        t = timed(first)
        starts = [22, 24, 28, 28, 32, 34, 38, 40, 44, 50, 54, 60]
        t.extend(dict(text=ch, start_sec=a / 25, end_sec=b / 25)
                 for ch, a, b in zip(second, starts, starts[1:]))
        rows = self.check(t, sentence_ends=[len(first)])
        self.assertEqual([r["text"] for r in rows], [first, "赶明儿就能", "娶个天仙回来"])
        self.assertEqual(rows[1]["start_frame"], 21)
        self.assertTrue(all(r["end_frame"] - r["start_frame"] >= 13 for r in rows))

    def test_sentence_marks_cannot_override_an_unrelated_whole_word(self):
        text = "赶紧把这份文件交到总经办"
        boundary = text.index("经")
        rows = self.check(timed(text), hotwords=["总经办"], sentence_ends=[boundary],
                          sentence_breaks={boundary: 2}, script_breaks=[boundary])
        self.assertTrue(any("总经办" in row["text"] for row in rows))

    def test_residual_two_frames_come_only_from_a_contiguous_neighbor(self):
        first, second = "那是我们", "集团的技术一把手"
        options = {"hotwords": [first, second]}
        tokens = timed(first, step=2, first=3) + timed(second, step=3, first=11)
        rows = self.check(tokens, frames=35, **options)
        self.assertEqual(rows, [
            {"text": first, "start_frame": 0, "end_frame": 13},
            {"text": second, "start_frame": 13, "end_frame": 35},
        ])
        for boundary in ({"turns": [4]}, {"sentence_ends": [4]}):
            with self.subTest(boundary=boundary):
                rows = self.check(tokens, frames=35, **options, **boundary)
                self.assertEqual(rows[0]["end_frame"], 11)
                self.assertEqual(rows[1]["start_frame"], 11)
        # Unsolvable pairs retain their original timing, with no partial
        # transfer or dropping of the rushed line.
        rows = self.check(tokens, frames=25, **options)
        self.assertEqual(rows[0]["end_frame"], 11)
        self.assertEqual(rows[1]["start_frame"], 11)

    def test_spare_frames_on_the_left_only_move_the_short_cue(self):
        words = ["欢迎回来", "我知道了", "明天再说"]
        tokens = timed(words[0], step=5) + timed(words[1], step=3, first=20) + timed(words[2], first=32)
        rows = self.check(tokens, frames=48, width=4, hotwords=words, turns=[8])
        self.assertEqual([(r["start_frame"], r["end_frame"]) for r in rows], [(0, 19), (19, 32), (32, 48)])

    def test_long_exclamation_has_an_onset_and_a_rapid_one_stays_attached(self):
        for duration, separate in ((16, True), (4, False)):
            with self.subTest(duration=duration):
                t = timed("啊", step=duration) + timed("赵医生您来了", first=duration + 4)
                rows = self.check(t, hotwords=["赵医生"], sentence_breaks={1: 3, 4: 3}, script_breaks=[4])
                self.assertEqual(rows[0]["text"] == "啊", separate)
                if separate:
                    self.assertEqual(rows[1]["text"], "赵医生您来了")
                    self.assertEqual(rows[1]["start_frame"], duration + 4)

    def test_particles_and_objects_generalize_beyond_one_script(self):
        for first, second in [
            ("他连个洗裤衩的", "都找不着"), ("他连个收衣服的", "都请不起"),
            ("那丑八怪", "抱床被子干啥"), ("一大早就出门", "替我拿信"),
            ("你缺个媳妇儿", "替你管家"), ("我连她的手", "都没摸着过"),
            ("送来一封信", "你怎么知道的"),
        ]:
            with self.subTest(first=first):
                marks = [len(first)] if first == "送来一封信" else []
                rows = self.check(timed(first + second), sentence_ends=marks)
                self.assertEqual([r["text"] for r in rows], [first, second])

    def test_dense_unreliable_timings_preserve_all_text_and_turns(self):
        rng = Random(2123)
        for _ in range(80):
            size = rng.randrange(7, 60)
            fps = rng.choice((24, 25, 30))
            width = rng.randrange(3, 10)
            text = "".join(rng.choices("你把我的包给她了他还没带我去过这里呀", k=size))
            spans = []
            cursor = 0
            for ch in text:
                start = cursor
                cursor += rng.randrange(0, 6)
                overlap = rng.choice((0, 0, 0, 1, 2))
                spans.append(dict(text=ch, start_sec=start / fps, end_sec=(cursor + overlap) / fps))
            turns = rng.sample(range(1, size), 3)
            ends = rng.sample(range(1, size), 4)
            self.check(spans, turns=turns, sentence_ends=ends, width=width, fps=fps, frames=cursor + size)


if __name__ == "__main__":
    unittest.main()
