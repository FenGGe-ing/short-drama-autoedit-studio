"""Independent text-only regressions for omitted passages and subtitle phrasing."""
import importlib.util
from itertools import accumulate
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, subdir):
    spec = importlib.util.spec_from_file_location(
        name, _base / subdir / "__init__.py",
        submodule_search_locations=[str(_base / subdir)],
    )
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_package("_rc20_quality", "")
_package("_rc20_quality.core", "core")
_package("_rc20_quality.engines", "engines")
from _rc20_quality.core import phrase_timing as timing, script_parser as parser
from _rc20_quality.core.linebreak_engine import segment_timed_tokens, visual_char_len
from _rc20_quality.core.reference_context import ScriptLines, episode_lines, resolve_reference
from _rc20_quality.core.phrase_display import recover_display
from _rc20_quality.core.pipeline_subtitles import _fill_uncovered


def timed(text, step=5):
    return [dict(text=c, start_sec=i * step / 25, end_sec=(i + 1) * step / 25) for i, c in enumerate(text)]


class OmissionTests(unittest.TestCase):
    def setUp(self):
        # These tests can also run without the Windows pronunciation library.
        groups = ("罗骆", "申沈", "青清", "新心", "公工", "布不", "石十")
        readings = {c: group[0] for group in groups for c in group}
        mock = patch.object(parser, "_pinyin", side_effect=lambda ch: readings.get(ch, ch))
        mock.start()
        self.addCleanup(mock.stop)

    def resolve(self, lines, raw):
        selected, _, text, marks, supported, turns, ends = resolve_reference(lines, raw, [])
        self.assertTrue(supported)
        self.assertEqual(len(text), len(raw))
        tokens = timed(text)
        display, *_ = recover_display(tokens, selected, marks, turns, ends, raw)
        self.assertEqual("".join(t["text"] for t in display), text)
        return text, turns

    def test_title_uses_local_role_after_an_untranscribed_call(self):
        left, right = "我给罗锦成留了三封信", "医生提前下班了吗"
        lines = ScriptLines([left + "。", "呵呵，罗" + right + "？"], ["病人", "助理"], ["罗锦成"])
        text, turns = self.resolve(lines, left + "骆" + right)
        self.assertEqual(text, left + "罗" + right)
        self.assertEqual(turns, {len(left)})
        self.assertFalse(parser.script_diff([{"text": left}, {"text": "罗" + right}], lines))
        raw = left + "骆" + right
        cues = _fill_uncovered(
            timed(text), [(0, len(text) * 5)], dict(fps=25, duration=len(text) * 5),
            {"speech_islands": []}, SimpleNamespace(max_visual_chars=9, min_frames=13, gap_snap_sec=.5),
            [], "script", [], speaker_breaks=turns, original_reading=raw,
        )
        flags = [f for cue in cues for f in cue.get("_script_issues", ())]
        self.assertEqual([(f["code"], f["asr_text"], f["script_text"]) for f in flags],
                         [("SCRIPT_ADOPTED", "骆" + right, "罗" + right)])

    def test_unknown_or_competing_surname_is_not_assigned(self):
        for left, people in [
            ("接到电话怎么不来", []),
            ("我给骆明月和罗锦成留了三封信", ["罗锦成", "骆明月"]),
        ]:
            with self.subTest(left=left):
                lines = ScriptLines([left + "。", "呵呵，罗医生提前下班了吗？"], ["甲", "乙"], people)
                raw = left + "骆医生提前下班了吗"
                self.assertEqual(self.resolve(lines, raw)[0], raw)

    def test_full_name_can_follow_an_internal_cut(self):
        lines = ScriptLines(["你再好好回想一下，算了吧，沈青已经把药带回来了。"], ["甲"], ["沈青"])
        raw = "你再好好回想一下申清已经把药带回来了"
        self.assertEqual(self.resolve(lines, raw), (raw.replace("申清", "沈青"), set()))

    def test_dictionary_compound_is_repaired_without_copying_missing_words(self):
        left, right = "院长说得没错", "脏病发作住了院"
        lines = ScriptLines([left + "，前些天我，心" + right + "。"], ["许姐"])
        text, turns = self.resolve(lines, left + "新" + right)
        self.assertEqual(text, left + "心" + right)
        self.assertFalse(turns)
        for cues in [[{"text": text}], [{"text": left}, {"text": "心" + right}]]:
            with self.subTest(cues=cues):
                diff = parser.script_diff(cues, lines)
                self.assertEqual(len(diff), 1)
                self.assertEqual((diff[0]["cue_idx"], diff[0]["script_text"]), (0, "前些天我"))
                self.assertEqual(bool(diff[0].get("between_cues")), len(cues) == 2)
                self.assertFalse(diff[0].get("missing_line"))

    def test_competing_noun_negation_and_quantity_are_preserved(self):
        left = "我收到通知才知道"
        for heard, expected in [
            ("公会已经开始营业", "工会已经开始营业"),
            ("不料已经全部卖光了", "布料已经全部卖光了"),
            ("十头已经搬到楼下", "石头已经搬到楼下"),
        ]:
            with self.subTest(heard=heard):
                lines = ScriptLines([left + "，几个钟头前，" + expected], ["甲"])
                self.assertEqual(self.resolve(lines, left + heard)[0], left + heard)

    def test_unrelated_or_ambiguous_context_cannot_authorize_spelling(self):
        left, right = "我给罗锦成留了三封信", "医生提前下班了吗"
        for lines, raw in [
            (ScriptLines([left, "怎么回事，罗" + right], ["甲", "乙"], ["罗锦成"]), left + "骆" + right),
            (ScriptLines([left, "哈哈", "罗" + right], ["甲", "乙", "丙"], ["罗锦成"]), left + "骆" + right),
            (ScriptLines([left, "哈哈，罗" + right, "陈" + right], ["甲", "乙", "丙"], ["罗锦成"]),
             left + "骆" + right),
            (ScriptLines([left, "哈哈，罗" + right], ["甲", "乙"], ["罗锦成"]), left + "陈" + right),
        ]:
            with self.subTest(lines=lines, raw=raw):
                self.assertEqual(self.resolve(lines, raw)[0], raw)

    def test_missing_call_is_not_an_independent_speaker_or_episode(self):
        left, right = "这份证明已经开好了", "什么时候能送过来"
        raw = left + right
        for roles, expected in [(["甲", "乙"], {len(left)}), (["甲", "甲"], set()), (["甲", ""], set())]:
            with self.subTest(roles=roles):
                lines = ScriptLines([left + "。", "哈哈，" + right + "？"], roles)
                self.assertEqual(self.resolve(lines, raw), (raw, expected))
        lines = episode_lines({"1": [left], "2": ["哈哈，" + right]}, 2,
                              {"1": ["甲"], "2": ["乙"]}, selection=(1, 0))
        self.assertFalse(self.resolve(lines, raw)[1])

    def test_no_review_noise_from_unlabelled_or_repeated_flanks(self):
        left, right = "大家已经到齐了", "准备出发去机场"
        words = left + "，你再看一看，" + right
        for lines in (ScriptLines([words]), ScriptLines([words, left], ["甲", "乙"])):
            with self.subTest(lines=lines):
                self.assertFalse(parser.script_diff([{"text": left + right}], lines))

    def test_particle_is_anchored_to_the_last_spoken_phrase(self):
        prefix = "会议早就开始了你还在加班"
        for particle, tail in [("呐", "我先走了。"), ("哪", "你还要待多久呢？")]:
            with self.subTest(particle=particle):
                lines = ScriptLines(["会议早就开始了。你还在加班" + particle + "？", tail], ["甲", "乙"])
                self.assertEqual(self.resolve(lines, prefix + "呢"), (prefix + particle, set()))

    def test_ambiguous_particle_location_question_and_polarity_are_untouched(self):
        for script, raw in [
            ("隔壁的人还在等你哪？隔壁的人还在等你吗？", "隔壁的人还在等你呢"),
            ("你明天打算去哪？我一起去。", "你明天打算去呢"),
            ("你明天打算出门吧？我也去。", "你明天打算出门吗"),
            ("再看看呐，谁来了。", "再看看呢"),
        ]:
            with self.subTest(script=script):
                self.assertEqual(self.resolve(ScriptLines([script], ["甲"]), raw)[0], raw)


class ClockEvidenceTests(unittest.TestCase):
    left, right, local = "书面材料都拿好", "请尽快把收据交给我", "请即快把收据交给我"

    def setUp(self):
        readings = {"尽": "jin", "即": "ji", "八": "ba", "班": "ban", "金": "jin", "基": "ji"}
        self.enterContext(patch.object(timing, "_pinyin", side_effect=lambda ch: readings.get(ch, ch)))

    def pair(self, start, lines, *, third=None, local=None):
        text = "好" + self.left + self.right
        split = len(self.left) + 1
        speakers = [dict(text=text[0], start_sec=start, end_sec=start)]
        for token in timed(text[1:]):
            speakers.append(dict(text=token["text"], start_sec=token["start_sec"] + start,
                                 end_sec=token["end_sec"] + start))
        before = [dict(t) for t in speakers]
        islands = [dict(start_sec=start - .25, end_sec=start + 1.34, peak_db=-10),
                   dict(start_sec=start + 1.46, end_sec=start + 3.35, peak_db=-9)]
        answers = [self.left, self.left, third or self.left, self.left[2:], self.left[2:], local or self.local]
        def read(windows):
            self.assertEqual(len(windows), 6)
            return answers
        accepted = timing._paired_clauses(
            SimpleNamespace(read=read), speakers, list(range(len(text) + 1)), text,
            1, split, len(text), start, start + 3.5, islands, lines,
        )
        self.assertEqual("".join(t["text"] for t in speakers), text)
        if not accepted:
            self.assertEqual(speakers, before)
        else:
            self.assertAlmostEqual(speakers[1]["start_sec"], start + .29)
            self.assertAlmostEqual(speakers[split - 1]["end_sec"], start + 1.34)
            self.assertAlmostEqual(speakers[split]["start_sec"], start + 1.46)
        return accepted

    def test_single_nasal_final_can_only_confirm_clocks_with_three_matching_crops(self):
        lines = ScriptLines([self.left + "！" + self.right + "。"], ["店员"])
        for start in (3.5, 19.6):
            with self.subTest(start=start):
                self.assertTrue(self.pair(start, lines))
        self.assertFalse(self.pair(3.5, lines, third=self.left[2:]))
        self.assertFalse(self.pair(3.5, lines, local="请明天把收据交给我"))
        self.assertFalse(self.pair(3.5, lines, local="请务快把收据交给我"))

    def test_unlabelled_split_or_ambiguous_script_is_insufficient_for_timing(self):
        row = self.left + "！" + self.right + "。"
        for lines in [
            ScriptLines([row]), ScriptLines([self.left, self.right], ["甲", "甲"]),
            ScriptLines([row, row], ["甲", "乙"]), ScriptLines([row, self.local], ["甲", "乙"]),
            ScriptLines([row], ["甲"], ["尽快"]),
        ]:
            with self.subTest(lines=lines, roles=lines.speakers):
                self.assertFalse(self.pair(4.5, lines))

    def test_clock_verification_does_not_relax_names_numbers_or_untrusted_spelling(self):
        for right, read, names in [
            ("我八点准时过来拿货", "我班点准时过来拿货", []),
            ("让金明过来交接材料", "让基明过来交接材料", ["金明"]),
        ]:
            answers = [self.left] * 3 + ["", "", read]
            lines = ScriptLines([self.left + "。" + right], ["甲"], names)
            self.assertFalse(timing._confirmed_right_clock(answers, right, right, lines))
        lines = ScriptLines([self.left + "。" + self.right], ["甲"])
        self.assertFalse(timing._confirmed_right_clock([self.left] * 5 + [self.local], self.right,
                                                      "请尽快把证据交给我", lines))


class PhraseQualityTests(unittest.TestCase):
    def segment(self, text, step=5, width=9, **kwargs):
        rows = segment_timed_tokens(
            timed(text, step), 25, max_visual_chars=width, timeline_frames=len(text) * step, **kwargs,
        )
        self.assertEqual("".join(r["text"] for r in rows), text)
        self.assertTrue(all(0 < visual_char_len(r["text"]) <= width for r in rows))
        self.assertTrue(all(0 <= r["start_frame"] < r["end_frame"] <= len(text) * step for r in rows))
        self.assertTrue(all(a["end_frame"] <= b["start_frame"] for a, b in zip(rows, rows[1:])))
        cuts = set(accumulate(len(r["text"]) for r in rows))
        self.assertTrue(set(kwargs.get("speaker_breaks", ())) <= cuts)
        return [r["text"] for r in rows]

    def test_modifier_and_head_survive_a_tight_width_limit(self):
        for text, term in [
            ("听说工厂里有个新员工替大家买早餐", "新员工"),
            ("这些都是后厨临下班才做好的鲜汤", "临下班"),
        ]:
            with self.subTest(text=text):
                self.assertTrue(any(term in t for t in self.segment(text)))

    def test_indivisible_measure_before_two_word_head(self):
        label, reply = "二十个小时的高速列车", "我们坐的是卧铺"
        rows = self.segment(label + reply, script_breaks=[len(label)], sentence_ends=[len(label)])
        self.assertTrue(any("高速列车" in t for t in rows))
        self.assertIn(len(label), accumulate(map(len, rows)))

    def test_nominalized_action_stays_with_its_location_before_a_total(self):
        for action, amount in [
            ("这周收到的", "总共有几张票"),
            ("今天卖掉的", "总计是多少元"),
            ("今年运来的", "合计有多少箱"),
            ("他最后留下的", "究竟是几份"),
            ("你们实际发放的", "一共多少份"),
            ("刚才送到院里的", "统共有多少箱"),
        ]:
            with self.subTest(action=action, amount=amount):
                self.assertEqual(self.segment(action + amount, step=4), [action, amount])

    def test_a_total_used_as_a_noun_does_not_open_a_new_question(self):
        for text in ("最新印刷的总计一栏写错了三个字", "我编写的累计数据只有三页", "那个仓库里的合计数量加错了"):
            with self.subTest(text=text):
                rows = self.segment(text, step=4)
                self.assertNotIn(text.index("的") + 1, accumulate(map(len, rows)))

    def test_affiliation_preserves_the_person_and_the_organization(self):
        rows = self.segment("这位就是远洋银行的林百川林总吧", hotwords=["林百川"])
        self.assertTrue(any("远洋银行" in t for t in rows))
        self.assertTrue(any("林百川" in t for t in rows))

    def test_speaker_change_can_override_a_compound(self):
        text = "我们要招个新员工周末就能来"
        self.segment(text, speaker_breaks=[text.index("员工")])
        text = "我来自北海医院的王敏今天值班"
        self.segment(text, speaker_breaks=[text.index("医院")], hotwords=["王敏"])

    def test_only_an_internal_comma_of_one_named_speaker_can_merge(self):
        raw = "核对地址马上发车"
        for script, expected in [
            (ScriptLines(["核对地址，马上发车。"], ["司机"]), {4}),
            (ScriptLines(["核对地址，马上发车。"]), set()),
            (ScriptLines(["核对地址，", "马上发车。"], ["司机", "司机"]), set()),
            (ScriptLines(["核对地址", "马上发车。"], ["司机", "售票员"]), set()),
            (ScriptLines(["核对地址。马上发车。"], ["司机"]), set()),
            (ScriptLines(["核对地址，马上发车。"] * 2, ["司机", "乘客"]), set()),
        ]:
            with self.subTest(script=script, roles=script.speakers):
                active, _, _, marks, _, turns, ends = resolve_reference(script, raw, [])
                self.assertEqual(active.same_line_commas, expected)
                rows = self.segment(raw, script_breaks=marks, speaker_breaks=turns, sentence_ends=ends,
                                    same_line_commas=active.same_line_commas)
                self.assertEqual(rows, [raw] if expected else [raw[:4], raw[4:]])

    def test_manual_boundaries_strong_punctuation_and_measured_silence_win(self):
        text = "核对地址马上发车"
        for options in [
            dict(speaker_breaks=[4]), dict(preferred_breaks=[4]), dict(sentence_ends=[4]),
            dict(sentence_breaks={4: 2}), dict(speech_islands=[(0., .68), (.92, 1.60)]),
            dict(step=9), dict(width=7),
        ]:
            with self.subTest(options=options):
                self.assertEqual(self.segment(text, script_breaks=[4], same_line_commas=[4], **options),
                                 [text[:4], text[4:]])

    def test_script_comma_moves_with_prior_insertion_and_free_interval(self):
        text = "这一会儿核对地址马上发车"
        changes = [dict(old_start=3, old_end=3, new_start=3, new_end=4)]
        cues = _fill_uncovered(
            timed(text), [(20, 60)], dict(fps=25, duration=60), {"speech_islands": []},
            SimpleNamespace(max_visual_chars=9, min_frames=13, gap_snap_sec=.5), [], "script", [],
            script_breaks=[8], same_line_commas=[7], original_reading=text.replace("儿", ""), substitutions=changes,
        )
        self.assertEqual([(c["text"], c["start_frame"], c["end_frame"]) for c in cues], [(text[4:], 20, 60)])

    def test_three_deliberate_readings_do_not_collapse_into_one(self):
        text = "深呼吸抬起头看前面"
        rows = self.segment(text, step=5, script_breaks=[3, 6], same_line_commas=[3, 6])
        self.assertEqual(len(rows), 2)

    def timed_clauses(self, parts, ticks, width):
        text = "".join(parts)
        self.assertEqual(len(ticks), len(text))
        start = 0
        tokens = []
        for ch, length in zip(text, ticks):
            tokens.append(dict(text=ch, start_sec=start / 25, end_sec=(start + length) / 25))
            start += length
        edges = list(accumulate(map(len, parts)))[:-1]
        rows = segment_timed_tokens(tokens, 25, timeline_frames=start, max_visual_chars=width, script_breaks=edges)
        self.assertEqual("".join(r["text"] for r in rows), text)
        self.assertTrue(set(edges) <= set(accumulate(len(r["text"]) for r in rows)))
        return rows

    def test_timing_retry_keeps_both_established_clauses(self):
        parts = ["他刚刚去了办公室", "我去楼上找一下", "我们一起回家"]
        ticks = [2, 5, 2, 2, 4, 5, 2, 5, 3, 3, 2, 4, 2, 4, 4, 3, 3, 3, 3, 3, 2]
        rows = self.timed_clauses(parts, ticks, 7)
        self.assertTrue(all(r["end_frame"] - r["start_frame"] >= 13 for r in rows))
        self.assertEqual([r["text"] for r in rows[-2:]], parts[-2:])

    def test_a_short_cue_is_not_fixed_by_carrying_the_pronoun_to_the_next_line(self):
        parts = ["这张票交给你", "我去打个电话", "你们稍等我一会"]
        ticks = [3, 4, 2, 5, 5, 3, 2, 4, 3, 3, 5, 2, 5, 3, 5, 2, 4, 3, 2]
        rows = self.timed_clauses(parts, ticks, 6)
        self.assertEqual([r["text"] for r in rows[:2]], parts[:2])


if __name__ == "__main__":
    unittest.main()
