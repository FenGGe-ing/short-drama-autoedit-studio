"""Synthetic clocks and scripted probe replies. No audio, inference or Resolve."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest


_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, directory):
    spec = importlib.util.spec_from_file_location(
        name, _base / directory / "__init__.py",
        submodule_search_locations=[str(_base / directory)],
    )
    package = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)


_package("_rc19_clock", "")
_package("_rc19_clock.core", "core")
_package("_rc19_clock.engines", "engines")
from _rc19_clock.core import phrase_timing as clock


class ProbePool:
    def __init__(self, *batches):
        self.replies = iter(batches)
        self.calls = []

    def transcribe_segments(self, chunks, *, language, context):
        # A range slice preserves the absolute sample indices without any data.
        self.calls.append(([(r.start, r.stop) for r in chunks], language, context))
        batch = next(self.replies, ())
        if isinstance(batch, Exception):
            raise batch
        return [{"asr_text": value} for value in batch]


def timed(text, spans):
    assert len(text) == len(spans)
    return [dict(text=word, start_sec=s, end_sec=e) for word, (s, e) in zip(text, spans)]


def island(start, end, peak=-18):
    return dict(start_sec=start, end_sec=end, peak_db=peak)


def collapsed(words="张明快走", start=0.):
    stop = start + 1.44
    return timed(words, [(start, stop), *[(stop, stop)] * (len(words) - 1)])


def delayed(text="还真叫他俩配上了"):
    n = len(text) - 1
    return timed(text, [(i * .16, (i + 1) * .16) for i in range(n)] + [(n * .16 + .88, n * .16 + 1.04)])


def paired(first="哎呦我的头啊", second="他这是要你的命啊", start=0.):
    def clocks(n, onset):
        return [(onset, onset + .16), (onset + .16, onset + .16), (onset + .16, onset + .16),
                *[(onset + 1. + .3 * i / (n - 3), onset + 1. + .3 * (i + 1) / (n - 3))
                  for i in range(n - 3)]]
    rows = timed(first, clocks(len(first), start)) + timed(second, clocks(len(second), start + 1.3))
    return rows, [island(start, start + 1.21), island(start + 1.37, start + 2.60)]


TWO = [island(.08, .54), island(.78, 1.26)]
EXACT = ["张明，", "快走！", "张明，快走！"]
PAIR = ["哎呦我的桃啊", "哎呦我的桃儿啊", "我的桃儿啊", "桃儿啊", "啊", "他这是要你的命啊"]
PAIR_SCRIPT = ["哎哟，我的桃儿啊！他这是要你的命啊！"]
TAIL = ["人还真叫他俩配上了", "人还真叫他俩配上了啊"]


class ClockSafetyTests(unittest.TestCase):
    def check(self, tokens, islands, *batches, original=None, free=((0, 3000),),
              punctuation=None, turns=(), sentences=(), language="Chinese", script=()):
        self.pool = ProbePool(*batches)
        if original is None:
            original = "".join(row["text"] for row in tokens)
        before = deepcopy(tokens)
        out, changes, notes = clock.recover_clocks(
            self.pool, range(16000 * 120), tokens, original, {"speech_islands": islands},
            list(free), 25., language, punctuation or {}, set(sentences), set(turns),
            **({"script_lines": script} if script else {}),
        )
        self.assertEqual(tokens, before)
        self.assertEqual([t["text"] for t in out], [t["text"] for t in before])
        self.assertEqual([t.get("sentence_breaks") for t in out], [t.get("sentence_breaks") for t in before])
        self.assertTrue(all(t["start_sec"] <= t["end_sec"] for t in out))
        self.assertTrue(all(a["end_sec"] <= b["start_sec"] + 1e-7 for a, b in zip(out, out[1:])), out)
        self.assertLessEqual(sum(len(w) for w, _, _ in self.pool.calls), 32)
        for windows, lang, context in self.pool.calls:
            self.assertEqual((lang, context), (language, ""))
            for a, b in windows:
                self.assertLess(a, b)
                self.assertTrue(any(x * 640 <= a < b <= y * 640 for x, y in free))
        if not changes:
            self.assertEqual(out, before)
        return out, changes, notes

    def test_ordinary_holds_and_punctuation_pauses_do_not_trigger(self):
        for rows in (
                timed("现在出发", [(0, .2), (.2, 1.61), (1.61, 1.77), (1.77, 1.92)]),
                timed("好我们走", [(0, .2), (1.82, 1.82), (1.82, 1.82), (1.82, 1.82)])):
            self.assertEqual(self.check(rows, TWO, punctuation={1: 2}), (rows, [], []))
            self.assertFalse(self.pool.calls)

    def test_exact_windows_accept_original_reading_preserve_corrections_and_local_marks(self):
        rows = collapsed()
        rows[1]["sentence_breaks"] = {1: 3}
        out, changes, notes = self.check(rows, TWO, ["张名，", "快走！", "张名，快走！"],
                                         original="张名快走", punctuation={2: 3})
        self.assertFalse(notes)
        self.assertEqual([edit["kind"] for edit in changes], ["exact_bursts"])
        self.assertEqual((changes[0]["start"], changes[0]["end"]), (0, 4))
        self.assertEqual(self.pool.calls[0][0], [(0, 9920), (11040, 21440), (0, 21440)])
        self.assertAlmostEqual(out[0]["start_sec"], .08)
        self.assertAlmostEqual(out[1]["end_sec"], .54)
        self.assertAlmostEqual(out[2]["start_sec"], .78)
        self.assertAlmostEqual(out[-1]["end_sec"], 1.26)

    def test_absent_quiet_overlong_or_unreliable_evidence_cannot_move_any_word(self):
        for islands, words, kwargs in (
                ([], "张明快走", {}), ([island(.1, 1.4)], "张明快走", {}),
                ([island(.1, .5, -51), island(.9, 1.4, -51)], "张明快走", {}),
                ([island(.1, .5), island(.9, 1.4, -34)], "张明快走", {}),
                (TWO, "哈哈哈哈", {}), (TWO, "张明快走", {"original": "快走"}),
                (TWO, "张明快走", {"free": []}), (TWO, "张明快走", {"free": [(0, 14), (20, 60)]})):
            with self.subTest(islands=islands, words=words, kwargs=kwargs):
                self.assertFalse(self.check(collapsed(words), islands, EXACT, **kwargs)[1])
                self.assertFalse(self.pool.calls)
        for answer in ([], ["张明", "快走"], ["张明", "快走", "张明快跑"],
                       ["", "快走", "张明快走"], RuntimeError("local engine unavailable")):
            with self.subTest(answer=answer):
                _, changes, notes = self.check(collapsed(), TWO, answer)
                self.assertFalse(changes)
                self.assertTrue(notes)

    def test_exact_never_splits_a_single_multichar_token_for_a_window(self):
        tokens = collapsed(["张明", "快", "走", "吧"])
        self.assertFalse(self.check(tokens, TWO, ["张", "明快走吧", "张明快走吧"])[1])
        _, changes, _ = self.check(tokens, TWO, ["张明", "快走吧", "张明快走吧"])
        self.assertEqual(changes[0]["end"], 5)

    def test_unverified_individual_syllable_cannot_be_spread_over_a_long_rest(self):
        spans = [island(.05, .21), island(.59, .78), island(.96, 1.2)]
        readings = ["张", "明", "快走", "张明", "", "张明快走"]
        out, changes, _ = self.check(collapsed(), spans, readings)
        self.assertTrue(changes)
        self.assertAlmostEqual(out[0]["end_sec"], .21)
        self.assertAlmostEqual(out[1]["start_sec"], .59)
        readings[1] = ""
        self.assertFalse(self.check(collapsed(), spans, readings)[1])

    def test_truncate_a_long_release_only_after_a_short_prefix_and_two_complete_reads(self):
        spans = [island(.0, .33), island(.49, 1.65)]
        out, changes, _ = self.check(collapsed(), spans, EXACT, ["快"] + ["快走"] * 8)
        self.assertTrue(changes)
        self.assertAlmostEqual(out[-1]["end_sec"], .955)
        for crops in (["快走"] * 9, ["快"] * 8 + ["快走"]):
            out, _, _ = self.check(collapsed(), spans, EXACT, crops)
            self.assertAlmostEqual(out[-1]["end_sec"], 1.65)

    def test_model_unavailable_or_overlong_interval_preserves_the_clock(self):
        rows = collapsed()
        output, edits, notes = clock.recover_clocks(
            object(), range(16000 * 3), rows, "张明快走", {"speech_islands": TWO},
            [(0, 75)], 25., "Chinese", {}, (), (),
        )
        self.assertEqual(output, rows)
        self.assertFalse(edits)
        self.assertTrue(notes)
        far = timed("张明快走", [(0., 16.), (16., 16.), (16., 16.), (16., 16.)])
        self.assertFalse(self.check(far, TWO, EXACT)[1])
        self.assertFalse(self.pool.calls)

    def test_free_ranges_and_neighbours_clip_probe_windows_and_repairs(self):
        rows = timed("嗯", [(0., .2)]) + collapsed(start=.24) + timed("谁", [(1.74, 1.92)])
        out, changes, _ = self.check(rows, [island(0., .72), island(.94, 1.94)], EXACT,
                                     free=[(5, 44)], turns={1, 5})
        self.assertEqual(len(changes), 1)
        self.assertEqual((out[0], out[-1]), (rows[0], rows[-1]))
        self.assertGreaterEqual(out[1]["start_sec"], .2)
        self.assertLessEqual(out[-2]["end_sec"], 1.74)
        self.assertTrue(all(3200 <= a < b <= 27840 for a, b in self.pool.calls[0][0]))

    def test_two_adjacent_successes_cannot_move_back_across_a_new_turn_end(self):
        tokens = collapsed() + collapsed("小林别动", start=1.7)
        spans = [island(.2, .66), island(.9, 1.92), island(2.25, 2.68)]
        out, edits, _ = self.check(tokens, spans, EXACT, ["小林", "别动", "小林别动"], turns={4})
        self.assertTrue(edits)
        self.assertLessEqual(out[3]["end_sec"], out[4]["start_sec"] + 1e-7)

    def test_go_unmodified_when_a_duplicate_name_or_phrase_makes_location_ambiguous(self):
        spans = [island(.1, .35), island(.50, .75), island(.9, 1.15)]
        answers = ["张明", "张明", "快走", "张明", "张明快走", "张明快走"]
        self.assertFalse(self.check(collapsed(), spans, answers)[1])
        spans = [island(.04 + i * .36, .24 + i * .36) for i in range(4)]
        answers = ["张明", "快走", "张明", "快走", "张明快走", "", "张明快走", "", ""]
        self.assertFalse(self.check(collapsed(), spans, answers)[1])

    def test_foreign_letter_clocks_do_not_use_chinese_syllable_interpolation(self):
        words = "John"
        for language in ("English", "Chinese"):
            self.assertFalse(self.check(collapsed(words), TWO, ["Jo", "hn", "John"], language=language)[1])
            self.assertFalse(self.pool.calls)
        mixed = collapsed(words) + timed("好", [(2., 2.16)])
        self.assertFalse(self.check(mixed, TWO, ["Jo", "hn", "John"], turns={4})[1])
        self.assertFalse(self.pool.calls)
        self.assertTrue(self.check(collapsed("A股快走"), TWO, ["A股", "快走", "A股快走"])[1])

    def test_delayed_tail_two_readings_may_differ_by_a_terminal_particle_only(self):
        rows = delayed()
        out, changes, _ = self.check(rows, [island(.12, 1.25)], TAIL)
        self.assertEqual([edit["kind"] for edit in changes], ["lost_tail"])
        self.assertEqual(out[:-2], rows[:-2])
        self.assertAlmostEqual(out[-1]["end_sec"], 1.25)
        self.assertEqual(len(set(self.pool.calls[0][0])), 2)

    def test_tail_substring_repetition_or_conflicting_second_window_is_not_confirmation(self):
        for ans in (["他说什么事情", "说什么说什么"], ["才说什么", "才说什么才说什么"],
                    ["刚才说什么", "完全没听清"], ["刚才说什么", "刚才说什么另外一件事"]):
            with self.subTest(answers=ans):
                _, changes, notes = self.check(delayed("刚才说什么"), [island(0, .75)], ans)
                self.assertFalse(changes)
                self.assertTrue(notes)
        self.assertFalse(self.check(delayed("快开门"), [island(0, .48)], ["谁快开门"] * 2)[1])

    def test_laughs_and_overlapping_repeats_are_not_unique_terminal_words(self):
        for text, answer in (("是哈哈哈哈", "哈哈哈哈哈"), ("喊快走快走", "快走快走快走")):
            with self.subTest(text=text):
                _, changes, notes = self.check(delayed(text), [island(0, .75)], [answer] * 2)
                self.assertFalse(changes)
                self.assertTrue(notes)

    def test_pair_keeps_a_real_gap_and_requires_independent_recognition(self):
        rows, islands = paired()
        original = "".join(t["text"] for t in rows)
        for spelling in ("呦", "哟"):
            rows[1]["text"] = spelling
            out, changes, notes = self.check(rows, islands, PAIR, punctuation={6: 2}, original=original,
                                             script=PAIR_SCRIPT)
            self.assertFalse(notes)
            self.assertEqual([edit["kind"] for edit in changes], ["paired_clauses"])
            self.assertAlmostEqual(out[5]["end_sec"], 1.21)
            self.assertAlmostEqual(out[6]["start_sec"], 1.37)
            self.assertEqual(len(set(self.pool.calls[0][0])), 6)
        rows[1]["text"] = "呦"
        self.assertFalse(self.check(rows, islands, PAIR[:-1] + ["谁要害你"], punctuation={6: 2},
                                    script=PAIR_SCRIPT)[1])
        self.assertFalse(self.check(rows, islands, ["哎呦我的头啊", "", "", "", "", PAIR[-1]], sentences={6})[1])

    def test_pair_disagreement_with_missing_or_unrelated_reference_is_review_only(self):
        rows, islands = paired()
        for lines in ((), ["哎哟，我的小猫啊！他这是要你的命啊！"]):
            _, changes, notes = self.check(rows, islands, PAIR, sentences={6}, script=lines)
            self.assertFalse(changes)
            self.assertTrue(notes)

    def test_fuzzy_word_in_an_unrelated_script_line_is_not_evidence_for_the_pair(self):
        rows, islands = paired()
        lines = ["走吧我的家啊！", "我的花啊！", *PAIR_SCRIPT]
        for answers in (["哎呦我的家啊"] * 2, ["哎呦我的家啊", "哎呦我的花啊"]):
            with self.subTest(answers=answers):
                _, changes, notes = self.check(rows, islands, answers + PAIR[2:],
                                                sentences={6}, script=lines)
                self.assertFalse(changes)
                self.assertTrue(notes)

    def test_audited_span_includes_the_preceding_pinned_syllable_if_its_release_moves(self):
        rows, islands = paired(start=.30)
        rows = timed("谁", [(.30, .30)]) + rows
        answers = ["哎呦我的头啊"] * 2 + PAIR[2:]
        out, changes, _ = self.check(rows, islands, answers, turns={1}, sentences={7})
        self.assertGreater(out[0]["end_sec"], rows[0]["end_sec"])
        self.assertAlmostEqual(out[0]["end_sec"], out[1]["start_sec"])
        self.assertEqual((changes[0]["affected_start"], changes[0]["start"]), (0, 1))

    def test_pair_matching_only_first_two_and_last_letter_must_not_retime(self):
        rows, islands = paired("今天吃饺子", "明天来开会")
        _, changes, notes = self.check(rows, islands, ["今天疯傻子", "不", "确", "定", "谁", "明天来开会"],
                                      punctuation={5: 2})
        self.assertFalse(changes)
        self.assertTrue(notes)
        rows, islands = paired()
        for answers in (["哎呦我的家啊"] * 2, ["哎呦我的花啊", "哎呦我的猫啊"]):
            self.assertFalse(self.check(rows, islands, answers + PAIR[2:], sentences={6}, script=PAIR_SCRIPT)[1])

    def test_no_more_than_32_crops_even_when_many_candidates_survive(self):
        rows, islands, punctuation = [], [], {}
        for i in range(7):
            pair, bursts = paired(start=i * 3.)
            punctuation[len(rows) + 6] = 2
            rows.extend(pair)
            islands.extend(bursts)
            punctuation[len(rows)] = 2
        exact = ["哎呦我的头啊"] * 2 + PAIR[2:]
        out, changes, _ = self.check(rows, islands, *([exact] * 7), punctuation=punctuation)
        self.assertTrue(changes)
        self.assertEqual(out[-14:], rows[-14:])
        pool = ProbePool(["好"] * 31, ["在"])
        probes = clock._LocalReads(pool, range(16000), "Chinese")
        self.assertEqual(len(probes.read([(0., .25)] * 31)), 31)
        self.assertEqual(probes.read([(0., .25)] * 2), [])
        self.assertEqual(probes.read([(0., .25)]), ["在"])
        self.assertEqual(probes.read([(0., .25)]), [])
        self.assertEqual(sum(len(crops) for crops, _, _ in pool.calls), 32)

    def test_optional_probe_failure_disables_retry(self):
        pool = ProbePool(RuntimeError("model load failed"), ["不应读取"])
        probes = clock._LocalReads(pool, range(16000), "Chinese")
        self.assertEqual(probes.read([(0., .25)]), [])
        self.assertEqual(probes.read([(0., .25)]), [])
        self.assertEqual(len(pool.calls), 1)


if __name__ == "__main__":
    unittest.main()
