"""Text and timing regressions for display-only, unequal-length script edits."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, directory):
    spec = importlib.util.spec_from_file_location(
        name, _base / directory / "__init__.py",
        submodule_search_locations=[str(_base / directory)],
    )
    package = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)


_package("_rc19_phrase", "")
_package("_rc19_phrase.core", "core")
_package("_rc19_phrase.engines", "engines")
from _rc19_phrase.core import phrase_display as display
from _rc19_phrase.core.reference_context import ScriptLines


def timed(text):
    return [dict(text=ch, start_sec=i * .16, end_sec=(i + 1) * .16) for i, ch in enumerate(text)]


def joined(tokens):
    return "".join(t["text"] for t in tokens)


def apply(tokens, lines, *, original=None, breaks=(), speakers=(), sentences=()):
    if isinstance(tokens, str):
        tokens = timed(tokens)
    if isinstance(lines, str):
        lines = [lines]
    return display.recover_display(tokens, lines, list(breaks), set(speakers), set(sentences),
                                   joined(tokens) if original is None else original)


class DisplayTests(unittest.TestCase):
    def setUp(self):
        # The standalone test runner may lack a platform transliterator.
        initials = {"头": "tou", "桃": "tao", "好": "hao", "囫": "hu", "香": "xiang"}
        mock = patch.object(display, "_pinyin", side_effect=lambda char: initials.get(char, char))
        mock.start()
        self.addCleanup(mock.stop)

    def test_onset_and_two_sided_evidence_change_one_syllable_only(self):
        for spoken, script, idx, expected in (
                ("哎哟我的头啊快醒过来吧", "哎哟，我的桃儿啊！快醒过来吧！", 4, "桃儿"),
                ("夜里能睡个好觉", "夜里能睡个囫囵觉。", 5, "囫囵")):
            source = timed(spoken)
            saved = deepcopy(source)
            source[idx]["sentence_breaks"] = {}
            output, _, _, _, changes = apply(source, script)
            self.assertEqual(joined(output), spoken[:idx] + expected + spoken[idx + 1:])
            self.assertEqual(output[idx], {**saved[idx], "text": expected})
            self.assertEqual(source[idx]["text"], saved[idx]["text"])
            self.assertEqual(changes, [dict(old_start=idx, old_end=idx + 1, new_start=idx,
                                            new_end=idx + 2, before=spoken[idx], asr_text=spoken[idx],
                                            script_text=expected)])
            self.assertEqual(display.original_slice(spoken, idx, idx + 2, changes), spoken[idx])
        self.assertFalse(apply("夜里能睡个香觉", "夜里能睡个囫囵觉")[-1])
        self.assertFalse(apply("我的头啊", "我的桃儿啊")[-1])

    def test_restore_partial_word_and_weak_particle_inside_spoken_clause(self):
        for spoken, script in (("今天下午去办室开会", "今天下午去办公室开会"),
                               ("请把大家资料送过来", "请把大家的资料送过来")):
            tokens = timed(spoken)
            out, _, _, _, changes = apply(tokens, script)
            self.assertEqual(joined(out), script)
            self.assertEqual([(x["start_sec"], x["end_sec"]) for x in out],
                             [(x["start_sec"], x["end_sec"]) for x in tokens])
            self.assertEqual(changes[0]["asr_text"], "")
            self.assertEqual(display.original_slice(spoken, 0, len(script), changes), spoken)

    def test_suffix_add_and_remove_keep_original_punctuation_and_turns(self):
        for old, new in (("门口开满了花儿", "门口开满了花"), ("门口开满了花", "门口开满了花儿")):
            rest = "你快去看"
            tokens = timed(old + rest)
            tokens[len(old) - 1]["sentence_breaks"] = {"1": 2}
            snapshot = deepcopy(tokens)
            script = ScriptLines([new + "。", rest + "。"], ["甲", "乙"])
            out, breaks, speakers, sentences, edits = apply(tokens, script)
            self.assertEqual(snapshot, tokens)
            self.assertEqual(joined(out), new + rest)
            self.assertEqual((breaks, speakers, sentences), ([len(new)], {len(new)}, {len(new)}))
            self.assertEqual(out[-len(rest) - 1]["end_sec"], tokens[len(old) - 1]["end_sec"])
            self.assertEqual(out[-len(rest) - 1]["sentence_breaks"], {1 + int(new.endswith("儿")): 2})
            self.assertEqual(display.map_offset(len(old), edits), len(new))
            self.assertEqual(display.original_slice(old + rest, 0, len(new), edits), old)
            self.assertEqual(display.original_slice(old + rest, len(new), len(new + rest), edits), rest)

    def test_multi_character_token_keeps_other_character_times(self):
        src = dict(text="夜里能睡个好觉", start_sec=2., end_sec=3.4, sentence_breaks={7: 2})
        out, *_, edits = apply([src], "夜里能睡个囫囵觉")
        self.assertEqual([t["text"] for t in out], ["夜里能睡个", "囫囵", "觉"])
        self.assertAlmostEqual(out[1]["start_sec"], 3.)
        self.assertAlmostEqual(out[1]["end_sec"], 3.2)
        self.assertEqual(out[-1]["end_sec"], 3.4)
        self.assertEqual(out[-1]["sentence_breaks"], {1: 2})
        self.assertEqual(display.map_offset(7, edits), 8)

    def test_remaps_mixed_insert_delete_substitute_and_preserves_old_spelling(self):
        original = "捫口开满了花她刚买的花儿真好看夜里能睡个好觉"
        revised = "门" + original[1:]
        script = "门口开满了花儿。她刚买的花真好看。夜里能睡个囫囵觉。"
        old = [6, 15]
        out, edges, turns, strong, edits = apply(revised, script, original=original, breaks=old,
                                                  speakers=old, sentences=old)
        self.assertEqual(len(edits), 3)
        self.assertEqual(joined(out), script.replace("。", ""))
        self.assertEqual((edges, turns, strong), ([7, 15], {7, 15}, {7, 15}))
        self.assertEqual(display.original_slice(original, 0, 7, edits), original[:6])
        for end in range(len(joined(out)) + 1):
            left = display.original_slice(original, 0, end, edits)
            right = display.original_slice(original, end, len(joined(out)), edits)
            self.assertEqual(left + right, original)

    def test_only_same_spoken_clause_no_unperformed_or_repeated_words(self):
        spoken = "请把大家资料送过来"
        expected = "请把大家的资料送过来"
        for text, lines in (
                (spoken, [expected, expected]),
                (spoken + spoken, [expected]),
                (spoken, ["请把大家，的，资料送过来"]),
                (spoken, ["请把大家，过来，资料送过来"]),
                (spoken, ["请把大家", "的资料送过来"]),
                (spoken, ["请把大家立即写好的资料送过来"]),
                ("今天不要来了", ["今天不要来了", "快走"]),
                ("把她当成自己的女", ["把她当成自己的女儿"]),
                ("他们家的儿子刚到", ["他们家的子刚到"]),
                ("他把大家的文件交给我", ["他把大家的文书件交给我"]),
                ("哈" * 8, ["哈哈哈哈儿哈哈哈哈"])):
            with self.subTest(text=text, lines=lines):
                self.assertFalse(apply(text, lines)[-1])
        self.assertFalse(apply(spoken, expected, original=spoken[:-1])[-1])

    def test_speaker_names_hotwords_numbers_negation_and_turns_are_protected(self):
        spoken = "今天下午去办室开会"
        script = "今天下午去办公室开会"
        for key in ("breaks", "speakers", "sentences"):
            self.assertFalse(apply(spoken, script, **{key: [6]})[-1])
        self.assertFalse(apply(spoken, ScriptLines([script], ["办公室 OS"]))[-1])
        self.assertFalse(apply(spoken, ScriptLines([script], hotwords=["办公室"]))[-1])
        for new in ("不", "没", "无", "未", "三", "2", "美金", "他", "要", "A", "别", "女"):
            self.assertFalse(apply("明天下午我去看望你", f"明天下午我{new}去看望你")[-1])

    def test_short_replacement_cannot_use_another_speakers_well_matched_words(self):
        heard = "谁在外面我的头啊快开开门"
        lines = ScriptLines(["谁在外面？", "我的桃儿啊！", "快开开门！"], ["甲", "乙", "甲"])
        self.assertFalse(apply(heard, lines)[-1])
        self.assertFalse(apply(heard, "".join(lines), speakers=[4, 8])[-1])

    def test_no_gap_closing_or_untimed_insertion(self):
        text, script = "请把大家资料送过来", "请把大家的资料送过来"
        for case in ("collapsed", "pause", "negative", "nonfinite", "punctuation"):
            tokens = timed(text)
            if case == "collapsed":
                tokens[3]["end_sec"] = tokens[3]["start_sec"]
            if case == "pause":
                for t in tokens[4:]:
                    t["start_sec"] += .42
                    t["end_sec"] += .42
            if case == "negative":
                tokens[3]["start_sec"] = -1
            if case == "nonfinite":
                tokens[4]["start_sec"] = float("nan")
            if case == "punctuation":
                tokens[3]["sentence_breaks"] = {1: 3}
            with self.subTest(case=case):
                self.assertFalse(apply(tokens, script)[-1])
        collapsed = [dict(text=c, start_sec=0., end_sec=0.) for c in "夜里能睡个好觉"]
        self.assertFalse(apply(collapsed, "夜里能睡个囫囵觉")[-1])

    def test_extra_performed_passage_after_suffix_must_remain_verbatim(self):
        spoken = "门口开满了花"
        extra = "我还有别的话要说"
        following = "你赶快来看看"
        tokens = timed(spoken + extra + following)
        tokens[len(spoken)-1]["sentence_breaks"] = {1: 2}
        out, _, _, _, edits = apply(tokens, [spoken + "儿。", following])
        self.assertEqual(joined(out), spoken + "儿" + extra + following)
        self.assertEqual(edits[0]["before"], "")

    def test_no_new_projection_on_unchanged_text(self):
        with patch.object(display, "_project_edges", side_effect=AssertionError("unexpected extra pass")):
            self.assertFalse(apply("你今天几点回来", "你今天几点回来。")[-1])
            self.assertFalse(apply("我们大家要出发了", "我们大家不要出发了")[-1])


if __name__ == "__main__":
    unittest.main()
