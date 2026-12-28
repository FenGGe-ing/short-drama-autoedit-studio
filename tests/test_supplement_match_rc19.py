"""Text-only regression tests for the cross-track ASR evidence gate."""

import importlib.util
from pathlib import Path
import sys
import unittest


_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, folder):
    spec = importlib.util.spec_from_file_location(
        name, _base / folder / "__init__.py",
        submodule_search_locations=[str(_base / folder)],
    )
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_package("_rc19_supplement", "")
_package("_rc19_supplement.core", "core")
_package("_rc19_supplement.engines", "engines")
from _rc19_supplement.core.reference_context import ScriptLines
from _rc19_supplement.core.supplement_match import corroborate_gap


LEFT = "登记表已经交给前台"
RIGHT = "咱们明天一早就出发"
PRIMARY = LEFT + RIGHT
CUT = len(LEFT)
SHORT = "放开我"
FIRST = "这件事我已经告诉了所有人"
SECOND = "我想去南边接孩子们回来"


class SupplementMatchTests(unittest.TestCase):
    def test_only_one_valid_offset_for_the_whole_short_utterance(self):
        lines = [LEFT + "。", SHORT + "！", RIGHT + "。"]
        accepted = [i for i in range(len(PRIMARY) + 1) if corroborate_gap(lines, PRIMARY, i, SHORT)]
        self.assertEqual(accepted, [CUT])

    def test_independent_recognitions_in_one_gap_do_not_need_the_other_lines(self):
        lines = [LEFT, FIRST, SHORT, SECOND, RIGHT]
        for heard in (FIRST, SECOND, SHORT):
            with self.subTest(heard=heard):
                self.assertTrue(corroborate_gap(lines, PRIMARY, CUT, heard))
        self.assertFalse(corroborate_gap(lines, PRIMARY, CUT, FIRST + SECOND))
        self.assertEqual(lines, [LEFT, FIRST, SHORT, SECOND, RIGHT])

    def test_accept_exact_clause_and_preserve_missing_unspoken_clauses(self):
        lines = [LEFT, FIRST + "，" + SECOND + "。", RIGHT]
        self.assertTrue(corroborate_gap(lines, PRIMARY, CUT, SECOND))
        self.assertTrue(corroborate_gap(lines, PRIMARY, CUT, FIRST + SECOND))
        self.assertFalse(corroborate_gap(lines, PRIMARY, CUT, SECOND[1:]))
        self.assertFalse(corroborate_gap(lines, PRIMARY, CUT, FIRST + "额外台词"))

    def test_missing_script_or_unheard_or_phonetically_similar_is_not_evidence(self):
        lines = [LEFT, FIRST, RIGHT]
        self.assertFalse(corroborate_gap([], PRIMARY, CUT, FIRST))
        self.assertFalse(corroborate_gap([LEFT, RIGHT], PRIMARY, CUT, FIRST))
        for heard in ("", "啊", "嗯", "好", SECOND, FIRST.replace("事", "市"), FIRST.replace("已", "未")):
            self.assertFalse(corroborate_gap(lines, PRIMARY, CUT, heard))

    def test_decline_repeated_dialogue_and_ambiguous_context(self):
        for lines in ([LEFT, FIRST, FIRST, RIGHT], [LEFT, FIRST, RIGHT, LEFT],
                      [LEFT, FIRST, RIGHT, RIGHT], [RIGHT, FIRST, LEFT]):
            self.assertFalse(corroborate_gap(lines, PRIMARY, CUT, FIRST))
        self.assertFalse(corroborate_gap([LEFT, FIRST, RIGHT], PRIMARY + FIRST, CUT, FIRST))
        self.assertFalse(corroborate_gap([LEFT, FIRST, RIGHT], PRIMARY + LEFT, CUT, FIRST))

    def test_decline_weak_anchors_and_unbounded_tails(self):
        for left, right in (("看", RIGHT), (LEFT, "去吧"), ("", RIGHT), (LEFT, ""), ("哈哈哈哈哈哈", RIGHT)):
            self.assertFalse(corroborate_gap([left, FIRST, right], left + right, len(left), FIRST))
        for offset in (-1, True, CUT + .1, 0, len(PRIMARY), len(PRIMARY) + 2):
            self.assertFalse(corroborate_gap([LEFT, FIRST, RIGHT], PRIMARY, offset, FIRST))

    def test_outside_the_specific_gap_cannot_be_borrowed(self):
        lines = [FIRST, LEFT, "中间确实漏了别的话", RIGHT, SECOND]
        for heard in (FIRST, SECOND):
            self.assertFalse(corroborate_gap(lines, PRIMARY, CUT, heard))

    def test_interjections_names_isolated_words_and_short_fragments_are_rejected(self):
        for heard in ("好", "嗯", "砰砰砰", "呵哈啊", "合同书", "三千块", SHORT * 2):
            self.assertFalse(corroborate_gap([LEFT, heard, RIGHT], PRIMARY, CUT, heard))
        self.assertFalse(corroborate_gap([LEFT, SHORT + "，我还有事要办。", RIGHT], PRIMARY, CUT, SHORT))
        self.assertFalse(corroborate_gap([LEFT, "现在马上" + SHORT, RIGHT], PRIMARY, CUT, SHORT))
        self.assertFalse(corroborate_gap(ScriptLines([LEFT, FIRST, RIGHT], hotwords=[FIRST]), PRIMARY, CUT, FIRST))
        labels = ["甲", "乙", FIRST]
        self.assertFalse(corroborate_gap(ScriptLines([LEFT, FIRST, RIGHT], speakers=labels), PRIMARY, CUT, FIRST))


if __name__ == "__main__":
    unittest.main()
