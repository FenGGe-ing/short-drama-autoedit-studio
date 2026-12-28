"""The script may propose a short prefix. Three independent crops must confirm it."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock


_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, directory):
    spec = importlib.util.spec_from_file_location(
        name, _base / directory / "__init__.py",
        submodule_search_locations=[str(_base / directory)],
    )
    package = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)


_package("_rc19_prefix", "")
_package("_rc19_prefix.core", "core")
_package("_rc19_prefix.engines", "engines")
from _rc19_prefix.core.spoken_prefix import recover_prefixes


def _raw(text, timed):
    return {"asr_text": text, "asr_tokens": [
        {"text": c, "start_sec": a / 100, "end_sec": b / 100} for c, a, b in timed
    ]}


class PrefixTests(unittest.TestCase):
    def fixture(self, *cases):
        self.tokens, self.lines, self.replies = [], [], []
        self.wave = {"step_ms": 10, "speech_islands": [], "speech_db": [-28] * 6000}
        now = 0
        for left, word, right in cases:
            if left:
                self.lines.append(left + "？")
                for char in left:
                    self.tokens.append({"text": char, "start_sec": now / 100, "end_sec": (now + 24) / 100})
                    now += 24
                self.tokens[-1]["sentence_breaks"] = {1: 2}
            self.lines.append(word + "，" + right + "。")
            gap = 16 * (1 + len(word))
            self.wave["speech_islands"].append({"start_sec": (now + 8) / 100, "end_sec": (now + gap + 24) / 100})
            now += gap
            for char in right:
                self.tokens.append({"text": char, "start_sec": now / 100, "end_sec": (now + 24) / 100})
                now += 24
            lead = [(char, 8 + i * 16, 24 + i * 16) for i, char in enumerate(word)]
            self.replies.extend((
                _raw(word + "。", lead),
                _raw(word + "，" + right[0], lead + [(right[0], gap, gap + 24)]),
                _raw(right[0], [(right[0], 0, 24)]),
            ))
        self.pool = Mock()
        self.pool.transcribe_segments.return_value = self.replies
        self.free = [(0, 1500)]

    def apply(self):
        return recover_prefixes(
            self.tokens, self.lines, range(60 * 16000), self.pool, self.wave, self.free, 25, "Chinese",
        )

    def test_signed_evidence_precedes_address_and_leaves_original_punctuation(self):
        self.fixture(("刚到家吗", "哎", "姐这边有你的信"))
        original = deepcopy(self.tokens)
        tokens, changes = self.apply()
        self.assertEqual(self.tokens, original)
        self.assertEqual("".join(t["text"] for t in tokens), "刚到家吗哎姐这边有你的信")
        self.assertEqual(tokens[3]["sentence_breaks"], {1: 2})
        self.assertEqual(tokens[4]["sentence_breaks"], {1: 3})
        self.assertEqual(tokens[5:], original[4:])
        self.assertEqual(changes[0]["offset"], 4)
        self.assertAlmostEqual(changes[0]["start_sec"], 1.04)
        self.assertAlmostEqual(changes[0]["end_sec"], 1.20)
        args, opts = self.pool.transcribe_segments.call_args
        self.assertEqual(opts, {"language": "Chinese", "context": ""})
        self.assertEqual([len(chunk) for chunk in args[0]], [5120, 8960, 3840])

    def test_two_inserts_offsets_are_in_the_final_text(self):
        self.fixture(("", "师傅", "请帮我看看轮子"), ("到底去哪", "喂", "你先听我解释"))
        tokens, added = self.apply()
        self.assertEqual([(c["offset"], c["text"]) for c in added], [(0, "师傅"), (13, "喂")])
        self.assertEqual(tokens[0]["text"], "师")
        self.assertEqual(tokens[1]["text"], "傅")
        self.assertEqual(tokens[13]["text"], "喂")
        self.assertTrue(all(a["end_sec"] <= b["start_sec"] for a, b in zip(tokens, tokens[1:])))

    def test_no_model_for_whole_sentence_numbers_negatives_or_repeated_prefix(self):
        for word in ("不", "没有", "二", "别", "妈妈", "一", "叔叔", "唱歌", "没有啊"):
            with self.subTest(word=word):
                self.fixture(("这是谁的", word, "请听我的解释"))
                self.assertEqual(self.apply()[1], [])
                self.pool.transcribe_segments.assert_not_called()
        self.fixture(("这是谁的", "哎", "请听我的解释"))
        for lines in (["这是谁的？", "哎。", "请听我的解释。"], ["这是谁的？哎！请听我的解释。"]):
            self.lines = lines
            self.assertEqual(self.apply()[1], [])
            self.pool.transcribe_segments.assert_not_called()
        self.fixture(("他要去哪", "哎", "哎我还没走呢"))
        self.assertEqual(self.apply()[1], [])
        self.pool.transcribe_segments.assert_not_called()

    def test_no_model_for_missing_interior_word_or_no_time_or_energy(self):
        for situation in ("interior", "adjacent", "quiet", "manual", "no_onset", "original"):
            with self.subTest(situation=situation):
                self.fixture(("明天来吗", "哎", "姐这边有你的信"))
                if situation == "interior":
                    self.lines = ["明天来吗哎姐这边有你的信"]
                elif situation == "adjacent":
                    self.tokens[3]["end_sec"] = self.tokens[4]["start_sec"]
                elif situation == "quiet":
                    self.wave["speech_db"] = [-65] * 6000
                elif situation == "manual":
                    self.free = [(0, 24), (32, 500)]
                elif situation == "no_onset":
                    self.wave["speech_islands"] = []
                else:
                    self.lines = ["明天来吗？", "姐这边有你的信。"]
                self.assertEqual(self.apply(), (self.tokens, []))
                self.pool.transcribe_segments.assert_not_called()

    def test_reject_any_disagreement_or_unreliable_alignment(self):
        for reason in ("isolated", "combined", "control", "timing", "zero", "duplicate", "short", "error"):
            with self.subTest(reason=reason):
                self.fixture(("明天来吗", "哎", "姐这边有你的信"))
                if reason == "isolated":
                    self.replies[0]["asr_text"] = "啊"
                elif reason == "combined":
                    self.replies[1]["asr_text"] = "姐"
                elif reason == "control":
                    self.replies[2]["asr_text"] = "哎姐"
                elif reason == "timing":
                    self.replies[1]["asr_tokens"][0]["start_sec"] = .21
                elif reason == "zero":
                    self.replies[1]["asr_tokens"][0]["end_sec"] = .08
                elif reason == "duplicate":
                    self.replies[1]["asr_tokens"].append(dict(self.replies[1]["asr_tokens"][-1]))
                elif reason == "short":
                    self.replies.pop()
                else:
                    self.pool.transcribe_segments.side_effect = RuntimeError("local model unavailable")
                self.assertEqual(self.apply(), (self.tokens, []))
                self.pool.transcribe_segments.assert_called_once()

    def test_cap_three_groups_per_timeline(self):
        self.fixture(
            ("明天来吗", "哎", "姐这边有你的信"), ("到底去哪", "喂", "你先听我解释"),
            ("还有谁在", "哥", "这件事你别管"), ("几点回家", "妈", "今晚加班了"),
        )
        del self.replies[9:]
        _, changes = self.apply()
        self.assertEqual(len(changes), 3)
        self.pool.transcribe_segments.assert_called_once()
        self.assertEqual(len(self.pool.transcribe_segments.call_args.args[0]), 9)


if __name__ == "__main__":
    unittest.main()
