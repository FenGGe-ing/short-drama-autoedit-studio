"""Guard partial-frame timing fixes at adjoining subtitle edges."""
import importlib.util
from pathlib import Path
import sys
import unittest


_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, subdir):
    spec = importlib.util.spec_from_file_location(
        name, _base / subdir / "__init__.py",
        submodule_search_locations=[str(_base / subdir)],
    )
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_package("_edge_timing", "")
_package("_edge_timing.core", "core")
_package("_edge_timing.engines", "engines")
from _edge_timing.core import pipeline_subtitles as sub


class ContinuousCuts(unittest.TestCase):
    def setUp(self):
        self.lines = ["等太阳升起来我们就出发"]
        self.cues = [
            dict(text="等太阳升起来", source="script", start_frame=0, end_frame=25),
            dict(text="我们就出发", source="asr", start_frame=25, end_frame=45),
        ]
        self.tokens = [dict(text=ch, start_sec=1.02 + (i-6)*.16, end_sec=1.02 + (i-5)*.16)
                       for i, ch in enumerate(self.lines[0])]
        self.wave = dict(step_ms=10, speech_db=[-19.0]*180, full_db=[-18.0]*180,
                         speech_islands=[dict(start_sec=.02, end_sec=1.76)])

    def check(self, expected=25, *, protected=(), fps=25):
        sub._retime_joined_cues(self.cues, self.tokens, self.wave, fps, 13, self.lines, set(protected))
        self.assertEqual(self.cues[0]["end_frame"], expected)
        self.assertEqual(self.cues[1]["start_frame"], expected)

    def test_gives_only_the_fractional_frame_to_the_outgoing_syllable(self):
        self.check(26)
        self.check(26)

    def test_extra_frame_needs_confirmation_in_both_bands(self):
        self.wave["speech_db"][107] = -38.0
        self.check(26)
        self.setUp()
        self.wave["speech_db"][107] = self.wave["full_db"][107] = -38.0
        self.check(27)

    def test_two_frame_evidence_with_one_frame_of_reading_margin(self):
        self.wave["speech_db"][107] = self.wave["full_db"][107] = -38.0
        self.cues[1]["end_frame"] = 39
        self.check(26)
        self.check(26)
        self.assertEqual(self.cues[1]["end_frame"] - self.cues[1]["start_frame"], 13)

    def test_decimal_word_duration_at_threshold_is_not_lost_to_subtraction(self):
        # 1.02 - .72 is slightly larger than .30 in binary floating point.
        self.tokens[5]["start_sec"] = .72
        self.tokens[4]["end_sec"] = .72
        self.check(26)
        self.setUp()
        self.tokens[5]["start_sec"] = .719
        self.check()

    def test_short_group_requires_shared_context_and_dual_band_recovery(self):
        for case in ("strong", "flat", "gap", "turn", "manual", "dispute", "punctuation", "start"):
            with self.subTest(case=case):
                self.setUp()
                self.cues[0].update(text="起来", start_frame=12)
                self.cues.insert(0, dict(text="等太阳升", start_frame=0, end_frame=12, source="script"))
                if case != "flat":
                    self.wave["speech_db"][107] = self.wave["full_db"][107] = -38.0
                if case == "manual":
                    self.cues[0]["source"] = "manual"
                elif case == "gap":
                    self.cues[0]["end_frame"] = 11
                elif case == "dispute":
                    self.cues[0]["_script_issues"] = [{"code": "WARN_TIMING_UNCERTAIN"}]
                elif case == "punctuation":
                    self.lines = ["等太阳升，起来我们就出发"]
                elif case == "start":
                    self.tokens = self.tokens[4:]
                    self.cues.pop(0)
                protected = {4} if case == "turn" else set()
                sub._retime_joined_cues(self.cues, self.tokens, self.wave, 25, 12, self.lines, protected)
                expected = 27 if case == "strong" else 25
                self.assertEqual(self.cues[-2]["end_frame"], expected)
                self.assertEqual(self.cues[-1]["start_frame"], expected)
                self.assertEqual(self.cues[-2]["start_frame"], 12)

    def test_one_bin_needs_independent_voiced_pulse(self):
        self.tokens[5]["end_sec"] = self.tokens[6]["start_sec"] = 1.01
        self.check()
        self.wave["speech_db"][97:100] = [-34.0]*3
        self.wave["speech_db"][106:109] = [-29.0]*3
        self.check(26)

    def test_cannot_cross_a_turn_or_a_punctuated_sentence(self):
        self.check(protected={6})
        self.lines = ["等太阳升起来", "我们就出发"]
        self.check()
        self.lines = ["等太阳升起来，我们就出发"]
        self.check()

    def test_anchor_must_be_unique_even_across_punctuation(self):
        self.lines.append("升起来，我门没关")
        self.lines.append("升起来，我们就")
        self.check()
        self.lines[-1] = "升起来我们就"
        self.check()

    def test_repeated_spoken_anchor(self):
        self.cues.append(dict(text="升起来我们就", start_frame=45, end_frame=60, source="asr"))
        self.tokens.extend(self.tokens[3:9])
        self.check()

    def test_prefix_loss_or_insertion_suspends_the_whole_adjustment(self):
        self.cues[0]["text"] = "太阳升起来"
        self.check()
        self.cues[0]["text"] = "等到太阳升起来"
        self.check()
        self.cues[0]["text"] = "待太阳升起来"
        self.check()

    def test_multi_character_tokens_touching_cut_are_untouched(self):
        self.tokens[5]["text"] += "我"
        self.tokens.pop(6)
        self.check()
        self.setUp()
        self.tokens[5]["text"] = "起来"
        self.tokens.pop(4)
        self.check()

    def test_invalid_or_missing_levels_never_trigger(self):
        for band in ("speech_db", "full_db"):
            for level in (float("nan"), float("inf"), float("-inf"), None):
                self.setUp()
                self.wave[band][106] = level
                self.check()
            self.setUp()
            self.wave.pop(band)
            self.check()

    def test_gap_and_quiet_boundary_are_untouched(self):
        self.wave["speech_islands"] = [dict(start_sec=.1,end_sec=1),dict(start_sec=1.08,end_sec=1.8)]
        self.check()
        self.setUp()
        self.wave["speech_db"][96:105] = [-55.0]*9
        self.check()

    def test_manual_unsupported_and_flagged_cues_are_untouched(self):
        for key, value in (("source", "llm"), ("source", "manual"), ("_script_issues", [{"code":"SCRIPT_ADOPTED"}])):
            self.setUp()
            self.cues[0][key] = value
            self.check()

    def test_protects_minimum_duration_and_short_incoming_word(self):
        self.cues[1]["end_frame"] = 38
        self.check()
        self.setUp()
        self.tokens[6]["end_sec"] = 1.06
        self.check()
        self.setUp()
        self.tokens[5]["end_sec"] = 1.0
        self.check()

    def test_exact_frame_cannot_be_extended(self):
        self.tokens[5]["end_sec"] = self.tokens[6]["start_sec"] = 1.0
        self.check()

    def test_does_not_close_existing_gap(self):
        self.cues[0]["end_frame"] = 24
        sub._retime_joined_cues(self.cues, self.tokens, self.wave, 25, 13, self.lines, set())
        self.assertEqual([r["end_frame"] for r in self.cues], [24,45])
        self.assertEqual([r["start_frame"] for r in self.cues], [0,25])
