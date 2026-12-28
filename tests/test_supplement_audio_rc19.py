"""Offline A2 verification with synthetic arrays and scripted batch responses."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("需要便携版 ASR Python 中的 NumPy。")

_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, part):
    spec = importlib.util.spec_from_file_location(
        name, _base / part / "__init__.py",
        submodule_search_locations=[str(_base / part)],
    )
    package = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)


_package("_rc19_secondary", "")
_package("_rc19_secondary.core", "core")
_package("_rc19_secondary.engines", "engines")
from _rc19_secondary.core.pipeline_subtitles import _recognized_tokens
from _rc19_secondary.core.supplement_audio import insert_verified, read_windows


LEFT, MISSING, RIGHT = "大家都到齐了", "先帮我拿伞", "咱们出发吧"
FPS, RATE = 25, 16000


def timed(text, onset, step=.16):
    return [dict(text=ch, start_sec=onset + i * step, end_sec=onset + (i + 1) * step)
            for i, ch in enumerate(text)]


def pair(text=MISSING, *, second=None, tokens=None):
    if tokens is None:
        tokens = timed(text, .12)
    return [dict(asr_text=text + "。", asr_tokens=tokens),
            dict(asr_text=(text if second is None else second) + "！")]


def clip(window):
    count = round((window["end"] - window["start"]) * RATE / FPS)
    used = [dict(track="A2", overlap=[window["start"], window["end"]])]
    return np.linspace(-.18, .18, count, dtype=np.float32), used, {}


class SupplementAudio(unittest.TestCase):
    def setUp(self):
        self.main = timed(LEFT, 0.) + timed(RIGHT, 2.4)
        self.window = dict(start=25, end=60, holes=[[28, 42]], clips=[dict(track="A2")])
        self.script = [LEFT, MISSING, RIGHT]
        self.pool = Mock()
        self.pool.transcribe_segments.return_value = pair()
        self.pool.separate.side_effect = lambda raw, sr: raw / 2
        self.decode = Mock(side_effect=clip)

    def read(self, **changes):
        opts = dict(windows=[self.window], primary=self.main, reference=self.script,
                    free=[(0, 90)], fps=FPS, language="Chinese", pool=self.pool,
                    decode=self.decode, tokenize=_recognized_tokens)
        return read_windows(**{**opts, **changes})

    def test_overlap_with_any_earlier_word_is_rejected(self):
        # An earlier sustained syllable may outlast the final collapsed token.
        self.main[len(LEFT) - 2]["end_sec"] = 1.4
        self.assertFalse(self.read()[0])

    def test_same_nonzero_span_for_all_words_is_not_alignment(self):
        collapsed = [dict(text=ch, start_sec=.12, end_sec=.92) for ch in MISSING]
        self.pool.transcribe_segments.return_value = pair(tokens=collapsed)
        self.assertFalse(self.read()[0])

    def test_only_interjections_do_not_prove_a_missing_sentence(self):
        for text in ("啊啊啊", "嗯嗯啊呀", "哦哎呀", "啊哎呀嗯哟哦", "砰咚哐嘭啪嗒"):
            self.pool.transcribe_segments.return_value = pair(text)
            with self.subTest(text=text):
                self.assertFalse(self.read(reference=[LEFT, text, RIGHT])[0])

    def test_missing_optional_separator_does_not_interrupt_a1(self):
        del self.pool.separate
        accepted, failures = self.read(separate=True)
        self.assertFalse(accepted)
        self.assertGreater(failures, 0)

    def test_corroborated_dialogue_may_extend_beyond_the_a1_hole(self):
        original = deepcopy(self.main)
        accepted, failures = self.read()
        self.assertEqual(failures, 0)
        [item] = accepted
        self.assertEqual((item["text"], item["pos"]), (MISSING, len(LEFT)))
        self.assertAlmostEqual(item["onset"], 1.12)
        self.assertAlmostEqual(item["stop"], 1.92)
        self.assertGreater(item["stop"], self.window["holes"][0][1] / FPS)
        self.assertEqual(self.main, original)
        [chunks], options = self.pool.transcribe_segments.call_args
        self.assertEqual(options, dict(language="Chinese", context=""))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[1]) - len(chunks[0]), 2 * round(.18 * RATE))

    def test_insert_preserves_all_a1_words_and_untouched_samples(self):
        for separate in (False, True):
            with self.subTest(separate=separate):
                additions, failures = self.read(separate=separate)
                self.assertEqual(failures, 0)
                [addition] = additions
                a, b = addition["first"], addition["last"]
                audio = np.linspace(-.96, .96, 4 * RATE, dtype=np.float32)
                model = np.full_like(audio, -.98) if separate else audio
                original, model_before = audio.copy(), model.copy()
                words = deepcopy(self.main)
                used = [dict(track="A1", overlap=[0, 24])]
                output = insert_verified(self.main, additions, audio, model, FPS, used)
                self.assertEqual(self.main, words)
                self.assertEqual(output, words[:len(LEFT)] + addition["tokens"] + words[len(LEFT):])
                self.assertEqual("".join(t["text"] for t in output), LEFT + MISSING + RIGHT)
                np.testing.assert_array_equal(audio[:a], original[:a])
                np.testing.assert_array_equal(audio[b:], original[b:])
                np.testing.assert_array_equal(model[:a], model_before[:a])
                np.testing.assert_array_equal(model[b:], model_before[b:])
                part = slice(a - addition["base"], b - addition["base"])
                raw = clip(self.window)[0][part]
                np.testing.assert_array_equal(audio[a:b], np.clip(original[a:b] + raw, -1, 1))
                expected = raw / 2 if separate else raw
                np.testing.assert_array_equal(model[a:b], np.clip(model_before[a:b] + expected, -1, 1))
                self.assertEqual(used[0], dict(track="A1", overlap=[0, 24]))
                self.assertEqual(len(used), 2)
                self.assertEqual(used[-1]["track"], "A2")

    def test_refused_window_never_changes_the_review_buffer(self):
        samples = np.full(RATE * 4, .2, dtype=np.float32)
        before = samples.copy()
        used = []
        self.assertEqual(insert_verified(self.main, [], samples, samples, FPS, used), self.main)
        np.testing.assert_array_equal(samples, before)
        self.assertEqual(used, [])

    def test_manual_ranges_and_unusable_windows_are_skipped_before_decoding(self):
        for free in ([], [(0, 24), (60, 90)], [(0, 48), (50, 90)], [(26, 70)]):
            with self.subTest(free=free):
                self.assertEqual(self.read(free=free), ([], 0))
        for override in (dict(holes=[]), dict(end=30), dict(end=850)):
            self.assertEqual(self.read(windows=[{**self.window, **override}], free=[(0, 1000)]), ([], 0))
        self.assertEqual(self.read(language="English"), ([], 0))
        self.assertEqual(self.read(primary=[]), ([], 0))
        self.assertEqual(self.read(reference=[]), ([], 0))
        self.decode.assert_not_called()
        self.pool.transcribe_segments.assert_not_called()

    def test_overlapping_neighbors_and_insufficient_hole_coverage(self):
        for early, late in ((1.13, 2.4), (.96, 1.91)):
            words = deepcopy(self.main)
            words[len(LEFT) - 1]["end_sec"] = early
            words[len(LEFT)]["start_sec"] = late
            with self.subTest(left_stop=early, right_start=late):
                self.assertFalse(self.read(primary=words)[0])
        for hole in ([[46, 49]], [[50, 59]]):
            self.assertFalse(self.read(windows=[{**self.window, "holes": hole}])[0])

    def test_context_handles_are_bounded_by_existing_words(self):
        self.main[len(LEFT) - 1]["end_sec"] = 1.08
        self.main[len(LEFT)]["start_sec"] = 1.99
        additions, _ = self.read()
        [addition] = additions
        self.assertEqual(addition["first"], round(1.08 * RATE))
        self.assertEqual(addition["last"], round(1.99 * RATE))

    def test_different_asr_readings_and_unconfirmed_text_are_not_added(self):
        self.pool.transcribe_segments.return_value = pair(second="请帮我拿伞")
        self.assertFalse(self.read()[0])
        self.pool.transcribe_segments.return_value = pair()
        for script in ([LEFT, "给我拿把伞", RIGHT], [MISSING, LEFT, RIGHT],
                       [LEFT, MISSING, MISSING, RIGHT], [MISSING]):
            with self.subTest(script=script):
                self.assertFalse(self.read(reference=script)[0])
        self.pool.transcribe_segments.return_value = pair(LEFT)
        self.assertFalse(self.read(reference=[LEFT, LEFT, RIGHT])[0])

    def test_repeated_recognition_in_two_windows_cannot_duplicate_the_sentence(self):
        self.pool.transcribe_segments.return_value = pair() + pair()
        second = dict(start=65, end=95, holes=[[65, 95]], clips=[dict(track="A2")])
        words = timed(LEFT, 0.) + timed(RIGHT, 4.)
        additions, failures = self.read(windows=[self.window, second], primary=words, free=[(0, 125)])
        self.assertEqual((len(additions), failures), (1, 0))
        self.assertEqual(additions[0]["text"], MISSING)

    def test_two_independent_missing_lines_at_one_multiword_token_boundary(self):
        # A1 resumes under the tail of the second A2 line, before its next spoken word.
        first, second = "先帮我拿伞", "小心别淋湿了"
        primary = [dict(text=LEFT, start_sec=0., end_sec=.94),
                   dict(text=RIGHT, start_sec=4., end_sec=5.)]
        west = dict(start=25, end=60, clips=[], holes=[[25, 60]])
        east = dict(start=62, end=99, clips=[], holes=[[62, 78]])
        self.pool.transcribe_segments.return_value = pair(first) + pair(second)
        additions, failures = self.read(windows=[west, east], primary=primary,
                                        reference=[LEFT, first, second, RIGHT], free=[(0, 125)])
        self.assertEqual(failures, 0)
        self.assertEqual([(a["pos"], a["text"]) for a in additions], [(1, first), (1, second)])
        samples = np.full(5 * RATE, .01, dtype=np.float32)
        initial = samples.copy()
        used = []
        result = insert_verified(primary, additions, samples, samples, FPS, used)
        self.assertEqual("".join(t["text"] for t in result), LEFT + first + second + RIGHT)
        self.assertEqual(len(used), 2)
        self.assertGreater(used[1]["overlap"][1], 78)
        a, b = additions[0]["last"], additions[1]["first"]
        self.assertLess(a, b)
        np.testing.assert_array_equal(samples[a:b], initial[a:b])

    def test_missing_invalid_or_unreliable_token_times_do_not_pass(self):
        samples = timed(MISSING, .12)
        for tokens in ([], samples[:-1], timed(MISSING, .12, step=0.), timed(MISSING, .12, step=.01),
                       list(reversed(samples)), [{**samples[0], "end_sec": float("nan")}, *samples[1:]],
                       [dict(text=MISSING, start_sec=.12, end_sec=.92)],
                       [{**samples[0], "end_sec": 1.3}, *samples[1:]]):
            with self.subTest(count=len(tokens)):
                self.pool.transcribe_segments.return_value = pair(tokens=tokens)
                self.assertFalse(self.read()[0])

    def test_faulty_decoder_or_model_does_not_change_the_primary_transcript(self):
        saved = deepcopy(self.main)
        for bad in (ValueError("bad source"), OSError("unavailable")):
            self.assertEqual(self.read(decode=Mock(side_effect=bad)), ([], 1))
        for bad in (np.full(RATE, np.nan), np.zeros(10)):
            self.assertFalse(self.read(decode=lambda _: (bad, [1], []))[0])
        self.assertFalse(self.read(decode=lambda _: (np.ones(RATE), [], []))[0])
        for fault in (RuntimeError("model unavailable"), ValueError("invalid batch")):
            self.pool.transcribe_segments.side_effect = fault
            self.assertEqual(self.read(), ([], 1))
        self.pool.transcribe_segments.side_effect = None
        for replies in ([], [None], [None, None], [{}], [pair()[0], None]):
            self.pool.transcribe_segments.return_value = replies
            self.assertEqual(self.read(), ([], 1))
        self.assertEqual(self.main, saved)

    def test_corruption_during_separation_fails_closed(self):
        for invalid in (np.ones(20), np.full(22400, np.inf)):
            self.pool.separate.side_effect = lambda raw, sr: invalid
            self.assertEqual(self.read(separate=True), ([], 1))
        self.pool.transcribe_segments.assert_not_called()

    def test_failed_batch_is_bounded_and_does_not_schedule_more_work(self):
        self.pool.transcribe_segments.side_effect = RuntimeError("bad model")
        windows = [dict(start=i * 25, end=(i + 1) * 25, holes=[[i * 25, (i + 1) * 25]])
                   for i in range(1, 7)]
        self.assertEqual(self.read(windows=windows, free=[(0, 200)]), ([], 4))
        self.assertEqual(self.decode.call_count, 4)
        self.pool.transcribe_segments.assert_called_once()
        self.assertEqual(len(self.pool.transcribe_segments.call_args.args[0]), 8)

    def test_unvoiced_candidate_cannot_use_other_activity_in_the_same_clip(self):
        signal, used, stats = clip(self.window)
        for flat in (0., .43):
            raw = signal.copy()
            raw[round(.10 * RATE):round(.95 * RATE)] = flat
            with self.subTest(flat=flat):
                self.assertFalse(self.read(decode=lambda w: (raw, used, stats))[0])
        self.pool.separate.side_effect = lambda raw, sr: np.zeros_like(raw)
        self.assertFalse(self.read(separate=True)[0])

    def test_several_decoded_cuts_must_cover_the_whole_verified_phrase(self):
        signal, _, stats = clip(self.window)
        for intervals, expected in [
            ([(25, 39), (39, 60)], True), ([(38, 60), (25, 39)], True),
            ([(25, 39), (40, 60)], False), ([(53, 60)], False), ([(25, 43)], False),
        ]:
            used = [dict(track="A2", overlap=list(pair)) for pair in intervals]
            with self.subTest(intervals=intervals):
                self.assertEqual(bool(self.read(decode=lambda w: (signal, used, stats))[0]), expected)

    def test_missing_decode_ranges_cannot_confirm_the_words(self):
        signal, _, stats = clip(self.window)
        for invalid in ([{"track": "A2"}], [{"track": "A2", "overlap": []}],
                        [{"track": "A2", "overlap": [25, 60]}, {"track": "A2"}]):
            with self.subTest(invalid=invalid):
                self.assertFalse(self.read(decode=lambda w: (signal, invalid, stats))[0])

    def test_short_reply_survives_a_cut_in_the_middle_of_a_word(self):
        text = "赶紧走"
        window = dict(start=245, end=276, holes=[[253, 276]], clips=[{}, {}])
        used = [dict(track="A2", overlap=[245, 257]), dict(track="A2", overlap=[257, 276])]
        tokens = [dict(text=ch, start_sec=a / 25, end_sec=b / 25)
                  for ch, a, b in zip(text, [10, 14, 20], [14, 20, 22])]
        primary = timed(LEFT, 8.9) + timed(RIGHT, 11.4)
        self.pool.transcribe_segments.return_value = pair(text, tokens=tokens)
        additions, failures = self.read(primary=primary, reference=[LEFT, text, RIGHT], free=[(0, 330)],
                                        windows=[window], decode=lambda w: (clip(w)[0], used, {}))
        self.assertEqual(failures, 0)
        [addition] = additions
        self.assertEqual(addition["text"], text)
        self.assertAlmostEqual(addition["onset"] * FPS, 255)
        self.assertAlmostEqual(addition["stop"] * FPS, 267)


if __name__ == "__main__":
    unittest.main()
