"""Synthetic CPU-only checks for conservative dialogue prosody evidence."""
from pathlib import Path
import json
import math
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import dialogue_prosody as prosody


RATE = 16000


def tone(f0, duration, amplitude, *, rate=RATE):
    """Periodic voiced-like harmonic tone with short anti-click fades."""
    count = int(round(duration * rate))
    time = np.arange(count, dtype=np.float64) / rate
    signal = amplitude * (
        0.70 * np.sin(2.0 * math.pi * f0 * time)
        + 0.22 * np.sin(2.0 * math.pi * 2.0 * f0 * time + 0.25)
        + 0.08 * np.sin(2.0 * math.pi * 3.0 * f0 * time + 0.55)
    )
    fade = min(count // 4, int(round(0.008 * rate)))
    if fade:
        signal[:fade] *= np.linspace(0.0, 1.0, fade)
        signal[-fade:] *= np.linspace(1.0, 0.0, fade)
    return signal


def write_pcm(path, spans, *, duration, noise_db=-62.0, rate=RATE, seed=5, channels=1):
    rng = np.random.default_rng(seed)
    count = int(round(duration * rate))
    noise_amplitude = 10.0 ** (noise_db / 20.0)
    signal = rng.normal(0.0, noise_amplitude, count)
    for start, end, f0, amplitude in spans:
        first, last = int(round(start * rate)), int(round(end * rate))
        signal[first:last] += tone(f0, (last - first) / rate, amplitude, rate=rate)
    quantized = np.round(np.clip(signal, -0.98, 0.98) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        if channels == 1:
            stream.writeframes(quantized.tobytes())
        else:
            stream.writeframes(np.repeat(quantized[:, None], channels, axis=1).tobytes())
    return path


def make_row(path, units, mapping, *, duration):
    return {
        "path": "synthetic.mp4",
        "wav": str(path),
        "units": units,
        "map": dict(mapping),
        "untimed": {},
        "duration": duration,
        "fps": 25,
        "n": int(round(duration * 25)),
    }


def make_line(text, **extra):
    return dict({"speaker": "角色", "text": text, "scene": "合成场景"}, **extra)


def make_group(row, text, script_start, script_end, a, b, line=1):
    return {
        "row": row,
        "text": text,
        "script_start": script_start,
        "script_end": script_end,
        "a": a,
        "b": b,
        "line": line,
    }


class DialogueProsodyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_pause_relative_emphasis_pitch_and_line_mapping(self):
        text = "你给我滚出去"
        spans = [
            (0.20, 0.42, 155, 0.22),
            (0.42, 0.64, 160, 0.23),
            (0.64, 0.86, 162, 0.21),
            (1.26, 1.58, 205, 0.58),
            (1.58, 1.80, 175, 0.28),
            (1.80, 2.02, 150, 0.16),
        ]
        wav = write_pcm(self.root / "emphatic.wav", spans, duration=2.40)
        units = [[char, first, last] for char, (first, last, _, _) in zip(text, spans)]
        mapping = {index: index for index in range(len(text))}
        row = make_row(wav, units, mapping, duration=2.40)
        lines = [make_line(text)]
        group = make_group(row, text, 0, len(text), spans[0][0], spans[-1][1])
        report = {"warnings": []}

        self.assertIsNone(prosody.annotate({}, [row], [group], lines, report))
        evidence = group["prosody"]
        self.assertEqual(evidence["status"], "ok")
        self.assertEqual(evidence["confidence"], "medium")
        self.assertEqual(evidence["timed_chars"], 6)
        self.assertEqual(evidence["coverage"], 1.0)
        self.assertEqual(len(evidence["segments"]), 6)
        self.assertAlmostEqual(evidence["speech_rate_cps"], 6 / 1.82, delta=0.03)
        self.assertEqual(evidence["pause_count"], 1)
        self.assertEqual(evidence["pauses"][0]["after_char"], "我")
        self.assertAlmostEqual(evidence["pause_total_s"], 0.40, delta=0.03)

        self.assertTrue(evidence["pitch"]["available"])
        self.assertGreater(evidence["pitch"]["median_hz"], 130.0)
        self.assertLess(evidence["pitch"]["median_hz"], 210.0)
        self.assertIn(evidence["level"]["volume_trend"], {"rising", "falling", "steady"})

        candidates = evidence["emphasis"]["candidates"]
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["text"], "滚")
        self.assertTrue({"energy", "duration", "pitch"}.issubset(set(candidates[0]["cues"])))
        self.assertGreater(candidates[0]["energy_delta_db"], 2.5)
        self.assertGreater(candidates[0]["duration_ratio"], 1.2)
        self.assertGreater(abs(candidates[0]["pitch_delta_st"]), 1.5)

        line_evidence = lines[0]["prosody"]
        self.assertEqual(line_evidence["group_count"], 1)
        self.assertEqual(line_evidence["status"], "ok")
        self.assertEqual(line_evidence["timed_chars"], 6)
        hint = prosody.summary(lines[0])
        self.assertTrue(hint)
        self.assertLess(len(hint), 180)
        for phrase in ("语速约", "停顿1处", "重音候选“滚”", "基频约", "可信", "不单独据此定情绪"):
            self.assertIn(phrase, hint)
        for emotion_label in ("愤怒", "悲伤", "开心", "恐惧"):
            self.assertNotIn(emotion_label, hint)
        self.assertEqual(report["dialogue_prosody"]["usable_groups"], 1)
        self.assertEqual(report["dialogue_prosody"]["groups"], 1)

    def test_repeated_word_spans_are_not_counted_as_separate_syllable_durations(self):
        spans = [
            (0.30, 0.85, 180, 0.25),
            (0.95, 1.35, 230, 0.32),
            (1.41, 1.63, 165, 0.22),
        ]
        wav = write_pcm(self.root / "word_spans.wav", spans, duration=2.0)
        units = [
            ["从", 0.30, 0.85],
            ["来", 0.30, 0.85],
            ["没", 0.30, 0.85],
            ["爱", 0.95, 1.35],
            ["过", 0.95, 1.35],
            ["你", 1.41, 1.63],
        ]
        text = "从来没爱过你"
        mapping = {position: position - 2 for position in range(2, 8)}
        row = make_row(wav, units, mapping, duration=2.0)
        lines = [make_line("开场"), make_line(text)]
        group = make_group(row, text, 2, 8, 0.30, 1.63, line=2)

        prosody.annotate({}, [row], [group], lines, {"warnings": []})
        evidence = group["prosody"]
        self.assertEqual(evidence["status"], "ok")
        self.assertEqual(evidence["timed_chars"], 6)
        self.assertEqual(evidence["coverage"], 1.0)
        self.assertEqual([item["text"] for item in evidence["segments"]], ["从来没", "爱过", "你"])
        self.assertEqual(evidence["pause_count"], 0)
        self.assertAlmostEqual(evidence["span_s"], 1.33, delta=0.01)
        self.assertAlmostEqual(evidence["speech_time_s"], 1.17, delta=0.02)
        self.assertAlmostEqual(evidence["articulation_rate_cps"], 6 / 1.17, delta=0.12)
        self.assertAlmostEqual(evidence["speech_rate_cps"], 6 / 1.33, delta=0.05)
        self.assertNotIn("prosody", lines[0])
        self.assertEqual(lines[1]["prosody"]["group_count"], 1)
        self.assertEqual(lines[1]["prosody"]["timed_chars"], 6)

    def test_multiple_caption_groups_aggregate_on_the_same_line(self):
        text = "一个字都别相信他"
        spans = [
            (0.20, 0.40, 165, 0.22),
            (0.40, 0.60, 170, 0.22),
            (0.60, 0.80, 172, 0.21),
            (0.80, 1.00, 168, 0.22),
            (1.30, 1.50, 175, 0.23),
            (1.50, 1.70, 180, 0.24),
            (1.70, 1.90, 174, 0.22),
            (1.90, 2.10, 166, 0.22),
        ]
        wav = write_pcm(self.root / "two_groups.wav", spans, duration=2.4)
        units = [[char, first, last] for char, (first, last, _, _) in zip(text, spans)]
        row = make_row(wav, units, {index: index for index in range(8)}, duration=2.4)
        lines = [make_line(text)]
        first = make_group(row, text[:4], 0, 4, 0.20, 1.00)
        second = make_group(row, text[4:], 4, 8, 1.30, 2.10)

        prosody.annotate({}, [row], [first, second], lines, {"warnings": []})
        self.assertEqual(first["prosody"]["status"], "ok")
        self.assertEqual(second["prosody"]["status"], "ok")
        merged = lines[0]["prosody"]
        self.assertEqual(merged["group_count"], 2)
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(merged["script_chars"], 8)
        self.assertEqual(merged["timed_chars"], 8)
        self.assertEqual(merged["coverage"], 1.0)
        self.assertEqual(len(merged["segments"]), 8)
        self.assertAlmostEqual(merged["span_s"], 1.60, delta=0.02)
        self.assertAlmostEqual(merged["speech_rate_cps"], 5.0, delta=0.06)
        self.assertEqual(merged["level"]["volume_trend"], "insufficient")
        self.assertEqual(merged["pitch"]["trend"], "insufficient")
        self.assertIn("原声韵律", prosody.summary(lines[0]))

    def test_single_loud_point_is_reported_as_loud_not_as_emphasis(self):
        text = "我从来没骗你"
        spans = []
        start = 0.15
        for index, f0 in enumerate((160, 162, 161, 159, 163, 160)):
            amplitude = 0.56 if index == 2 else 0.20
            spans.append((start, start + 0.22, f0, amplitude))
            start += 0.22
        wav = write_pcm(self.root / "loud_only.wav", spans, duration=1.65)
        units = [[char, first, last] for char, (first, last, _, _) in zip(text, spans)]
        row = make_row(wav, units, {index: index for index in range(6)}, duration=1.65)
        lines = [make_line(text)]
        group = make_group(row, text, 0, 6, spans[0][0], spans[-1][1])

        prosody.annotate({}, [row], [group], lines, {"warnings": []})
        evidence = group["prosody"]
        self.assertEqual(evidence["status"], "ok")
        self.assertEqual(evidence["emphasis"]["candidates"], [])
        self.assertTrue(evidence["emphasis"]["loud_points"])
        self.assertEqual(evidence["emphasis"]["loud_points"][0]["text"], "来")
        self.assertEqual(evidence["emphasis"]["loud_points"][0]["cues"], ["energy"])
        hint = prosody.summary(lines[0])
        self.assertIn("较响字词“来”", hint)
        self.assertIn("仅音量线索", hint)
        self.assertNotIn("重音候选", hint)

    def test_partial_alignment_and_untimed_tail_lower_coverage_and_confidence(self):
        text = "别相信他说的话"
        spans = []
        start = 0.15
        for index in range(5):
            spans.append((start, start + 0.22, 165 + index * 7, 0.25))
            start += 0.24
        wav = write_pcm(self.root / "partial.wav", spans, duration=1.70)
        units = [[char, first, last] for char, (first, last, _, _) in zip(text[:5], spans)]
        units.extend([[char, start + 0.01, start + 0.01] for char in text[5:]])
        row = make_row(
            wav,
            units,
            {index: index for index in range(5)},
            duration=1.70,
        )
        row["untimed"] = {5: 5, 6: 6}
        lines = [make_line(text)]
        group = make_group(row, text, 0, 7, spans[0][0], spans[-1][1])

        prosody.annotate({}, [row], [group], lines, {"warnings": []})
        evidence = group["prosody"]
        self.assertEqual(evidence["status"], "ok")
        self.assertEqual(evidence["script_chars"], 7)
        self.assertEqual(evidence["timed_chars"], 5)
        self.assertAlmostEqual(evidence["coverage"], 5 / 7, delta=0.002)
        self.assertEqual(evidence["confidence"], "low")
        self.assertEqual([item["text"] for item in evidence["segments"]], list(text[:5]))
        self.assertIn("低可信", prosody.summary(lines[0]))
        dumped = json.dumps(group["prosody"], ensure_ascii=False)
        self.assertIn('"confidence": "low"', dumped)

    def test_short_sentence_keeps_only_low_confidence_rate_evidence(self):
        wav = write_pcm(self.root / "short.wav", [(0.10, 0.45, 200, 0.30)], duration=0.60)
        row = make_row(wav, [["好", 0.10, 0.45]], {0: 0}, duration=0.60)
        lines = [make_line("好")]
        group = make_group(row, "好", 0, 1, 0.10, 0.45)

        prosody.annotate({}, [row], [group], lines, {"warnings": []})
        evidence = group["prosody"]
        self.assertEqual(evidence["status"], "short")
        self.assertEqual(evidence["confidence"], "low")
        self.assertEqual(evidence["emphasis"]["candidates"], [])
        self.assertEqual(evidence["level"]["volume_trend"], "insufficient")
        self.assertEqual(evidence["pitch"]["trend"], "insufficient")
        hint = prosody.summary(lines[0])
        self.assertIn("短句", hint)
        self.assertIn("低可信", hint)
        self.assertIn("不判断重音", hint)
        self.assertNotIn("重音候选", hint)

    def test_noise_missing_pcm_bad_format_and_length_mismatch_return_empty_hints(self):
        noise_path = self.root / "noise.wav"
        rng = np.random.default_rng(11)
        noise = np.round(np.clip(rng.normal(0.0, 0.15, int(1.5 * RATE)), -0.95, 0.95) * 32767).astype("<i2")
        with wave.open(str(noise_path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(RATE)
            stream.writeframes(noise.tobytes())
        text = "这是纯噪声样本"
        units = [[char, 0.15 + i * 0.18, 0.15 + (i + 1) * 0.18] for i, char in enumerate(text)]
        row = make_row(noise_path, units, {i: i for i in range(len(text))}, duration=1.5)
        lines = [make_line(text)]
        group = make_group(row, text, 0, len(text), units[0][1], units[-1][2])
        prosody.annotate({}, [row], [group], lines, {"warnings": []})
        self.assertEqual(group["prosody"]["status"], "noisy")
        self.assertEqual(group["prosody"]["confidence"], "none")
        self.assertEqual(prosody.summary(lines[0]), "")

        missing = make_row(self.root / "missing.wav", units, {i: i for i in range(len(text))}, duration=1.5)
        missing_line = make_line(text)
        missing_group = make_group(missing, text, 0, len(text), units[0][1], units[-1][2])
        prosody.annotate({}, [missing], [missing_group], [missing_line], {"warnings": []})
        self.assertEqual(missing_group["prosody"]["status"], "unavailable")
        self.assertEqual(prosody.summary(missing_line), "")

        bad_path = write_pcm(self.root / "wrong_rate.wav", [(0.1, 0.4, 180, 0.3)], duration=0.6, rate=8000)
        bad = make_row(bad_path, [["好", 0.10, 0.40]], {0: 0}, duration=0.60)
        bad_line = make_line("好")
        bad_group = make_group(bad, "好", 0, 1, 0.10, 0.40)
        prosody.annotate({}, [bad], [bad_group], [bad_line], {"warnings": []})
        self.assertEqual(bad_group["prosody"]["status"], "unavailable")
        self.assertIn("16 kHz", bad_group["prosody"]["reason"])

        short_pcm = write_pcm(self.root / "too_short.wav", [(0.1, 0.35, 180, 0.3)], duration=0.4)
        mismatch = make_row(short_pcm, [["正", 0.10, 0.35], ["常", 0.35, 0.60]], {0: 0, 1: 1}, duration=0.4)
        mismatch_line = make_line("正常")
        mismatch_group = make_group(mismatch, "正常", 0, 2, 0.10, 0.60)
        prosody.annotate({}, [mismatch], [mismatch_group], [mismatch_line], {"warnings": []})
        self.assertEqual(mismatch_group["prosody"]["status"], "unavailable")
        self.assertIn("长度", mismatch_group["prosody"]["reason"])
        self.assertEqual(prosody.summary(mismatch_line), "")
        self.assertEqual(prosody.summary({}), "")
        self.assertEqual(prosody.summary(None), "")


if __name__ == "__main__":
    unittest.main()
