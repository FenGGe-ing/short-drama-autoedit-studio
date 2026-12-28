"""End-of-timeline ownership, whole-caption writeback and role-aware review."""
import hashlib
import importlib.util
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, subdir):
    spec = importlib.util.spec_from_file_location(
        name, _base / subdir / "__init__.py",
        submodule_search_locations=[str(_base / subdir)],
    )
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_package("_rc19_integrity", "")
_package("_rc19_integrity.core", "core")
_package("_rc19_integrity.engines", "engines")
from _rc19_integrity.core import pipeline_subtitles as sub


class SubtitleIntegrity(unittest.TestCase):
    def setUp(self):
        self.timeline = dict(fps=25, name="测试", duration=100, require_complete_subtitles=True)
        self.cues = [
            dict(text="怎么了", start_frame=10, end_frame=29, source="asr"),
            dict(text="我没事", start_frame=30, end_frame=55, source="script"),
        ]
        self.timeline.update(speaker_text_hash=hashlib.sha256("怎么了我没事".encode()).hexdigest(),
                             speaker_offsets=[3])
        self.flags = [
            dict(cue_idx=0, code="WARN_BAD_BREAK", level="WARN", detail="Mergeable with next cue '我没事'"),
            dict(cue_idx=1, code="WARN_BAD_BREAK", level="WARN", detail="Orphan particle at start after '怎么了'"),
            dict(cue_idx=0, code="WARN_BAD_BREAK", level="WARN", detail="Tiny fragment"),
            dict(cue_idx=0, code="WARN_BAD_BREAK", level="ERROR", detail="Mergeable with next cue"),
            dict(cue_idx=0, code="ERR_STRUCT", level="ERROR", detail="Duration"),
        ]

    def test_turn_warnings_leave_acoustic_and_unrelated_flags(self):
        self.assertEqual(sub._check_turn_warnings(self.flags, self.cues, self.timeline), self.flags[2:])

    def test_edited_text_and_manual_captions_invalidate_role_metadata(self):
        for patch_data in ({"text": "我有事"}, {"source": "manual"}, {"start_frame": 20}):
            changed = [self.cues[0], {**self.cues[1], **patch_data}]
            self.assertEqual(sub._check_turn_warnings(self.flags, changed, self.timeline), self.flags)

    def test_commit_refuses_partial_automatic_output_before_contacting_resolve(self):
        bridge = Mock()
        pipeline = sub.SubtitlePipeline(bridge, Mock(), Mock())
        metadata = {"timeline": self.timeline, "subtitle_defaults": {}, "script_lines": []}
        pipeline._review_data = Mock(return_value=(None, metadata, {}))
        for bad in (dict(flags=[self.flags[-1]]), dict(start_frame=21), dict(end_frame=101)):
            with self.subTest(bad=bad):
                result = pipeline.commit({}, [self.cues[0], {**self.cues[1], **bad}])
                self.assertTrue(result["incomplete_subtitles"])
                self.assertEqual(result["written_cues"], 0)
                self.assertEqual(result["skipped_cue_indices"], [1])
                self.assertFalse(bridge.mock_calls)

    def _fill(self, tokens, free):
        return sub._fill_uncovered(
            tokens, free, self.timeline, {"speech_islands": []}, sub.SubtitleDefaults(), [], "asr", [],
        )

    def test_exact_right_edge_only_belongs_to_last_free_region(self):
        tokens = [dict(text="好", start_sec=2., end_sec=2.), dict(text="走", start_sec=4., end_sec=4.)]
        rows = self._fill(tokens, [(0, 50), (75, 100)])
        self.assertEqual([r["text"] for r in rows], ["走"])
        self.assertEqual(rows[0]["end_frame"], 100)
        self.assertGreaterEqual(100 - rows[0]["start_frame"], 13)

    def test_segmentation_is_not_permitted_to_skip_or_swap_words(self):
        tokens = [dict(text="不能", start_sec=0.3, end_sec=0.8)]
        for replacement in ("能", "能不", "不能不能"):
            with patch.object(sub, "segment_timed_tokens", return_value=[
                dict(text=replacement, start_frame=7, end_frame=20)
            ]):
                with self.assertRaisesRegex(ValueError, "文字不一致"):
                    self._fill(tokens, [(0, 100)])


if __name__ == "__main__":
    unittest.main()
