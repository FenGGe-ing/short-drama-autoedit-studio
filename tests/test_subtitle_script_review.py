"""Portable host checks without a Resolve connection or real tasks."""
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from subtitle_workspace_worker import WorkspaceActions, _write_review_markers


class WorkspaceScriptReview(unittest.TestCase):
    def setUp(self):
        self.kit = Mock()
        self.kit.bridge.project_scope.return_value = nullcontext((None, None, None))
        self.kit.list_timelines.return_value = {"project_id":"p", "timelines":[{"id":"t1"}]}
        self.kit.get_script.return_value = {"mapping":{"t1":"1"}, "episodes":{"1":["早啊"], "2":[]}}
        self.workspace = WorkspaceActions(self.kit, nullcontext, None)
        self.input = dict(project_id="p", kind="subtitles", timelines=["t1"], script_id="s")

    def test_automatic_mapping_is_passed_on(self):
        self.workspace._submit(self.input)
        self.assertEqual(self.kit.submit.call_args.args[1]["script_mapping"], {"t1":"1"})

    def test_empty_episode_requires_deliberate_transcription(self):
        with self.assertRaisesRegex(ValueError, "没有读到对白"):
            self.workspace._submit(dict(self.input, script_mapping={"t1":"2"}))
        self.kit.submit.assert_not_called()
        self.workspace._submit(dict(self.input, script_mapping={"t1":None}))
        self.assertEqual(self.kit.submit.call_args.args[1]["script_mapping"], {"t1":None})

    def test_collision_and_repeated_write_preserve_the_original(self):
        timeline = Mock()
        timeline.GetStartFrame.return_value = 90000
        timeline.GetEndFrame.return_value = 90100
        original = {"name":"手工标记", "color":"Green", "duration":1, "note":"留着", "customData":""}
        recorded = {26:original.copy()}
        timeline.GetMarkers.side_effect = lambda: recorded.copy()
        def add(frame, color, name, note, duration, custom):
            self.assertNotIn(frame, recorded)
            recorded[frame] = dict(color=color, name=name, note=note, duration=duration, customData=custom)
            return True
        timeline.AddMarker.side_effect = add
        cues = [dict(start_frame=26, end_frame=60, text="小雨快跑")]
        flag = dict(cue_idx=0, code="SCRIPT_ADOPTED", detail="原识别「小宇快跑」，已按剧本写为「小雨快跑」。")
        selection = dict(skipped_cue_indices=[], review_audit={"flagged":[flag]})
        for _ in range(2):
            self.assertEqual(_write_review_markers(timeline, cues, selection), 1)
        self.assertEqual(recorded[26], original)
        self.assertIn("小宇快跑", recorded[27]["note"])
        self.assertEqual(recorded[27]["color"], "Yellow")
        self.assertEqual(timeline.AddMarker.call_count, 1)

    def test_clean_cues_do_not_create_extra_markers(self):
        timeline = Mock()
        self.assertEqual(_write_review_markers(timeline, [], dict(skipped_cue_indices=[],review_audit={"flagged":[]})),0)
        timeline.AddMarker.assert_not_called()
