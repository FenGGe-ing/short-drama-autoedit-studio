"""Exercise a newly duplicated timeline's render seek without opening Resolve."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE / 'resolve_components' / 'scripts')]

from native.isolated_audio import IsolatedAudioRecoveryError
from score_reference import capture


class WorkingCopyPlayheadTests(unittest.TestCase):
    def setUp(self):
        self.original = '01:00:34:13'
        self.edge = '01:00:32:21'
        self.page = 'edit'
        self.position = self.original
        self.state = dict(fps='25', start_frame=90000, end_frame=92000, start_timecode='01:00:00:00')
        self.app = Mock()
        self.app.GetCurrentPage.side_effect = lambda: self.page
        self.app.OpenPage.side_effect = self.open_page
        self.timeline = Mock()
        self.timeline.GetUniqueId.return_value = 'new-id'
        self.timeline.GetStartTimecode.return_value = self.state['start_timecode']
        self.timeline.GetStartFrame.return_value = self.state['start_frame']
        self.timeline.GetEndFrame.return_value = self.state['end_frame']
        self.timeline.GetSetting.return_value = '25'
        self.timeline.GetCurrentTimecode.side_effect = lambda: self.position
        self.timeline.SetCurrentTimecode.side_effect = self.seek
        self.project = Mock()
        self.project.GetCurrentTimeline.return_value = self.timeline
        self.project.GetCurrentRenderFormatAndCodec.return_value = dict(format='mp4', codec='H264')
        self.project.GetCurrentRenderMode.return_value = 0
        self.project.GetRenderJobList.return_value = []
        self.project.IsRenderingInProgress.return_value = False
        self.guard = Mock()
        self.clock = 0.
        timer = patch('score_reference.time')
        self.addCleanup(timer.stop)
        time = timer.start()
        time.monotonic.side_effect = lambda: self.clock
        time.sleep.side_effect = lambda seconds: setattr(self, 'clock', self.clock + seconds)

    def open_page(self, page):
        self.page = page
        return True

    def seek(self, target):
        self.position = target
        return True

    def render(self, *, draft_id='new-id'):
        def video(*args):
            self.position = self.edge
        with tempfile.TemporaryDirectory() as tmp, patch('score_reference._video', side_effect=video):
            return capture(self.app, self.project, self.timeline, tmp, self.state,
                           dict(first=90000, end=92000),
                           dict(video=[(90821, 91411)], audio=False), self.guard, Mock(),
                           ffprobe='fake', draft_id=draft_id)

    def test_stuck_at_mark_in_one_retry_then_exact_restore(self):
        def first_ignored(target):
            if self.timeline.SetCurrentTimecode.call_count == 2:
                self.position = target
            return True
        self.timeline.SetCurrentTimecode.side_effect = first_ignored
        result = self.render()
        self.assertEqual(result['video'][0][:2], (90821, 91411))
        self.assertEqual(self.timeline.SetCurrentTimecode.call_args_list, [call(self.original)] * 2)
        self.assertEqual(self.position, self.original)
        self.assertEqual(self.page, 'edit')
        self.project.SaveAsNewRenderPreset.assert_called_once()

    def test_delayed_seek_or_single_stale_read_does_not_trigger_second_set(self):
        def seek(target):
            samples = iter([target, self.edge, self.edge, target, target])
            self.timeline.GetCurrentTimecode.side_effect = lambda: next(samples, target)
            return True
        self.timeline.SetCurrentTimecode.side_effect = seek
        self.render()
        self.timeline.SetCurrentTimecode.assert_called_once_with(self.original)

    def test_mark_out_is_inclusive(self):
        self.edge = '01:00:56:10'
        self.render()
        self.timeline.SetCurrentTimecode.assert_called_once_with(self.original)

    def test_foreign_position_beyond_end_of_render_is_left_alone(self):
        self.edge = '01:00:56:11'
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '离开本次渲染边界'):
            self.render()
        self.timeline.SetCurrentTimecode.assert_not_called()

    def test_mismatched_copy_is_rejected_before_render(self):
        with self.assertRaisesRegex(RuntimeError, '工作副本身份不符'):
            self.render(draft_id='different-id')
        self.project.SaveAsNewRenderPreset.assert_not_called()

    def test_missing_original_position_does_not_start_render(self):
        self.position = None
        with self.assertRaisesRegex(RuntimeError, '原播放位置'):
            self.render()
        self.app.OpenPage.assert_not_called()
        self.project.SaveAsNewRenderPreset.assert_not_called()

    def test_no_seek_when_position_was_already_restored(self):
        self.edge = self.original
        self.render()
        self.timeline.SetCurrentTimecode.assert_not_called()

    def test_new_activity_after_first_seek_prevents_another_seek(self):
        for event in ('page', 'project', 'timeline', 'queue', 'render', 'format', 'fps', 'cursor'):
            with self.subTest(event=event):
                def intervene(target):
                    if event == 'page':
                        self.page = 'cut'
                    elif event == 'project':
                        self.guard.side_effect = RuntimeError('工程已切换')
                    elif event == 'timeline':
                        self.project.GetCurrentTimeline.return_value = Mock()
                    elif event == 'queue':
                        self.project.GetRenderJobList.return_value = [dict(JobId='external')]
                    elif event == 'render':
                        self.project.IsRenderingInProgress.return_value = True
                    elif event == 'format':
                        self.project.GetCurrentRenderFormatAndCodec.return_value = dict(format='mov', codec='ProRes')
                    elif event == 'fps':
                        self.timeline.GetSetting.return_value = '30'
                    else:
                        self.position = '01:00:47:24'
                    return True
                self.timeline.SetCurrentTimecode.side_effect = intervene
                with self.assertRaises(IsolatedAudioRecoveryError):
                    self.render()
                self.timeline.SetCurrentTimecode.assert_called_once_with(self.original)
                self.project.DeleteRenderJob.assert_not_called()
                self.timeline.SetCurrentTimecode.reset_mock()
                self.position = self.original
                self.page = 'edit'
                self.project.GetCurrentTimeline.return_value = self.timeline
                self.project.GetRenderJobList.return_value = []
                self.project.IsRenderingInProgress.return_value = False
                self.project.GetCurrentRenderFormatAndCodec.return_value = dict(format='mp4', codec='H264')
                self.timeline.GetSetting.return_value = '25'
                self.guard.side_effect = None

    def test_persistent_stale_boundary_remains_an_error(self):
        self.timeline.SetCurrentTimecode.side_effect = lambda target: True
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '复核后仍停在渲染边界'):
            self.render()
        self.assertEqual(self.timeline.SetCurrentTimecode.call_count, 2)


if __name__ == '__main__':
    unittest.main()
