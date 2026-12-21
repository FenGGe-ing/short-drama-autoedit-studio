"""Black-box page and ownership transitions, using a deterministic Resolve double."""
from collections import deque
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

APP = Path(__file__).resolve().parents[1]
ENGINE = APP / 'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE / 'resolve_components' / 'scripts')]

from native.isolated_audio import IsolatedAudioRecoveryError
from native.state import CancelledError
from score_reference import _delivery, capture


class Session:
    """Only Resolve calls are simulated. Writes remain visible after a failure."""
    def __init__(self, page='edit'):
        self.page = page
        self.original = '01:00:34:13'
        self.position = self.original
        self.real_page = page
        self.page_replies = deque()
        self.transitions = {}
        self.hidden = {}
        self.timeline_ready = 0.
        self.writes = []
        self.active_project = 'show'
        self.timeline = Mock()
        self.timeline.GetUniqueId.return_value = 'copy'
        self.timeline.GetStartFrame.return_value = 90000
        self.timeline.GetEndFrame.return_value = 92000
        self.timeline.GetStartTimecode.return_value = '01:00:00:00'
        self.timeline.GetSetting.return_value = '25'
        self.timeline.GetCurrentTimecode.side_effect = lambda: self.position
        self.timeline.SetCurrentTimecode.side_effect = self.seek
        self.active = self.timeline
        self.format = {'format': 'mov', 'codec': 'ProRes'}
        self.mode = 0
        self.saved = {}
        self.jobs = [dict(JobId='user', MarkIn=100, MarkOut=999)]
        self.rendering = False
        self.after_load = None
        self.app = Mock()
        self.app.GetCurrentPage.side_effect = self.get_page
        self.app.OpenPage.side_effect = self.open_page
        self.project = Mock()
        self.project.GetUniqueId.return_value = 'show'
        self.project.GetCurrentTimeline.side_effect = self.get_timeline
        self.project.GetRenderJobList.side_effect = lambda: [dict(j) for j in self.jobs]
        self.project.IsRenderingInProgress.side_effect = lambda: self.rendering
        self.project.GetCurrentRenderFormatAndCodec.side_effect = lambda: dict(self.format)
        self.project.GetCurrentRenderMode.side_effect = lambda: self.mode
        self.project.SaveAsNewRenderPreset.side_effect = self.save
        self.project.LoadRenderPreset.side_effect = self.load
        self.project.DeleteRenderPreset.side_effect = self.delete
        self.project.GetRenderPresetList.side_effect = lambda: list(self.saved)
        self.cancel = Mock()
        for method in ('SetCurrentTimeline','SetCurrentRenderMode','SetCurrentRenderFormatAndCodec',
                       'SetRenderSettings','DeleteRenderJob','DeleteAllRenderJobs','StopRendering'):
            getattr(self.project, method).side_effect = self.record(method)

    def record(self, method):
        def write(*args):
            self.writes.append((method, args))
            return True
        return write

    def identity(self):
        if self.active_project != 'show':
            raise RuntimeError('工程已切换')

    def get_page(self):
        if self.page_replies:
            self.page = self.page_replies.popleft()
        else:
            self.page = self.real_page
        return self.page

    def get_timeline(self):
        return self.active if time.monotonic() >= self.timeline_ready else None

    def open_page(self, page):
        self.writes.append(('open', page))
        self.real_page = page
        self.page_replies = deque(self.transitions.get(page, ()))
        self.timeline_ready = time.monotonic() + self.hidden.get(page, 0)
        return True

    def seek(self, position):
        self.writes.append(('seek', position))
        if self.real_page == 'edit':
            self.position = position
        return True

    def save(self, name):
        self.writes.append(('save', name))
        self.saved[name] = (dict(self.format), self.mode)
        return True

    def load(self, name):
        self.writes.append(('load', name))
        self.format, self.mode = self.saved.get(name, (dict(format='mp4', codec='H264'), 1))
        if self.after_load:
            callback, self.after_load = self.after_load, None
            callback()
        return True

    def delete(self, name):
        self.writes.append(('delete', name))
        return self.saved.pop(name, None) is not None

    def external(self, kind):
        if kind == 'project':
            self.active_project = 'other'
        elif kind == 'timeline':
            self.active = Mock()
            self.active.GetUniqueId.return_value = 'foreign'
        elif kind == 'queue':
            self.jobs[0]['MarkOut'] += 1
        elif kind == 'render':
            self.rendering = True
        elif kind == 'page':
            self.real_page = self.page = 'fairlight'
        else:
            raise AssertionError(kind)

    def delivery(self, **kwargs):
        return _delivery(self.app, self.project, self.timeline, self.identity, self.cancel, **kwargs)


class ScoreDeliveryContract(unittest.TestCase):
    def setUp(self):
        self.now = 1.
        # One virtual clock covers both page polling and the shared render helpers.
        for name, method in [('monotonic', lambda: self.now), ('sleep', self.elapse)]:
            timer = patch.object(time, name, method)
            timer.start()
            self.addCleanup(timer.stop)

    def elapse(self, seconds):
        self.now += max(.001, seconds)
        if self.now > 90:
            raise AssertionError('unbounded waits in a single offline test')

    def restored(self, s, page='edit'):
        self.assertEqual(s.get_page(), page)
        self.assertEqual(s.position, s.original)
        self.assertEqual((s.format, s.mode), (dict(format='mov', codec='ProRes'), 0))
        self.assertEqual(s.saved, {})
        self.assertEqual(s.jobs, [dict(JobId='user', MarkIn=100, MarkOut=999)])
        s.project.DeleteRenderJob.assert_not_called()
        s.project.StopRendering.assert_not_called()

    def test_mode_query_opens_deliver_in_resolve_even_during_playhead_recovery(self):
        s = Session()
        implicit_switches = []
        def mode():
            if s.real_page != 'deliver':
                implicit_switches.append(s.real_page)
                s.real_page = 'deliver'
            return s.mode
        s.project.GetCurrentRenderMode.side_effect = mode
        for refresh in (False, True):
            with self.subTest(refresh=refresh):
                rendered = dict(draft_id='copy', bounds=(90821,91411),
                                state=dict(fps='25', start_frame=90000, end_frame=92000,
                                           start_timecode='01:00:00:00'))
                with s.delivery(refresh=refresh, rendered_copy=rendered):
                    s.load('H.264 Master')
                    s.position = '01:00:32:21'
                self.restored(s)
                self.assertEqual(implicit_switches, [])
        self.assertEqual([p for k,p in s.writes if k == 'open'], ['deliver','edit'] * 2)
        self.assertEqual([p for k,p in s.writes if k == 'seek'], [s.original] * 2)

    def test_unrequested_deliver_change_still_blocks_all_preset_writes(self):
        s = Session()
        def move_externally():
            s.real_page = 'deliver'
            return s.position
        s.timeline.GetCurrentTimecode.side_effect = move_externally
        with self.assertRaises(IsolatedAudioRecoveryError):
            with s.delivery():
                self.fail('unexpected page change must stop before the first preset')
        self.assertEqual(s.writes, [])

    def test_modal_render_hides_page_beyond_transition_deadline_but_not_job_identity(self):
        s = Session()
        with s.delivery() as (guard, _):
            job = dict(JobId='ours', MarkIn=12, MarkOut=129)
            s.jobs.append(job)
            s.project.GetRenderJobStatus.side_effect = lambda uid: dict(
                JobStatus=status if uid == 'ours' else 'Ready')
            s.real_page, s.rendering = None, True
            writes = list(s.writes)
            for status in ('Ready', 'Rendering', 'Complete'):
                for _ in range(25):
                    self.assertIs(guard.poll('ours', dict(job)), s.timeline)
                    self.elapse(.2)
            self.assertEqual(s.writes, writes)
            s.real_page, s.rendering = 'deliver', False
            guard()
            s.jobs.pop()
        self.restored(s)

    def test_blank_page_cannot_authorize_a_write_or_mask_a_changed_render(self):
        for kind in ('unowned', 'other', 'timeline', 'project', 'queue', 'signature', 'page', 'ordinary'):
            with self.subTest(kind=kind):
                s = Session()
                with self.assertRaises(IsolatedAudioRecoveryError):
                    with s.delivery() as (guard, _):
                        job = dict(JobId='ours', MarkIn=0, MarkOut=20)
                        s.jobs.append(dict(job))
                        s.real_page, s.rendering = None, True
                        s.project.GetRenderJobStatus.side_effect = lambda uid: dict(
                            JobStatus=None if kind == 'unowned' else
                            'Rendering' if uid == 'ours' or kind == 'other' else 'Ready')
                        if kind == 'signature':
                            s.jobs[-1]['MarkOut'] += 1
                        elif kind in ('timeline', 'project', 'queue', 'page'):
                            s.external(kind)
                        writes = list(s.writes)
                        if kind == 'ordinary':
                            guard()
                        else:
                            guard.poll('ours', job)
                        self.fail('render ownership was not verified')
                self.assertEqual(s.writes, writes)

    def test_page_temporarily_returns_to_previous_value_on_both_crossings(self):
        s = Session()
        s.transitions['deliver'] = ['edit', None, 'deliver', 'edit', '', 'deliver']
        s.transitions['edit'] = [None, '', 'deliver', 'edit', 'deliver', None, 'edit']
        with s.delivery() as (guard, _):
            self.assertIs(guard(), s.timeline)
            self.assertEqual(s.get_page(), 'deliver')
            s.load('H.264 Master')
        self.restored(s)
        self.assertEqual([p for k,p in s.writes if k == 'open'], ['deliver','edit'])

    def test_current_timeline_can_lag_behind_the_page(self):
        for target in ('edit', 'deliver'):
            with self.subTest(target=target):
                s = Session()
                s.hidden[target] = .35
                with s.delivery() as (guard, _):
                    self.assertIs(guard(), s.timeline)
                    s.load('H.264 Master')
                self.restored(s)
                self.assertIs(s.get_timeline(), s.timeline)

    def test_temporary_empty_reads_on_unchanged_page_do_not_require_navigation(self):
        s = Session('deliver')
        s.page_replies.extend([None, '', 'deliver'])
        with s.delivery() as (guard, _):
            s.load('H.264 Master')
            s.page_replies.extend(['', None, 'deliver'])
            s.timeline_ready = self.now + .10
            self.assertIs(guard(), s.timeline)
            s.page_replies.extend([None, '', 'deliver'])
        self.restored(s, 'deliver')
        s.app.OpenPage.assert_not_called()

    def test_unverifiable_entry_page_never_authorizes_a_write(self):
        s = Session(None)
        with self.assertRaises(RuntimeError):
            with s.delivery():
                self.fail('a page that never becomes readable cannot be restored')
        self.assertEqual(s.writes, [])

    def test_cancel_during_entry_does_not_begin_render_or_leave_changed_page(self):
        s = Session()
        s.hidden['deliver'] = .25
        def cancel():
            if s.real_page == 'deliver':
                raise CancelledError('cancel during page switch')
        s.cancel.side_effect = cancel
        with self.assertRaises(CancelledError):
            with s.delivery():
                self.fail('a cancelled render must not begin')
        self.restored(s)
        s.project.SaveAsNewRenderPreset.assert_not_called()

    def test_capture_handles_settling_after_render_before_page_return(self):
        s = Session()

        def video(*args, **kwargs):
            s.position = '01:00:32:21'
            s.page_replies.extend([None, '', 'deliver'])
            s.timeline_ready = self.now + .15

        with TemporaryDirectory() as root, patch('score_reference._video', side_effect=video):
            refs = capture(s.app, s.project, s.timeline, root,
                           dict(fps='25', start_frame=90000, end_frame=92000,
                                start_timecode='01:00:00:00'),
                           dict(first=90000, end=92000), dict(video=[(90821,91411)], audio=False),
                           s.identity, s.cancel, ffprobe='unused', draft_id='copy')
        self.assertEqual(refs['video'][0][:2], (90821,91411))
        self.restored(s)

    def test_recoverable_read_glitch_during_unwind_preserves_original_exception(self):
        for failure in (CancelledError('cancelled'), ValueError('decoder stopped')):
            with self.subTest(failure=type(failure).__name__):
                s = Session('cut')
                with self.assertRaises(type(failure)) as raised:
                    with s.delivery():
                        s.load('H.264 Master')
                        s.page_replies.extend(['', None, 'deliver'])
                        if isinstance(failure, CancelledError):
                            s.cancel.side_effect = failure
                        raise failure
                self.assertIs(raised.exception, failure)
                self.restored(s, 'cut')

    def test_audio_preset_failure_cannot_load_fallback_on_a_different_timeline(self):
        from score_reference import _load_audio_preset
        s = Session()
        def failed_load(name):
            s.external('timeline')
            return False
        s.project.LoadRenderPreset.side_effect = failed_load
        with self.assertRaises(IsolatedAudioRecoveryError):
            with s.delivery() as (guard, queue):
                _load_audio_preset(s.project, guard, s.cancel, queue)
        s.project.LoadRenderPreset.assert_called_once_with('Audio Only')
        self.assertEqual(len(s.saved), 1)

    def test_lower_level_conflict_inhibits_page_and_preset_cleanup(self):
        s = Session()
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '轨道'):
            with s.delivery():
                prior = list(s.writes)
                raise IsolatedAudioRecoveryError('轨道开关变动')
        self.assertEqual(s.writes, prior)
        self.assertEqual(len(s.saved), 1)

    def test_real_interference_leaves_recovery_preset_and_does_not_steal_focus(self):
        for kind in ('page','timeline','project','queue','render'):
            with self.subTest(kind=kind):
                s = Session()
                with self.assertRaises(IsolatedAudioRecoveryError):
                    with s.delivery():
                        s.load('H.264 Master')
                        s.external(kind)
                        prior = list(s.writes)
                self.assertEqual(s.writes, prior)
                self.assertEqual(len(s.saved), 1)

    def test_change_during_preset_restore_blocks_all_later_setters(self):
        for kind in ('page','timeline','project','queue','render'):
            with self.subTest(kind=kind):
                s = Session()
                before = []

                def intervene():
                    s.external(kind)
                    before.extend(s.writes)

                with self.assertRaises(IsolatedAudioRecoveryError):
                    with s.delivery():
                        s.load('H.264 Master')
                        s.after_load = intervene
                self.assertTrue(before)
                self.assertEqual(s.writes, before)
                self.assertEqual(len(s.saved), 1)

    def test_format_drift_after_original_value_returns_keeps_recovery_preset(self):
        s = Session()
        s.project.GetRenderFormats.return_value = {}
        s.project.GetRenderCodecs.return_value = {}
        first_read = True

        def late_drift():
            nonlocal first_read
            if s.format['format'] == 'mov':
                if first_read:
                    first_read = False
                else:
                    s.format = dict(format='mxf', codec='DNxHR')
            return dict(s.format)

        with self.assertRaises(IsolatedAudioRecoveryError):
            with s.delivery():
                s.load('H.264 Master')
                s.project.GetCurrentRenderFormatAndCodec.side_effect = late_drift
        self.assertFalse(first_read)
        self.assertEqual(s.format['format'], 'mxf')
        self.assertEqual(len(s.saved), 1)
        s.project.DeleteRenderPreset.assert_not_called()

    def test_timeline_change_after_render_mode_prevents_setting_video_codec(self):
        s = Session()
        values = dict(timelineFrameRate='25', timelineResolutionWidth='1920',
                      timelineResolutionHeight='1080')
        s.timeline.GetSetting.side_effect = values.get
        s.after_load = lambda: setattr(s, 'mode', 0)

        def switch_timeline(mode):
            s.mode = mode
            s.external('timeline')
            return True

        s.project.SetCurrentRenderMode.side_effect = switch_timeline
        with TemporaryDirectory() as root, self.assertRaises(IsolatedAudioRecoveryError):
            capture(s.app, s.project, s.timeline, root,
                    dict(fps='25', start_frame=90000, end_frame=92000,
                         start_timecode='01:00:00:00'),
                    dict(first=90000, end=92000), dict(video=[(90821,91411)], audio=False),
                    s.identity, s.cancel, ffprobe='unused', draft_id='copy')
        s.project.SetCurrentRenderMode.assert_called_once()
        s.project.SetCurrentRenderFormatAndCodec.assert_not_called()
        s.project.AddRenderJob.assert_not_called()
        s.project.DeleteRenderPreset.assert_not_called()
        self.assertEqual(s.real_page, 'deliver')

    def test_different_page_during_requested_switch_is_not_a_transient_empty_read(self):
        s = Session()
        s.transitions['deliver'] = ['edit', None, 'fairlight', 'deliver']
        with self.assertRaises(RuntimeError):
            with s.delivery():
                self.fail('a foreign page must latch the interruption')
        self.assertEqual(s.writes, [('open', 'deliver')])

    def test_missing_timeline_is_bounded_and_never_authorizes_cleanup(self):
        s = Session()
        with self.assertRaises(IsolatedAudioRecoveryError):
            with s.delivery():
                s.load('H.264 Master')
                s.active = None
                prior = list(s.writes)
        self.assertEqual(s.writes, prior)
        self.assertEqual(len(s.saved), 1)


if __name__ == '__main__':
    unittest.main()
