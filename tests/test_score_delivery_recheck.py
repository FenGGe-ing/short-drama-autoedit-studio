"""First Deliver initialization can disagree with the cached Edit reader."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP/'engine'), str(APP/'engine/resolve_components/scripts')]
from tests.test_score_delivery_contract import Session
from native.isolated_audio import IsolatedAudioRecoveryError
from native.state import CancelledError

EDIT = dict(format='mp4', codec='H264')
DELIVER = dict(format='mov', codec='ProRes')
OTHER = dict(format='mxf', codec='DNxHR')
EDGE = '01:00:32:21'


def copy_state():
    return dict(draft_id='copy', bounds=(90821, 91411),
                state=dict(fps='25', start_frame=90000, end_frame=92000,
                           start_timecode='01:00:00:00'))


class RebindingSession(Session):
    """The Edit reader can remain page-local, or converge to the Deliver settings."""
    def __init__(self, page='edit'):
        super().__init__(page)
        self.edit = EDIT
        self.visits = 0
        self.probes = []
        self.read_event = lambda what: None
        self.project.GetRenderFormats.return_value = {'QuickTime': 'mov', 'MP4': 'mp4', 'MXF': 'mxf'}
        self.project.GetRenderCodecs.return_value = {'Apple ProRes': 'ProRes', 'H.264': 'H264'}
        self.project.GetCurrentRenderFormatAndCodec.side_effect = self.read_pair
        self.project.GetCurrentRenderMode.side_effect = self.read_mode

    def open_page(self, page):
        if page == 'deliver':
            self.visits += 1
        return super().open_page(page)

    def read_pair(self):
        self.probes.append(('pair', self.real_page, self.visits))
        self.read_event('pair')
        result = self.format if self.real_page == 'deliver' else self.edit
        return dict(result) if result is not None else None

    def read_mode(self):
        if self.real_page != 'deliver':
            raise AssertionError('mode query would open Deliver and overwrite the current view')
        self.probes.append(('mode', self.real_page, self.visits))
        self.read_event('mode')
        return self.mode


class DeliveryRecheck(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        for attr, callback in [('monotonic', lambda: self.now), ('sleep', self.elapse)]:
            timer = patch.object(time, attr, callback)
            timer.start()
            self.addCleanup(timer.stop)

    def elapse(self, seconds):
        self.now += max(.001, seconds)
        if self.now > 80:
            raise AssertionError('unbounded validation')

    def assert_not_written(self, s):
        self.assertTrue(all(k == 'open' for k, _ in s.writes), s.writes)
        s.project.SaveAsNewRenderPreset.assert_not_called()
        s.project.LoadRenderPreset.assert_not_called()
        s.project.DeleteRenderPreset.assert_not_called()
        s.project.SetCurrentRenderMode.assert_not_called()
        s.project.SetCurrentRenderFormatAndCodec.assert_not_called()
        s.project.AddRenderJob.assert_not_called()
        s.project.SetCurrentTimeline.assert_not_called()
        s.timeline.SetCurrentTimecode.assert_not_called()

    def test_built_in_switch_failure_cannot_load_an_unrelated_user_preset(self):
        s = RebindingSession()
        s.saved['my export'] = (OTHER, 1)
        def load(name):
            return False if name == 'H.264 Master' else s.load(name)
        s.project.LoadRenderPreset.side_effect = load
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '用户预设'):
            with s.delivery():
                pass
        self.assertNotIn(('load', 'my export'), s.writes)
        self.assertEqual(s.saved['my export'], (OTHER, 1))
        self.assertEqual(len(s.saved), 2)
        s.project.DeleteRenderPreset.assert_not_called()

    def test_unrelated_cursor_before_recovery_leaves_the_backup_untouched(self):
        s = RebindingSession()
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '播放头'):
            with s.delivery(rendered_copy=copy_state()):
                s.load('H.264 Master')
                s.position = '01:00:50:12'
                boundary = list(s.writes)
        self.assertEqual(s.writes, boundary)
        self.assertEqual(len(s.saved), 1)
        s.timeline.SetCurrentTimecode.assert_not_called()
        s.project.DeleteRenderPreset.assert_not_called()

    def test_valid_old_edit_and_repeated_deliver_preserve_deliver_and_seek_on_edit(self):
        s = RebindingSession()
        log = StringIO()
        with redirect_stdout(log), s.delivery(rendered_copy=copy_state()) as (guard, queue):
            self.assertIs(guard(), s.timeline)
            self.assertEqual(list(queue), ['user'])
            self.assertEqual(list(s.saved.values()), [(DELIVER, 0)])
            self.assertEqual([v for key, v in s.writes if key == 'open'], ['deliver', 'edit', 'deliver'])
            self.assertEqual(s.visits, 2)
            for visit in (1, 2):
                self.assertGreaterEqual(s.probes.count(('mode', 'deliver', visit)), 2)
            s.load('H.264 Master')
            s.position = EDGE
        self.assertEqual((s.real_page, s.position, s.saved), ('edit', s.original, {}))
        self.assertEqual((s.format, s.mode), (DELIVER, 0))
        self.assertEqual(s.jobs, [dict(JobId='user', MarkIn=100, MarkOut=999)])
        s.timeline.SetCurrentTimecode.assert_called_once_with(s.original)
        s.project.SaveAsNewRenderPreset.assert_called_once()
        s.project.DeleteRenderPreset.assert_called_once_with(s.project.SaveAsNewRenderPreset.call_args.args[0])
        s.project.SetCurrentRenderMode.assert_not_called()
        s.project.SetCurrentRenderFormatAndCodec.assert_not_called()
        for word in ('mov', 'ProRes', 'mp4', 'H264', '模式'):
            self.assertIn(word, log.getvalue())
        self.assertLess(self.now, 6.)

    def test_edit_may_converge_on_second_read_or_after_render(self):
        for on_recheck in (True, False):
            with self.subTest(on_recheck=on_recheck):
                s = RebindingSession()
                if on_recheck:
                    s.read_event = lambda _: setattr(s, 'edit', DELIVER) if s.visits else None
                with s.delivery(rendered_copy=copy_state()):
                    s.load('H.264 Master')
                    s.position = EDGE
                    s.edit = DELIVER
                self.assertEqual((s.position, s.saved, s.real_page), (s.original, {}, 'edit'))
                s.timeline.SetCurrentTimecode.assert_called_once_with(s.original)

    def test_alias_fast_path_and_audio_only_rebind(self):
        s = RebindingSession()
        s.edit = dict(format='QuickTime', codec='Apple ProRes')
        with s.delivery():
            self.assertEqual(s.visits, 1)
        s.project.GetRenderPresetList.assert_not_called()
        s = RebindingSession()
        original = dict(format='wav', codec='')
        s.format = original
        with s.delivery():
            self.assertEqual(list(s.saved.values()), [(original, 0)])
            s.load('H.264 Master')
        self.assertEqual((s.format, s.saved), (original, {}))

    def test_entry_outside_edit_is_not_a_rebind_authorization(self):
        for page in ('cut', 'fairlight', 'deliver'):
            with self.subTest(origin=page):
                s = RebindingSession(page)
                if page == 'deliver':
                    def change(what):
                        if what == 'pair' and s.probes.count(('pair', 'deliver', 0)) > 1:
                            s.format = OTHER
                    s.read_event = change
                with self.assertRaisesRegex(RuntimeError, '原导出设置不一致'):
                    with s.delivery():
                        self.fail('a mismatch on a different page cannot be adopted')
                self.assert_not_written(s)
                self.assertLessEqual(s.visits, 1)

    def test_already_on_deliver_rejects_mode_change_with_same_format(self):
        s = RebindingSession('deliver')
        def change(what):
            if what == 'mode' and s.probes.count(('mode', 'deliver', 0)) > 1:
                s.mode = 1
        s.read_event = change
        with self.assertRaisesRegex(RuntimeError, '模式'):
            with s.delivery():
                self.fail('existing Deliver state is authoritative')
        self.assert_not_written(s)

    def test_explicit_reselection_cannot_trade_one_baseline_for_another(self):
        s = RebindingSession()
        with self.assertRaisesRegex(RuntimeError, '原导出设置不一致'):
            with s.delivery(refresh=True):
                self.fail('the reselect path cannot use the first-entry exception')
        s.project.SetCurrentTimeline.assert_called_once_with(s.timeline)
        self.assertEqual(s.visits, 1)
        self.assertTrue(all(k in ('open', 'SetCurrentTimeline') for k,_ in s.writes))

    def test_first_or_second_visit_drift_latches_even_if_next_sample_recovers(self):
        for visit, n in ((1, 2), (1, 3), (2, 1), (2, 2), (2, 3)):
            for field in ('format', 'codec', 'mode', 'bool', 'unknown'):
                with self.subTest(visit=visit, sample=n, field=field):
                    s = RebindingSession()
                    def change(what):
                        if s.real_page != 'deliver':
                            return
                        event = s.visits == visit and s.probes.count((what, 'deliver', visit)) == n
                        if what == 'mode':
                            s.mode = (False if field == 'bool' else 1) if event and field in ('mode','bool') else 0
                        if what == 'pair':
                            s.format = dict(DELIVER)
                            if event and field in ('format','codec'):
                                s.format[field] = OTHER[field]
                            if event and field == 'unknown':
                                s.format = dict(format='unknown', codec='')
                    s.read_event = change
                    with self.assertRaisesRegex(RuntimeError, '模式|编码|格式'):
                        with s.delivery():
                            self.fail('a conflicting value cannot be polled away')
                    self.assert_not_written(s)

    def test_unverified_edit_echo_before_render_rejects_every_write(self):
        for second in (OTHER, None, dict(format='unknown', codec=''), 'oscillating'):
            with self.subTest(second=second):
                s = RebindingSession()
                def change(what):
                    if s.real_page == 'edit' and s.visits == 1:
                        if second == 'oscillating':
                            s.edit = EDIT if s.probes.count(('pair','edit',1)) == 1 else DELIVER
                        else:
                            s.edit = second
                s.read_event = change
                with self.assertRaisesRegex(RuntimeError, '剪辑页'):
                    with s.delivery():
                        self.fail('a third, missing or unstable pair cannot authorize the operation')
                self.assert_not_written(s)

    def test_during_recheck_user_changes_latch_and_never_trigger_cleanup(self):
        for page, visit in (('edit', 1), ('deliver', 2)):
            for kind in ('project', 'timeline', 'queue', 'render', 'page', 'prior_page', 'cursor', 'presets'):
                with self.subTest(stage=page, kind=kind):
                    s = RebindingSession()
                    boundary = []
                    def change(what):
                        if what != 'pair' or s.real_page != page or s.visits != visit or boundary:
                            return
                        boundary.extend(s.writes)
                        if kind == 'cursor':
                            s.position = EDGE
                        elif kind == 'presets':
                            s.saved['new-user-preset'] = (OTHER, 1)
                        elif kind == 'prior_page':
                            s.real_page = 'edit' if page == 'deliver' else 'deliver'
                        else:
                            s.external(kind)
                    s.read_event = change
                    with self.assertRaises(IsolatedAudioRecoveryError):
                        with s.delivery():
                            self.fail('external activity during validation must stop the render')
                    self.assertTrue(boundary)
                    if kind != 'presets' or page != 'edit':
                        self.assertEqual(s.writes, boundary)
                    self.assert_not_written(s)

    def test_cancel_at_either_crossing_never_saves(self):
        for page, visit in (('edit', 1), ('deliver', 2)):
            with self.subTest(page=page):
                s = RebindingSession()
                def cancel():
                    if s.real_page == page and s.visits == visit:
                        raise CancelledError('cancel during recheck')
                s.cancel.side_effect = cancel
                with self.assertRaises(CancelledError):
                    with s.delivery():
                        self.fail('must not render after cancel')
                self.assertEqual(s.real_page, 'edit')
                self.assert_not_written(s)

    def test_missing_or_ambiguous_preset_inventory_never_authorizes_save(self):
        for names in (None, False, ['a','a'], [None], ['']):
            with self.subTest(names=names):
                s = RebindingSession()
                s.project.GetRenderPresetList.side_effect = None
                s.project.GetRenderPresetList.return_value = names
                with self.assertRaisesRegex(IsolatedAudioRecoveryError, '预设列表'):
                    with s.delivery():
                        self.fail('expected refusal')
                self.assert_not_written(s)

    def test_backup_must_be_verified_before_either_render_or_restore(self):
        for kind in ('mode', 'pair', 'disappeared', 'renamed', 'position', 'page', 'project', 'queue'):
            with self.subTest(kind=kind):
                s = RebindingSession()
                def change_on_save(name):
                    s.save(name)
                    if kind == 'mode':
                        s.mode = 1
                    elif kind == 'pair':
                        s.format = OTHER
                    elif kind == 'disappeared':
                        s.saved.clear()
                    elif kind == 'renamed':
                        s.saved['user'] = s.saved.pop(name)
                    elif kind == 'position':
                        s.position = EDGE
                    else:
                        s.external(kind)
                    return True
                s.project.SaveAsNewRenderPreset.side_effect = change_on_save
                with self.assertRaisesRegex(IsolatedAudioRecoveryError, '临时渲染预设'):
                    with s.delivery():
                        self.fail('unverified backup must never be used')
                self.assertEqual(s.writes[-1][0], 'save')
                s.project.LoadRenderPreset.assert_not_called()
                s.project.DeleteRenderPreset.assert_not_called()

    def test_changed_preset_inventory_during_render_or_recovery_prevents_followup(self):
        for when in ('render','reload'):
            with self.subTest(when=when):
                s = RebindingSession()
                boundary = []
                def rename():
                    s.saved['user-new'] = (dict(OTHER), 1)
                    boundary.extend(s.writes)
                with self.assertRaisesRegex(IsolatedAudioRecoveryError, '预设列表'):
                    with s.delivery():
                        s.load('H.264 Master')
                        if when == 'render':
                            rename()
                        else:
                            s.after_load = rename
                self.assertTrue(boundary)
                self.assertEqual(s.writes, boundary)
                self.assertEqual(len(s.saved), 2)
                s.project.DeleteRenderPreset.assert_not_called()

    def test_unconfirmed_edit_after_restore_cannot_authorize_the_seek(self):
        for changed in (OTHER, None, EDIT):
            with self.subTest(changed=changed):
                s = RebindingSession()
                if changed == EDIT:
                    def converge(what):
                        if s.visits == 1:
                            s.edit = DELIVER
                    s.read_event = converge
                with self.assertRaisesRegex(IsolatedAudioRecoveryError, '剪辑页'):
                    with s.delivery(rendered_copy=copy_state()):
                        s.load('H.264 Master')
                        s.position = EDGE
                        s.edit = changed
                self.assertEqual((s.format, s.mode, s.saved, s.position), (DELIVER, 0, {}, EDGE))
                s.timeline.SetCurrentTimecode.assert_not_called()

    def test_edit_cannot_toggle_back_to_other_known_pair_during_seek_retry(self):
        s = RebindingSession()
        def drift(target):
            s.edit = DELIVER
            return True
        s.timeline.SetCurrentTimecode.side_effect = drift
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '剪辑页'):
            with s.delivery(rendered_copy=copy_state()):
                s.load('H.264 Master')
                s.position = EDGE
        s.timeline.SetCurrentTimecode.assert_called_once_with(s.original)
        self.assertEqual(s.position, EDGE)

    def test_last_configuration_getter_cannot_move_cursor_or_change_presets_before_save(self):
        for kind in ('cursor','preset'):
            with self.subTest(kind=kind):
                s = RebindingSession()
                def interfere(what):
                    if what == 'mode' and s.probes.count(('mode','deliver',2)) == 3:
                        if kind == 'cursor':
                            s.position = EDGE
                        else:
                            s.saved['user'] = (OTHER, 1)
                s.read_event = interfere
                with self.assertRaises(IsolatedAudioRecoveryError):
                    with s.delivery():
                        self.fail('late intervention must not allow preset changes')
                self.assert_not_written(s)

    def test_cancel_immediately_after_save_rechecks_before_unwind(self):
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                s = RebindingSession()
                def cancel():
                    if s.saved:
                        if interrupted:
                            s.format = OTHER
                        raise CancelledError('cancelled after save')
                s.cancel.side_effect = cancel
                with self.assertRaises(IsolatedAudioRecoveryError if interrupted else CancelledError):
                    with s.delivery():
                        self.fail('no render on cancellation')
                if interrupted:
                    self.assertEqual(s.writes[-1][0], 'save')
                    s.project.LoadRenderPreset.assert_not_called()
                    s.project.DeleteRenderPreset.assert_not_called()
                else:
                    self.assertEqual((s.real_page, s.saved, s.position), ('edit', {}, s.original))

    def test_unreadable_or_drifting_post_render_state_cannot_start_recovery(self):
        for kind in ('none', 'unstable', 'bad mode'):
            with self.subTest(kind=kind):
                s = RebindingSession()
                with self.assertRaises(IsolatedAudioRecoveryError):
                    with s.delivery():
                        s.load('H.264 Master')
                        s.probes.clear()
                        if kind == 'none':
                            s.format = None
                        elif kind == 'bad mode':
                            s.mode = False
                        else:
                            def drift(what):
                                if what == 'pair' and s.probes.count(('pair','deliver',2)) == 2:
                                    s.format = OTHER
                            s.read_event = drift
                        before = list(s.writes)
                self.assertEqual(s.writes, before)
                self.assertEqual(len(s.saved), 1)

    def test_unknown_diagnostic_reports_the_actual_pair_and_mode(self):
        s = RebindingSession()
        s.format = dict(format='unknown', codec='unbound-codec')
        s.mode = 9
        with self.assertRaisesRegex(RuntimeError, r"unknown.*unbound-codec.*render_mode.*9"):
            with s.delivery():
                self.fail('no valid restore point')
        self.assert_not_written(s)
        self.assertEqual(s.real_page, 'edit')
        self.assertLess(self.now, 4.)

    def test_capture_audio_video_uses_one_backup_for_both_references(self):
        from tempfile import TemporaryDirectory
        from score_reference import capture

        s = RebindingSession()
        state = dict(copy_state()['state'], tracks=[dict(kind='audio', index=1, enabled=True)])
        selection = dict(first=90000, end=92000, source=[dict(track=1, enabled=True, uid='voice')])
        def audio(*args):
            s.format = dict(format='wav', codec='')
            return 'isolated.wav'
        def video(*args):
            self.assertEqual(s.format, EDIT)
            s.position = EDGE
        with TemporaryDirectory() as tmp, patch('score_reference._audio', side_effect=audio) as a, \
                patch('score_reference._video', side_effect=video) as v:
            references = capture(s.app, s.project, s.timeline, tmp, state, selection,
                                 dict(video=[(90821, 91411)], audio=True), s.identity, s.cancel,
                                 ffprobe='unused', draft_id='copy')
        a.assert_called_once()
        v.assert_called_once()
        self.assertEqual(references['video'][0][:2], (90821, 91411))
        self.assertEqual(references['audio'], 'isolated.wav')
        self.assertEqual((s.format, s.mode, s.saved, s.position), (DELIVER, 0, {}, s.original))
        s.project.SaveAsNewRenderPreset.assert_called_once()
        s.project.DeleteRenderPreset.assert_called_once()
        self.assertEqual(s.real_page, 'edit')

    def test_page_change_during_shared_restore_does_not_invoke_mode_getter_off_deliver(self):
        s = RebindingSession()
        implicit = []
        def mode():
            if s.real_page != 'deliver':
                implicit.append(s.real_page)
                s.real_page = 'deliver'
            return s.mode
        s.project.GetCurrentRenderMode.side_effect = mode
        with self.assertRaises(IsolatedAudioRecoveryError):
            with s.delivery():
                s.load('H.264 Master')
                def after_reload(what):
                    if what == 'pair' and s.format == DELIVER:
                        s.edit = DELIVER
                        s.real_page = 'edit'
                s.read_event = after_reload
        self.assertEqual(implicit, [])
        self.assertEqual(s.real_page, 'edit')
        self.assertEqual(len(s.saved), 1)
        s.project.DeleteRenderPreset.assert_not_called()
