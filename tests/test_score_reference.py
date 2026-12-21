"""Exercise delivery-page restoration without connecting to Resolve."""
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE / 'resolve_components' / 'scripts')]

from native.isolated_audio import IsolatedAudioRecoveryError
from native.state import CancelledError, read, write
from score_reference import _delivery, _readback


class ScoreDeliveryRestoreTests(unittest.TestCase):
    def setUp(self):
        self.start = '01:00:00:00'
        self.position = '01:00:07:18'
        self.page = 'deliver'
        self.rendering = False
        self.queue = [{'JobId': 'previous-job', 'TimelineName': '原时间线'}]
        self.app = Mock()
        self.app.GetCurrentPage.side_effect = lambda: self.page
        self.app.OpenPage.side_effect = self.open_page
        self.project = Mock()
        self.project.IsRenderingInProgress.side_effect = lambda: self.rendering
        self.project.GetRenderJobList.side_effect = lambda: self.queue
        self.project.GetCurrentRenderFormatAndCodec.return_value = {'format': 'mp4', 'codec': 'H264'}
        self.project.GetCurrentRenderMode.return_value = 0
        self.project.SaveAsNewRenderPreset.return_value = True
        self.project.LoadRenderPreset.return_value = True
        self.project.DeleteRenderPreset.return_value = True
        self.timeline = self.timeline_handle()
        self.project.GetCurrentTimeline.return_value = self.timeline
        self.project.SetCurrentTimeline.side_effect = self.select
        self.identity_guard = Mock()
        self.cancel = Mock()
        patcher = patch('score_reference._readback',
                        side_effect=lambda get, expected, message: _readback(get, expected, message, timeout=0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def timeline_handle(self, uid='episode'):
        timeline = Mock()
        timeline.GetUniqueId.return_value = uid
        timeline.GetStartTimecode.return_value = self.start
        timeline.GetCurrentTimecode.side_effect = lambda: self.position
        timeline.SetCurrentTimecode.side_effect = self.seek
        return timeline

    def open_page(self, page):
        self.page = page
        return True

    def select(self, timeline):
        self.project.GetCurrentTimeline.return_value = timeline
        return True

    def seek(self, position):
        if self.page == 'edit':
            self.position = position
        return True

    def delivery(self, **options):
        return _delivery(self.app, self.project, self.timeline, self.identity_guard, self.cancel, **options)

    def test_unknown_before_deliver_does_not_stop_six_timeline_batch(self):
        self.page = 'edit'
        original = self.position
        def settings():
            if self.page == 'deliver':
                return {'format': 'mp4', 'codec': 'H264'}
            return {'format': 'unknown', 'codec': ''}
        self.project.GetCurrentRenderFormatAndCodec.side_effect = settings
        for name in ('1-1', '1-2', '2', '2-1', '3', '3-1'):
            self.timeline = self.timeline_handle(name)
            self.select(self.timeline)
            with self.delivery():
                self.assertEqual(self.page, 'deliver')
            self.assertEqual((self.page, self.position), ('edit', original))
        self.assertEqual(self.project.DeleteRenderPreset.call_count, 6)
        self.project.GetRenderCodecs.assert_not_called()
        self.project.SetCurrentRenderFormatAndCodec.assert_not_called()

    def test_wait_for_real_format_and_mode_before_saving_any_preset(self):
        self.page = 'edit'
        values = [None, {'format':' UNKNOWN ', 'codec':''}]
        real = {'format':'mov','codec':'ProRes'}
        self.project.GetCurrentRenderFormatAndCodec.side_effect = lambda: values.pop(0) if values else real
        self.project.GetCurrentRenderMode.side_effect = lambda: 0 if values or self.page == 'edit' else 1
        with patch('score_reference._readback', side_effect=lambda get, target, message:
                   _readback(get, target, message, timeout=.5)):
            with self.delivery():
                self.assertFalse(values)
                self.project.SaveAsNewRenderPreset.assert_called_once()
        self.project.SetCurrentRenderMode.assert_not_called()
        self.project.SetCurrentRenderFormatAndCodec.assert_not_called()
        self.project.DeleteRenderPreset.assert_called_once()

    def test_still_unknown_never_loads_or_modifies_a_preset(self):
        self.page = 'edit'
        self.project.GetCurrentRenderFormatAndCodec.return_value = {'format':'unknown','codec':''}
        with self.assertRaisesRegex(RuntimeError, '请在交付页选择'):
            with self.delivery():
                self.fail('cannot render without a restorable baseline')
        self.assertEqual(self.page, 'edit')
        self.project.SaveAsNewRenderPreset.assert_not_called()
        self.project.LoadRenderPreset.assert_not_called()
        self.project.DeleteRenderPreset.assert_not_called()

    def test_real_audio_format_with_empty_codec_is_preserved(self):
        self.project.GetCurrentRenderFormatAndCodec.return_value = {'format':'wav', 'codec':''}
        with self.delivery():
            pass
        self.project.DeleteRenderPreset.assert_called_once()
        self.project.SetCurrentRenderFormatAndCodec.assert_not_called()

    def test_real_mismatch_after_initialization_still_keeps_backup(self):
        self.page = 'edit'
        orig = {'format':'mov', 'codec':'ProRes'}
        self.project.GetCurrentRenderFormatAndCodec.side_effect = lambda: (
            {'format':'unknown','codec':''} if self.page == 'edit' else orig)
        self.project.GetRenderFormats.return_value = {}
        self.project.GetRenderCodecs.return_value = {}
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '未能恢复导出前'):
            with self.delivery():
                orig.update(format='mp4', codec='H264')
        self.project.SetCurrentRenderFormatAndCodec.assert_called_once_with('mov','ProRes')
        self.project.DeleteRenderPreset.assert_not_called()

    def test_new_episode_accepts_verified_first_frame_after_deliver_reload(self):
        self.position = '01:20:00:00'
        with self.delivery(refresh=True, restore_start=True) as (active, queue):
            self.assertIs(active(), self.timeline)
            self.assertEqual({'previous-job'}, set(queue))
            self.position = self.start
        self.assertEqual(self.start, self.position)
        self.assertEqual('deliver', self.page)
        self.assertEqual([call('edit'), call('deliver')], self.app.OpenPage.call_args_list)
        self.project.SetCurrentTimeline.assert_called_once_with(self.timeline)
        self.timeline.SetCurrentTimecode.assert_not_called()
        self.project.DeleteRenderPreset.assert_called_once_with(self.project.SaveAsNewRenderPreset.call_args.args[0])

    def test_new_episode_restores_start_even_when_render_stops_mid_timeline(self):
        with self.delivery(refresh=True, restore_start=True):
            self.position = '01:00:11:23'
        self.assertEqual(self.start, self.position)
        self.assertEqual('deliver', self.page)
        self.timeline.SetCurrentTimecode.assert_called_once_with(self.start)

    def test_existing_timeline_restores_original_frame_through_live_edit_view(self):
        original = self.position
        fresh = self.timeline_handle()

        def open_with_live_handle(page):
            self.project.GetCurrentTimeline.return_value = fresh
            return self.open_page(page)
        self.app.OpenPage.side_effect = open_with_live_handle

        with self.delivery():
            self.position = self.start
        self.assertEqual((original, 'deliver'), (self.position, self.page))
        fresh.SetCurrentTimecode.assert_called_once_with(original)
        self.timeline.SetCurrentTimecode.assert_not_called()
        self.assertEqual([call('edit'), call('deliver')], self.app.OpenPage.call_args_list)

    def test_existing_timeline_checks_position_after_returning_to_original_page(self):
        original = self.position

        def reset_deliver(page):
            if page == 'deliver':
                self.position = self.start
            return self.open_page(page)
        self.app.OpenPage.side_effect = reset_deliver
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, "目标 '01:00:07:18'.*observed='01:00:00:00'"):
            with self.delivery():
                self.position = self.start
        self.timeline.SetCurrentTimecode.assert_called_once_with(original)
        self.assertEqual('deliver', self.page)

    def test_late_queue_change_is_reported_even_if_position_cannot_be_verified(self):
        def unsuccessful_seek(position):
            self.queue.append({'JobId': 'external-job'})
            return True
        self.timeline.SetCurrentTimecode.side_effect = unsuccessful_seek
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '播放位置读回不符.*渲染队列与提取前不符'):
            with self.delivery():
                self.position = self.start
        self.assertEqual(['previous-job', 'external-job'], [row['JobId'] for row in self.queue])
        self.project.DeleteRenderJob.assert_not_called()

    def test_failed_seek_still_returns_the_page_when_the_capture_is_untouched(self):
        self.timeline.SetCurrentTimecode.side_effect = lambda position: True
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '播放位置读回不符'):
            with self.delivery():
                self.position = self.start
        self.assertEqual('deliver', self.page)
        self.assertEqual([call('edit'), call('deliver')], self.app.OpenPage.call_args_list)

    def test_failed_seek_does_not_overwrite_an_external_page_change(self):
        self.page = 'cut'

        def external_page_after_seek(position):
            self.page = 'deliver'
            return True

        self.timeline.SetCurrentTimecode.side_effect = external_page_after_seek
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '当前页面已切换'):
            with self.delivery():
                self.position = self.start
        self.assertEqual('deliver', self.page)
        self.assertEqual([call('deliver'), call('cut'), call('edit')], self.app.OpenPage.call_args_list)

    def test_page_readback_can_wait_while_the_timeline_proxy_is_unavailable(self):
        original = self.position
        pending = []

        def open_delayed(page):
            pending[:] = [self.page, None, page]
            return True

        def read_page():
            if pending:
                self.page = pending.pop(0)
            return self.page

        self.app.OpenPage.side_effect = open_delayed
        self.app.GetCurrentPage.side_effect = read_page
        self.project.GetCurrentTimeline.side_effect = lambda: None if pending else self.timeline
        with patch('score_reference._readback', side_effect=lambda get, target, message:
                   _readback(get, target, message, timeout=.3)):
            with self.delivery():
                self.position = self.start
        self.assertEqual(('deliver', original), (self.page, self.position))
        self.timeline.SetCurrentTimecode.assert_called_once_with(original)

    def test_foreign_project_timeline_or_rendering_is_left_alone(self):
        for failure, start_failure in (
            ('工程已切换', lambda: setattr(self.identity_guard, 'side_effect', RuntimeError('工程已切换'))),
            ('时间线已切换', lambda: self.select(self.timeline_handle(uid='foreign'))),
            ('仍在渲染', lambda: setattr(self, 'rendering', True)),
            ('渲染队列与提取前不符', lambda: self.queue.append({'JobId': 'external-job'})),
        ):
            with self.subTest(failure=failure):
                with self.assertRaisesRegex(IsolatedAudioRecoveryError, failure):
                    with self.delivery():
                        start_failure()
                self.app.OpenPage.assert_not_called()
                self.timeline.SetCurrentTimecode.assert_not_called()
                self.project.DeleteRenderPreset.assert_not_called()
                self.project.DeleteRenderJob.assert_not_called()
                self.identity_guard.side_effect = None
                self.project.GetCurrentTimeline.return_value = self.timeline
                self.rendering = False
                self.queue[:] = self.queue[:1]

    def test_preset_restore_failures_are_not_converted_to_a_playhead_issue(self):
        self.project.LoadRenderPreset.return_value = False
        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '无法载入.*交付预设'):
            with self.delivery():
                pass
        self.project.DeleteRenderPreset.assert_not_called()

    def test_cancelled_render_still_returns_the_existing_view(self):
        self.page = 'edit'
        position = self.position
        with self.assertRaisesRegex(CancelledError, 'cancel'):
            with self.delivery():
                self.position = self.start
                raise CancelledError('cancel')
        self.assertEqual(('edit', position), (self.page, self.position))

    def test_batch_reuses_a_verified_episode_and_stops_only_for_real_recovery_errors(self):
        from native_export import export_batch

        for queue_changed in (False, True):
            with self.subTest(queue_changed=queue_changed), TemporaryDirectory() as folder:
                root = Path(folder)
                batch_work = root/'resolve'
                batch_work.mkdir()
                journal = batch_work/'新工程制作记录.json'
                output = root/'成品'
                drp = output/'batch.drp'
                episodes = [str(number) for number in range(12, 18)]
                entries = [dict(job={'episode': ep}, work=root/'分集'/ep,
                                plan={'segments': [{'episode': ep}]}) for ep in episodes]
                old_attempt = entries[0]['work']/'resolve/attempts/verified'
                old_attempt.mkdir(parents=True)
                old_plan = json.dumps(entries[0]['plan'], ensure_ascii=False, sort_keys=True).encode()
                state = dict(timeline='12', timeline_uid='12', duration=123)
                write(journal, dict(task_id='job', project_name='batch', project_uid='batch-project',
                                    drp=str(drp), episodes={'12': dict(
                                        phase='verified', state=state, attempt=str(old_attempt),
                                        plan_sha256=sha256(old_plan).hexdigest(), edit_fingerprint='12',
                                        template_report={}, scale_report={}, marker_report={})}))
                timeline = self.timeline_handle('12')
                timeline.GetName.return_value = '12'
                timelines = [timeline]
                self.queue[:] = [{'JobId': 'previous-job'}]
                self.select(timeline)
                self.project.GetTimelineCount.side_effect = lambda: len(timelines)
                self.project.GetTimelineByIndex.side_effect = lambda index: timelines[index-1]
                self.project.GetUniqueId.return_value = 'batch-project'
                manager = self.app.GetProjectManager.return_value
                manager.LoadProject.return_value = self.project
                manager.GetCurrentProject.return_value = self.project
                manager.GetProjectAttributesInCurrentFolder.return_value = {}
                attempted = []

                def build(app, manager, project, job, work, plan, selected, scaling):
                    ep = job['episode']
                    attempted.append(ep)
                    created = self.timeline_handle(ep)
                    created.GetName.return_value = ep
                    timelines.append(created)
                    job['_native_register']('timeline', created)
                    self.select(created)
                    self.position = '01:20:00:00'
                    # Native writes no longer launch a render. Exercise recovery
                    # under today's project guard, including the no-render check.
                    with _delivery(app, project, created, job['_native_guard'], lambda: None,
                                   refresh=True, restore_start=True):
                        self.position = self.start
                        if queue_changed:
                            self.queue.append({'JobId': 'external-job'})
                    write(work/'模板核对.json', {})
                    write(work/'复核标记.json', {})
                    return project, created, dict(timeline=ep, timeline_uid=ep, duration=123)

                def roundtrip(app, manager, project, partial, states, verify, **options):
                    partial.write_bytes(b'fake DRP for offline test')
                    return project

                with ExitStack() as stack:
                    for name, options in {
                        'native_export.resolve_lock': dict(side_effect=nullcontext),
                        'native_export.sdk': dict(side_effect=lambda job: nullcontext(self.app)),
                        'native_export.original_project': dict(return_value={'name': None}),
                        'native_export.restore': {},
                        'native_export.snapshot': dict(return_value=state),
                        'native_export._edit_fingerprint': dict(side_effect=lambda p, t: t.GetUniqueId()),
                        'native_export._roundtrip': dict(side_effect=roundtrip),
                        'native.templates.confirm_bound': {},
                        'native.templates.prepare_fonts': dict(return_value={}),
                        'native.scaling.new_report': dict(return_value={}),
                        'native.timeline.build': dict(side_effect=build),
                    }.items():
                        stack.enter_context(patch(name, **options))
                    job = dict(id='job', title='batch', output_dir=str(output),
                               _selected_templates={'drt': 'fake', 'style_sha256': 'offline-style'})
                    if queue_changed:
                        with self.assertRaisesRegex(IsolatedAudioRecoveryError, '渲染队列与提取前不符'):
                            export_batch(job, root, entries)
                    else:
                        result = export_batch(job, root, entries)
                        self.assertEqual(episodes, [row['binding']['timeline'] for row in result['episodes']])
                        self.assertEqual(drp, Path(result['drp']))
                self.assertEqual(['13'] if queue_changed else episodes[1:], attempted)
                self.assertEqual('verified', read(journal)['episodes']['12']['phase'])
                self.assertIs(timeline, timelines[0])
                self.project.GetMediaPool.return_value.DeleteTimelines.assert_not_called()
                if queue_changed:
                    self.assertFalse(read(batch_work/'工程恢复.json')['restored'])
                    self.assertFalse(drp.exists())
