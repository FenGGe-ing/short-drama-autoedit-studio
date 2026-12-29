"""Offline import transactions. No SDK, live project, DRT parser or media needed."""
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch


_base = Path(__file__).resolve().parents[1] / 'subtitle_kit/app/resolve_kit'
_spec = importlib.util.spec_from_file_location('_import_selection', _base / '__init__.py',
                                               submodule_search_locations=[str(_base)])
_pkg = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pkg)
from _import_selection.core.resolve_bridge import ResolveBridge, ResolveConnectionError
from _import_selection.core import pipeline_endframe as tail
from _import_selection.service import KitError, KitService
from _import_selection.store import KitStore


def item(uid, name):
    obj = Mock()
    obj.GetUniqueId.return_value = uid
    obj.GetName.return_value = name
    obj.SetName.side_effect = lambda value: setattr(obj.GetName, 'return_value', value)
    return obj


class FakeImport:
    def __init__(self, existing=False):
        self.bridge = ResolveBridge.__new__(ResolveBridge)
        self.bridge._lock = threading.RLock()
        self.app, self.pool, self.project = Mock(), Mock(), item('project', 'test')
        self.bridge.connect = Mock(return_value=(self.app, self.project, self.pool))
        self.save = self.app.GetProjectManager.return_value.SaveProject
        self.save.return_value = True
        self.root = item('root', 'root')
        # A duplicate display name outside the root must never pass an ID check.
        self.origin = self.folder = item('nested', 'output')
        self.target = item('dest', 'output')
        self.target.GetClipList.return_value = []
        self.target.GetSubFolderList.return_value = []
        self.root.GetSubFolderList.return_value = [self.target] if existing else []
        self.pool.GetRootFolder.return_value = self.root
        self.pool.GetCurrentFolder.side_effect = lambda: self.folder
        self.pool.SetCurrentFolder.side_effect = self.select
        self.pool.AddSubFolder.side_effect = self.create
        self.pool.ImportTimelineFromFile.side_effect = self.load
        self.pool.DeleteTimelines.side_effect = self.remove
        self.source = self.active = item('prior', 'source')
        self.position = '01:00:02:20'
        self.source.GetCurrentTimecode.side_effect = lambda: self.position
        self.source.SetCurrentTimecode.side_effect = self.seek
        self.project.GetCurrentTimeline.side_effect = lambda: self.active
        self.project.SetCurrentTimeline.side_effect = self.activate
        self.project.GetTimelineCount.return_value = 1
        self.project.GetTimelineByIndex.return_value = self.source

    def select(self, folder):
        self.folder = folder
        return True

    def create(self, root, name):
        self.folder = self.target  # The side effect that used to be captured as the prior selection.
        return self.target

    def activate(self, timeline):
        self.active = timeline
        self.folder = self.root
        self.position = '00:00:00:00'
        return True

    def seek(self, tc):
        self.position = tc
        return True

    def load(self, path, options):
        result = item('new', options['timelineName'])
        result.GetMediaPoolItem.return_value = item('clip', 'output')
        result.GetMediaPoolItem.return_value.GetClipProperty.return_value = ''
        self.target.GetClipList.return_value = [result.GetMediaPoolItem.return_value]
        return result

    def remove(self, timelines):
        self.target.GetClipList.return_value = []
        return True

    def race(self, when, outcome=True):
        def switch():
            if when in ('unreadable', 'pre_read_error'):
                self.bridge.connect.side_effect = OSError('project unavailable')
            else:
                self.bridge.connect.return_value = (self.app, item('other', 'other'), Mock())
            return 'project'

        def verify(timeline):
            def rename(name):
                timeline.GetName.return_value = name
                if when in ('before', 'pre_read_error'):
                    switch()
                elif when == 'last_read':
                    self.project.GetUniqueId.side_effect = switch
            timeline.SetName.side_effect = rename

        def save():
            if when in ('during', 'unreadable'):
                switch()
            if outcome == 'exception':
                raise OSError('save interrupted')
            return outcome

        self.save.side_effect = save
        return self.run(verify)

    def run(self, verify=None):
        # Only Path.is_file() runs before the mock importer; no fixture is read.
        return self.bridge.import_drt_safely(Path(__file__), 'output', 'published', verify=verify,
                                             expected_project_id='project')


class ImportSelection(unittest.TestCase):
    def assert_restored(self, f):
        self.assertIs(f.folder, f.origin)
        self.assertIs(f.active, f.source)
        self.assertEqual(f.position, '01:00:02:20')

    def test_success_and_verify_failure_for_existing_and_new_target(self):
        for existing in (True, False):
            for fails in (True, False):
                with self.subTest(existing=existing, fails=fails):
                    f = FakeImport(existing)
                    if fails:
                        error = ValueError('original verification error')
                        with self.assertRaises(ValueError) as raised:
                            f.run(Mock(side_effect=error))
                        self.assertIs(raised.exception, error)
                        f.pool.DeleteTimelines.assert_called_once()
                        self.assertEqual(f.pool.DeleteFolders.call_count, int(not existing))
                        f.save.assert_not_called()
                    else:
                        result = f.run()
                        self.assertEqual(result['timeline_id'], 'new')
                        self.assertNotIn('restore_warning', result)
                        f.save.assert_called_once()
                        f.pool.DeleteTimelines.assert_not_called()
                    self.assert_restored(f)

    def test_creation_failure_after_selection_change_is_guarded(self):
        f = FakeImport()
        def failure(*args):
            f.folder = f.target
            raise ValueError('new bin failed')
        f.pool.AddSubFolder.side_effect = failure
        with self.assertRaisesRegex(ValueError, 'new bin failed'):
            f.run()
        self.assert_restored(f)
        f.pool.ImportTimelineFromFile.assert_not_called()

    def test_unknown_original_identity_fails_before_creation(self):
        f = FakeImport()
        f.origin.GetUniqueId.return_value = ''
        with self.assertRaisesRegex(ResolveConnectionError, '原媒体夹'):
            f.run()
        f.pool.AddSubFolder.assert_not_called()

    def test_failed_target_selection_readback_blocks_import(self):
        f = FakeImport(existing=True)
        f.pool.SetCurrentFolder.side_effect = lambda folder: True
        with self.assertRaisesRegex(ResolveConnectionError, '定位媒体夹'):
            f.run()
        f.pool.ImportTimelineFromFile.assert_not_called()
        self.assert_restored(f)

    def test_saved_result_survives_false_success_on_restore(self):
        for failure in ('folder', 'position', 'timeline'):
            with self.subTest(failure=failure):
                f = FakeImport()
                if failure == 'folder':
                    f.pool.SetCurrentFolder.side_effect = lambda folder: True if folder is f.origin else f.select(folder)
                elif failure == 'position':
                    f.source.SetCurrentTimecode.side_effect = lambda tc: True
                else:
                    f.project.SetCurrentTimeline.side_effect = lambda tl: True if tl is f.source else f.activate(tl)
                result = f.run()
                self.assertEqual(result['timeline_id'], 'new')
                self.assertIn('已保存', result['restore_warning'])
                if failure != 'folder':
                    self.assertIs(f.folder, f.origin)
                if failure == 'timeline':
                    f.source.SetCurrentTimecode.assert_not_called()
                f.save.assert_called_once()
                f.pool.DeleteTimelines.assert_not_called()

    def test_cleanup_and_restore_errors_keep_original_cause(self):
        f = FakeImport()
        f.pool.DeleteTimelines.side_effect = RuntimeError('delete failed')
        f.source.SetCurrentTimecode.side_effect = RuntimeError('seek failed')
        error = ValueError('verification failed')
        with self.assertRaisesRegex(ResolveConnectionError, 'verification failed.*delete failed.*seek failed') as exc:
            f.run(Mock(side_effect=error))
        self.assertIs(exc.exception.__cause__, error)
        self.assertIs(f.folder, f.origin)

    def test_no_cleanup_or_restore_in_another_project(self):
        f = FakeImport()
        def change_project(timeline):
            f.bridge.connect.return_value = (f.app, item('other', 'other'), Mock())
        with self.assertRaisesRegex(ResolveConnectionError, '切换'):
            f.run(change_project)
        f.save.assert_not_called()
        f.pool.DeleteTimelines.assert_not_called()
        f.pool.DeleteFolders.assert_not_called()
        f.pool.SetCurrentFolder.assert_called_once_with(f.target)

    def test_absent_or_unreadable_selection_stops_before_mutating(self):
        for case in ('none', 'read', 'id', 'timecode'):
            for operation in ('inspect', 'import'):
                with self.subTest(case=case, operation=operation):
                    f = FakeImport()
                    if case == 'none':
                        f.active = None
                    elif case == 'read':
                        f.project.GetCurrentTimeline.side_effect = OSError('cannot read')
                    elif case == 'id':
                        f.source.GetUniqueId.return_value = ''
                    else:
                        f.source.GetCurrentTimecode.side_effect = OSError('cannot seek')
                    with self.assertRaisesRegex(ResolveConnectionError, '时间线.*未开始操作'):
                        if operation == 'inspect':
                            f.project.GetTimelineByIndex.return_value = item('other', 'other')
                            f.bridge.inspect_timeline('other')
                        else:
                            f.run()
                    f.pool.AddSubFolder.assert_not_called()
                    f.pool.ImportTimelineFromFile.assert_not_called()
                    f.project.SetCurrentTimeline.assert_not_called()
                    f.pool.SetCurrentFolder.assert_not_called()
                    f.save.assert_not_called()

    def test_project_switched_by_final_rename_never_saved_or_cleaned(self):
        f = FakeImport()
        def verify(timeline):
            def rename(name):
                timeline.GetName.return_value = name
                f.bridge.connect.return_value = (f.app, item('other', 'other'), Mock())
            timeline.SetName.side_effect = rename
        with self.assertRaisesRegex(ResolveConnectionError, '命名后工程已切换.*未执行保存'):
            f.run(verify)
        f.save.assert_not_called()
        f.pool.DeleteTimelines.assert_not_called()
        f.pool.DeleteFolders.assert_not_called()
        f.pool.SetCurrentFolder.assert_called_once_with(f.target)

    def test_unconfirmed_save_never_rolls_back_or_claims_success(self):
        for when in ('before', 'pre_read_error', 'last_read', 'during', 'unreadable', 'stable'):
            for outcome in (True, False, 'exception', None):
                with self.subTest(when=when, outcome=outcome):
                    f = FakeImport()
                    if when == 'stable' and outcome is True:
                        self.assertNotIn('restore_warning', f.race(when, outcome))
                        self.assert_restored(f)
                    elif when == 'stable' and outcome is False:
                        with self.assertRaisesRegex(ResolveConnectionError, '未能保存'):
                            f.race(when, outcome)
                        f.pool.DeleteTimelines.assert_called_once()
                        self.assert_restored(f)
                    else:
                        with self.assertRaisesRegex(ResolveConnectionError, '人工确认') as caught:
                            f.race(when, outcome)
                        self.assertNotIn('已保存', str(caught.exception))
                        self.assertEqual(caught.exception.timeline_id, 'new')
                        f.pool.DeleteTimelines.assert_not_called()
                        f.pool.DeleteFolders.assert_not_called()
                        f.pool.SetCurrentFolder.assert_called_once_with(f.target)
                    self.assertEqual(f.save.call_count, int(when not in ('before', 'pre_read_error')))

    def test_switch_during_rollback_stops_later_cleanup(self):
        f = FakeImport()
        def remove(timelines):
            f.bridge.connect.return_value = (f.app, item('other', 'other'), Mock())
            return f.remove(timelines)
        f.pool.DeleteTimelines.side_effect = remove
        with self.assertRaisesRegex(ResolveConnectionError, 'verify failed.*切换'):
            f.run(Mock(side_effect=ValueError('verify failed')))
        f.pool.DeleteFolders.assert_not_called()
        f.pool.SetCurrentFolder.assert_called_once_with(f.target)

    def test_freeze_binding_restores_before_write_and_skips_cross_project_cleanup(self):
        with TemporaryDirectory() as work, patch.object(tail, 'image_digest', return_value='digest'):
            f = FakeImport()
            preview = Path(work) / 'fake.bin'
            preview.write_bytes(b'no media')
            plan = dict(project_id='project', timeline_name='第1集',
                        timeline_capture=dict(path=str(preview), sha256='digest'))
            f.bridge._build_clip_bin_map = Mock(return_value={})
            def bind(paths):
                still = item('image', 'mock')
                still.GetClipProperty.side_effect = lambda key: paths[0] if key == 'File Path' else '0'
                f.target.GetClipList.return_value = [still]
                return [still]
            f.pool.ImportMedia.side_effect = bind
            with self.assertRaisesRegex(ResolveConnectionError, 'failed after binding.*切换'):
                with tail._bind_freeze_media(f.bridge, plan):
                    self.assert_restored(f)
                    f.bridge.connect.return_value = (f.app, item('other', 'other'), Mock())
                    raise ValueError('failed after binding')
            f.pool.DeleteClips.assert_not_called()
            f.pool.DeleteFolders.assert_not_called()

    @patch.object(tail, '_check_source')
    @patch.object(tail, '_media_revision', return_value='v1')
    @patch.object(tail, '_verify_overlay_media', return_value='overlay')
    def test_seed_rollback_only_removes_a_verified_copy_in_original_project(self, *_):
        plan = dict(project_id='project', timeline_id='prior',
                    freeze_source_clip=dict(media_pool_id='clip', source_media_revision='v1'),
                    overlay_asset=dict(media_pool_id='overlay', media_revision='v1', video_track=1, audio_track=1))
        for case in ('unreadable', 'existing', 'switch', 'mismatch'):
            with self.subTest(case=case):
                f = FakeImport()
                f.bridge.find_media_pool_clip = Mock(return_value=(Mock(), {}))
                scratch = item('work', 'copy')
                f.source.DuplicateTimeline.return_value = scratch
                if case == 'unreadable':
                    scratch.GetUniqueId.side_effect = [OSError('unreadable copy'), 'prior']
                if case == 'existing':
                    f.project.GetTimelineCount.return_value = 2
                    f.project.GetTimelineByIndex.side_effect = lambda i: (f.source, scratch)[i-1]
                def fail(kind):
                    if case == 'switch':
                        f.bridge.connect.return_value = (f.app, item('other', 'other'), Mock())
                    raise tail._FreezeSeedMismatch('mock seed failure')
                scratch.GetTrackCount.side_effect = fail
                error, message = {
                    'unreadable': (OSError, 'unreadable copy'),
                    'existing': (ResolveConnectionError, '无法确认独立'),
                    'switch': (ResolveConnectionError, 'mock seed failure.*切换'),
                    'mismatch': (tail._FreezeSeedMismatch, 'mock seed failure'),
                }[case]
                with self.assertRaisesRegex(error, message):
                    tail._export_seed(f.bridge, plan, Path('unused.bin'), 'copy')
                if case == 'mismatch':
                    f.pool.DeleteTimelines.assert_called_once_with([scratch])
                else:
                    f.pool.DeleteTimelines.assert_not_called()
                if case != 'switch':
                    self.assert_restored(f)
                f.save.assert_not_called()

    def test_preflight_inspection_failure_restores_before_import(self):
        f = FakeImport()
        other = item('inspect', 'other')
        f.project.GetTimelineByIndex.return_value = other
        f.bridge._build_clip_bin_map = Mock(side_effect=ValueError('inspection failed'))
        with self.assertRaisesRegex(ValueError, 'inspection failed'):
            f.bridge.inspect_timeline('inspect')
        self.assert_restored(f)


class PublicationWarnings(unittest.TestCase):
    def test_uncertain_stage_survives_reopen_without_publication_or_retry(self):
        for stage in ('subtitle', 'endframe'):
            for when, outcome in (('before', True), ('last_read', True), ('during', True),
                                  ('during', False), ('during', 'exception'), ('unreadable', True),
                                  ('stable', 'exception')):
                with self.subTest(stage=stage, when=when, outcome=outcome), TemporaryDirectory() as work, \
                        patch('_import_selection.service.execute_endframe') as execute:
                    f = FakeImport()
                    path = Path(work) / 'jobs.sqlite'
                    service = KitService.__new__(KitService)
                    service.store = KitStore(path)
                    service.bridge = f.bridge
                    service._gate, service._active, service._llm_sessions = threading.RLock(), {}, {}
                    service._schedule, service._profile, service.subtitles = Mock(), Mock(), Mock()
                    service._profile.return_value.subtitle.name_prefix = ''
                    def write(*args, **kwargs):
                        result = f.race(when, outcome)
                        result.pop('timeline')  # The pipelines return only serializable fields.
                        return result
                    service.subtitles.commit.side_effect = write
                    execute.side_effect = write
                    job_id = service.store.create_job('pipeline', 'auto_all', params=dict(project_id='project', profile={}))
                    previous = dict(timeline_id='old', timeline_name='字幕', restore_warning='字幕已保存，原夹待核')
                    service.store.upsert_episode(
                        job_id, '1', 'prior', 'published', 'review',
                        plan=dict(subtitle=dict(timeline=dict(require_complete_subtitles=True)),
                                  endframe=dict(frame_probe=dict(checked=True), final_name='published')),
                        result={'subtitle': previous} if stage == 'endframe' else {},
                        cues=[dict(text='原句', start_frame=0, end_frame=40)],
                    )
                    def run():
                        service._run(job_id, {'1'}, 'commit', threading.Event(), None, True, None, True, None)
                    run()
                    service.store = KitStore(path)
                    service._recover()
                    job = service.get_job(job_id)
                    episode, = job['episodes']
                    self.assertEqual((job['status'], episode['status'], job['summary']['completed']), ('review', 'review', 0))
                    self.assertFalse(episode['can_edit_subtitle'] or episode['can_commit_subtitle'] or episode['can_retry_endframe'])
                    pending = episode['result']['save_unconfirmed']
                    self.assertEqual((pending['stage'], pending['timeline_id'], pending['timeline_name']), (stage, 'new', 'published'))
                    self.assertEqual(pending['message'], episode['error'])
                    self.assertIn('人工确认', pending['message'])
                    self.assertNotIn('已保存', pending['message'])
                    self.assertNotIn(stage, episode['result'])
                    if stage == 'endframe':
                        self.assertEqual(episode['result']['subtitle'], previous)
                    self.assertFalse(service.store.owned_output('project', 'prior', stage, 'published'))
                    f.bridge.connect.side_effect = None
                    f.bridge.connect.return_value = (f.app, f.project, f.pool)
                    for method, args in ((service.commit_job, ({},)), (service.commit_job, ({'episodes': ['1'], 'force': True},)),
                                         (service.retry_episode, ('1',)), (service.adjust_endframe, ('1', 0)),
                                         (service.patch_cues, ('1', {'edits': [{'text': '修改'}]}))):
                        with self.assertRaises(KitError):
                            method(job_id, *args)
                    service._schedule.assert_not_called()
                    run()
                    self.assertEqual(service.get_job(job_id)['episodes'][0]['result'], episode['result'])
                    self.assertEqual(service.subtitles.commit.call_count, int(stage == 'subtitle'))
                    self.assertEqual(execute.call_count, int(stage == 'endframe'))
                    self.assertEqual(f.save.call_count, int(when != 'before'))
                    f.pool.DeleteTimelines.assert_not_called()

    def test_confirmed_subtitle_and_uncertain_tail_use_separate_durable_fields(self):
        with TemporaryDirectory() as work, patch('_import_selection.service.execute_endframe') as execute, \
                patch.object(tail, 'image_digest', return_value='digest'):
            path = Path(work) / 'jobs.sqlite'
            f = FakeImport()
            f.pool.SetCurrentFolder.side_effect = lambda folder: True if folder is f.origin else f.select(folder)
            def subtitle(*args, **kwargs):
                result = f.run()
                return {k: result[k] for k in ('timeline_id', 'timeline_name', 'restore_warning')}
            preview = Path(work) / 'fake.bin'
            preview.write_bytes(b'fake')
            still = item('still', 'still')
            def bind(paths):
                still.GetClipProperty.side_effect = lambda key: paths[0] if key == 'File Path' else '0'
                f.target.GetClipList.return_value = [still]
                return [still]
            def uncertain_tail(bridge, plan, **kwargs):
                f.pool.SetCurrentFolder.side_effect = f.select
                f.folder = f.origin
                f.bridge._build_clip_bin_map = Mock(return_value={})
                f.pool.ImportMedia.side_effect = bind
                with tail._bind_freeze_media(bridge, plan):
                    f.race('stable', 'exception')
            execute.side_effect = uncertain_tail
            service = KitService.__new__(KitService)
            service.store, service.data_dir, service.bridge = KitStore(path), Path(work).resolve(), f.bridge
            service._gate, service._active, service._llm_sessions = threading.RLock(), {}, {}
            service._profile, service.subtitles = Mock(), Mock()
            service._profile.return_value.subtitle.name_prefix = ''
            service.subtitles.commit.side_effect = subtitle
            def preview_tail(job, episode, *args, **kwargs):
                episode['plan']['endframe'] = dict(project_id='project', timeline_name='第1集', final_name='尾帧',
                                                    frame_probe=dict(checked=True),
                                                    timeline_capture=dict(path=preview.name, sha256='digest'))
            service._make_endframe = preview_tail
            job_id = service.store.create_job('pipeline', 'auto_all', params=dict(project_id='project', profile={}))
            service.store.upsert_episode(job_id, '1', 'prior', 'published', 'review',
                                         plan=dict(subtitle=dict(timeline=dict(require_complete_subtitles=True))),
                                         cues=[dict(text='原句', start_frame=0, end_frame=40)])
            service._run(job_id, {'1'}, 'commit', threading.Event(), None, True, None, True, None)
            service.store = KitStore(path)
            episode, = service.get_job(job_id)['episodes']
            self.assertEqual(episode['status'], 'review')
            self.assertIn('已保存', episode['result']['subtitle']['restore_warning'])
            self.assertIn('save_unconfirmed', episode['result'], episode['error'])
            self.assertEqual(episode['result']['save_unconfirmed']['stage'], 'endframe')
            self.assertNotIn('已保存', episode['error'])
            self.assertNotIn('endframe', episode['result'])
            self.assertEqual(service.store.owned_output('project', 'prior', 'subtitle', 'published'), 'new')
            self.assertEqual(f.save.call_count, 2)
            f.pool.DeleteClips.assert_not_called()
            f.pool.DeleteFolders.assert_not_called()
            self.assertTrue((preview.parent / '定格素材' / preview.name).is_file())

    def test_saved_warnings_survive_next_episode_lost_progress_and_store_reopen(self):
        with TemporaryDirectory() as work, patch('_import_selection.service.execute_endframe') as execute:
            path = Path(work) / 'jobs.sqlite'
            service = KitService.__new__(KitService)
            service.store = KitStore(path)
            service.bridge = MagicMock()
            service._profile = Mock()
            service._profile.return_value.subtitle.name_prefix = '字幕_'
            service.subtitles = Mock()
            service.subtitles.commit.side_effect = [
                dict(timeline_id='s1', timeline_name='字幕_1', restore_warning='字幕已保存，原夹待核'),
                dict(timeline_id='s2', timeline_name='字幕_2'),
            ]
            execute.side_effect = [dict(timeline_id='t1', timeline_name='尾帧_1', restore_warning='尾帧已保存，位置待核'),
                                   dict(timeline_id='t2', timeline_name='尾帧_2')]
            def preview(job, episode, *args, **kwargs):
                episode['plan']['endframe'] = dict(frame_probe=dict(checked=True), final_name='尾帧_' + episode['ep_key'])
            service._make_endframe = preview
            job_id = service.store.create_job('pipeline', 'auto_all', params=dict(project_id='project', profile={}))
            for key in ('1', '2'):
                service.store.upsert_episode(job_id, key, 'source' + key, key, 'review',
                                             plan=dict(subtitle=dict(timeline=dict(require_complete_subtitles=True))),
                                             cues=[dict(text='原句', start_frame=0, end_frame=40)])
            append = service.store.append_event
            def lose_hint(jid, event):
                if event.get('stage') == 'restore_warning':
                    raise IOError('lost optional progress')
                append(jid, event)
            service.store.append_event = lose_hint
            def commit(job, episode):
                service._commit_episode(job, episode, False, None, threading.Event(), True,
                                        stage=None, retry_endframe=False)
            job = service._job(job_id)
            for episode in job['episodes']:
                commit(job, episode)
            service.store = KitStore(path)
            first, second = service.get_job(job_id)['episodes']
            self.assertEqual(first['result']['subtitle']['restore_warning'], '字幕已保存，原夹待核')
            self.assertEqual(first['result']['endframe']['restore_warning'], '尾帧已保存，位置待核')
            for kind in ('subtitle', 'endframe'):
                self.assertNotIn('restore_warning', second['result'][kind])
            self.assertEqual(first['status'], 'completed')
            self.assertFalse(first['can_commit_subtitle'])
            self.assertFalse(first['subtitle_review_pending'])
            job = service._job(job_id)
            commit(job, job['episodes'][0])
            self.assertEqual(service.subtitles.commit.call_count, 2)
            self.assertEqual(execute.call_count, 2)
            self.assertEqual(service.get_job(job_id)['episodes'][0]['result'], first['result'])
