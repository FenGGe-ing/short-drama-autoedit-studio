"""Cold-start and cross-job save guards, on an isolated SQLite workspace."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import importlib.util
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from subtitle_workspace_worker import WorkspaceActions
from timeline_catalog import TimelineCatalog

_base = ROOT / 'subtitle_kit/app/resolve_kit'
_spec = importlib.util.spec_from_file_location('_save_locks', _base / '__init__.py', submodule_search_locations=[str(_base)])
_pkg = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pkg)
from _save_locks.core.resolve_bridge import SaveUnconfirmed
from _save_locks.service import KitError, KitService
from _save_locks.store import KitStore


class SaveLocks(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'workspace.sqlite'
        self.service = self.open_service()
        self.store = self.service.store
        self.lock = self.hold()
        self.request = {k: v for k, v in self.lock.items() if k != 'message'} | {'confirmed': True}

    def open_service(self):
        service = KitService.__new__(KitService)
        service.store = KitStore(self.path)
        service._gate, service._active, service._llm_sessions = threading.RLock(), {}, {}
        service._closing = False
        service._worker = Mock()
        service.bridge = MagicMock()
        service.bridge.current_project_id.return_value = 'p'
        service.bridge.project_scope.return_value = nullcontext((None, None, None))
        service.subtitles = Mock()
        service.list_presets = Mock(return_value={})
        service._submission_timelines = Mock(return_value=self.directory())
        service._recover()
        return service

    @staticmethod
    def directory(project='p'):
        return dict(project_id=project, project_name='同名', catalog_revision='mock-v1', timelines=[
            dict(id=uid, name='重名', fps=25) for uid in ('source', 'target', 'other', 'later')])

    def hold(self, source='source', target='target', stage='subtitle', project='p'):
        jid = self.store.create_job('pipeline', params=dict(project_id=project, project_name='同名'))
        pending = dict(timeline_id=target, timeline_name='原输出', stage=stage, message='请先人工核对')
        result = {'save_unconfirmed': pending}
        if stage == 'endframe':
            result['subtitle'] = dict(timeline_id='confirmed', timeline_name='已确认字幕', restore_warning='原夹待核')
        self.store.upsert_episode(jid, '1', source, '旧名称', 'review', result=result, error=pending['message'])
        self.store.update_job(jid, 'review')
        return dict(job_id=jid, project_id=project, source_timeline_id=source, timeline_id=target,
                    stage=stage, message=pending['message'])

    def draft(self, *sources, project='p', kind='subtitles'):
        jid = self.store.create_job(kind, 'auto_clean', dict(project_id=project, project_name='同名', profile={}))
        for i, uid in enumerate(sources, 1):
            plan = dict(subtitle=dict(timeline=dict(require_complete_subtitles=True, start_frame=0, end_frame=40)),
                        endframe=dict(frame_probe=dict(checked=True), final_name='尾帧'))
            self.store.upsert_episode(jid, str(i), uid, '重名', 'review', plan=plan,
                                      cues=[dict(text='草稿', start_frame=0, end_frame=40)])
        self.store.update_job(jid, 'review')
        return jid

    @staticmethod
    def workspace(service):
        catalog = Mock()
        catalog.overview.return_value = catalog.selection.return_value = SaveLocks.directory()
        return WorkspaceActions(service, nullcontext, None, catalog)

    def tail_workspace(self):
        service = self.open_service()
        service.data_dir = self.path.parent
        project = MagicMock()
        project.GetUniqueId.return_value = 'p'
        project.GetName.return_value = '离线工程'
        rows = []
        for uid, name in (('tl', '片段一'), ('confirmed', '字幕_片段一'), ('tail', '尾帧_字幕_片段一'),
                          ('free', '同名但无关')):
            row = MagicMock()
            row.GetUniqueId.return_value, row.GetName.return_value = uid, name
            row.GetSetting.return_value = 25
            rows.append(row)
        project.GetTimelineCount.return_value = len(rows)
        project.GetTimelineByIndex.side_effect = lambda i: rows[i-1]
        project.GetCurrentTimeline.return_value = rows[0]
        service.bridge.project_scope.return_value = nullcontext((None, project, None))
        actions = WorkspaceActions(service, nullcontext, None, TimelineCatalog(lambda _: 4))
        actions._tail_media = Mock(return_value='stub')
        service._submission_timelines.side_effect = lambda p: actions.catalog.selection(project, p)
        overview = actions.execute('overview', {})
        self.assertTrue(overview['timelines'][1]['kit_output'])
        request = dict(kind='endframe', project_id='p', timelines=['confirmed'], auto_write=True,
                       catalog_revision=overview['catalog_revision'], timeline_names={'confirmed': '字幕_片段一'})
        return actions, request

    @staticmethod
    def run_scheduled(service):
        callback, *args = service._worker.submit.call_args.args
        callback(*args)

    @patch('_save_locks.service.execute_endframe')
    def test_pipeline_tail_actual_source_on_cold_start_and_preexisting_manual_draft(self, writer):
        def plan(bridge, uid, *args, **kwargs):
            return dict(project_id='p', timeline_id=uid, final_name='尾帧_字幕_片段一', frame_probe=dict(checked=True))
        self.enterContext(patch('_save_locks.service.plan_endframe', side_effect=plan))
        self.enterContext(patch('_save_locks.core.pipeline_combo.plan_endframe', side_effect=plan))
        actions, request = self.tail_workspace()
        draft = actions.execute('start', dict(request, auto_write=False))
        self.run_scheduled(actions.kit)
        manual = dict(job_id=draft['job_id'], episodes=['4'], stage='endframe')
        writer.assert_not_called()
        pipeline = self.draft('tl', kind='pipeline')
        subtitle = dict(timeline_id='confirmed', timeline_name='字幕_片段一', restore_warning='已保存，原夹恢复失败')
        actions.kit.subtitles.commit.return_value = subtitle
        writer.side_effect = [SaveUnconfirmed('tail', '尾帧_字幕_片段一', '保存归属不明'),
                              RuntimeError('probe stop'), RuntimeError('probe stop')]
        actions.kit._run(pipeline, {'1'}, 'commit', threading.Event(), None, True, 'archive_owned', True, None)
        self.assertEqual(writer.call_count, 1)
        for _ in range(13):
            self.draft('free')
        actions, request = self.tail_workspace()
        blocked = []
        for action, payload in (('start', request), ('commit', manual)):
            try:
                actions.execute(action, payload)
            except KitError as exc:
                self.assertEqual(exc.code, 'SAVE_UNCONFIRMED')
                blocked.append(action)
            else:
                self.run_scheduled(actions.kit)
        self.assertEqual([call.args[1]['timeline_id'] for call in writer.call_args_list], ['confirmed'])
        self.assertEqual(blocked, ['start', 'commit'])
        actions._tail_media.assert_not_called()
        actions.kit._worker.submit.assert_not_called()
        actions.kit._run(draft['job_id'], {'4'}, 'commit', threading.Event(), None, True, 'archive_owned', True, 'endframe')
        self.assertEqual(writer.call_count, 1)
        recent = actions.execute('recent', {})
        self.assertNotIn(pipeline, [job['job_id'] for job in recent['jobs']])
        poll = actions.execute('poll', dict(job_id=pipeline))
        for snapshot in (recent, actions.execute('overview', {}), poll, poll['job']):
            lock, = [item for item in snapshot['save_unconfirmed_locks'] if item['job_id'] == pipeline]
            self.assertEqual(lock['related_timeline_ids'], ['confirmed'])
            self.assertEqual((lock['source_timeline_id'], lock['timeline_id']), ('tl', 'tail'))
        pending = poll['job']['episodes'][0]['result']['save_unconfirmed']
        self.assertEqual(pending['related_timeline_ids'], ['confirmed'])
        for uid in ('tl', 'confirmed', 'tail'):
            with self.assertRaises(KitError):
                actions.kit.check_submission('p', [uid])
        self.assertFalse(actions.kit.check_submission('another', ['confirmed']))
        self.assertFalse(actions.kit.check_submission('p', ['free']))
        ack = {k: lock[k] for k in ('project_id', 'source_timeline_id', 'timeline_id', 'job_id', 'stage')}
        state = actions.execute('acknowledge_save', dict(ack, confirmed=True))
        episode, = state['episodes']
        self.assertEqual(episode['status'], 'cancelled')
        self.assertEqual(episode['result']['save_acknowledged']['evidence'], pending)
        self.assertEqual(episode['result']['subtitle'], subtitle)
        self.assertEqual(state['save_unconfirmed_locks'], [self.lock])
        self.assertEqual(writer.call_count, 1)
        actions, _ = self.tail_workspace()
        with self.assertRaises(KitError):
            actions.execute('retry', dict(job_id=pipeline, episode='1'))
        writer.side_effect = None
        writer.return_value = dict(timeline_id='manual-tail', timeline_name='尾帧_字幕_片段一')
        actions.execute('commit', manual)
        self.run_scheduled(actions.kit)
        self.assertEqual(writer.call_count, 2)  # Only after a separate, explicit manual request.
        self.assertEqual(actions.kit.get_job(draft['job_id'])['status'], 'completed')
        self.assertEqual(actions.kit.get_job(pipeline)['status'], 'cancelled')

    def test_legacy_results_share_one_input_across_distinct_locks_without_rewriting_history(self):
        first = self.hold('origin-a', 'candidate-a', stage='endframe')
        second = self.hold('origin-b', 'candidate-b', stage='endframe')
        original = self.store.get_episodes(first['job_id'])[0]['result']['save_unconfirmed']
        self.assertNotIn('related_timeline_ids', original)
        draft = self.draft('confirmed', kind='endframe')
        service = self.open_service()
        def related():
            return [item for item in service.save_unconfirmed_locks() if 'confirmed' in item.get('related_timeline_ids', [])]
        self.assertEqual(len(related()), 2)
        for expected, record in ((1, first), (0, second)):
            with self.assertRaises(KitError):
                service.commit_job(draft, {'episodes': ['1'], 'stage': 'endframe', 'force': True})
            service._worker.submit.assert_not_called()
            req = {key: value for key, value in record.items() if key != 'message'}
            ack = service.acknowledge_save(dict(req, confirmed=True))
            service = self.open_service()
            self.assertEqual(len(related()), expected)
            if record == first:
                self.assertEqual(ack['episodes'][0]['result']['save_acknowledged']['evidence'], original)
        service.commit_job(draft, {'episodes': ['1'], 'stage': 'endframe'})
        service._worker.submit.assert_called_once()

    def test_legacy_plan_needs_a_matching_project_and_cannot_infer_id_from_names(self):
        for i, (plan, expected) in enumerate((
            (dict(endframe=dict(project_id='p', timeline_id='base-id')), ['base-id']),
            (dict(endframe=dict(project_id='foreign', timeline_id='base-id')), []),
            (dict(endframe=dict(timeline_id='obsolete'), endframe_source_changed=True), []),
            (dict(endframe=dict(timeline_name='base-id')), []),
        )):
            with self.subTest(plan=plan):
                jid = self.store.create_job('pipeline', params=dict(project_id='p'))
                pending = dict(stage='endframe', timeline_id=f'tail{i}', timeline_name='base-id', message='核对')
                self.store.upsert_episode(jid, '1', f'origin{i}', 'base-id', 'review', plan=plan,
                                          result=dict(save_unconfirmed=pending, subtitle=dict(timeline_name='base-id')))
                self.store.update_job(jid, 'review')
                lock, = [x for x in self.open_service().save_unconfirmed_locks() if x['job_id'] == jid]
                self.assertEqual(lock.get('related_timeline_ids', []), expected)

    def test_explicit_relationships_are_deduplicated_and_malformed_data_fails_closed(self):
        # Fail before the cursor has consumed the valid job from setUp.
        jid = self.store.create_job('pipeline', params=dict(project_id='p'), job_id='first')
        pending = dict(stage='endframe', timeline_id='tail', message='待核对',
                       related_timeline_ids=['tl', 'confirmed', 'tail', 'confirmed'])
        self.store.upsert_episode(jid, '1', 'tl', '原线', 'review', result=dict(save_unconfirmed=pending))
        self.store.update_job(jid, 'review')
        lock, other = self.store.save_unconfirmed_locks()
        self.assertEqual((lock['job_id'], other['job_id']), (jid, self.lock['job_id']))
        self.assertEqual(lock['related_timeline_ids'], ['confirmed'])
        with self.store._connect() as db:
            db.execute("UPDATE episodes SET result_json=json_set(result_json, '$.save_unconfirmed.related_timeline_ids', ?) "
                       "WHERE job_id=?", ('confirmed', jid))
        with self.assertRaises(KitError) as caught:
            self.service.check_submission('p', ['confirmed'])
        self.assertEqual(caught.exception.code, 'SAVE_LOCKS_UNAVAILABLE')
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        self.service._worker.submit.assert_not_called()
        # A retained traceback must not pin the reader or the Windows file handle.
        with closing(sqlite3.connect(self.path, timeout=0)) as writer:
            writer.execute('UPDATE jobs SET updated_at=updated_at+1 WHERE job_id=?', (jid,))
            writer.commit()
            self.assertEqual(writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone(), (0, 0, 0))
        self.path.unlink()
        self.assertIsNotNone(caught.exception.__cause__.__traceback__)

    def test_writer_input_precedes_old_output_and_prewrite_rechecks_related_lock(self):
        jid = self.draft('original', kind='pipeline')
        plan = dict(endframe=dict(project_id='p', timeline_id='actual', final_name='输出', frame_probe=dict(checked=True)))
        self.store.upsert_episode(jid, '1', 'original', '片段', 'review', plan=plan,
                                  result=dict(subtitle=dict(timeline_id='previous', timeline_name='字幕')))
        with patch('_save_locks.service.execute_endframe', side_effect=SaveUnconfirmed('tail', '输出', '核对')) as writer:
            self.service._run(jid, {'1'}, 'commit', threading.Event(), None, True, None, True, 'endframe')
            self.assertEqual(writer.call_args.args[1]['timeline_id'], 'actual')
        service = self.open_service()
        pending = service.get_job(jid)['episodes'][0]['result']['save_unconfirmed']
        self.assertEqual(pending['related_timeline_ids'], ['actual'])
        self.assertFalse(service.check_submission('p', ['previous']))
        with self.assertRaises(KitError):
            service.check_submission('p', ['actual'])
        draft = self.draft('confirmed', kind='endframe')
        def add_racing_lock(*args):
            self.hold('different-source', 'other-tail', stage='endframe')
            return nullcontext()
        service.bridge.project_scope.side_effect = add_racing_lock
        with patch('_save_locks.service.execute_endframe') as writer:
            service._run(draft, {'1'}, 'commit', threading.Event(), None, True, None, True, 'endframe')
            writer.assert_not_called()
        self.assertEqual(service.get_job(draft)['status'], 'review')

    def test_history_second_and_beyond_page_block_automatic_and_draft_without_opening(self):
        draft = self.draft('source')
        for page in ('second', 'outside'):
            with self.subTest(page=page):
                if page == 'outside':
                    for _ in range(13):
                        self.draft('other')
                service = self.open_service()
                actions = self.workspace(service)
                with self.assertRaises(KitError):
                    service.submit('subtitles', dict(timelines=['source'], commit_mode='auto_clean'))
                with self.assertRaises(KitError):
                    actions.execute('commit', dict(job_id=draft, episodes=['1'], stage='subtitle'))
                service._worker.submit.assert_not_called()
                recent = actions.execute('recent', {})
                ids = [j['job_id'] for j in recent['jobs']]
                if page == 'second':
                    self.assertEqual(ids[1], self.lock['job_id'])
                else:
                    self.assertNotIn(self.lock['job_id'], ids)
                poll = actions.execute('poll', {'job_id': draft})
                self.assertEqual(poll['job']['project_id'], 'p')
                self.assertTrue(all(j['project_id'] == 'p' for j in recent['jobs']))
                self.assertFalse(poll['job']['episodes'][0]['can_commit_subtitle'])
                self.assertFalse(actions.execute('cues', dict(job_id=draft, episode='1'))['can_edit_subtitle'])
                for snapshot in (recent, poll, poll['job'], actions.execute('overview', {}), service.list_jobs(1)):
                    self.assertEqual(snapshot['save_unconfirmed_locks'], [self.lock])
                actions.execute('poll', {'job_id': self.lock['job_id']})
                with self.assertRaises(KitError):
                    service.commit_job(draft, {'episodes': ['1'], 'force': True, 'save_unconfirmed_locks': []})
                service._worker.submit.assert_not_called()

    def test_opening_the_pending_job_does_not_enable_a_separate_draft(self):
        draft = self.draft('source')
        actions = self.workspace(self.service)
        actions.execute('poll', {'job_id': self.lock['job_id']})
        with self.assertRaises(KitError):
            actions.execute('commit', dict(job_id=draft, episodes=['1'], stage='subtitle'))
        self.service._worker.submit.assert_not_called()

    def test_source_target_and_mixed_batch_checks_precede_tail_import_and_scheduling(self):
        actions = self.workspace(self.service)
        with patch.object(actions, '_tail_media') as media:
            for uid in ('source', 'target'):
                with self.assertRaises(KitError):
                    actions.execute('start', dict(kind='pipeline', project_id='p', timelines=[uid], auto_write=True))
                with self.assertRaises(KitError):
                    self.service.submit('endframe', dict(timelines=[uid], commit_mode='auto_all'))
                draft = self.draft(uid, kind='endframe')
                with self.assertRaises(KitError):
                    self.service.commit_job(draft, {'stage': 'endframe', 'force': True})
                with self.assertRaises(KitError):
                    self.service.retry_episode(draft, '1')
            media.assert_not_called()
        self.service._worker.submit.assert_not_called()
        mixed = self.draft('source', 'target', 'other')
        self.service.commit_job(mixed, {'episodes': ['1', '2', '3']})
        self.assertEqual(self.service._worker.submit.call_args.args[2], {'3'})
        job = self.service.submit('subtitles', dict(timelines=['source', 'other'], commit_mode='auto_clean'))
        self.assertEqual(self.service._worker.submit.call_args.args[2], {'2'})
        self.assertIn('核对', job['episodes'][0]['error'])
        self.assertNotEqual(job['episodes'][0]['status'], 'completed')
        self.service._submission_timelines.return_value = self.directory('other-project')
        self.service.submit('subtitles', dict(timelines=['source'], commit_mode='auto_all'))
        self.assertEqual(self.service._worker.submit.call_args.args[2], {'1'})
        other = self.draft('source', project='other-project')
        self.service.commit_job(other, {'episodes': ['1']})
        self.assertEqual(self.service._worker.submit.call_args.args[1], other)

    def test_protect_related_target_and_keep_unrelated_episode_of_same_job_writable(self):
        related = self.draft('other', kind='pipeline')
        ep, = self.store.get_episodes(related)
        self.store.upsert_episode(related, '1', 'other', '改名', 'review', plan=ep['plan'],
                                  result=dict(subtitle=dict(timeline_id='target', timeline_name='旧名')))
        with self.assertRaises(KitError):
            self.service.commit_job(related, {'stage': 'endframe', 'episodes': ['1']})
        job_id = self.lock['job_id']
        self.store.upsert_episode(job_id, '2', 'later', '正常集', 'review', plan=ep['plan'])
        state = self.service.acknowledge_save(self.request)
        self.assertEqual(state['status'], 'review')
        self.assertEqual(state['summary']['cancelled'], 1)
        self.assertEqual(state['summary']['review'], 1)
        self.assertEqual(state['episodes'][0]['status'], 'cancelled')
        self.assertTrue(state['episodes'][1]['can_commit_subtitle'])
        self.service._worker.submit.assert_not_called()
        self.service.subtitles.commit.assert_not_called()
        self.service.commit_job(job_id, {'episodes': ['1', '2']})
        self.assertEqual(self.service._worker.submit.call_args.args[2], {'2'})

    def test_successful_first_copy_does_not_allow_same_batch_duplicate(self):
        jid = self.draft('other', 'other', 'later')
        self.service.subtitles.commit.side_effect = [dict(timeline_id=uid, timeline_name='完成') for uid in ('t1', 't2')]
        self.service._run(jid, {'1', '2', '3'}, 'commit', threading.Event(), None, True, None, True, None)
        self.assertEqual(self.service.subtitles.commit.call_count, 2)
        rows = self.service.get_job(jid)['episodes']
        self.assertEqual([ep['status'] for ep in rows], ['completed', 'review', 'completed'])
        self.assertIn('重复', rows[1]['error'])

    def test_new_lock_after_scheduling_and_in_same_batch_blocks_only_related_writes(self):
        jid = self.draft('other', 'other', 'later')
        self.service.commit_job(jid, {})
        def write(*args, **kwargs):
            if self.service.subtitles.commit.call_count == 1:
                raise SaveUnconfirmed('new-output', '目标', '工程身份不可读')
            return dict(timeline_id='ok', timeline_name='完成')
        self.service.subtitles.commit.side_effect = write
        args = self.service._worker.submit.call_args.args
        args[0](*args[1:])
        self.assertEqual(self.service.subtitles.commit.call_count, 2)
        first, second, last = self.service.get_job(jid)['episodes']
        self.assertIn('save_unconfirmed', first['result'])
        self.assertNotIn('save_unconfirmed', second['result'])
        self.assertNotEqual(second['status'], 'completed')
        self.assertEqual(last['status'], 'completed')
        queued = self.draft('later', kind='endframe')
        self.service.commit_job(queued, {})
        self.hold('later', 'late')
        args = self.service._worker.submit.call_args.args
        with patch('_save_locks.service.execute_endframe') as tail:
            args[0](*args[1:])
            tail.assert_not_called()
        self.assertEqual(self.service.get_job(queued)['status'], 'review')

    def test_last_check_inside_project_scope_before_each_writer(self):
        for kind, source in (('subtitles', 'other'), ('endframe', 'later')):
            with self.subTest(kind=kind), patch('_save_locks.service.execute_endframe') as tail:
                jid = self.draft(source, kind=kind)
                def enter(*args):
                    self.hold(source, 'race-' + source)
                    return nullcontext()
                self.service.bridge.project_scope.side_effect = enter
                self.service.subtitles.commit.return_value = tail.return_value = dict(timeline_id='unsafe', timeline_name='误写')
                self.service._run(jid, {'1'}, 'commit', threading.Event(), None, True, None, True, None)
                self.service.subtitles.commit.assert_not_called()
                tail.assert_not_called()
                self.assertEqual(self.service.get_job(jid)['status'], 'review')

    def test_acknowledge_exactly_one_preserves_evidence_and_other_locks(self):
        second = self.hold(target='target2', stage='endframe')
        actions = self.workspace(self.service)
        first = actions.execute('acknowledge_save', self.request)
        self.assertEqual(first['save_unconfirmed_locks'], [dict(second, related_timeline_ids=['confirmed'])])
        self.assertEqual(first['status'], 'cancelled')
        self.assertEqual(first['summary']['completed'], 0)
        with self.assertRaises(KitError):
            actions.execute('acknowledge_save', self.request)
        with self.assertRaises(KitError):
            self.service.submit('subtitles', dict(timelines=['source']))
        request = dict(self.request, job_id=second['job_id'], timeline_id='target2', stage='endframe')
        actions.execute('acknowledge_save', request)
        reopened = self.open_service()
        state = reopened.get_job(second['job_id'])
        self.assertEqual(state['save_unconfirmed_locks'], [])
        episode, = state['episodes']
        self.assertEqual(episode['result']['subtitle']['restore_warning'], '原夹待核')
        self.assertNotIn('save_unconfirmed', episode['result'])
        ack = episode['result']['save_acknowledged']
        self.assertEqual(ack['evidence']['message'], second['message'])
        self.assertRegex(ack['acknowledged_at'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d.*\+00:00$')
        self.assertEqual({key: ack[key] for key in second if key != 'message'},
                         {key: value for key, value in second.items() if key != 'message'})
        self.assertFalse(episode['can_retry_endframe'] or episode['can_commit_subtitle'])
        with self.assertRaises(KitError):
            reopened.retry_episode(second['job_id'], '1')
        reopened._worker.submit.assert_not_called()
        reopened.submit('subtitles', dict(timelines=['source']))
        reopened._worker.submit.assert_called_once()

    def test_reject_malformed_stale_busy_wrong_project_or_ambiguous_acknowledgement(self):
        def rejected(payload):
            with self.assertRaises(KitError):
                self.service.acknowledge_save(payload)
            self.assertEqual(self.store.save_unconfirmed_locks(), [self.lock])
        for field in self.request:
            rejected({k: v for k, v in self.request.items() if k != field})
            rejected(dict(self.request, **{field: 'wrong'}))
        for bad in (False, 1, 'true', None):
            rejected(dict(self.request, confirmed=bad))
        self.service._active['other'] = threading.Event()
        rejected(self.request)
        self.service._active.clear()
        self.service.bridge.current_project_id.return_value = 'other'
        rejected(self.request)
        self.service.bridge.current_project_id.side_effect = ['p', 'other']
        rejected(self.request)
        self.service.bridge.current_project_id.side_effect = None
        self.service.bridge.current_project_id.return_value = 'p'
        result = self.store.get_episodes(self.lock['job_id'])[0]['result']
        self.store.upsert_episode(self.lock['job_id'], '2', 'source', '同源', 'review', result=result)
        with self.assertRaises(KitError):
            self.service.acknowledge_save(self.request)
        self.assertEqual(len(self.store.save_unconfirmed_locks()), 2)

    def test_transaction_rollback_and_concurrent_duplicate(self):
        with self.store._connect() as db:
            db.execute("CREATE TRIGGER abort_ack BEFORE UPDATE ON jobs BEGIN SELECT RAISE(ABORT,'abort ack'); END")
        with self.assertRaises((sqlite3.Error, KitError)):
            self.service.acknowledge_save(self.request)
        self.assertEqual(self.store.save_unconfirmed_locks(), [self.lock])
        with self.store._connect() as db:
            db.execute('DROP TRIGGER abort_ack')
        workers = [self.open_service(), self.open_service()]
        barrier = threading.Barrier(2)
        def ack(service):
            barrier.wait(timeout=5)
            try:
                service.acknowledge_save(self.request)
                return True
            except KitError:
                return False
        with ThreadPoolExecutor(max_workers=2) as executor:
            self.assertCountEqual(executor.map(ack, workers), [True, False])
        self.assertEqual(self.store.save_unconfirmed_locks(), [])

    def test_ordinary_deletion_and_stale_upserts_cannot_discard_evidence(self):
        job = self.lock['job_id']
        other = self.draft('other')
        with self.assertRaises(KitError):
            self.service.delete_jobs([job, other])
        self.assertEqual(self.store.save_unconfirmed_locks(), [self.lock])
        self.assertEqual(self.service.delete_jobs([other])['deleted_job_ids'], [other])
        with self.assertRaises((ValueError, RuntimeError)):
            self.store.upsert_episode(job, '1', 'source', '旧名称', 'completed', result={})
        self.service.acknowledge_save(self.request)
        with self.assertRaises(KitError):
            self.service.delete_jobs([job])
        self.assertIn('save_acknowledged', self.store.get_episodes(job)[0]['result'])

    def test_invalid_durable_identity_is_not_an_empty_snapshot(self):
        with self.store._connect() as db:
            db.execute("UPDATE episodes SET result_json=json_remove(result_json,'$.save_unconfirmed.timeline_id')")
        for operation in (lambda: self.service.list_jobs(1), lambda: self.service.submit('subtitles', dict(timelines=['source']))):
            with self.assertRaises((ValueError, RuntimeError)):
                operation()
        self.service._worker.submit.assert_not_called()
