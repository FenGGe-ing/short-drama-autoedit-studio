"""Offline checks for audio batch isolation, interrupted workers and timeline identity."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
sys.path[:0] = [str(ROOT), str(ENGINE), str(ENGINE / 'resolve_components' / 'scripts')]

import music_score
from native.state import CancelledError, read, write
import score_evidence
import score_timeline
import score_workspace
import score_workspace_worker as worker
import timeline_action


class BatchMaintenance(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job_id = '8' * 32
        self.request = dict(job_id=self.job_id, project_id='p', timeline_ids=['a', 'b', 'c'],
                            include_music=True, include_sfx=False)

    def test_music_catalog_prepared_once_per_worker_without_leaking_between_batches(self):
        visits = []

        def simulate(editor, library):
            visits.append(([row['path'] for row in music_score.candidate_paths(editor.job)], editor.include_sfx))
            picture = dict(uid='v', path='v.mp4', enabled=True, start=0, end=25)
            effect = dict(uid='s', path='manual.wav', enabled=True, start=0, end=20, text='手工音效',
                          links=[], source=dict(media_kind='audio'))
            state = dict(fps='25', tracks=[
                dict(kind='video', index=1, enabled=True, items=[picture]),
                dict(kind='audio', index=5, name='音效', enabled=True, locked=False, items=[effect])])
            for _ in range(2):
                selection = score_timeline.classify(state, *library, include_sfx=False,
                                                    library_index=editor.library_index)
                self.assertEqual(selection['remove'], [])
                self.assertEqual(selection['retained_effects'], [effect])
            return dict(timeline_id=editor.source_id + '-copy'), []

        with patch.object(music_score, '_prepare_candidates', wraps=music_score._prepare_candidates) as prepare, \
                patch.object(score_timeline.clips, 'file_key', wraps=score_timeline.clips.file_key) as resolve, \
                patch.object(worker, 'run_item', side_effect=simulate), redirect_stdout(io.StringIO()):
            for name in ('one.wav', 'two.wav'):
                work = self.root / name
                work.mkdir()
                write(work / 'request.json', self.request)
                with patch.object(worker, 'build_job', return_value=dict(music_file=name)):
                    self.assertEqual(worker.run_task(work), 0)
        self.assertEqual(visits, [([Path('one.wav')], False)] * 3 + [([Path('two.wav')], False)] * 3)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual([call.args[0] for call in resolve.call_args_list if isinstance(call.args[0], Path)],
                         [Path('one.wav'), Path('two.wav')])

    def test_an_occupied_item_folder_does_not_overwrite_it_or_cancel_later_items(self):
        write(self.root / 'request.json', self.request)
        occupied = self.root / '时间线_002'
        occupied.mkdir()
        marker = occupied / 'keep.txt'
        marker.write_bytes(b'keep')
        with patch.object(worker, 'build_job', return_value=dict(music_file='music.wav')), \
                patch.object(worker, 'run_item', return_value=(dict(timeline_id='copy'), [])) as run, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(worker.run_task(self.root), 1)
        self.assertEqual([call.args[0].source_id for call in run.call_args_list], ['a', 'c'])
        self.assertEqual(marker.read_bytes(), b'keep')
        self.assertEqual([r['state'] for r in read(self.root / 'status.json')['items']],
                         ['completed', 'failed', 'completed'])

    def register_worker(self):
        work = self.root / self.job_id
        work.mkdir()
        write(work / 'request.json', self.request)
        write(self.root / 'active.json', dict(job_id=self.job_id, pid=1, process_token='live'))
        return work, score_workspace.ScoreWorkspace(self.root, work_root=self.root)

    def test_corrupt_status_only_repaired_after_exit_and_only_verified_items_restored(self):
        work, workspace = self.register_worker()
        status = work / 'status.json'
        status.write_bytes(b'{')
        for index, source in enumerate(self.request['timeline_ids'], 1):
            folder = work / f'时间线_{index:03d}'
            folder.mkdir()
            result = dict(project_id='p', source_timeline_id=source, timeline_id=source + '-copy',
                          timeline_name=source + ' 配乐', music_clips=2, sound_effects=0)
            write(folder / '副本记录.json', dict(state='saving' if source == 'b' else 'completed',
                  job_id='foreign' if source == 'c' else self.job_id, result=result, **result))
        with patch.object(score_workspace, '_live_process_token', return_value='live'):
            self.assertTrue(workspace.request('status', {}, None, None)['busy'])
            self.assertEqual(status.read_bytes(), b'{')
        with patch.object(score_workspace, '_live_process_token', return_value=None):
            response = workspace.request('status', {'job_id': self.job_id}, None, None)
        self.assertTrue(response['ok'], response)
        self.assertFalse(response['busy'])
        self.assertFalse((self.root / 'active.json').exists())
        items = response['data']['items']
        self.assertEqual([row['state'] for row in items], ['completed', 'failed', 'failed'])
        self.assertEqual(items[0]['result']['timeline_id'], 'a-copy')
        self.assertEqual(read(status)['items'], items)

    def test_exit_between_copy_readback_and_status_update_keeps_the_verified_result(self):
        work, workspace = self.register_worker()
        request = dict(self.request, timeline_ids=['a'], timeline_id='a')
        write(work / 'request.json', request)
        progress = worker.Progress(work, request)
        progress.items[0]['state'] = 'running'
        write(work / 'status.json', progress.data)
        folder = work / '时间线_001'
        folder.mkdir()
        result = dict(project_id='p', source_timeline_id='a', timeline_id='copy',
                      timeline_name='已核对', music_clips=2, sound_effects=0, audio_review_required=True)
        editor = worker.EditCopy(request, progress, {}, work=folder)
        editor.draft_id, editor.final_name = 'copy', '已核对'
        editor.register('completed', result=result)
        with patch.object(score_workspace, '_live_process_token', return_value=None):
            response = workspace.request('status', {'job_id': self.job_id}, None, None)
        self.assertTrue(response['ok'], response)
        self.assertEqual(response['data']['items'][0]['state'], 'completed')
        self.assertEqual(response['data']['result'], result)
        self.assertIn('音频需复核', response['data']['message'])

    def test_sfx_only_uses_the_reference_and_falls_back_if_unreadable(self):
        original = str(self.root / 'camera.mp4')
        reference = str(self.root / 'voice.wav')
        item = dict(uid='v', track=1, text='camera', path=original, start=0, end=25, gain=0,
                    source=dict(media_kind='video'))
        state = dict(fps='25', tracks=[])
        selection = dict(first=0, end=25, picture=[], source=[item], tail=[])
        job = dict(model_root=str(self.root))
        for broken in (False, True):
            seen = []

            def source_row(job, cache, path, kind):
                seen.append(path)
                if broken and path == reference:
                    raise ValueError('不可读的参考')
                return dict(path=path, wav=path, units=[['好', 0.1, 0.5]])

            with self.subTest(broken=broken), patch.object(score_evidence, '_direct', return_value=(0, 1, 25)), \
                    patch.object(score_evidence, '_audio_row', side_effect=source_row), \
                    patch.object(score_evidence, 'speech'):
                result = score_evidence.prepare(job, self.root, state, selection, {'audio': reference}, {},
                                                allow_new_isolation=False)
                self.assertEqual(seen, [reference, original] if broken else [reference])
                self.assertEqual(result['cues'][0]['source'], original if broken else reference)
                self.assertEqual(result['isolation'], {})

    def test_cancel_during_extraction_prevents_recognition(self):
        cancel = self.root / 'cancel.requested'

        def extract(*args):
            cancel.touch()
            return dict(path='a', wav='evidence.wav')

        with patch.object(score_evidence, '_audio_row', side_effect=extract), \
                patch.object(score_evidence, 'speech') as recognize:
            with self.assertRaises(CancelledError):
                score_evidence._load_audio(dict(model_root=str(self.root), _cancel_file=str(cancel)), self.root,
                                           [('a', 'video')], {'a'}, dict(missing=[]))
            recognize.assert_not_called()

    def test_speech_cancellation_is_not_treated_as_missing_evidence(self):
        receipt = dict(missing=[])
        with patch.object(score_evidence, '_audio_row', return_value=dict(path='a', wav='x')), \
                patch.object(score_evidence, 'speech', side_effect=CancelledError('结束')):
            with self.assertRaises(CancelledError):
                score_evidence._load_audio(dict(model_root=str(self.root)), self.root,
                                           [('a', 'video')], {'a'}, receipt)
        self.assertEqual(receipt['missing'], [])

    def test_unexpected_track_mute_or_clock_change_blocks_save(self):
        baseline = dict(start_frame=0, start_timecode='00:00:00:00', fps='25', tracks=[], markers={}, settings={})
        new = dict(kind='audio', index=3, name=score_timeline.FIXED_NAMES['3'], locked=False, enabled=True, items=[])
        for change in (dict(tracks=[dict(new, enabled=False)]), dict(start_timecode='01:00:00:00'), dict(fps='24')):
            current = dict(baseline, tracks=[new])
            current.update(change)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                score_timeline.verify_preserved(baseline, current, set(), set(), {}, {('audio', 3)}, {('audio', 3)})

    def test_two_episode_bindings_cannot_mutate_the_same_timeline(self):
        project = Mock()
        project.GetUniqueId.return_value = 'p'
        project.GetTimelineCount.return_value = 1
        project.GetTimelineByIndex.return_value.GetUniqueId.return_value = 'a'
        binding = dict(project_uid='p', timeline_uid='a')
        with self.assertRaisesRegex(RuntimeError, '重复'):
            timeline_action.resolve_targets(project, [('1', binding), ('2', binding)])


if __name__ == '__main__':
    unittest.main()
