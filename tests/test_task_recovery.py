"""Local integration tests for the two entrypoints and interrupted batches."""
from contextlib import nullcontext
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'engine')]
import edit_job
import planner
import run_job
import 界面 as ui
from local_evidence import file_state
from music_history import MusicChoices
from native.state import write
from plan_receipt import save_accepted


def plan(media, music=None):
    v = dict(path=str(media), source_in_s=0, source_out_s=1, source_fps=25,
             record_start_s=0, record_length_frames=25)
    audio = [dict(v, path=music, library_source=music, role='music')] if music else []
    cues = [dict(library_source=music)] if music else []
    return dict(fps=25, timeline_frames=25, segments=[v], audio=audio,
                subtitles=[], music_plan=dict(cues=cues))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / 'task'
        self.work = self.home / '工作记录'
        self.media = self.root / '素材'
        self.output = self.home / '成品'
        for folder in (self.work, self.media, self.output):
            folder.mkdir(parents=True)
        self.status = self.home / 'status.json'
        self.saved = self.work / 'job.json'
        self.script = self.root / '剧本.txt'
        self.script.write_text('第一集\n甲：出发\n第2集\n乙：等等', 'utf-8')
        self.ep1 = self.media / '1-1-1.mp4'
        self.ep1.touch()
        self.ep2 = self.media / '2-1-1.mp4'
        self.settings = dict(job_dir=str(self.home), output_root=str(self.root),
                             installation=str(self.root), resolve_home=str(self.root))
        self.job = dict(id='own', episode='1', title='离线核验', script=str(self.script),
                        media=str(self.media), status_file=str(self.status),
                        model_root=str(self.root), output_dir=str(self.output),
                        plan_only=True, episodes=edit_job.collect_media(self.media, [1, 2]),
                        sfx_candidates=[], music_candidates=[], evidence_cache=str(self.root/'cache'),
                        ffmpeg=str(self.script), ffprobe=str(self.script), plugin_scripts=str(self.root))
        write(self.home / ui.SNAPSHOT_PATH, self.settings)
        write(self.saved, self.job)
        write(self.status, dict(id='own', state='running', progress=81))
        self.locker = self.work/'.运行锁'
        self.locker.touch()

    def test_live_lock_blocks_both_ui_and_direct_worker_without_overwriting_progress(self):
        old = self.status.read_bytes()
        with edit_job.own_worker(self.work):
            self.assertIsNone(ui.recovery_options(self.home))
            with self.assertRaisesRegex(ValueError, '已有进程'):
                run_job.main(self.work)
        self.assertEqual(ui.recovery_options(self.home)[0], '--resume')
        self.assertEqual(ui._load_task_status(self.home)['state'], 'failed')
        self.assertEqual(old, self.status.read_bytes())
        self.locker.unlink()
        self.assertIsNone(ui.recovery_options(self.home))
        self.assertFalse(self.locker.exists())

    def test_startup_reopens_only_a_matching_interrupted_task_and_caches_idle_status(self):
        prefs = self.root / 'settings.json'
        write(prefs, dict(last_job=str(self.home)))
        with patch.object(ui, 'SETTINGS_PATH', prefs), patch.object(ui, 'default_installation', return_value=''):
            api = ui.DesktopApi()
            self.assertEqual(api.job_dir, self.home)
            with patch.object(ui, 'recovery_options', wraps=ui.recovery_options) as recover:
                for _ in range(5):
                    self.assertEqual(api._build_snapshot()['recoveryAction']['flag'], '--resume')
                self.assertEqual(recover.call_count, 1)
                write(self.saved, dict(self.job, id='other'))
                self.assertIsNone(api._build_snapshot()['recoveryAction'])
                self.assertIsNone(ui.DesktopApi().job_dir)

    def test_native_handoff_power_loss_on_either_side_of_config_publication(self):
        self.job['episodes'] = self.job['episodes'][:1]
        folder = self.work / '分集/1'
        folder.mkdir(parents=True)
        write(folder / '剪辑决定.json', plan(self.ep1))
        for checkpoint, expected in ((self.status, '--resume-native'), (self.saved, '--resume')):
            write(self.saved, self.job)
            write(self.status, dict(id='own', state='completed', progress=100))
            def interrupted(path, obj):
                write(path, obj)
                if path == checkpoint:
                    raise SystemExit('simulated power loss')
            with self.subTest(checkpoint=checkpoint), self.assertRaises(SystemExit):
                edit_job.run_locked(self.settings, self.home, self.work, True, False, interrupted, Mock())
            self.assertEqual(ui.recovery_options(self.home)[0], expected)

    def test_recheck_only_missing_episodes_and_keep_unnumbered_files_out(self):
        (self.media / '1-2-3.mp4').touch()
        (self.media / 'other.mp4').touch()
        edit_job.refresh_missing_media(self.job, self.work)
        self.assertIn('media_error', self.job['episodes'][1])
        self.ep2.touch()
        edit_job.refresh_missing_media(self.job, self.work)
        one, two = self.job['episodes']
        self.assertEqual(one['media_files'], [str(self.ep1)])
        self.assertEqual(two['media_files'], [str(self.ep2)])
        self.assertNotIn('media_error', two)

    def test_preload_later_music_only_plan_missing_episode_do_not_scan_on_next_run(self):
        self.ep2.touch()
        edit_job.refresh_missing_media(self.job, self.work)
        folder = self.work / '分集/2'
        folder.mkdir(parents=True)
        song = str(self.root/'chosen.mp3')
        save_accepted(run_job._episode_job(self.job, self.job['episodes'][1]), folder, plan(self.ep2, song))
        with patch('run_job.preload_speech', return_value={}) as gather, \
             patch('planner.plan', return_value=plan(self.ep1)) as decide, \
             patch('audio_track_contract.new_plan', side_effect=lambda edit,tail:edit):
            self.job['_selected_templates'] = {'tail_has_audio':False}
            self.assertEqual(run_job.batch(self.job, self.work, Mock()), 0)
            self.assertEqual(set(gather.call_args.args[2]), {'1'})
            self.assertEqual(decide.call_args.args[0]['adjacent_music'][0]['library_source'], song)
            self.assertFalse(run_job._needs_planning(self.job,self.work))
            self.assertEqual(run_job.batch(self.job, self.work, Mock()), 0)
            self.assertEqual(gather.call_count, 1)
            self.assertEqual(decide.call_count, 1)

    def test_malformed_or_swapped_plan_never_reaches_export(self):
        self.ep2.touch()
        edit_job.refresh_missing_media(self.job, self.work)
        self.job['plan_only'] = False
        for ep in (1, 2):
            sub = self.work / '分集' / str(ep)
            sub.mkdir(parents=True)
            edit = plan(self.ep2)
            if ep == 2:
                del edit['audio']
            write(sub / '剪辑决定.json', edit)
        state = Mock()
        with patch('run_job.export_prepared') as export, patch('planner.plan') as decide:
            self.assertEqual(run_job.batch(self.job, self.work, state), 1)
            export.assert_not_called()
            decide.assert_not_called()
        rows = state.call_args.kwargs['episodes']
        self.assertTrue(all(row['state']=='failed' and '已保留' in row['message'] for row in rows))

    def test_resume_with_bad_official_id_stops_before_scanning_or_calling_any_episode(self):
        self.job["model_profile"] = dict(provider="model_api", protocol="responses",
            endpoint="https://api.deepseek.com/v1/responses", model="deepseek-v4.1-flash", reasoningEffort="max")
        write(self.saved, self.job)
        before = self.saved.read_bytes()
        with patch("native.scaling.new_report"), patch("native.templates.prepare", return_value={}), \
             patch("run_job.configure_libraries") as scan, patch("run_job.batch") as batch, \
             patch("urllib.request.build_opener") as opener:
            self.assertEqual(run_job.main(self.work), 1)
            scan.assert_not_called()
            batch.assert_not_called()
            opener.assert_not_called()
        self.assertEqual(before, self.saved.read_bytes())
        self.assertIn("deepseek-flash", json.loads(self.status.read_bytes())["message"])

    def test_single_plan_only_never_exports_and_avoids_reopening_catalog(self):
        self.job.pop('episodes')
        self.job["model_profile"] = dict(provider="model_api", protocol="responses",
            endpoint="https://api.deepseek.com/v1/responses", model="deepseek-v4.1-flash", reasoningEffort="max")
        write(self.saved, self.job)
        write(self.work / '剪辑决定.json', plan(self.ep1))
        with patch('run_job.for_job',return_value=nullcontext(MusicChoices())), \
             patch('native.scaling.new_report'), patch('native.templates.prepare', return_value={}), \
             patch('run_job.configure_libraries') as scan, patch('native_export.export') as export:
            self.assertEqual(run_job.main(self.work), 0)
            scan.assert_not_called()
            export.assert_not_called()
        self.assertEqual(json.loads(self.status.read_bytes())['state'], 'completed')

    def test_script_snapshot_and_episode_digits(self):
        self.assertEqual([planner.number(n) for n in ('〇七','一二','十二','两百零三','2十')], [7,12,12,203,20])
        with patch('planner.script_lines', wraps=planner.script_lines) as parse:
            _, first = planner.get_dialogue(self.script, '1')
            first[0]['text'] = '修改'
            self.assertEqual(planner.get_dialogue(self.script, '1')[1][0]['text'], '出发')
            self.assertEqual(planner.get_dialogue(self.script, '2')[1][0]['text'], '等等')
            self.assertEqual(parse.call_count, 1)
            self.script.write_text('第1集\n甲：重新出发','utf-8')
            self.assertEqual(planner.get_dialogue(self.script,'1')[1][0]['text'], '重新出发')
            self.assertEqual(parse.call_count, 2)

    def test_changed_file_rejected_after_assembly(self):
        def mutate(*args, **kwargs):
            self.ep1.write_bytes(b'new footage')
            return plan(self.ep1)
        rows=[dict(path=str(self.ep1),source_state=file_state(self.ep1),units=[])]
        with patch('cut_decisions.decisions',return_value=[]), patch('picture_join.observe_sources'), \
             patch('planner.visual',return_value={}), patch('cut_decisions.assemble',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'发生更改'):
                planner.plan(self.job,self.work,source_rows=rows)
        self.assertEqual(json.loads((self.work/'planner_report.json').read_bytes())['status'], 'failed')
