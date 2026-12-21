"""Offline music discovery and saved-job notices. All media and indexes are temporary."""
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
import run_job
from music_score import candidate_paths
from native.state import write


class DefaultMusicLibraryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.sounds = self.root/'sounds'
        self.database = self.root/'总库/data/audio_index.sqlite'
        self.enterContext(patch('sound_library.DEFAULT_SFX_CATALOG', self.database))
        self.log = self.enterContext(redirect_stdout(StringIO()))

    def file(self, name, data=''):
        path = self.root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding='utf-8')
        return path

    def catalog(self):
        self.database.parent.mkdir(parents=True)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('CREATE TABLE assets (rel_path TEXT, kind TEXT, playable INT, available INT, '
                       'category TEXT, subcategory TEXT, moods TEXT, styles TEXT, sfx_types TEXT)')
            db.executemany("INSERT INTO assets VALUES (?, ?, ?, ?, '悬疑', '', '对抗', '管弦', '')", [
                ('音乐/可用.mp4', 'bgm', 1, 1), ('音效.wav', 'sfx', 1, 1), ('下架.mp3', 'bgm', 1, 0),
                ('损坏.wav', 'bgm', 0, 1), ('../库外.mp3', 'bgm', 1, 1), ('丢失.mp3', 'bgm', 1, 1)])
        for path in ('总库/音效.wav', '总库/下架.mp3', '总库/损坏.wav', '库外.mp3'):
            self.file(path)

    def configure(self, **values):
        job = dict(sound_root=str(self.sounds), **values)
        run_job.configure_libraries(job, include_sfx=False)
        return job

    def test_both_entry_points_use_only_available_music_without_bundled_directory(self):
        from score_workspace_worker import build_job

        self.catalog()
        song = self.file('总库/音乐/可用.mp4')
        original = self.database.read_bytes()
        self.file('runtime/ffmpeg.exe')
        self.file('runtime/ffprobe.exe')
        request = dict(job_id='offline', installation=str(self.root), resolve_home=str(self.root),
                       cache_root=str(self.root/'cache'), include_sfx=False)
        with patch.dict('os.environ'), patch('edit_job.bundled_model_profile', return_value={'model':'Qwen4.gguf'}):
            workspace = build_job(request)
        expected = [dict(path=str(song), category='悬疑 对抗 管弦')]
        self.assertEqual(workspace['music_candidates'], expected)
        self.file('sounds/音乐/随包.mp3')
        self.assertEqual(self.configure()['music_candidates'], expected)
        self.assertEqual(self.database.read_bytes(), original)

    def test_catalog_can_lack_optional_tags(self):
        song = self.file('总库/音乐.wav')
        self.database.parent.mkdir(parents=True)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('CREATE TABLE assets (rel_path TEXT, kind TEXT, playable INT, available INT)')
            db.execute("INSERT INTO assets VALUES ('音乐.wav', 'bgm', 1, 1)")
        self.assertEqual(self.configure()['music_candidates'], [dict(path=str(song), category='')])

    def test_fallback_for_missing_invalid_and_empty_catalog(self):
        song = self.file('sounds/音乐/剧情/片尾.mp3')
        for state in ('missing', 'empty', 'invalid'):
            with self.subTest(state=state):
                if state == 'empty':
                    self.catalog()
                elif state == 'invalid':
                    self.database.write_bytes(b'not sqlite')
                self.assertEqual([row['path'] for row in candidate_paths(self.configure())], [song])

    def test_user_choice_never_mixes_in_defaults(self):
        self.file('sounds/音乐/随包.mp3')
        song = self.file('自选/原曲.wav')
        index = self.file('自选.md', '[主题](自选/原曲.wav)')
        self.catalog()
        indexed = self.file('总库/音乐/可用.mp4')
        with patch('sound_library.default_music_candidates', side_effect=AssertionError('查找了默认音乐')):
            for selection in (song, song.parent, index, self.database):
                with self.subTest(selection=selection):
                    pool = candidate_paths(self.configure(music_file=str(selection)))
                    if selection == self.database:
                        # A selected catalog containing only a video has no
                        # writable music. Never substitute the bundled song.
                        self.assertTrue(indexed.is_file())
                        self.assertEqual(pool, [])
                        continue
                    self.assertEqual([row['path'] for row in pool], [song])
                    self.assertEqual(pool[0]['explicit'], selection == song)
            empty = self.root/'空目录'
            empty.mkdir()
            self.assertEqual(candidate_paths(self.configure(music_file=str(empty))), [])
            with self.assertRaises(ValueError):
                self.configure(music_file=str(self.root/'不存在.md'))

    def test_effects_only_does_not_read_music(self):
        effect = self.file('自选/出场.wav')
        job = dict(sound_root=str(self.sounds), music_file='不可读.md', sfx_file=str(effect))
        with patch('sound_library.default_music_candidates') as music:
            run_job.configure_libraries(job, include_music=False)
            music.assert_not_called()
        self.assertEqual(job['music_candidates'], [])
        self.assertEqual(job['sfx_file'], str(effect))
        self.assertNotIn('音乐', self.log.getvalue())

    def test_empty_library_preserves_results_and_flags_only_uncovered_episodes(self):
        job = self.configure()
        self.assertIn('素材与模板', self.log.getvalue())
        self.assertIn('音乐', self.log.getvalue())
        job.update(id='test', title='离线', output_dir=str(self.root), plan_only=True,
                   episodes=[dict(episode=ep, media=str(self.root)) for ep in ('1', '2')],
                   _selected_templates={'tail_has_audio':False})

        def plan(subjob, work, **kwargs):
            missing = subjob['episode'] == '1'
            clip = dict(path=str(self.root/'源.mp4'), source_in_s=0, source_out_s=1,
                        record_start_s=0, record_length_frames=25, source_fps=25)
            music = dict(version=3, cues=[], status='unavailable' if missing else 'complete',
                         coverage=dict(uncovered_frames=25 if missing else 0, retained_music_frames=0 if missing else 25))
            write(work/'planner_report.json', dict(script_characters=0, music_plan=music))
            return dict(segments=[clip], audio=[], subtitles=[], fps=25, timeline_frames=25, music_plan=music)

        state = Mock()
        with patch('run_job.preload_speech', return_value={}), patch('planner.plan', side_effect=plan), \
                patch('audio_track_contract.new_plan', side_effect=lambda edit, tail: edit):
            self.assertEqual(run_job.batch(job, self.root, state), 0)
        self.assertTrue((self.root/'分集/1/剪辑决定.json').is_file())
        self.assertIn('1 集需补配乐', state.call_args.args[2])
        job['plan_only'] = False
        for ep in ('1', '2'):
            receipts = self.root/'分集'/ep/'resolve'
            receipts.mkdir()
            write(receipts/'复核标记.json', dict(reimported=True, issue_count=0, marker_count=0))
            write(receipts/'配乐分段核对.json', dict(fps=25, segments=[]))
        result = dict(drp=str(self.file('offline.drp', 'offline')),
                      episodes=[dict(episode=ep, binding={'timeline':ep}) for ep in ('1','2')])
        with patch('run_job.export_prepared', return_value=result), patch('run_job.prepare', side_effect=AssertionError):
            self.assertEqual(run_job.batch(job, self.root, state), 0)
        self.assertEqual(state.call_args.args[0], 'completed')
        self.assertIn('1 集需补配乐', state.call_args.args[2])
        self.assertIn('素材与模板', state.call_args.args[2])
        first, second = state.call_args.kwargs['episodes']
        self.assertIn('需补配乐', first['message'])
        self.assertNotIn('需补配乐', second['message'])
        self.assertIn('1 集需补配乐', (self.root/'分集剪辑核对.txt').read_text('utf-8-sig'))
