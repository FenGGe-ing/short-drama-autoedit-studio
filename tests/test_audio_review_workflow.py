"""Offline exercise of the automatic edit's save and review result paths."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

APP = Path(__file__).resolve().parents[1]
ENGINE = APP/'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE/'resolve_components/scripts')]

from native import timeline as native_timeline
from native.markers import AUDIO_REVIEW_MESSAGE
from native.state import write
import run_job


class AutomaticAudioReviewTests(unittest.TestCase):
    def test_portable_cold_import_and_saved_status_do_not_require_resolve_scripts(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            (work/'resolve').mkdir()
            write(work/'planner_report.json', dict(script_characters=0))
            write(work/'resolve/复核标记.json', dict(reimported=True,issue_count=0,marker_count=0,
                audio_review=dict(reasons=['全混峰值待复核'],marker_tokens=[],warnings=[])))
            command = '''
import sys
from pathlib import Path
app, work = map(Path, sys.argv[1:])
engine = app/'engine'
scripts = engine/'resolve_components/scripts'
sys.path[:0] = [str(app), str(engine)]
assert scripts not in [Path(path) for path in sys.path]
import run_job
result = {}
note = run_job.review_note(work, {'title':'离线', 'episode':'16', 'output_dir':str(work)},
    {'subtitles':[]}, audio_fields=result)
assert result['audio_review_required'] and '已保存，音频需复核' in note
assert scripts not in [Path(path) for path in sys.path]
assert 'resolve_edit' not in sys.modules and 'sfx_native_meter' not in sys.modules
import score_workspace_worker
assert 'resolve_edit' not in sys.modules and 'sfx_native_meter' not in sys.modules
'''
            result = subprocess.run([sys.executable,'-I','-B','-X','utf8','-c',command,str(APP),str(work)],
                                    capture_output=True,encoding='utf-8',timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_save_failure_does_not_close_or_render_the_timeline(self):
        manager,project=Mock(),Mock()
        manager.SaveProject.return_value=False
        with self.assertRaisesRegex(RuntimeError,'保存新工程失败'):
            native_timeline.reopen_new_project(manager,project,lambda:None)
        manager.CloseProject.assert_not_called()
        project.AddRenderJob.assert_not_called()
        project.StartRendering.assert_not_called()

    def test_pending_sound_uses_source_clip_and_preserves_the_saved_plan(self):
        import numpy as np
        import soundfile as sf
        from native.state import read
        from copy import deepcopy
        with TemporaryDirectory() as folder:
            work=Path(folder)
            path=work/'hit.wav'
            data=np.random.default_rng(7).normal(0,.045,(48000,2)).astype('float32')
            sf.write(path,data,48000,subtype='PCM_24')
            spec=dict(role='sfx',path=str(path),source_in_s=0.,source_out_s=1.,record_start_s=.4,
                      gain_db=-4.,record_length_frames=25,attack_frame=10,requires_isolated_a1_check=True)
            source=dict(record_start_s=0.,record_length_frames=50,source_in_s=0.,path='dialogue',
                        voice_isolation=dict(enabled=True,amount=100),gain_db=0.)
            plan=dict(audio=[spec],timeline_frames=50,dialogue_segments=[source])
            rows=[source,dict(isolated_sfx_index=0,track=5,gain_db=-4.,native_fades=dict(fade_in=0,fade_out=3))]
            before=deepcopy(plan)
            for existing in (False,True):
                samples=np.zeros((96000,2),dtype='float32')
                if existing:
                    samples[19200:67200]=data
                with patch('audio_mix_preview.source_pcm',return_value=samples), \
                        patch('native.isolated_audio.render_isolated_a1',side_effect=AssertionError('render')):
                    kept=native_timeline._timeline_rows({},work,plan,rows)
                self.assertEqual(kept,rows[:1] if existing else rows)
                self.assertEqual(before,plan)
                receipt=read(work/'原声落点核对.json')
                self.assertEqual(receipt['added'],int(not existing))
                self.assertFalse(receipt['post_isolation_measured'])
                self.assertFalse((work/'隔离后音效核对.json').exists())

    def test_timeline_only_build_and_resume_do_not_schedule_renders(self):
        import ast
        import inspect
        import native_export
        from score_workspace_worker import EditCopy
        from textwrap import dedent
        forbidden={'AddRenderJob','StartRendering','render_isolated_a1','retry_a1_readback',
                   'isolated_voice_evidence','calibrate','_calibrate_sfx','isolated_audio','render_clean'}
        for func in [native_timeline.build,native_export._export,EditCopy.apply]:
            tree=ast.parse(dedent(inspect.getsource(func)))
            calls={getattr(n.func,'attr',getattr(n.func,'id',None))
                   for n in ast.walk(tree) if isinstance(n,ast.Call)}
            self.assertFalse(forbidden & calls,func.__qualname__)
            self.assertNotIn("'deliver'",inspect.getsource(func))


    def test_saved_review_episode_and_remaining_episodes_are_completed(self):
        for marker_written in (True, False):
            with self.subTest(marker_written=marker_written), TemporaryDirectory() as folder:
                work = Path(folder)
                output = work/'成品'
                output.mkdir()
                drp = output/'batch.drp'
                drp.write_bytes(b'offline fake DRP')
                episodes = [str(n) for n in range(12,18)]
                for episode in episodes:
                    plan = work/'分集'/episode
                    (plan/'resolve').mkdir(parents=True)
                    clip = dict(path=str(work/f'{episode}.mp4'),source_in_s=0,source_out_s=1,
                                record_start_s=0,record_length_frames=25,source_fps=25)
                    write(plan/'剪辑决定.json', dict(segments=[clip], subtitles=[], audio=[],
                                                   fps=25, timeline_frames=25))
                    write(plan/'planner_report.json', dict(script_characters=0))
                    receipt = dict(reimported=True, issue_count=0, marker_count=0)
                    if episode == '16':
                        receipt.update(audio_review=dict(reasons=['全混真峰 0.0 dBTP，仍有 3 个满刻度采样。'],
                            marker_tokens=['audio'] if marker_written else [],
                            warnings=[] if marker_written else ['未能写入音频复核标记']))
                        if marker_written:
                            receipt.update(issue_count=1,marker_count=1)
                    write(plan/'resolve/复核标记.json', receipt)
                job = dict(id='job', title='音频复核模拟', output_dir=str(output),
                           music_candidates=[],sfx_candidates=[],
                           episodes=[dict(episode=ep,media=str(work)) for ep in episodes])
                result = dict(drp=str(drp), episodes=[dict(episode=ep,binding={'timeline':ep}) for ep in episodes])
                state = Mock()
                with patch.object(run_job,'preload_speech',return_value={}), \
                        patch.object(run_job,'export_prepared',return_value=result) as export, redirect_stdout(StringIO()) as log:
                    self.assertEqual(run_job.batch(job,work,state),0)
                self.assertEqual([item['job']['episode'] for item in export.call_args.args[2]], episodes)
                complete = state.call_args
                self.assertEqual(complete.args[0],'completed')
                self.assertIn('已保存 6/6',complete.args[2])
                self.assertIn(AUDIO_REVIEW_MESSAGE,complete.args[2])
                rows = complete.kwargs['episodes']
                self.assertTrue(all(row['state']=='completed' for row in rows))
                flagged = rows[4]
                self.assertTrue(flagged['audio_review_required'])
                self.assertEqual(flagged['audio_review_marker_count'], int(marker_written))
                self.assertEqual(bool(flagged['audio_review_marker_warnings']), not marker_written)
                self.assertIn(f'第16集 · {AUDIO_REVIEW_MESSAGE}', log.getvalue())
