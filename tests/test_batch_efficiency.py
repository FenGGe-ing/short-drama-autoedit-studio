"""Regression tests for batch-only optimization and retry/cancel boundaries."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import cut_decisions
import local_evidence
import music_score
import run_job
from music_history import MusicChoices, file_key
from native.state import CancelledError


class BatchCatalogTests(unittest.TestCase):
    def test_order_priority_duplicates_and_changing_history(self):
        # Explicit override also exists in the directory. Keep it at the front.
        library=[dict(path='a.mp3',category='old'),dict(path='B.mp3',category='warm'),
                 dict(path='./B.mp3',category='alt'),dict(path='c.mp3',previously_used=True)]
        job=dict(music_file='a.mp3',music_candidates=library)
        batch=music_score.BatchMusicPool()
        history=MusicChoices({2:[dict(library_source='B.mp3')],4:[dict(library_source='a.mp3')]})
        previous_rows=[]
        for ep,used in [(1,[]),(2,[]),(3,[file_key('c.mp3')])]:
            before=dict(job,episode=str(ep))
            after=dict(before,_batch_music_pool=batch)
            history.configure(before,used)
            history.configure(after,used)
            actual=music_score.candidate_paths(after)
            self.assertEqual(music_score.candidate_paths(before),actual)
            self.assertEqual([str(v['path']) for v in actual],['a.mp3','B.mp3','c.mp3'])
            self.assertTrue(actual[0]['explicit'])
            self.assertFalse(actual[0]['previous'])
            previous_rows.append(actual)
        self.assertEqual([[v['previous'] for v in rows] for rows in previous_rows],
                         [[False,True,False],[False,False,False],[False,True,True]])
        self.assertTrue(library[3]['previously_used'])

    def test_new_batch_new_library_and_no_refresh_per_episode(self):
        with patch.object(music_score,'_prepare_candidates',wraps=music_score._prepare_candidates) as build:
            for folder in ('first','second'):
                batch=music_score.BatchMusicPool()
                job=dict(music_candidates=[dict(path=folder+'/x.mp3')],_batch_music_pool=batch)
                for ep in ('1','2','3'):
                    item=dict(job,episode=ep)
                    MusicChoices().configure(item)
                    self.assertEqual(music_score.candidate_paths(item)[0]['path'].parent,Path(folder))
            self.assertEqual(build.call_count,2)

    def test_empty_and_single_episode_paths(self):
        self.assertEqual(music_score.candidate_paths({}),[])
        self.assertTrue(music_score.candidate_paths({'music_candidates':[dict(path='A',previously_used=True)]})[0]['previous'])
        pool=music_score.BatchMusicPool()
        self.assertEqual(pool.for_episode({'music_candidates':[]},set()),[])


class DisplayAndSpeechTests(unittest.TestCase):
    def setUp(self):
        self.display=[dict(text="咱们学生",line=3,source="a.mp4",speech_start_frame=5,
                           speech_end_frame=17,source_seconds=[1,1.48])]
        self.anchors=[dict(self.display[0],text="咱们",speech_end_frame=10,source_seconds=[1,1.2]),
                      dict(self.display[0],text="学生",speech_start_frame=10,source_seconds=[1.2,1.48])]

    def test_same_words_and_recording_allow_different_display(self):
        report={}
        self.assertIs(cut_decisions._editorial_input(self.display,self.anchors,report),self.anchors)
        self.assertTrue(report['editorial_cue_layout']['separate'])

    def test_changed_line_source_words_or_endpoints_keep_current_display(self):
        for difference in (dict(line=9),dict(source="b.mp4"),dict(text="同学"),
                           dict(source_seconds=[1.2,1.7]),dict(speech_end_frame=20),dict(source_seconds=[])):
            with self.subTest(difference=difference):
                anchors=[self.anchors[0],dict(self.anchors[1],**difference)]
                self.assertIs(cut_decisions._editorial_input(self.display,anchors,{}),self.display)
        self.assertIs(cut_decisions._editorial_input(self.display,[],{}),self.display)


class BatchBoundaryTests(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.work=Path(td.name)
        self.stop=self.work/'cancel.requested'
        self.job=dict(_cancel_file=str(self.stop),episode='1',model_root=str(self.work),
                      _selected_templates={'tail_has_audio':False})

    def test_no_new_inference_after_cancellation(self):
        with patch.object(local_evidence,'vision_session') as host:
            with local_evidence.task_model(self.job,self.work,False) as request:
                self.stop.touch()
                with self.assertRaises(CancelledError):
                    request('/v1/chat/completions',{})
            host.assert_not_called()

    def test_cancel_during_optional_sfx_does_not_start_music(self):
        def cancel_window(*args,**kwargs):
            self.stop.touch()
            return []
        with patch('sound_spotting.plan_editorial',side_effect=cancel_window), patch('music_score.render_music') as music:
            with self.assertRaises(CancelledError):
                cut_decisions.sound(self.job,self.work,[],[],75,{})
            music.assert_not_called()

    def test_cancelled_result_not_saved_as_accepted_plan(self):
        def cancel_plan(*args,**kwargs):
            self.stop.touch()
            return dict(segments=[{}])
        with patch('planner.plan',side_effect=cancel_plan) as planner:
            with self.assertRaises(CancelledError):
                run_job.prepare(self.job,self.work)
            self.assertEqual(planner.call_count,1)
            self.assertFalse((self.work/'剪辑决定.json').exists())

    def test_retry_keeps_first_timings_and_marks_reused_plans(self):
        job=dict(self.job,id='timing-job',episodes=[dict(episode='1',media='m')],output_dir=str(self.work),
                 plan_only=True,music_candidates=[],sfx_candidates=[])
        def state(*args,**kwargs):
            pass
        def plan(*args,**kwargs):
            clip=dict(path='m/one.mp4',source_in_s=0,source_out_s=1,record_start_s=0,
                      source_fps=25,record_length_frames=25)
            return dict(segments=[clip],audio=[],subtitles=[],fps=25,timeline_frames=25)
        with patch('run_job.preload_speech',return_value={}), patch('planner.plan',side_effect=plan) as planner, \
                patch('audio_track_contract.new_plan',side_effect=lambda edit,tail:edit):
            for _ in range(2):
                self.assertEqual(run_job.batch(job,self.work,state),0)
            self.assertEqual(planner.call_count,1)
        samples=[json.loads(line) for line in (self.work/'阶段耗时历史.jsonl').read_text('utf8').splitlines()]
        self.assertEqual([row['reused_episodes'] for row in samples],[[],['1']])
        self.assertEqual(json.loads((self.work/'阶段耗时.json').read_bytes()),samples[1]['timings_s'])


if __name__=='__main__':
    unittest.main()
