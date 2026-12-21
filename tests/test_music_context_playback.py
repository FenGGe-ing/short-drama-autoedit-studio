"""Require the actual selected audio, picture-script directions and timed sung role to agree."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from local_evidence import file_state
from music_playback import playback_coverage
from music_score import render_music


class SourcePlaybackTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work=Path(tmp.name)
        self.path=self.work/'take.wav'
        self.write_audio()
        self.beats=[
            dict(line=1,scene='室内',speaker='甲',text='好的',record_start_s=10.,record_end_s=10.6),
            dict(line=2,scene='室内',speaker='乙',text='来听听',action_before='乙打开收音机，收音机里响起了欢快的音乐。',
                 record_start_s=14.,record_end_s=14.6),
            dict(line=3,scene='室内',speaker='收音机传来的歌声（轻快）',text='啦啦啦',
                 record_start_s=15.,record_end_s=17.84)]
        self.cues=[dict(line=b['line'],source=str(self.path),start_s=b['record_start_s'],end_s=b['record_end_s'],
                        speech_start_frame=round(25*b['record_start_s']),speech_end_frame=round(25*b['record_end_s']),
                        source_seconds=[b['record_start_s']-9,b['record_end_s']-9]) for b in self.beats]
        self.clip=dict(path=str(self.path),record_start_s=10.,record_length_frames=200,source_seconds=[1.,9.],
                       status='uncertain',method='acoustic',contains_timed_speech=True,
                       support=[dict(source_seconds=[t,t+.512],outside_timed_speech=True,pitch_classes=[1,6])
                                for t in (2.44,3.6)])

    def write_audio(self, gap=False):
        t=np.arange(16000*10)/16000
        data=.08*(np.sin(2*np.pi*220*t)+np.sin(2*np.pi*330*t))
        data[t<2.52]=0
        if gap:
            data[(t>3.1)&(t<3.5)]=0
        with wave.open(str(self.path),'wb') as stream:
            stream.setparams((1,2,16000,0,'NONE','not compressed'))
            stream.writeframes((data*32767).astype('<i2').tobytes())
        self.row=dict(path=str(self.path),hash=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                      wav=self.path,source_state=file_state(self.path))

    def coverage(self):
        return playback_coverage(self.beats,self.cues,[self.clip],[self.row])

    def test_only_the_confirmed_short_source_interval_is_reserved(self):
        [span]=self.coverage()
        self.assertEqual((span['start_frame'],span['end_frame']),(288,450))
        evidence=span['evidence']
        self.assertEqual(evidence['source_seconds'],[2.52,9.])
        self.assertEqual(evidence['source_sha256'],self.row['hash'])
        self.assertEqual((evidence['action_line'],evidence['singing_line']),(2,3))
        self.assertEqual(evidence['audible_fraction'],1.)

    def test_a_request_song_title_or_unplayed_action_never_suffices(self):
        self.beats[1]['text']='收音机里响起了音乐'
        for direction in ('','提到一首歌名。','准备让收音机里响起音乐。','收音机没有播放音乐。',
                          '手机放了段音乐。','背景配乐渐起。'):
            with self.subTest(direction=direction):
                self.beats[1]['action_before']=direction
                self.assertFalse(self.coverage())

    def test_other_speaker_scene_take_or_source_interval_cannot_supply_evidence(self):
        for obj,field,value in ((self.beats[2],'speaker','丙（开心地说）'),(self.beats[2],'scene','室外'),
                                (self.cues[2],'source','other.wav'),(self.cues[2],'source_seconds',[15.,17.]),
                                (self.clip,'status','detected'),(self.clip,'voice_isolation',dict(enabled=True)),
                                (self.row,'source_state',(0,0,0)),(self.row,'wav',None)):
            with self.subTest(field=field,value=value):
                saved=deepcopy(obj)
                obj[field]=value
                self.assertFalse(self.coverage())
                obj.clear()
                obj.update(saved)

    def test_speech_or_overlapping_pitch_windows_and_gaps_are_not_playback(self):
        second=self.clip['support'][1]
        for override in (dict(outside_timed_speech=False),dict(pitch_classes=[6]),
                         dict(source_seconds=[2.5,3.]),dict(source_seconds=[7.,7.5])):
            with self.subTest(override=override):
                self.clip['support'][1]=dict(second,**override)
                self.assertFalse(self.coverage())
        self.clip['support'][1]=second
        self.write_audio(gap=True)
        self.assertFalse(self.coverage())

    def test_drifted_source_is_skipped_and_null_isolation_is_not_an_error(self):
        self.row['voice_isolation']=self.clip['voice_isolation']=None
        self.assertEqual(len(self.coverage()),1)
        self.row['frame_clock_drift']=True
        with patch('music_playback._audible_frames',side_effect=AssertionError):
            self.assertFalse(self.coverage())

    def test_render_keeps_one_song_and_resumes_on_the_correct_native_source_frame(self):
        scene=dict(start_frame=0,end_frame=550,kind='neutral',score_kind='neutral',intensity=1,score=True,
                   carry=False,scene='室内',reason='日常交代',trigger_line=1)
        report=dict(story_beats=self.beats,embedded_music=dict(segments=[self.clip]),warnings=[])
        job=dict(music_candidates=[dict(path='instrumental.wav')])
        def pick(job,work,window,*args):
            length=window['render_end']-window['render_start']
            return dict(window=window,start=window['start_frame'],end=window['end_frame'],
                        render_start=window['render_start'],render_end=window['render_end'],
                        target=Path('instrumental.wav'),row=dict(path=Path('instrumental.wav')),
                        identity={},match=dict(start_s=3.),level=dict(source_passage_frames=length))
        with patch('music_sections.plan_sections',return_value=([scene],{})), \
                patch('music_score._choose_stem',side_effect=pick),patch('original_score.calibrate'):
            tracks=render_music(job,self.work,self.beats,self.cues,550,report,source_rows=[self.row])
        plan=report['music_plan']
        self.assertEqual(plan['coverage']['retained_music_frames'],162)
        self.assertEqual((plan['song_count'],plan['coverage']['uncovered_frames']),(1,0))
        self.assertFalse(plan['pauses'])
        self.assertEqual([c['native_fades'] for c in tracks],[dict(fade_in=0,fade_out=4),dict(fade_in=4,fade_out=18)])
        self.assertEqual([(x['record_start_s'],x['source_in_s']) for x in tracks],[(0.,3.),(18.,21.)])
        self.assertEqual(tracks[0]['record_length_frames'],288)


if __name__=='__main__':
    unittest.main()
