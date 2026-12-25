"""The final native score meter is independent of the reference/calibration pass."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import music_balance as mb
import audio_mix_preview as preview
from audio_track_contract import checked_transitions, _window
from native import clips


class NativeBody(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.job = dict(ffmpeg='unused',_selected_templates=dict(tail_has_audio=False))
        self.frames = 400
        self.original = dict(path='voice',role='source',record_start_s=0.,source_in_s=0.,
                             record_length_frames=self.frames, gain_db=0.)
        self.song = dict(music_reference='original',score_cue=0,path='song',role='music',
                         record_start_s=0.,record_length_frames=self.frames,gain_db=0.,
                         library_source='song',library_source_in_s=0.,library_source_out_s=16.,
                         source_in_s=0.,source_out_s=16.,library_sha256='test',
                         native_fades=dict(fade_in=0,fade_out=0))
        self.rows = [self.song]
        self.cue = dict(start_s=0.,end_s=16.,fade_in_s=0.,fade_out_s=0.,
                        normalization=dict(gain_db=0.,active_p85_after_dbfs=-16.))
        self.plan = dict(media_reference='original',cues=[self.cue],transitions=[])
        self.report = dict(music_plan=self.plan)
        self.source = np.full((self.frames*mb.STEP,2),10**(-16/20),dtype=np.float32)
        self.voice = np.zeros_like(self.source)
        def read(job,path,start,seconds,**kw):
            a=round(start*48000)
            return (self.source if path=='song' else self.voice)[a:a+round(seconds*48000)]
        for name,opts in [('source_pcm',dict(side_effect=read)),('_music_lead',dict(return_value=0))]:
            mock=patch.object(preview,name,**opts)
            mock.start()
            self.addCleanup(mock.stop)

    def balance(self):
        mb.balance_score(self.job,self.work,[self.original],self.rows,self.frames,self.report)
        return self.plan['body_meter']['cues'][0]

    def test_body_not_tallest_peak_and_idempotent(self):
        self.source[350171,1] = .29
        self.assertAlmostEqual(self.balance()['after']['p50_dbfs'],-15.,delta=.11)
        self.assertEqual(len(self.rows),1)
        self.assertEqual(self.rows[0]['gain_db'],1.)
        snapshot=copy.deepcopy((self.rows,self.report))
        self.balance()
        self.assertEqual(snapshot,(self.rows,self.report))

    def test_peak_during_voice_only_costs_one_region(self):
        at = 200*mb.STEP
        self.voice[at:at+10] = .76
        self.assertAlmostEqual(self.balance()['after']['p50_dbfs'],-15.,delta=.11)
        self.assertEqual(len(self.rows),3)
        self.assertEqual(len(checked_transitions([_window(r) for r in self.rows],'配乐')),2)
        for t in self.rows:
            self.assertEqual(t['record_start_s'],t['source_in_s'])
            self.assertEqual(t['source_in_s'],t['library_source_in_s'])
            self.assertEqual(t['library_sha256'],'test')
        self.assertEqual(self.rows[-1]['source_out_s'],16.)
        level=preview.effect_mix_window(self.job,self.rows,0,self.frames)
        self.assertLess(np.max(np.abs(level+self.voice)),.96)
        self.assertLess(np.max(abs(np.diff(level[:,0]))),.0001)
        # The ten-sample pulse has a +0.18 dBTP peak at the original
        # reference. Let the middle clip duck, keeping the two sides at -15.
        self.assertEqual([self.rows[i]['gain_db'] for i in (0,-1)], [1.,1.])
        self.assertGreater(level.min(),.095)
        self.assertLess(np.max(abs(mb._interpolate(level+self.voice, np.array([200])))),.976)

    def test_tail_left_at_reference_even_when_template_is_loud(self):
        self.frames-=32
        self.job['_selected_templates']['tail_has_audio']=True
        self.song.update(ending_music=True,closing_fade=dict(start_frame=382,end_frame=400))
        self.song['native_fades']['fade_out']=18
        self.cue['fade_out_s']=.72
        self.balance()
        self.assertEqual(self.rows[0]['gain_db'],1.)
        self.assertEqual(self.rows[-1]['gain_db'],0.)
        self.assertEqual(self.rows[-1]['closing_fade'],self.song['closing_fade'])
        self.assertTrue(all(preview._frame_range(r)[1]<=self.frames-23 for r in self.rows[:-1]))
        self.assertFalse(any('closing_fade' in r for r in self.rows[:-1]))

    def test_no_split_without_two_verified_lanes_and_clock(self):
        for options in ({'_score_tail_lanes':True},{'_native_preview_music_fps':25},
                        {'_native_preview_music_fps':30,'_score_tail_lanes':True}):
            with self.subTest(options):
                self.assertFalse(mb._can_split(dict(_score_workspace=True,**options)))
        self.job.update(_score_workspace=True,_native_preview_music_fps=25)
        self.voice[200*mb.STEP]=.76
        self.balance()
        self.assertEqual(len(self.rows),1)
        self.assertLess(self.rows[0]['gain_db'],2.)

    def test_both_rails_must_be_protected(self):
        self.voice[20*mb.STEP]=[-.79,.77]
        self.source[20*mb.STEP]=[-.15,.15]
        room=mb._boost_room(self.voice,self.source,6.)
        self.assertLess(room[20],.2)
        self.assertAlmostEqual(room[-1],6.)

    def test_protected_crossfade_and_true_peak(self):
        other = np.zeros_like(self.source)
        other[40*mb.STEP]=.49
        self.assertLess(mb._boost_room(other,self.source,6.,other)[40],1.)
        alternating=np.tile([.23,.23,-.23,-.23],mb.STEP//4).astype(np.float32)
        wave=np.repeat(alternating[:,None],2,axis=1)
        self.assertLess(mb._boost_room(np.zeros_like(wave),wave,9.)[0],7.)

    def test_failed_meter_and_cancellation_never_mutate_rows(self):
        initial=copy.deepcopy(self.rows)
        with patch.object(mb,'effect_mix_window',side_effect=ValueError('decode')):
            self.assertEqual(self.balance()['status'],'unavailable')
        self.assertEqual(initial,self.rows)
        self.plan.pop('body_meter')
        with patch.object(mb,'effect_mix_window',side_effect=mb.CancelledError('stopped')):
            with self.assertRaises(mb.CancelledError):
                self.balance()
        self.assertEqual(initial,self.rows)

    def test_rendered_music_unchanged(self):
        self.plan['media_reference']='rendered'
        copy_before=copy.deepcopy((self.rows,self.report))
        mb.balance_score(self.job,self.work,[self.original],self.rows,self.frames,self.report)
        self.assertEqual(copy_before,(self.rows,self.report))

    def test_short_native_ramp_refused_only_on_its_own_edge(self):
        requested=dict(fade_in=9,fade_out=10)
        for field,expected in (('fade_in',True),('fade_out',False)):
            row=dict(role='配乐',duration=60,native_fades=requested,
                     transition_in=dict(id='body-2-90'),transition_out=dict(id='music-1'))
            observed=dict(requested)
            observed[field]-=1
            with patch.object(clips,'audio_gain',return_value=-8.), \
                 patch.object(clips,'read_native_fades',return_value=observed), \
                 patch.object(clips.redit,'apply_checked_fades',side_effect=RuntimeError):
                if expected:
                    with self.assertRaisesRegex(RuntimeError,'原生淡化未通过核对'):
                        clips.apply_audio_fields(Mock(),row,allow_fade_review=True)
                else:
                    clips.apply_audio_fields(Mock(),row,allow_fade_review=True)
                    self.assertIn('fade_review',row)
