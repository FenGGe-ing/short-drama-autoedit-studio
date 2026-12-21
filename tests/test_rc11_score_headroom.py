"""Tests of the predicted music/production-sound sum. No Resolve or recordings."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'engine'
sys.path[:0]=[str(ROOT),str(ROOT/'resolve_components/scripts')]
import score_headroom as change
from audio_mix_preview import _clip_level


class MixReserve(unittest.TestCase):
    def setUp(self):
        self.work=Path(self.enterContext(TemporaryDirectory()))
        self.job=dict(ffmpeg='test',_score_workspace=True)
        self.cue=dict(score_kind='suspense',library_passages=[dict(source_in_s=1.,source_out_s=3.)],
                      library_source_in_s=1.,library_source_out_s=3.,
                      normalization=dict(gain_db=-6.,clip_gain_db=-6.,active_p85_after_dbfs=-12.),
                      excerpt_selection=dict(mode='measured_excerpt',bpm=None,bpm_confidence=0.,
                                             start_s=1.,duration_s=2.,analyzed_seconds=5.,
                                             vocal_profile=dict(vocal_activity='low')))
        self.row=dict(music_reference='original',role='music',path='score.wav',score_cue=0,
                      source_in_s=1.,source_out_s=3.,library_source_in_s=1.,library_source_out_s=3.,
                      record_start_s=0.,record_length_frames=50,gain_db=-6.,
                      native_fades=dict(fade_in=0,fade_out=0))
        self.rows=[self.row]
        self.plan=dict(media_reference='original',cues=[self.cue],transitions=[])
        self.report=dict(music_plan=self.plan,score_evidence=dict(native_fps=25,audio_method='resolve_reference'))
        self.base=[dict(path='original.wav',gain_db=0.)]
        self.orig=np.zeros((50*1920,2),dtype=np.float32)
        self.music=np.zeros_like(self.orig)
        self.at=27*1920+120
        self.original=deepcopy(self.base)

    def preview(self,job,rows,first,stop):
        r=rows[0]
        if r['path']=='original.wav':
            return self.orig[first*1920:stop*1920]
        shift=round((r['source_in_s']-1.)*25)
        signal=np.roll(self.music,-shift*1920,axis=0)[first*1920:stop*1920]
        envelope=_clip_level(r,0,50,first,len(signal),1920,0.)
        return signal*envelope*10**((r['gain_db']+6.)/20)

    @staticmethod
    def calibrate(job,cues,rows,joins):
        for r in rows:r['gain_db']=-6.

    def run_guard(self,voice='low'):
        with patch.object(change,'effect_mix_window',self.preview),\
                patch('original_score.calibrate',side_effect=self.calibrate),\
                patch('music_vocal.vocal_profile',return_value=dict(vocal_activity=voice,prominent=voice=='high')):
            change.protect_score(self.job,self.work,self.base,self.rows,50,self.report)
        self.assertEqual(self.base,self.original)
        self.assertEqual(self.rows[0]['record_start_s'],0.)
        self.assertEqual(self.rows[0]['record_length_frames'],50)
        return self.plan.get('mix_preview',{})

    def test_quiet_episode_never_changed(self):
        before=deepcopy(self.rows)
        self.orig[:,0]=.15
        self.music[:,0]=.03
        self.assertEqual(self.run_guard()['status'],'below_guard')
        self.assertEqual(self.rows,before)

    def test_trim_without_slipping_an_anchored_recording(self):
        self.orig[self.at,1]=.78
        self.music[self.at,1]=.26
        self.cue['excerpt_selection']['bpm']=120.
        meta=self.run_guard()
        self.assertTrue(-4<=meta['trim_db']<0)
        self.assertEqual(self.row['source_in_s'],1.)
        self.assertEqual(self.rows[0]['gain_db'],-6.+meta['trim_db'])
        self.assertEqual(self.plan['cues'][0]['normalization']['clip_gain_db'],self.rows[0]['gain_db'])
        self.assertFalse(meta['full_scale_samples'])

    def test_unmetered_bed_can_relocate_the_source_only(self):
        self.orig[self.at,0]=.98
        self.music[self.at,0]=.14
        meta=self.run_guard()
        self.assertEqual(abs(meta['slip_frames']),1)
        self.assertEqual(meta['trim_db'],0.)
        self.assertFalse(meta['full_scale_samples'])
        self.assertEqual(self.rows[0]['source_in_s'],self.plan['cues'][0]['library_source_in_s'])
        self.assertAlmostEqual(self.rows[0]['source_out_s']-self.rows[0]['source_in_s'],2.)
        self.assertEqual(self.plan['cues'][0]['excerpt_selection']['original_start_s'],1.)

    def test_hot_sample_five_frames_before_fade_can_use_an_interior_slip(self):
        self.row['native_fades']['fade_out']=10
        self.at=(50-10-5)*1920+120
        self.orig[self.at,0]=.98
        self.music[self.at,0]=.14
        meta=self.run_guard()
        self.assertEqual(meta['slip_frames'],-1)
        self.assertEqual(meta['trim_db'],0.)
        self.assertEqual(meta['added_full_scale_samples'],0)
        self.assertEqual(meta['status'],'checked')
        self.assertEqual(self.rows[0]['native_fades']['fade_out'],10)
        self.assertEqual(self.rows[0]['record_length_frames'],50)

    def test_slip_can_cross_fade_start_without_moving_the_fade(self):
        self.row['native_fades']['fade_out']=10
        self.at=(50-10-5)*1920+120
        self.orig[self.at,0]=.98
        for shift in range(-5,5):
            self.music[self.at+shift*1920,0]=.14
        self.music[self.at+5*1920,0]=.01
        meta=self.run_guard()
        self.assertEqual(meta['slip_frames'],5)
        self.assertEqual(meta['added_full_scale_samples'],0)
        self.assertEqual(meta['status'],'checked')
        self.assertEqual(self.rows[0]['native_fades']['fade_out'],10)
        self.assertEqual(self.rows[0]['record_length_frames'],50)

    def test_slip_estimation_avoids_dividing_by_a_nearly_silent_fade(self):
        self.row['native_fades']['fade_out']=10
        self.at=49*1920+120
        self.orig[self.at,0]=.98
        self.music[self.at,0]=.9
        meta=self.run_guard()
        self.assertNotIn('slip_frames',meta)
        self.assertEqual(meta['status'],'review')
        self.assertGreater(meta['added_full_scale_samples'],0)
        self.assertTrue(self.report['warnings'])
        self.assertEqual(self.rows[0]['native_fades']['fade_out'],10)

    def test_fade_estimate_matches_the_preview_envelope(self):
        row=dict(self.row,native_fades=dict(fade_in=3,fade_out=10))
        start,stop=7,57
        positions=np.array([start*1920+10,(start+3)*1920+10,
                            (stop-10)*1920+120,(stop-1)*1920+120])
        expected=_clip_level(row,start,stop,start,(stop-start)*1920,1920,0.)[:,0]
        np.testing.assert_allclose(change._fade_envelope(row,positions,start,stop),
                                   expected[positions-start*1920],rtol=0,atol=1e-12)

    def test_slip_estimate_does_not_shift_an_overlapping_second_cue(self):
        self.row['native_fades']['fade_out']=10
        other=dict(self.row,path='other.wav',score_cue=1,record_start_s=1.4,
                   record_length_frames=10)
        second=dict(self.cue,score_kind='action')
        plan=dict(self.plan,cues=[self.cue,second])
        data=dict(at=np.array([35*1920+120]),x=np.array([.98]),
                  y=np.array([[.01,.14,.14,.14,.14,.14,.14,.14,.14,.14,.01]]))
        _,index,slip=change._search(data,[self.row,other],plan,True)
        self.assertIsNone(index)
        self.assertEqual(slip,0)

    def test_redecoded_slip_that_still_clips_keeps_the_warning(self):
        self.orig[self.at,0]=.98
        self.music[self.at,0]=.14
        def different_decode(job,rows,first,stop):
            result=self.preview(job,rows,first,stop).copy()
            if (rows[0]['path']=='score.wav' and rows[0]['source_in_s']!=1. and
                    first*1920<=self.at<stop*1920):
                result[self.at-first*1920,0]=.14*10**((rows[0]['gain_db']+6.)/20)
            return result
        with patch.object(change,'effect_mix_window',side_effect=different_decode),\
                patch('original_score.calibrate',side_effect=self.calibrate),\
                patch('music_vocal.vocal_profile',return_value=dict(vocal_activity='low',prominent=False)):
            change.protect_score(self.job,self.work,self.base,self.rows,50,self.report)
        meta=self.plan['mix_preview']
        self.assertEqual(meta['status'],'review')
        self.assertGreater(meta['added_full_scale_samples'],0)
        self.assertTrue(self.report['warnings'])
        self.assertEqual(self.base,self.original)

    def test_untrimmed_slip_with_more_clips_is_rechecked_after_trim(self):
        second=self.at-10*1920
        self.orig[self.at,0]=.98
        self.orig[second,0]=.94
        for shift in range(-5,6):
            self.music[self.at+shift*1920,0]=.14
            self.music[second+shift*1920,0]=.04
        self.music[self.at-1920,0]=.032
        self.music[second-1920,0]=.10
        meta=self.run_guard()
        self.assertEqual(meta['slip_frames'],-1)
        self.assertEqual(meta['trim_db'],-6.)
        self.assertEqual(meta['added_full_scale_samples'],0)
        self.assertEqual(meta['status'],'checked')
        self.assertNotIn('warnings',self.report)

    def test_slip_recalibration_cannot_bury_music_beyond_trim_limit(self):
        self.orig[self.at,0]=.98
        self.music[self.at,0]=.14
        def unusually_quiet_calibration(job,cues,rows,joins):
            for row in rows:
                row['gain_db']=-24.
        with patch.object(change,'effect_mix_window',self.preview),\
                patch('original_score.calibrate',side_effect=unusually_quiet_calibration),\
                patch('music_vocal.vocal_profile',return_value=dict(vocal_activity='low',prominent=False)):
            change.protect_score(self.job,self.work,self.base,self.rows,50,self.report)
        meta=self.plan['mix_preview']
        self.assertNotIn('slip_frames',meta)
        self.assertEqual(self.rows[0]['gain_db'],-12.)
        self.assertEqual(meta['status'],'review')
        self.assertGreater(meta['added_full_scale_samples'],0)
        self.assertTrue(self.report['warnings'])
        self.assertEqual(self.base,self.original)

    def test_new_vocal_risk_and_user_request_prevent_slips(self):
        self.orig[self.at,0]=.98
        self.music[self.at,0]=.14
        self.assertNotIn('slip_frames',self.run_guard('high'))
        self.plan['single_requested_music']=True
        self.assertNotIn('slip_frames',self.run_guard())
        self.assertEqual(self.row['source_in_s'],1.)

    def test_musical_accent_or_loop_is_not_a_free_bed(self):
        self.plan['transitions']=[dict(measured_beat={'frame':22},from_source=self.row['path'])]
        self.assertFalse(change._candidate(self.row,self.cue,self.plan,self.rows))
        self.plan['transitions']=[]
        self.assertFalse(change._candidate(self.row,self.cue,self.plan,[self.row,dict(self.row)]))
        self.assertFalse(change._candidate(self.row,dict(self.cue,score_kind='action'),self.plan,self.rows))

    def test_original_full_scale_remains_a_review_item(self):
        self.orig[self.at,1]=1.
        meta=self.run_guard()
        self.assertEqual(meta['status'],'review')
        self.assertEqual(meta['added_full_scale_samples'],0)
        self.assertTrue(self.report['warnings'])
        self.assertEqual(self.row['gain_db'],-6.)

    def test_corrupt_preview_keeps_original_plan(self):
        saved=deepcopy(self.rows)
        with patch.object(change,'effect_mix_window',side_effect=ValueError('bad decode')):
            change.protect_score(self.job,self.work,self.base,self.rows,50,self.report)
        self.assertEqual(self.rows,saved)
        self.assertEqual(self.plan['mix_preview']['status'],'unavailable')

    def test_other_frame_rate_and_direct_source_do_not_use_native_slip(self):
        self.orig[self.at,0]=.98
        self.music[self.at,0]=.14
        self.report['score_evidence']['native_fps']=30
        self.assertNotIn('slip_frames',self.run_guard())
        self.report['score_evidence']=dict(native_fps=25,audio_method='source')
        self.assertNotIn('slip_frames',self.run_guard())

    def test_only_the_hot_cue_is_trimmed(self):
        rows=[dict(self.row,record_length_frames=25),dict(self.row,score_cue=1,path='other.wav',
                                                           record_start_s=1.,record_length_frames=25)]
        plan=dict(self.plan,cues=[self.cue,deepcopy(self.cue)])
        at=np.array([self.at,2*1920])
        data=dict(at=at,x=np.array([.83,.92]),y=np.array([[.23]*11,[.01]*11]))
        levels,index,slip=change._search(data,rows,plan,False)
        self.assertFalse(index)
        self.assertEqual(slip,0)
        self.assertEqual(set(levels),{1})
        self.assertLess(levels[1],0)

    def test_near_capacity_but_antiphase_is_never_boosted(self):
        self.orig[self.at,1]=1.
        self.music[self.at,1]=-.12
        meta=self.run_guard()
        self.assertEqual(meta['status'],'below_guard')
        self.assertEqual(self.rows[0]['gain_db'],-6.)

    def test_hot_original_does_not_mask_an_unrelated_near_overload(self):
        self.orig[self.at,1]=1.
        self.orig[1728,0]=.811
        self.music[1728,0]=.188
        meta=self.run_guard()
        self.assertEqual(meta['status'],'review')
        self.assertLess(meta['trim_db'],0.)
        self.assertEqual(meta['added_full_scale_samples'],0)
        self.assertLess((self.orig+self.preview(self.job,self.rows,0,50))[1728,0],.99)

    def test_unchanged_hot_voice_and_quiet_song_need_no_trim(self):
        self.orig[self.at,1]=1.
        self.orig[1728,0]=.952
        self.music[1728,0]=.013
        self.assertEqual(self.run_guard()['trim_db'],0.)


if __name__=='__main__':unittest.main()
