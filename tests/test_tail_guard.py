"""Focused CPU-only tests for optional closing-fade headroom rescue."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import score_headroom as guard
from audio_mix_preview import _clip_level
from audio_track_contract import checked_transitions
from native.state import CancelledError


class ClosingFadeGuard(unittest.TestCase):
    def setUp(self):
        self.work=Path(self.enterContext(TemporaryDirectory()))
        self.job=dict(ffmpeg='test',_score_workspace=True)
        fade=dict(fade_in=0,fade_out=10)
        closing=dict(start_frame=40,end_frame=50)
        self.row=dict(music_reference='original',role='music',path='song.wav',score_cue=0,
                      source_in_s=1.,source_out_s=3.,library_source_in_s=1.,library_source_out_s=3.,
                      record_start_s=0.,record_length_frames=50,gain_db=-6.,
                      native_fades=deepcopy(fade),closing_fade=deepcopy(closing),fade_out_s=.4)
        self.cue=dict(score_kind='suspense',arc='steady',start_s=0.,end_s=2.,
                      library_passages=[dict(source_in_s=1.,source_out_s=3.,start_frame=0,end_frame=50)],
                      library_source_in_s=1.,library_source_out_s=3.,native_fades=deepcopy(fade),
                      closing_fade=deepcopy(closing),fade_in_s=0.,fade_out_s=.4,
                      normalization=dict(gain_db=-6.,clip_gain_db=-6.,active_p85_after_dbfs=-12.),
                      excerpt_selection=dict(mode='measured_excerpt',bpm=None,bpm_confidence=0.,
                          start_s=1.,duration_s=2.,analyzed_seconds=5.,
                          vocal_profile=dict(vocal_activity='low',prominent=False)))
        self.rows=[self.row]
        self.plan=dict(media_reference='original',cues=[self.cue],transitions=[])
        self.report=dict(music_plan=self.plan,score_evidence=dict(native_fps=25,audio_method='resolve_reference'))
        self.base=[dict(path='dialogue.wav',gain_db=0.)]
        self.original=deepcopy(self.base)
        self.orig=np.zeros((50*1920,2),dtype=np.float32)
        self.music=np.zeros_like(self.orig)
        self.music[:,0]=.095
        self.at=41*1920+120
        self.orig[self.at,0]=.9585

    def samples(self):
        at=np.array([self.at])
        envelope=guard._fade_envelope(self.row,at,0,50)[0]
        return dict(at=at,x=np.array([.9585]),
                    y=np.full((1,11),.095*10**(-6/20)*envelope),prior=.9585)

    def preview(self,job,rows,first,stop):
        row=rows[0]
        if row['path']=='dialogue.wav':
            return self.orig[first*1920:stop*1920]
        shift=round((row['source_in_s']-1.)*25)
        data=np.roll(self.music,-shift*1920,axis=0)[first*1920:stop*1920]
        env=_clip_level(row,0,50,first,len(data),1920,0.)
        return data*env*10**((row['gain_db']+6.)/20)

    def run_guard(self,*,meter_p85=-18.,preview=None,meter_error=None):
        value=dict(p85_dbfs=meter_p85)
        with patch.object(guard,'effect_mix_window',side_effect=preview or self.preview),\
             patch('audio_mix_preview.window',return_value=np.zeros((1,2))) as meter,\
             patch('music_gain.music_peak_envelope',return_value=value,side_effect=meter_error),\
             patch('music_vocal.vocal_profile',return_value=dict(vocal_activity='low',prominent=False)) as voice:
            guard.protect_score(self.job,self.work,self.base,self.rows,50,self.report)
        self.assertEqual(self.base,self.original)
        return self.plan['mix_preview'],meter.call_count,voice.call_count

    def test_safe_tail_rescue_keeps_timeline_and_remeasures_level(self):
        result,meter_calls,voice_calls=self.run_guard()
        self.assertEqual(result['status'],'checked')
        self.assertEqual(result['added_full_scale_samples'],0)
        self.assertLessEqual(result['after_dbfs'],-.05)
        self.assertEqual(result['trim_db'],-6.)
        self.assertEqual(result['tail_score_cue'],0)
        self.assertNotIn('score_cue',result)
        self.assertGreater(result['tail_fade_after_frames'],10)
        self.assertLessEqual(result['tail_fade_after_frames'],20)
        self.assertLessEqual(result['tail_max_attenuation_db'],6.03)
        self.assertEqual(result['tail_fade_before_frames'],10)
        self.assertEqual(self.rows[0]['source_in_s'],1.)
        self.assertEqual(self.rows[0]['record_start_s'],0.)
        self.assertEqual(self.rows[0]['record_length_frames'],50)
        self.assertEqual(self.rows[0]['closing_fade'],self.plan['cues'][0]['closing_fade'])
        self.assertEqual(self.rows[0]['native_fades'],self.plan['cues'][0]['native_fades'])
        closing=self.rows[0]['closing_fade']
        self.assertEqual(closing['end_frame']-closing['start_frame'],self.rows[0]['native_fades']['fade_out'])
        checked_transitions([dict(start_frame=0,end_frame=50,native_fades=self.rows[0]['native_fades'])],'配乐')
        self.assertEqual(meter_calls,1)
        self.assertEqual(voice_calls,0)
        self.assertNotIn('warnings',self.report)

    def test_fallback_keeps_warning_if_full_redecode_still_clips(self):
        def wrong_estimate(job,rows,first,stop):
            if rows[0]['path']=='song.wav' and rows[0]['native_fades']['fade_out']>10:
                rows=deepcopy(rows)
                rows[0]['native_fades']['fade_out']=10
            return self.preview(job,rows,first,stop)
        result,meter_calls,_=self.run_guard(preview=wrong_estimate)
        self.assertEqual(result['status'],'review')
        self.assertGreater(result['added_full_scale_samples'],0)
        self.assertEqual(self.rows[0]['native_fades']['fade_out'],10)
        self.assertTrue(self.report['warnings'])
        self.assertEqual(meter_calls,0)

    def test_full_redecode_requires_margin_when_original_has_room(self):
        def barely_below_full_scale(job,rows,first,stop):
            result=self.preview(job,rows,first,stop).copy()
            if (rows[0]['path']=='song.wav' and rows[0]['native_fades']['fade_out']>10 and
                    first*1920<=self.at<stop*1920):
                result[self.at-first*1920,0]=.0404
            return result
        result,meter_calls,_=self.run_guard(preview=barely_below_full_scale)
        self.assertEqual(result['status'],'review')
        self.assertGreater(result['added_full_scale_samples'],0)
        self.assertEqual(self.rows[0]['native_fades']['fade_out'],10)
        self.assertTrue(self.report['warnings'])
        self.assertEqual(meter_calls,0)

    def test_bad_p85_or_meter_error_keeps_original_fade_and_warning(self):
        result,_,_=self.run_guard(meter_p85=-25.)
        self.assertEqual(result['status'],'review')
        self.assertEqual(self.rows[0]['native_fades']['fade_out'],10)
        self.assertTrue(self.report['warnings'])

    def test_meter_exception_keeps_original_fade_and_warning(self):
        result,_,_=self.run_guard(meter_error=ValueError('incomplete measurement'))
        self.assertEqual(result['status'],'review')
        self.assertEqual(self.rows[0]['native_fades']['fade_out'],10)
        self.assertTrue(self.report['warnings'])

    def test_early_hotspot_is_not_hidden_by_changing_the_tail(self):
        self.orig[self.at,0]=0.
        self.at=27*1920+120
        self.orig[self.at,0]=.9585
        result,meter_calls,_=self.run_guard()
        self.assertEqual(result['status'],'review')
        self.assertEqual(self.rows[0]['native_fades']['fade_out'],10)
        self.assertTrue(self.report['warnings'])
        self.assertEqual(meter_calls,0)

    def test_nearby_other_cue_prevents_fade_candidate(self):
        other=dict(self.row,path='other.wav',score_cue=1,record_start_s=1.4,record_length_frames=15)
        samples=self.samples()
        self.assertIsNotNone(guard._tail_offer(samples,self.rows,self.plan,50,True))
        plan=dict(self.plan,cues=[self.cue,dict(self.cue,score_kind='action')])
        self.assertIsNone(guard._tail_offer(samples,[self.row,other],plan,50,True))

    def test_misaligned_cue_or_passage_prevents_rescue(self):
        samples=self.samples()
        self.cue['end_s']=1.96
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))
        self.cue['end_s']=2.
        self.cue['library_passages'][0]['end_frame']=49
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))
        self.cue['library_passages'][0]['end_frame']=50
        self.cue['library_source_in_s']=float('nan')
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))

    def test_long_cue_skips_unbounded_level_remeasurement(self):
        end=guard._TAIL_MAX_CUE_FRAMES+1
        self.row.update(record_length_frames=end,source_out_s=1+end/25,library_source_out_s=1+end/25,
                        closing_fade=dict(start_frame=end-10,end_frame=end))
        self.cue.update(end_s=end/25,library_source_out_s=1+end/25,
                        closing_fade=deepcopy(self.row['closing_fade']))
        self.cue['library_passages'][0].update(end_frame=end,source_out_s=1+end/25)
        samples=dict(at=np.array([(end-11)*1920+120]),x=np.array([.9585]),
                     y=np.full((1,11),.095*10**(-6/20)),prior=.9585)
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,end,True))

    def test_tail_gets_one_more_frame_when_it_increases_headroom(self):
        first,last=2028,3702
        self.row.update(record_start_s=first/25,record_length_frames=last-first,
                        source_in_s=1.62,source_out_s=68.58,
                        library_source_in_s=1.62,library_source_out_s=68.58,
                        native_fades=dict(fade_in=30,fade_out=18),
                        closing_fade=dict(start_frame=last-18,end_frame=last),fade_out_s=18/25)
        self.cue.update(start_s=first/25,end_s=last/25,library_source_in_s=1.62,library_source_out_s=68.58,
                        native_fades=deepcopy(self.row['native_fades']),
                        closing_fade=deepcopy(self.row['closing_fade']),fade_in_s=30/25,fade_out_s=18/25,
                        library_passages=[dict(start_frame=first,end_frame=last,source_in_s=1.62,source_out_s=68.58)])
        at=np.array([3676*1920+120,1000*1920])
        samples=dict(at=at,x=np.array([.974,.9956]),y=np.array([[.02655]*11,[0.]*11]),prior=.9956)
        self.assertEqual(guard._tail_offer(samples,self.rows,self.plan,last,True),(0,18,33))
        samples['at'][0]=(last-36)*1920+120
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,last,True))

    def test_extension_never_exceeds_twice_original_fade(self):
        samples=dict(at=np.array([29*1920+120]),x=np.array([.974]),
                     y=np.full((1,11),.02655),prior=.9956)
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))

    def test_safe_samples_do_not_trigger_any_tail_change(self):
        x=10**(-.038/20)
        already_safe=10**(-.071/20)
        samples=dict(at=np.array([41*1920+120]),x=np.array([x]),
                     y=np.full((1,11),already_safe-x),prior=x)
        with patch.object(guard,'_fade_envelope',side_effect=AssertionError('no tail work needed')):
            self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))

    def test_earlier_overload_prevents_tail_rescue(self):
        first,last=2028,3702
        self.row.update(record_start_s=first/25,record_length_frames=last-first,
                        source_in_s=1.62,source_out_s=68.58,library_source_in_s=1.62,library_source_out_s=68.58,
                        native_fades=dict(fade_in=30,fade_out=18),
                        closing_fade=dict(start_frame=last-18,end_frame=last),fade_out_s=18/25)
        self.cue.update(start_s=first/25,end_s=last/25,library_source_in_s=1.62,library_source_out_s=68.58,
                        native_fades=deepcopy(self.row['native_fades']),closing_fade=deepcopy(self.row['closing_fade']),
                        fade_in_s=30/25,fade_out_s=18/25,
                        library_passages=[dict(start_frame=first,end_frame=last,source_in_s=1.62,source_out_s=68.58)])
        samples=dict(at=np.array([3390*1920+120,3676*1920+120,1000*1920]),
                     x=np.array([.98,.974,.9956]),y=np.array([[.03]*11,[.02655]*11,[0.]*11]),prior=.9956)
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,last,True))

    def test_longer_fade_is_not_preferred_if_overall_peak_rises(self):
        first,last=2028,3702
        self.row.update(record_start_s=first/25,record_length_frames=last-first,
                        source_in_s=1.62,source_out_s=68.58,library_source_in_s=1.62,library_source_out_s=68.58,
                        native_fades=dict(fade_in=30,fade_out=18),
                        closing_fade=dict(start_frame=last-18,end_frame=last),fade_out_s=18/25)
        self.cue.update(start_s=first/25,end_s=last/25,library_source_in_s=1.62,library_source_out_s=68.58,
                        native_fades=deepcopy(self.row['native_fades']),closing_fade=deepcopy(self.row['closing_fade']),
                        fade_in_s=30/25,fade_out_s=18/25,
                        library_passages=[dict(start_frame=first,end_frame=last,source_in_s=1.62,source_out_s=68.58)])
        at=3676*1920+120
        samples=dict(at=np.array([at,at]),x=np.array([.974,.9956]),
                     y=np.array([[.02655]*11,[-.00005]*11]),prior=.9956)
        self.assertEqual(guard._tail_offer(samples,self.rows,self.plan,last,True),(0,18,32))

    def test_anchors_user_selection_and_unverified_source_prevent_rescue(self):
        samples=self.samples()
        self.plan['single_requested_music']=True
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))
        self.plan.pop('single_requested_music')
        self.cue['excerpt_selection']['bpm']=120
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))
        self.cue['excerpt_selection']['bpm']=None
        self.cue['arc']='build'
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))
        self.cue['arc']='steady'
        self.row['closing_fade']['anchor_frame']=49
        self.cue['closing_fade']['anchor_frame']=49
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))
        self.row['closing_fade'].pop('anchor_frame')
        self.cue['closing_fade'].pop('anchor_frame')
        samples['prior']=1.
        self.assertIsNone(guard._tail_offer(samples,self.rows,self.plan,50,True))

    def test_cancellation_is_not_swallowed(self):
        with patch.object(guard,'_tail_offer',side_effect=CancelledError('cancel')):
            with self.assertRaises(CancelledError):
                guard._try_tail(self.job,self.work,self.base,self.rows,[self.cue],[],50,self.plan,{},True)


if __name__=='__main__':
    unittest.main()
