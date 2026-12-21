"""The standalone local reserve must keep the original and the score's source clock."""
import sys
import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import score_headroom as g
from native.state import CancelledError
from audio_mix_preview import _clip_level
from audio_track_contract import _window, checked_transitions


class LocalPeakReserve(unittest.TestCase):
    def setUp(self):
        self.work=Path(self.enterContext(TemporaryDirectory()))
        self.job=dict(ffmpeg='stub',_score_workspace=True,_native_preview_music_fps=25)
        self.frames=200
        self.raw=np.zeros((self.frames*g.STEP,2),dtype='float32')
        self.hot=98*g.STEP
        self.raw[self.hot:self.hot+45,1]=1.
        self.raw[self.hot+50:self.hot+60,1]=.999
        self.source=[dict(path='dry.wav',gain_db=0.)]
        self.row=dict(role='music',music_reference='original',path='song.wav',score_cue=0,
                      library_source_in_s=7.5,library_source_out_s=15.5,source_in_s=7.5,source_out_s=15.5,
                      record_start_s=0.,record_length_frames=self.frames,native_fades=dict(fade_in=6,fade_out=10),
                      ending_music=True,closing_fade=dict(start_frame=190,end_frame=200),fade_out_s=.4,gain_db=-8.)
        self.cue=dict(library_source_in_s=7.5,library_source_out_s=15.5,start_s=0.,end_s=8.,
                      score_kind='melancholy',arc='steady',fade_in_s=.24,fade_out_s=.4,
                      native_fades=deepcopy(self.row['native_fades']),
                      excerpt_selection=dict(mode='measured_excerpt',vocal_profile=dict(vocal_activity='low')),
                      normalization=dict(clip_gain_db=-8.,gain_db=-8.,active_p85_after_dbfs=-21.98),
                      library_passages=[dict(source_in_s=7.5,source_out_s=15.5,start_frame=0,end_frame=200)])
        self.plan=dict(cues=[self.cue],media_reference='original',transitions=[])
        self.report=dict(music_plan=self.plan,score_evidence=dict(native_fps=25,audio_method='resolve_reference'))
        self.rows=[self.row]

    def preview(self,job,rows,a,b):
        if rows[0]['path']=='dry.wav':
            return self.raw[a*g.STEP:b*g.STEP]
        signal=np.zeros(((b-a)*g.STEP,2),dtype='float32')
        for row in rows:
            start,end=g._frame_range(row)
            left,right=max(a,start),min(b,end)
            if right<=left:
                continue
            level=_clip_level(row,start,end,left,(right-left)*g.STEP,g.STEP,row['gain_db'])
            signal[(left-a)*g.STEP:(right-a)*g.STEP]=.2*level
        return signal

    def run_preview(self,preview=None):
        dry=deepcopy(self.source)
        snapshot=self.raw.copy()
        with patch.object(g,'effect_mix_window',side_effect=preview or self.preview):
            g.protect_score(self.job,self.work,self.source,self.rows,self.frames,self.report)
        self.assertEqual(dry,self.source)
        np.testing.assert_array_equal(snapshot,self.raw)
        return self.plan['mix_preview']

    def test_real_envelope_eliminates_only_newly_saturated_positions(self):
        original=deepcopy(self.row)
        result=self.run_preview()
        self.assertEqual(result['source_full_scale_samples'],45)
        self.assertEqual(result['status'],'review')
        self.assertEqual(result['added_full_scale_samples'],0)
        self.assertEqual(result['local_peak_dip']['prior_added_samples'],10)
        self.assertIn('原声本身',self.report['warnings'][0])
        self.assertEqual(len(self.rows),3)
        self.assertEqual(len(self.plan['cues']),1)
        self.assertEqual(len(self.cue['library_passages']),1)
        left,middle,right=self.rows
        self.assertEqual(original['source_in_s'],left['source_in_s'])
        self.assertEqual(original['source_out_s'],right['source_out_s'])
        self.assertEqual(sum(r['record_length_frames'] for r in self.rows),self.frames)
        self.assertEqual(left['gain_db'],right['gain_db'])
        self.assertEqual(left['native_fades']['fade_in'],6)
        self.assertEqual(right['native_fades']['fade_out'],10)
        self.assertTrue(right['ending_music'])
        self.assertEqual(right['closing_fade'],original['closing_fade'])
        for r in [left,middle]:
            self.assertNotIn('ending_music',r)
            self.assertNotIn('closing_fade',r)
        for r in self.rows:
            frame=lambda k:int(Fraction(str(r[k]))*25+Fraction(1,2))
            self.assertEqual(frame('source_out_s')-frame('source_in_s'),r['record_length_frames'])
            self.assertEqual(r['source_in_s'],r['library_source_in_s'])
            self.assertEqual(r['source_out_s'],r['library_source_out_s'])
        for a,b in zip(self.rows,self.rows[1:]):
            self.assertEqual(a['source_out_s'],b['source_in_s'])
            self.assertEqual(g._frame_range(a)[1],g._frame_range(b)[0])

    def test_both_crossfades_survive_on_their_proper_edges(self):
        for field in ['ending_music','closing_fade','fade_out_s']:
            self.row.pop(field)
        self.row['record_start_s']=1.
        left=dict(id='in',kind='crossfade',start_frame=25,end_frame=31,anchor_frame=28)
        right=dict(id='out',kind='crossfade',start_frame=215,end_frame=225,anchor_frame=218)
        self.row.update(transition_in=left,transition_out=right)
        pieces=g._dip_clips(self.row,92,101,15)
        first=dict(record_start_s=0,record_length_frames=31,native_fades=dict(fade_in=0,fade_out=6),transition_out=left)
        last=dict(record_start_s=215/25,record_length_frames=80,native_fades=dict(fade_in=10,fade_out=0),transition_in=right)
        self.assertEqual(len(checked_transitions([_window(x) for x in [first,*pieces,last]],'配乐')),2)
        self.assertNotIn('transition_out',pieces[0])
        self.assertNotIn('transition_in',pieces[-1])

    def test_malformed_or_noncontinuous_cue_is_not_split(self):
        self.cue['library_passages'][0]['source_in_s']=8.
        self.assertNotIn('local_peak_dip',self.run_preview())
        self.assertEqual(len(self.rows),1)

    def test_manual_selection_not_split(self):
        self.job['music_file']='chosen.wav'
        self.assertNotIn('local_peak_dip',self.run_preview())

    def test_other_clock_not_split(self):
        self.report['score_evidence']['native_fps']=24
        self.assertNotIn('local_peak_dip',self.run_preview())

    def test_prominent_vocal_and_beats_not_split(self):
        self.cue['excerpt_selection']['vocal_profile']['prominent']=True
        self.assertNotIn('local_peak_dip',self.run_preview())
        self.cue['excerpt_selection']['vocal_profile']['prominent']=False
        self.cue['excerpt_selection']['bpm']=87
        self.assertNotIn('local_peak_dip',self.run_preview())

    def test_widely_separated_full_scale_clusters_do_not_trigger_a_long_silence(self):
        self.raw[140*g.STEP:140*g.STEP+10,0]=.999
        self.assertNotIn('local_peak_dip',self.run_preview())
        self.assertEqual(len(self.rows),1)

    def test_distant_mild_overload_uses_a_separate_smooth_level_change(self):
        self.job['_score_tail_lanes']=True
        self.frames=450
        self.raw=np.pad(self.raw,((0,250*g.STEP),(0,0)))
        self.raw[352*g.STEP+24,0]=.969
        self.row.update(record_length_frames=self.frames,source_out_s=25.5,library_source_out_s=25.5,
                        closing_fade=dict(start_frame=440,end_frame=450))
        self.cue.update(end_s=18.,library_source_out_s=25.5)
        self.cue['library_passages'][0].update(source_out_s=25.5,end_frame=self.frames)
        result=self.run_preview()
        self.assertEqual(result['added_full_scale_samples'],0)
        self.assertEqual(result['local_peak_dip']['gentle_reserve']['drop_db'],3)
        self.assertEqual(len(self.rows),5)
        self.assertEqual(len(checked_transitions([_window(r) for r in self.rows],'配乐')),2)
        self.assertEqual(self.rows[-1]['gain_db'],self.rows[0]['gain_db'])
        self.assertEqual(self.rows[-1]['closing_fade'],self.row['closing_fade'])
        for r in self.rows:
            self.assertAlmostEqual(r['source_in_s']-r['record_start_s'],7.5)
        self.assertEqual(sum(1 for r in self.rows if r['gain_db']==-84.),1)

    def test_a_high_but_unclipped_original_is_not_a_saturated_cluster(self):
        self.raw[self.hot:self.hot+44,1]=.994
        self.assertNotIn('local_peak_dip',self.run_preview())

    def test_no_trigger_inside_entry_fade(self):
        self.raw=np.roll(self.raw,-94*g.STEP,axis=0)
        self.assertNotIn('local_peak_dip',self.run_preview())

    def test_no_new_overload_never_splits_a_track(self):
        self.raw[self.hot+50:self.hot+60,1]=0.
        self.assertNotIn('local_peak_dip',self.run_preview())

    def test_unrelated_existing_peak_still_monitored_separately(self):
        self.raw[165*g.STEP,0]=1.
        result=self.run_preview()
        self.assertEqual(result['added_full_scale_samples'],0)
        self.assertEqual(len(self.rows),3)
        self.assertEqual(result['status'],'review')

    def test_failed_complete_recheck_keeps_the_pre_dip_plan(self):
        def bad(job,rows,a,b):
            data=self.preview(job,rows,a,b)
            if len(rows)>1:
                data[self.hot+55,1]=.015
            return data
        result=self.run_preview(bad)
        self.assertGreater(result['added_full_scale_samples'],0)
        self.assertEqual(len(self.rows),1)
        self.assertNotIn('local_peak_dip',self.cue['normalization'])

    def test_meter_failure_or_a_disappearing_cue_keeps_the_warning(self):
        with patch('music_gain.music_peak_envelope',return_value=dict(p85_dbfs=-60.)):
            result=self.run_preview()
        self.assertNotIn('local_peak_dip',result)
        self.assertEqual(result['status'],'review')
        self.assertEqual(len(self.rows),1)

    def test_never_swallow_user_cancellation(self):
        with patch('music_gain.music_peak_envelope',side_effect=CancelledError('stop')):
            self.assertRaises(CancelledError,self.run_preview)
        self.assertEqual(len(self.rows),1)

    def prepare_tail(self):
        self.raw.fill(0)
        self.raw[179*g.STEP+10:179*g.STEP+39,1]=.988
        self.job['_score_tail_lanes']=True
        self.cue['score_kind']='reveal'
        self.cue['closing_fade']=deepcopy(self.row['closing_fade'])

    def test_one_local_end_ramp_keeps_the_source_and_closing_fade(self):
        self.prepare_tail()
        result=self.run_preview()
        self.assertEqual(result['added_full_scale_samples'],0)
        self.assertEqual(result['status'],'checked')
        self.assertEqual(len(self.rows),2)
        left,right=self.rows
        self.assertEqual(left['transition_out'],right['transition_in'])
        self.assertEqual(len(checked_transitions([_window(row) for row in self.rows],'配乐')),1)
        self.assertNotIn('ending_music',left)
        self.assertNotIn('closing_fade',left)
        self.assertTrue(right['ending_music'])
        self.assertEqual(right['closing_fade'],dict(start_frame=190,end_frame=200))
        self.assertEqual(right['native_fades']['fade_out'],10)
        self.assertEqual(right['source_out_s'],15.5)
        self.assertAlmostEqual(right['source_in_s']-right['record_start_s'],7.5)
        self.assertAlmostEqual(left['source_out_s']-left['record_length_frames']/25,7.5)
        self.assertGreater(left['gain_db'],right['gain_db'])
        self.assertLessEqual(result['tail_reserve']['drop_db'],24)
        self.assertEqual(len(self.plan['cues']),1)
        self.assertEqual(self.plan['cues'][0]['score_kind'],'reveal')
        self.assertEqual(result['tail_reserve']['prior_added_samples'],29)

    def test_fifteen_frame_source_burst_still_has_one_frame_of_padding(self):
        self.raw[self.hot+7*g.STEP+8,1]=.999
        self.raw[self.hot+14*g.STEP+8,1]=.999
        result=self.run_preview()
        self.assertEqual(result['added_full_scale_samples'],0)
        self.assertEqual(len(self.rows),3)
        self.assertEqual(self.rows[1]['record_length_frames'],17)

    def test_padding_does_not_extend_the_maximum_burst_duration(self):
        self.raw[self.hot+7*g.STEP+8,1]=.999
        self.raw[self.hot+15*g.STEP+8,1]=.999
        self.assertNotIn('local_peak_dip',self.run_preview())
        self.assertEqual(len(self.rows),1)

    def test_safe_near_limit_elsewhere_does_not_block_tail_help(self):
        self.prepare_tail()
        self.raw[50*g.STEP+8,0]=.958
        result=self.run_preview()
        self.assertEqual(result['added_full_scale_samples'],0)
        self.assertIn('tail_reserve',result)
        self.assertEqual(len(self.rows),2)
        self.assertGreater(result['after_dbfs'],-.05)

    def test_recheck_rejects_a_new_near_limit_peak_away_from_the_ramp(self):
        self.prepare_tail()
        self.raw[50*g.STEP+8,0]=.945
        def unexpected(job,rows,a,b):
            data=self.preview(job,rows,a,b)
            if len(rows)==2:
                data[50*g.STEP+8,0]=.054
            return data
        result=self.run_preview(unexpected)
        self.assertNotIn('tail_reserve',result)
        self.assertEqual(len(self.rows),1)

    def test_no_new_overlap_when_a_track_is_unavailable(self):
        self.prepare_tail()
        self.job['_score_tail_lanes']=False
        self.assertNotIn('tail_reserve',self.run_preview())
        self.assertEqual(len(self.rows),1)

    def test_no_tail_ramp_for_earlier_bursts(self):
        self.prepare_tail()
        self.raw[148*g.STEP,0]=.99
        self.assertNotIn('tail_reserve',self.run_preview())

    def test_no_ramp_on_measured_beat_or_protected_end(self):
        self.prepare_tail()
        self.cue['excerpt_selection']['bpm_confidence']=.69
        self.assertNotIn('tail_reserve',self.run_preview())
        self.cue['excerpt_selection']['bpm_confidence']=0.
        self.cue['closing_fade_reason']='explicit'
        self.assertNotIn('tail_reserve',self.run_preview())

    def test_no_level_change_when_quieter_layer_still_overloads(self):
        self.prepare_tail()
        self.raw[179*g.STEP+16,1]=.9999
        self.assertNotIn('tail_reserve',self.run_preview())
        self.assertEqual(len(self.rows),1)

    def test_recheck_after_tail_ramp_is_mandatory(self):
        self.prepare_tail()
        def unexpected(job,rows,a,b):
            data=self.preview(job,rows,a,b)
            if len(rows)==2:
                data[179*g.STEP+13,1]=.1
            return data
        result=self.run_preview(unexpected)
        self.assertEqual(result['status'],'review')
        self.assertNotIn('tail_reserve',result)
        self.assertEqual(len(self.rows),1)

    def test_cancel_during_second_meter_pass_aborts(self):
        self.prepare_tail()
        with patch('music_gain.music_peak_envelope',side_effect=CancelledError('stop')):
            self.assertRaises(CancelledError,self.run_preview)
        self.assertEqual(len(self.rows),1)


if __name__=='__main__':
    unittest.main()
