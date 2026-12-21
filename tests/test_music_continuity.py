import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from music_arrangement import continuous_windows,script_music_pauses
from music_passage import audible_passage,extend_passage,measured_accent,overlap_meter
from music_score import _timeline_music,render_music,write_cue
from music_sections import LABELS


def section(a,b,kind,scored=True):
    return dict(start_frame=a,end_frame=b,kind=kind,score_kind=kind,intensity=2,score=scored,carry=True,
                scene='客厅',phase='',trigger_line=1,reason='剧本依据',label=kind,arc='steady')


def stem(window,name):
    return dict(window=window,start=window['start_frame'],end=window['end_frame'],
                render_start=window['render_start'],render_end=window['render_end'],target=Path(name+'.wav'),
                row=dict(path=Path(name+'.mp3')),identity={},match=dict(start_s=5.),
                level=dict(source_passage_frames=window['render_end']-window['render_start']))


class ContinuousMusicTests(unittest.TestCase):
    def test_old_neutral_holds_remain_with_the_same_dark_underscore(self):
        spans = [section(0,616,'warmth'),section(616,899,'suspense'),section(899,1099,'neutral',False),
                 section(1099,1229,'suspense'),section(1229,1459,'neutral',False),section(1459,2180,'suspense')]
        windows = continuous_windows(spans,[],32)
        self.assertEqual([(w['kind'],w['render_start'],w['render_end']) for w in windows],
                         [('warmth',0,631),('suspense',601,2212)])
        self.assertEqual(windows[1]['section_indexes'],[1,2,3,4,5])
        neutral = [s for s in windows[1]['section_shape'] if s['kind']=='neutral']
        self.assertEqual(sum(s['end_offset_frame']-s['start_offset_frame'] for s in neutral),430)

    def test_native_fade_pairs_span_the_real_overlap_and_only_the_tail_fades_out(self):
        spans = [section(0,882,'argument'),section(882,1923,'menace')]
        windows = continuous_windows(spans,[],32)
        stems = [stem(w,str(i)) for i,w in enumerate(windows)]
        with patch('music_passage.overlap_meter',return_value={'true_peak_dbtp':-11.}):
            cues,audio,joins = _timeline_music({'ffmpeg':'meter'},None,stems,spans,LABELS,{},[],1955)
        self.assertEqual([(round(c['start_s']*25),round(c['end_s']*25)) for c in audio],[(0,897),(867,1955)])
        self.assertEqual([(r['source_in_s'],r['source_out_s']) for r in audio],[(0.,35.88),(0.,43.52)])
        self.assertEqual(cues[0]['native_fades'],dict(fade_in=0,fade_out=30))
        self.assertEqual(cues[1]['native_fades'],dict(fade_in=30,fade_out=18))
        self.assertEqual(cues[1]['closing_fade'],dict(start_frame=1937,end_frame=1955))
        self.assertEqual(cues[0]['transition_out'],audio[1]['transition_in'])
        self.assertEqual(joins[0]['dramatic_frame'],882)

    def test_only_timed_script_stop_can_leave_room_silent_and_it_is_capped(self):
        script = [dict(text='把音乐停下',action_before='对方喊了一声住手，现场鸦雀无声。'),
                  dict(action_before='配乐骤然停止，留白八秒。'),dict(action_after='他关掉手机里的音乐。'),
                  dict(action_after='不要停止配乐。')]
        subtitles = [dict(line=i+1,start_s=i*10.,end_s=i*10.+1.) for i in range(4)]
        pauses = script_music_pauses(script,subtitles,1000)
        self.assertEqual([(s['start_frame'],s['end_frame'],s['trigger_line']) for s in pauses],[(250,375,2)])

    def test_verified_source_intervals_split_one_wav_with_correct_native_offsets(self):
        spans = [section(0,300,'neutral',False)]
        [window] = continuous_windows(spans,[],32)
        with patch('music_sections.plan_sections',return_value=(spans,{})),patch('music_score._choose_stem',
                side_effect=lambda job,work,w,*args: stem(w,'take')):
            report = dict(warnings=[])
            audio = render_music(dict(music_candidates=[dict(path='take.mp3')]),'.',[],[],300,report,
                                 retained_music=[dict(start_frame=30,end_frame=70,evidence='保留的定时原声'),
                                                  dict(start_frame=90,end_frame=110,evidence='')],originals=False)
        self.assertEqual([(x['record_start_s'],x['source_in_s'],x['source_out_s']) for x in audio],
                         [(0.,0.,1.2),(2.8,2.8,332/25)])
        plan = report['music_plan']
        self.assertEqual((plan['version'],plan['song_count'],plan['coverage']['uncovered_frames']),(3,1,0))
        self.assertEqual((plan['coverage']['retained_music_frames'],plan['coverage']['new_music_frames']),(40,292))
        self.assertFalse(plan['pauses'])

    def test_same_song_loop_references_original_ranges_through_tail(self):
        spans=[section(0,300,'warmth')]
        [window]=continuous_windows(spans,[],32)
        current=stem(window,'complete-recording')
        current['level'].update(source_passage_frames=150,
                               phrase_join=dict(start_frame=25,exit_frame=125,period_frames=100,overlap_frames=6))
        with patch('original_score.calibrate'):
            cues,rows,joins=_timeline_music({},None,[current],spans,LABELS,{},[],332,originals=True)
        self.assertEqual({Path(row['path']).name for row in rows},{'complete-recording.mp3'})
        self.assertEqual({row['music_reference'] for row in rows},{'original'})
        self.assertEqual(len(rows),3)
        self.assertEqual([(j['start_frame'],j['end_frame']) for j in joins],[(125,131),(225,231)])
        self.assertEqual(rows[1]['source_in_s'],6.)
        self.assertEqual(rows[0]['transition_out'],rows[1]['transition_in'])
        self.assertEqual(rows[-1]['closing_fade'],dict(start_frame=314,end_frame=332))
        self.assertEqual(rows[-1]['native_fades'],dict(fade_in=6,fade_out=18))
        self.assertEqual(cues[-1]['native_fades'],dict(fade_in=0,fade_out=18))
        self.assertEqual(cues[-1]['closing_fade'],rows[-1]['closing_fade'])
        self.assertEqual(cues[-1]['library_passages'][-1],
                         dict(start_frame=225,end_frame=332,source_in_s=6.,source_out_s=10.28))
        self.assertEqual(cues[-1]['library_passages'][-1]['source_out_s'],rows[-1]['source_out_s'])

    def test_short_tail_records_that_no_previous_source_handle_reaches_the_end(self):
        spans=[section(0,300,'warmth')]
        [window]=continuous_windows(spans,[],32)
        current=stem(window,'limited-recording')
        current['level'].update(source_passage_frames=131,
                               phrase_join=dict(start_frame=25,exit_frame=125,period_frames=100,overlap_frames=6))
        with patch('original_score.calibrate'):
            cues,rows,_=_timeline_music({},None,[current],spans,LABELS,{},[],332,originals=True)
        self.assertEqual(rows[-1]['closing_fade'],dict(start_frame=331,end_frame=332))
        self.assertEqual(cues[-1]['native_fades']['fade_out'],1)
        reason=cues[-1]['closing_fade_reason']
        self.assertEqual(rows[-1]['closing_fade_reason'],reason)
        self.assertEqual((reason['requested_frames'],reason['available_frames']),(18,1))
        self.assertEqual(reason['handles'][1],dict(start_frame=225,verified_end_frame=331,fade_out_frames=0))

    def test_handoff_removes_an_edge_loop_that_would_consume_the_entire_crossfade(self):
        spans=[section(0,200,'warmth'),section(200,450,'argument')]
        left,right=[stem(w,str(i)) for i,w in enumerate(continuous_windows(spans,[],32))]
        left['render_end'],right['render_start']=202,199
        left['level'].update(source_passage_frames=210,
                             phrase_join=dict(start_frame=25,exit_frame=199,period_frames=174,overlap_frames=6))
        right['level']['source_passage_frames']=283
        with patch('original_score.calibrate'):
            cues,rows,joins=_timeline_music({},None,[left,right],spans,LABELS,{},[],482,originals=True)
        [change]=joins
        self.assertEqual((change['kind'],change['start_frame'],change['end_frame']),('crossfade',199,202))
        self.assertIsNone(change['measured_beat'])
        self.assertEqual(rows[0]['transition_out'],rows[1]['transition_in'])
        self.assertEqual((rows[0]['native_fades']['fade_out'],rows[1]['native_fades']['fade_in']),(3,3))
        self.assertEqual(cues[0]['library_passages'],[dict(start_frame=0,end_frame=202,source_in_s=5.,source_out_s=13.08)])

    def test_handoff_fails_when_a_selected_original_has_no_verified_overlap(self):
        spans=[section(0,200,'warmth'),section(200,450,'argument')]
        left,right=[stem(w,str(i)) for i,w in enumerate(continuous_windows(spans,[],32))]
        left['level']['source_passage_frames']=184
        with patch('original_score.calibrate'),self.assertRaisesRegex(ValueError,'第 200 帧.*交叉淡化'):
            _timeline_music({},None,[left,right],spans,LABELS,{},[],482,originals=True)

    def test_handoff_uses_available_pause_fade_when_music_resumes_just_before_a_loop(self):
        spans=[section(0,302,'warmth'),section(302,587,'argument')]
        left,right=[stem(w,str(i)) for i,w in enumerate(continuous_windows(spans,[],32))]
        left['level'].update(source_passage_frames=96,
                             phrase_join=dict(start_frame=21,exit_frame=82,period_frames=61,overlap_frames=6))
        with patch('original_score.calibrate'):
            cues,_,joins=_timeline_music({},None,[left,right],spans,LABELS,{},[(250,263)],619,originals=True)
        self.assertEqual(cues[1]['native_fades'],dict(fade_in=2,fade_out=30))
        change=next(row for row in joins if row.get('dramatic_frame')==302)
        self.assertEqual((change['kind'],change['start_frame'],change['end_frame']),('crossfade',287,317))

    def test_two_frame_island_uses_one_available_handle(self):
        spans = [section(0,200,'warmth'),section(200,450,'argument')]
        stems = [stem(w,str(i)) for i,w in enumerate(continuous_windows(spans,[],32))]
        cues,_,joins = _timeline_music({},None,stems,spans,LABELS,{},[(0,199),(201,482)],482)
        self.assertEqual([(round(x['start_s']*25),round(x['end_s']*25)) for x in cues],[(199,201)])
        self.assertFalse(joins)

    def test_no_qualified_candidate_records_the_real_gap_including_freeze(self):
        report = dict(warnings=[])
        audio = render_music({},'.',[],[],120,report)
        self.assertFalse(audio)
        plan = report['music_plan']
        self.assertEqual((plan['status'],plan['coverage']['uncovered_frames']),('unavailable',152))
        self.assertEqual((plan['unscored_beats'][0]['start_frame'],plan['unscored_beats'][0]['end_frame']),(0,152))
        self.assertTrue(plan['exception'])

    def test_long_interior_digital_silence_and_silent_edges_fail(self):
        constant = np.full((150*1920,2),.15,dtype=np.float32)
        signal = constant.copy()
        signal[70*1920:91*1920] = 0.
        with self.assertRaisesRegex(ValueError,'21 帧'):
            audible_passage(signal)
        signal = constant.copy()
        signal[-4*1920:] = 0.
        with self.assertRaisesRegex(ValueError,'4 帧'):
            audible_passage(signal)
        extended,loop = extend_passage(constant,410,bpm=120)
        self.assertEqual(loop['period_frames']%50,0)
        self.assertAlmostEqual(float(extended.min()),.15,places=6)
        self.assertEqual(audible_passage(extended)['longest_quiet_frames'],0)

    def test_beat_cut_uses_an_observed_strong_pulse_and_the_exact_drama_frame(self):
        spans = [section(0,200,'warmth'),section(200,450,'argument')]
        stems = [stem(w,str(i)) for i,w in enumerate(continuous_windows(spans,[],32))]
        onsets = np.zeros(1400)
        onsets[10::50] = .55
        onsets[160::200] = 1.
        profile = dict(low_onset_series=onsets.tolist(),pulse_hop_seconds=.01,pulse_origin_seconds=0.)
        marks = dict(beat_cut_candidates=[dict(frame=200,model='Qwen4',evidence='当面摔下证据')])
        with patch('music_features.analyze',return_value=profile),patch('music_passage.overlap_meter',return_value={}) as meter:
            cues,_,joins = _timeline_music({'ffmpeg':'meter'},None,stems,spans,LABELS,marks,[],482)
            self.assertEqual((joins[0]['kind'],joins[0]['anchor_frame']),('beat_cut',200))
            self.assertEqual(cues[0]['native_fades']['fade_out'],0)
            self.assertEqual(cues[1]['native_fades']['fade_in'],0)
            self.assertEqual(joins[0]['measured_beat']['offset_frames'],0)
            meter.assert_not_called()
            self.assertIsNone(measured_accent(profile,5.2,15,200,185,215))
            flat_pulse = np.minimum(onsets,.55)
            self.assertIsNone(measured_accent(dict(profile,low_onset_series=flat_pulse.tolist()),5.,15,200,185,215))
            _,_,without_model = _timeline_music({'ffmpeg':'meter'},None,stems,spans,LABELS,{},[],482)
            self.assertEqual(without_model[0]['kind'],'crossfade')
            with patch('music_features.analyze',return_value=dict(profile,low_onset_series=[0.]*1400)):
                _,_,without_pulse = _timeline_music({'ffmpeg':'meter'},None,stems,spans,LABELS,marks,[],482)
                self.assertEqual(without_pulse[0]['kind'],'crossfade')

    def test_native_stems_preserve_edges_and_legacy_wav_still_contains_its_fades(self):
        signal = np.full((50*1920,2),.18,dtype=np.float32)
        def exact(data,**kwargs):
            return data,{}
        with TemporaryDirectory() as temp,patch('music_score.decode',return_value=signal),patch(
                'music_gain.finalize_metered_music',side_effect=exact),patch('music_gain.measure_audio',
                return_value=dict(true_peak_dbtp=-14.)):
            root = Path(temp)
            original = root/'source.wav'
            original.touch()
            job = dict(ffmpeg=str(original),evidence_cache=str(root/'cache'/'local'))
            for native in (False,True):
                target = root/f'{native}.wav'
                level = {}
                write_cue(job,original,target,0,50,native=native,level_receipt=level)
                readback,_ = sf.read(target)
                if native:
                    np.testing.assert_allclose(readback[[0,-1]],.18,atol=1e-6)
                    self.assertFalse(level['fades_baked'])
                else:
                    self.assertTrue(np.max(np.abs(readback[[0,-1]]))<1e-6)

    def test_overlap_meter_corrects_a_strong_polarity_null_only_on_the_work_copy(self):
        with TemporaryDirectory() as temp,patch('music_gain.measure_audio',side_effect=lambda data,**kw:
                dict(true_peak_dbtp=round(20*np.log10(np.max(np.abs(data))),2))):
            root = Path(temp)
            size = 30*1920
            source = .20*np.sin(2*np.pi*200*np.arange(size)/48000)
            for name,sign in (('a',1),('b',-1)):
                sf.write(root/(name+'.wav'),np.column_stack((source,source))*sign,48000,subtype='PCM_24')
            outgoing,incoming = [dict(path=str(root/(name+'.wav')),source_in_s=0.,start_s=0.) for name in ('a','b')]
            evidence = overlap_meter(outgoing,incoming,0,30,'meter')
            self.assertTrue(evidence['incoming_polarity_inverted'])
            self.assertAlmostEqual(evidence['true_peak_dbtp'],-13.98,places=2)
            self.assertAlmostEqual(evidence['reference_midpoint_dbfs'],evidence['midpoint_rms_dbfs'],places=3)


if __name__=='__main__':
    unittest.main()
