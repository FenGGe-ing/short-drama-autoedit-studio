"""Positive and negative controls for continuing a song and deliberate silence."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from audio_track_contract import checked_transitions
from music_arrangement import continuous_windows
from music_match import match_continuation
from music_turn import reveal_pauses,turn_context
from music_score import _timeline_music,render_music
from music_sections import LABELS
from tests.test_music_continuity import section,stem


def profile(*,gap=False,phase=0,new_period=50,active=False,metre=True):
    rows=[]
    for i in range(60):
        silent=gap and 22<=i<30
        rows.append(dict(at=i/2,duration=.5,rms_db=-120 if silent else -21,
                         activity=(.68 if active and i>=20 else .41) if active else .21,
                         brightness=.107,bass=.4,bass_floor=.23,speech_band=.1,entropy=.45,flux=.7,
                         attack_rate=1.,attack_strength=.38,layered_rate=.14,low_motion=.04))
    onsets=[0.]*3000
    if metre:
        for t in [*range(0,1100 if gap else 3000,50),*(range(1500+phase,3000,new_period) if gap else [])]:
            onsets[t]=.7
    return dict(analyzed_seconds=30.,truncated=False,windows=rows,pulse_hop_seconds=.01,
                pulse_origin_seconds=0.,low_onset_series=onsets)


def evaluate_turn(data,*,stronger=False,used=()):
    kind='argument' if stronger else 'warmth'
    parts=[section(0,250,kind),dict(section(250,500,kind),intensity=3 if stronger else 2,scene='庭院')]
    left,right=continuous_windows(parts,[],0)
    outgoing=stem(left,'recording')
    outgoing['match']['start_s']=0.
    turn=turn_context(outgoing,right,[outgoing])
    turn['used'].extend(used)
    with patch('music_match.analyze',return_value=data):
        return match_continuation({},Path('recording.mp3'),(right['render_end']-right['render_start'])/25,
                                  right,'.',description='',turn=turn)


class SongContinuationTests(unittest.TestCase):
    def test_continuous_source_is_first_choice_and_never_borrows_a_generic_alternate(self):
        match=evaluate_turn(profile())
        self.assertTrue(match['appropriate'],match['reason'])
        self.assertEqual(match['start_s'],9.4)
        self.assertEqual(match['same_recording']['method'],'continuous_source')
        self.assertFalse(match['alternatives'])

    def test_swell_must_be_audible_even_on_a_compatible_track(self):
        rejected=evaluate_turn(profile(),stronger=True)
        self.assertFalse(rejected['appropriate'])
        accepted=evaluate_turn(profile(active=True),stronger=True)
        self.assertTrue(accepted['appropriate'],accepted['reason'])
        self.assertGreater(accepted['same_recording']['drive_change'],.055)

    def test_realign_the_actual_pulse_and_do_not_recycle_a_used_source_range(self):
        match=evaluate_turn(profile(gap=True,phase=17))
        self.assertTrue(match['appropriate'],match['reason'])
        detail=match['same_recording']
        self.assertEqual(detail['method'],'pulse_aligned')
        self.assertGreaterEqual(match['start_s'],15.)
        self.assertLessEqual(detail['phase_error_s'],.04)
        self.assertAlmostEqual(detail['next_source_s'],match['start_s']+.60)
        self.assertFalse(evaluate_turn(profile(gap=True),used=[(14.,30.)])['appropriate'])
        self.assertFalse(evaluate_turn(profile(),used=[(14.,30.)])['appropriate'])

    def test_a_switch_can_use_observed_shared_pulses_but_keeps_the_story_anchor(self):
        parts=[section(0,250,'warmth'),dict(section(250,500,'argument'),scene='楼外')]
        def rendered(incoming):
            left,right=[stem(w,str(i)) for i,w in enumerate(continuous_windows(parts,[],0))]
            left['match'].update(bpm=120.,bpm_confidence=.93,start_s=0.)
            right['match'].update(bpm=120.,bpm_confidence=.93,start_s=8.9)
            with patch('music_features.analyze',side_effect=[profile(),incoming]),patch('original_score.calibrate'):
                _,rows,joins=_timeline_music({},None,[left,right],parts,LABELS,{},[],500,originals=True)
            self.assertEqual(rows[0]['transition_out'],rows[1]['transition_in'])
            return joins[0]
        locked=rendered(profile())
        self.assertEqual((locked['kind'],locked['anchor_frame']),('crossfade',250))
        self.assertEqual((locked['start_frame'],locked['end_frame']),(238,262))
        self.assertIn('pulse_alignment',locked)
        shifted=profile()
        shifted['pulse_origin_seconds']=.19
        ordinary=rendered(shifted)
        self.assertEqual((ordinary['start_frame'],ordinary['end_frame']),(235,265))
        self.assertNotIn('pulse_alignment',ordinary)

    def test_incompatible_tempos_do_not_become_a_beat_cut(self):
        self.assertFalse(evaluate_turn(profile(gap=True,new_period=39))['appropriate'])
        unmetered=evaluate_turn(profile(gap=True,metre=False))
        self.assertTrue(unmetered['appropriate'],unmetered['reason'])
        self.assertEqual(unmetered['same_recording']['method'],'quiet_crossfade')

    def render(self,parts,*,cues=(),lines=(),unavailable=False,retained=(),picture=(),spots=None):
        report=dict(warnings=[],editorial_sound_spots=spots or {})
        def choose(job,work,w,order,catalog,number,label,attempts):
            chosen=stem(w,'song'+str(number))
            chosen['match']=dict(start_s=0.)
            chosen['row'].update(description='',previous=False,explicit=False)
            return chosen
        def verify(job,work,w,row,match,target,voices):
            if unavailable:
                raise ValueError('拟用乐段的人声突出')
            return dict(stem(w,row['path'].stem),match=match,row=row,identity={})
        job=dict(music_candidates=[dict(path='song1.mp3'),dict(path='song2.mp3')])
        with TemporaryDirectory() as folder,patch('music_sections.plan_sections',return_value=(parts,{})), \
                patch('music_score._choose_stem',side_effect=choose) as select, \
                patch('music_score._try_stem',side_effect=verify) as verify_span, \
                patch('music_match.analyze',return_value=profile()),patch('original_score.calibrate'):
            rows=render_music(job,folder,lines,cues,parts[-1]['end_frame'],report,
                              retained_music=retained,picture=picture)
        checked_transitions([dict(r,start_frame=round(r['record_start_s']*25),
                                end_frame=round(r['record_start_s']*25)+r['record_length_frames']) for r in rows],'配乐')
        return report['music_plan'],rows,select.call_count,verify_span.call_count

    def test_a_related_mood_can_cross_a_real_location_cut(self):
        parts=[section(0,250,'warmth'),dict(section(250,500,'warmth'),scene='庭院')]
        plan,rows,n,checked=self.render(parts)
        self.assertEqual((n,checked),(1,1))
        self.assertFalse(plan['song_changes'])
        self.assertEqual(plan['song_count'],1)
        self.assertEqual(plan['narrative_analysis']['continued_turns'][0]['frame'],250)
        self.assertTrue(plan['transitions'][0]['same_recording'])
        self.assertEqual([r['source_in_s'] for r in rows],[0.,9.4])
        self.assertEqual(rows[0]['transition_out'],rows[1]['transition_in'])
        self.assertEqual(plan['coverage']['uncovered_frames'],0)

    def test_failed_voice_recheck_restores_the_real_change(self):
        parts=[section(0,250,'warmth'),dict(section(250,500,'warmth'),scene='庭院')]
        plan,rows,n,checked=self.render(parts,unavailable=True)
        self.assertEqual((n,checked),(2,1))
        self.assertNotEqual(rows[0]['path'],rows[1]['path'])
        self.assertEqual(plan['song_changes'][0]['frame'],250)
        self.assertIn('人声',plan['selection_notes'][0]['reason'])

    def test_hard_time_reset_and_decisive_reversal_keep_their_own_cues(self):
        for second in (dict(section(250,500,'warmth'),scene='病房｜回忆'),
                       dict(section(250,500,'reveal'),intensity=3,phase='discovery'),
                       dict(section(250,500,'danger'),phase='present_risk')):
            plan,rows,n,checked=self.render([section(0,250,'warmth'),second])
            self.assertEqual((n,checked),(2,0))
            self.assertNotEqual(rows[0]['path'],rows[1]['path'])
            self.assertEqual(plan['song_changes'][0]['frame'],250)
        picture=[dict(path='scene',record_start_s=a/25,record_length_frames=250,source_fps=25,
                      source_in_s=a/25,source_out_s=(a+250)/25) for a in (0,250)]
        spot=dict(effect='visual_transition',frame=250,evidence='time_change')
        plan,_,n,_=self.render([section(0,500,'warmth')],picture=picture,spots=dict(events=[spot]))
        self.assertEqual(n,2)
        self.assertEqual(plan['song_changes'][0]['frame'],250)
        plan,_,n,_=self.render([section(0,500,'warmth')],picture=picture,
                               spots=dict(events=[spot],rejected_scene_cuts=[250]))
        self.assertEqual(n,1)
        self.assertFalse(plan['song_changes'])

    def test_carry_is_respected_for_a_reaction_but_reconsidered_for_a_sustained_reversal(self):
        second=dict(section(500,900,'argument'),decision_source='local_model',music_treatment='carry',
                    timing=dict(basis='speech'),intensity=3,evidence_type='D',evidence='今天必须说清楚')
        opening=section(0,500,'warmth')
        for overrides,count in (({},2),({'evidence':'啊'},1),({'evidence_type':'V'},1),
                                ({'timing':dict(basis='caption_context')},1),({'end_frame':630},1)):
            windows=continuous_windows([opening,dict(second,**overrides)],[],0)
            self.assertEqual(len(windows),count)

    def test_a_quiet_opening_and_the_main_dispute_have_a_single_developing_cue(self):
        opening=section(0,270,'neutral',False)
        main=dict(section(270,1000,'argument'),intensity=1,music_treatment='carry')
        [cue]=continuous_windows([opening,main],[],0)
        self.assertEqual((cue['kind'],cue['arc'],cue['start_frame']),('argument','build',0))

    def test_major_reveal_leaves_only_the_confirmed_reaction_gap(self):
        disclosure=dict(section(200,400,'reveal',False),intensity=3,trigger_line=1,decision_source='local_model',
                        evidence_type='D',evidence='货单上的日期是假的',timing=dict(basis='speech'),music_treatment='room')
        parts=[section(0,200,'suspense'),disclosure]
        cues=[dict(line=i+1,text=words,start_s=a/25,end_s=b/25,speech_start_frame=a,speech_end_frame=b)
              for i,(a,b,words) in enumerate(((200,240,disclosure['evidence']),(255,300,'再查一遍')))]
        lines=[dict(text=c['text']) for c in cues]
        plan,rows,_,_=self.render(parts,cues=cues,lines=lines)
        self.assertEqual([p['kind'] for p in plan['pauses']],['reveal_pause'])
        self.assertEqual([round(r['record_start_s']*25) for r in rows],[0,255])
        self.assertEqual(rows[0]['record_length_frames'],240)
        self.assertEqual((plan['coverage']['reveal_pause_frames'],plan['coverage']['script_pause_frames'],
                          plan['coverage']['uncovered_frames']),(15,0,0))
        self.assertFalse(plan['song_changes'])
        for changed in (dict(intensity=1),dict(music_treatment='carry'),dict(evidence_type='C'),
                        dict(evidence='另外一件事'),dict(timing=dict(basis='caption_context'))):
            self.assertFalse(reveal_pauses([dict(disclosure,**changed)],lines,cues,400,[]))
        for altered in ([dict(cues[0],evidence='caption_only'),cues[1]],
                        [cues[0],dict(cues[1],speech_start_frame=241)],
                        [cues[0],dict(cues[1],speech_start_frame=228)]):
            self.assertFalse(reveal_pauses(parts,lines,altered,400,[]))
        self.assertFalse(reveal_pauses(parts,lines,cues,400,[(242,261)]))
        lines[0]['action_after']='背景音乐继续'
        self.assertFalse(reveal_pauses(parts,lines,cues,400,[]))


if __name__=='__main__':
    unittest.main()
