"""Grounded reserves, source-first placement and the audible beginning of a linked ending."""
from pathlib import Path
from shutil import which
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import editorial_audio as audio
from audio_track_contract import new_plan
from isolation_sound import resolve_isolated_effects
from original_effect import selected_preview
from sfx_guide import VARIANTS
from sfx_rhythm import distinct_events
from sfx_spacing import _tail_onset, prop_tap, protected_ranges, protected_window, tail_protection


RATE=48000
STEP=RATE//25
FFMPEG=which('ffmpeg')


def proposal(at,kind='shock_line',family='hit',strength=2,**fields):
    row=dict(id=f'C{at}',beat=f'event{at}',kind='speech' if family=='hit' else 'picture',
             frame=at,line=at,scene='门厅',effect=kind,family=family,strength=strength,
             quote=f'事件{at}',proof=f'证据{at}',reason='已核实')
    row.update(fields)
    return row


def turn(at,**fields):
    return proposal(at,'key_line',script_link=dict(relation='payoff',feeling='反转'),**fields)


def prop(at,**fields):
    return proposal(at,'clue_ding','ding',**fields)


class GroundedReserves(unittest.TestCase):
    def test_turn_can_come_before_or_after_a_louder_echo(self):
        for a,b in ((110,174),(174,110)):
            principal=turn(a)
            other=proposal(b,strength=3)
            reserve=[]
            self.assertEqual(distinct_events([other,principal],standby=reserve),[principal])
            self.assertEqual(reserve[0]['blocked_by']['id'],principal['id'])
        impact=proposal(90,'reaction_turn','whoosh_hit',evidence='impact',
                        quote='',proof='玻璃突然砸碎')
        self.assertEqual(distinct_events([proposal(145),impact]),[impact])

    def test_same_word_can_be_a_request_and_later_an_actual_reversal(self):
        first=proposal(100,quote='交接',proof='明天交接')
        transfer=turn(244,quote='交接',proof='当场签字完成交接')
        same=dict(transfer,id='again',frame=255,beat='again')
        reserve=[]
        self.assertEqual(distinct_events([transfer,same,first],standby=reserve),[first,transfer])
        self.assertEqual(reserve,[])
        # A different camera or a stronger repeat cannot earn a second slot.
        self.assertEqual(distinct_events([first,dict(first,id='r',frame=238,beat='r')]),[first])

    def test_present_order_outranks_a_threat_or_an_insult_in_either_order(self):
        for a,b in ((80,145),(145,80)):
            now=proposal(a,'pressure_hit',quote='冻结账户',proof='主管下令立刻冻结账户')
            threat=proposal(b,'pressure_hit',strength=3,quote='开除',proof='你再迟到我就开除你')
            insult=proposal(b,'pressure_hit',strength=3,quote='废物',proof='你这个废物')
            self.assertEqual(distinct_events([threat,now]),[now])
            self.assertEqual(distinct_events([insult,now]),[now])

    def test_silent_reaction_needs_comparison_frames_and_an_actual_dialogue_gap(self):
        context=dict(visual_change=dict(mean=14.,area=.23))
        reaction=proposal(150,'reaction_turn','whoosh_hit',proof='她猛然转身瞪大双眼',
                          quote='',comparison=True,_support=context)
        setup=proposal(103,'key_line',strength=1)
        marked=[dict(frame=102,end=130),dict(frame=173,end=180)]
        result,=distinct_events([reaction,setup],speech=marked)
        self.assertTrue(result['reaction_in_gap'])
        self.assertEqual(distinct_events([reaction,setup],speech=[dict(frame=99,end=157)]),[setup])
        still=dict(reaction,_support=dict(visual_change=dict(mean=.1,area=.001)))
        self.assertEqual(distinct_events([still,setup],speech=marked),[setup])
        action=dict(reaction,family='hit',proof='花瓶掉落砸碎')
        self.assertTrue(distinct_events([action,setup])[0]['action_change'])

    def test_claimed_key_word_inside_a_routine_question_does_not_reenter_as_a_reserve(self):
        q=proposal(60,quote='原因',proof='什么原因',_support={'heard':'什么情况','words':'什么情况'})
        answer=turn(95)
        reserve=[]
        rejected=[]
        self.assertEqual(distinct_events([q,answer],rejected,standby=reserve),[answer])
        self.assertFalse(reserve)
        self.assertIn('追问',rejected[0]['reason'])

    def test_grounded_prop_can_deliver_reversal_but_new_source_or_new_subject_cannot_borrow_it(self):
        visible=prop(170,source='view.mov',line=8,comparison=True,quote='钥匙盒',proof='打开钥匙盒')
        reply=turn(175,source='view.mov',line=8,quote='是钥匙')
        reserve=[]
        selected,=distinct_events([reply,visible],standby=reserve)
        self.assertEqual(selected['turn_cue']['id'],reply['id'])
        self.assertEqual(reserve[0]['frame'],175)
        for change in (dict(source='elsewhere.mov'),dict(line=10),dict(quote='票据'),dict(comparison=False)):
            self.assertEqual(distinct_events([reply,dict(visible,**change)]),[reply])

    def test_true_pair_voices_the_setup_lightly_without_raising_the_payoff(self):
        setup=proposal(42,'key_line',strength=3,line=1,
                       script_link=dict(relation='setup',episode=5,other_episode=5,other_line=7))
        payoff=proposal(360,'key_line',strength=2,line=7,
                        script_link=dict(relation='payoff',episode=5,other_episode=5,other_line=1))
        self.assertEqual(audio._strength(setup,[setup,payoff]),1)
        self.assertEqual(audio._strength(payoff,[setup,payoff]),2)
        self.assertEqual(audio._strength(setup,[setup,dict(payoff,line=8)]),3)


class ReconsiderAfterMeasurement(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work=Path(temp.name)
        self.job={'sfx_candidates':[]}
        self.rng=np.random.default_rng(438)

    def file(self,name,pcm=None,*,seconds=1.,register=True):
        if pcm is None:
            t=np.arange(round(RATE*seconds))/RATE
            pcm=(.12*self.rng.normal(size=len(t))+.2*np.sin(2*np.pi*75*t))*np.exp(-t*(5/seconds))
        path=self.work/name
        sf.write(path,pcm,RATE,format='WAV',subtype='PCM_24')
        if register:
            self.job['sfx_candidates'].append({'path':str(path)})
        return path

    def place(self,events,*,frames=950,tracks=(),dialogue=(),cues=(),plan=True):
        reserves=[]
        active=distinct_events(events,standby=reserves) if plan else events
        self.report={'editorial_sound_spots':{'events':active,'standby':reserves}}
        return audio.render_editorial(self.job,self.work,active,dialogue,tracks,[],frames,self.report,cues=cues)

    def test_later_turn_gets_only_copy_and_earlier_spot_can_take_a_distinct_recording(self):
        first=self.file('68 Dreamy Hit 4.mp3')
        events=[proposal(70,strength=1),turn(320)]
        effects,notes=self.place(events)
        self.assertEqual([x['attack_frame'] for x in effects],[320])
        self.assertIn('同一录音',notes[0]['reason'])
        alternative=self.file('Trailer Hit 24.wav')
        effects,_=self.place(events[::-1])
        self.assertEqual([(x['attack_frame'],x['path']) for x in effects],[(70,str(alternative)),(320,str(first))])

    def test_after_two_failures_try_next_recording_without_moving_either_anchor(self):
        first=self.file('68 Dreamy Hit 4.mp3')
        alias=self.file('Trailer Hit 06.wav',sf.read(first)[0])
        other=self.file('Trailer Hit 24.wav')
        effects,notes=self.place([proposal(40),turn(238)])
        self.assertEqual([x['attack_frame'] for x in effects],[40,238])
        self.assertEqual([x['path'] for x in effects],[str(other),str(first)])
        self.assertEqual({e['name'] for e in notes[0]['excluded_variants']},{first.name,alias.name})

    def test_volume_adjusted_and_renamed_copy_cannot_bypass_the_recording_interval(self):
        first=self.file('68 Dreamy Hit 4.mp3')
        pcm=sf.read(first)[0]
        self.file('Trailer Hit 06.wav',pcm*.55)
        effects,notes=self.place([proposal(70),turn(255)])
        self.assertEqual([e['attack_frame'] for e in effects],[255])
        self.assertTrue(any('波形' in x['reason'] for x in notes[0]['excluded_variants']))
        effects,_=self.place([proposal(70),turn(570)])
        self.assertEqual([e['attack_frame'] for e in effects],[70,570])

    def test_winner_cannot_be_placed_release_both_neighbors_not_a_repeated_or_weak_echo(self):
        self.file('68 Dreamy Hit 4.mp3')
        self.file('Trailer Hit 24.wav')
        self.job['_sfx_protected_ranges']=[(200,201)]
        left,right=proposal(132),proposal(267)
        failed=turn(200)
        echo=dict(failed,id='echo',frame=215)
        weak=proposal(220,'key_line',strength=1)
        effects,notes=self.place([right,weak,failed,echo,left])
        self.assertEqual([e['attack_frame'] for e in effects],[132,267])
        self.assertEqual([e['record_frame'] for e in notes],[132,200,267])
        self.assertEqual(self.report['editorial_sound_mix']['reconsidered'],2)
        self.assertEqual([e['blocked_by']['frame'] for e in notes if e.get('reconsidered')],[200,200])

    def test_if_a_prop_has_no_usable_chime_the_checked_reply_can_still_land(self):
        self.file('Trailer Hit 24.wav')
        visible=prop(210,source='a.mov',comparison=True,line=8,quote='书包',proof='掀开书包')
        spoken=turn(214,source='a.mov',line=8,quote='书包里',beat=visible['beat'],native_frame=257)
        effects,notes=self.place([visible,spoken])
        self.assertEqual([e['attack_frame'] for e in effects],[214])
        self.assertTrue(notes[1]['reconsidered'])
        catalogue=self.report['editorial_sound_spots']
        self.assertEqual({s['frame']:s['native_frame'] for s in catalogue['events']
                          if type(s.get('native_frame')) is int},{214:257})
        self.assertEqual(catalogue['standby'],[])
        self.file('梦幻叮.mp3')
        effects,notes=self.place([visible,spoken])
        self.assertEqual([e['attack_frame'] for e in effects],[210])
        self.assertEqual(notes[1]['kept_frame'],210)

    def test_sole_bright_chime_cannot_become_a_loss_even_if_the_library_has_no_other_pick(self):
        bright=self.file('67 Dreamy Hit 3.mp3')
        item=dict(next(v for v in VARIANTS if v['id']=='hit_dreamy3'),path=bright)
        claim=proposal(80,proof='账单应付金额三千元',quote='三千元',strength=3,asset_id='hit_dreamy3')
        with patch.object(audio,'bound_assets',return_value=[item]):
            effects,notes=self.place([claim])
            self.assertEqual(effects,[])
            self.assertIn('成功提示',notes[0]['reason'])
            other=self.file('Trailer Hit 06.wav')
            effects,notes=self.place([claim])
            self.assertEqual(effects[0]['path'],str(other))
            self.assertEqual(effects[0]['strength'],2)
            self.assertTrue(notes[0]['used_fallback'])
            prize=dict(claim,proof='宣布奖项',quote='一等奖')
            self.assertNotEqual(self.place([prize])[0][0]['path'],str(bright))
            self.assertEqual(self.place([dict(prize,award_response={'frame':80})])[0][0]['path'],str(bright))

    def test_unavailable_tone_can_use_selected_library_reserve_but_weak_beat_cannot(self):
        first=self.file('梦幻叮.mp3')
        spare=self.file('清脆叮.wav')
        curated=[dict(v,path=p) for key,p in [('ding_dream',first),('ding_clear',spare)]
                 for v in VARIANTS if v['id']==key]
        with patch.object(audio,'bound_assets',return_value=curated):
            effects,notes=self.place([prop(94),prop(255,strength=3)])
            self.assertEqual([x['path'] for x in effects],[str(spare),str(first)])
            self.assertTrue(notes[0]['used_reserve'])
            effects,notes=self.place([prop(94,strength=1),prop(255,strength=3)])
            self.assertEqual([x['path'] for x in effects],[str(first)])
            self.assertEqual(effects[0]['attack_frame'],255)

    def test_warm_payoff_takes_precedence_over_its_setup_without_filling_in_a_dark_hit(self):
        first=self.file('67 Dreamy Hit 3.mp3')
        other=self.file('10 Essential Hit 10.mp3')
        curated=[dict(v,path=p) for key,p in [('hit_dreamy3',first),('hit_essential',other)]
                 for v in VARIANTS if v['id']==key]
        setup=proposal(51,'key_line',strength=1,asset_id='hit_dreamy3',
                       script_link=dict(relation='setup',feeling='意外之喜',bright_confirmed=True))
        reply=proposal(240,'key_line',strength=1,asset_id='hit_dreamy3',
                       script_link=dict(relation='payoff',feeling='意外之喜',bright_confirmed=True))
        with patch.object(audio,'bound_assets',return_value=curated):
            effects,notes=self.place([setup,reply])
        self.assertEqual([(e['attack_frame'],e['path']) for e in effects],[(240,str(first))])
        self.assertIn('同一录音',notes[0]['reason'])

    def test_short_source_replaces_overlong_hit_without_cutting_or_retiming_main_attack(self):
        self.job['tail_has_audio']=True
        self.file('68 Dreamy Hit 4.mp3',seconds=2.2)
        short=self.file('Trailer Hit 24.wav',seconds=.32)
        effects,notes=self.place([proposal(155)],frames=200)
        self.assertEqual(effects[0]['path'],str(short))
        self.assertLessEqual(notes[0]['end_frame'],165)
        self.assertEqual(effects[0]['attack_frame'],155)
        self.assertIn('尾音',notes[0]['excluded_variants'][0]['reason'])
        pr=audio._profile(self.job,short)
        original=audio._excerpt(pr,155,0,165,'hit',2)
        np.testing.assert_array_equal(original['data'],selected_preview(pr[0],original))

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_a_different_family_standby_cannot_hide_the_actual_source_chime(self):
        self.job['ffmpeg']=FFMPEG
        bell=self.file('梦幻叮.mp3')
        self.file('Trailer Hit 24.wav')
        visible=prop(60,source='a.mov',comparison=True,line=8,quote='书包',proof='掀开书包')
        spoken=turn(64,source='a.mov',line=8,quote='书包里',beat=visible['beat'])
        voice=np.zeros(180*STEP)
        sound=sf.read(bell)[0]
        voice[64*STEP:64*STEP+len(sound)]=sound
        clip=dict(path=str(self.file('对白.wav',voice,register=False)),record_start_s=0.,record_length_frames=180,
                  source_in_s=0.,source_out_s=180/25)
        effects,notes=self.place([visible,spoken,prop(148)],frames=180,dialogue=[clip])
        self.assertFalse(effects)
        self.assertEqual(notes[0]['status'],'source_retained')
        self.assertEqual(notes[0]['library_source'],str(bell))
        self.assertIn('同一录音',notes[-1]['reason'])

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_later_recording_in_original_blocks_earlier_reuse_even_when_it_has_lower_priority(self):
        self.job['ffmpeg']=FFMPEG
        first=self.file('68 Dreamy Hit 4.mp3')
        sound=sf.read(first)[0]
        voice=np.zeros(430*STEP)
        voice[260*STEP:260*STEP+len(sound)]=sound
        clip=dict(path=str(self.file('原音.wav',voice,register=False)),record_start_s=0.,record_length_frames=430,
                  source_in_s=0.,source_out_s=430/25)
        effects,notes=self.place([turn(50),proposal(260,strength=1)],dialogue=[clip],frames=430)
        self.assertFalse(effects)
        self.assertEqual(notes[1]['status'],'source_retained')
        self.assertIn('同一录音',notes[0]['reason'])

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_music_must_have_a_real_attack_at_the_beat_and_not_just_a_segment_start(self):
        self.job['ffmpeg']=FFMPEG
        self.file('68 Dreamy Hit 4.mp3')
        t=np.arange(180*STEP)/RATE
        tone=.29*np.sin(2*np.pi*56*t)
        for name,pcm,expected in [('冲击',tone*((t>=3.)&(t<=3.48)),0),('持续',tone*.28,1),
                                  ('错开',tone*((t>=3.6)&(t<=4.1)),1)]:
            song=dict(path=str(self.file(name+'.wav',pcm,register=False)),record_start_s=0.,
                      source_in_s=0.,source_out_s=180/25,record_length_frames=180,role='music')
            effects,notes=self.place([proposal(75)],tracks=[song],frames=180)
            self.assertEqual(len(effects),expected,name)
            if not expected:
                self.assertEqual(notes[0]['evidence']['origin'],'music')
                report={'retained_mix':{'reference':song}}
                effects,notes=audio.render_editorial(self.job,self.work,[proposal(75)],[],[song],[],180,report)
                self.assertFalse(effects)
                self.assertEqual(notes[0]['evidence']['origin'],'music')

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_alternate_match_does_not_break_a_later_isolation_review(self):
        self.job['ffmpeg']=FFMPEG
        self.file('68 Dreamy Hit 4.mp3')
        alternate=self.file('变体.wav',register=False)
        stem=self.file('对白.wav',np.zeros(740*STEP),register=False)
        clip=dict(path=str(stem),record_start_s=0.,record_length_frames=740,source_in_s=0.,
                  source_out_s=740/25,voice_isolation={'enabled':True})
        effects,notes=self.place([proposal(50),proposal(650)],frames=740,dialogue=[clip])
        self.assertEqual([x['status'] for x in notes],['pending_isolated_a1']*2)
        effects[0]['isolation_match_reference']=dict(path=str(alternate),source_in_s=0.,first=50,frames=25,lead=0)
        self.assertEqual(resolve_isolated_effects(self.job,self.work,dict(audio=effects,timeline_frames=740),
                                                  stem,total_frames=740),{0,1})

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_short_sync_tap_surviving_isolation_still_protects_the_prop(self):
        self.job['ffmpeg']=FFMPEG
        self.file('梦幻叮.mp3')
        pcm=np.zeros(160*STEP)
        pcm[62*STEP+180:62*STEP+252]=.24
        stem=self.file('对白.wav',pcm,register=False)
        clip=dict(path=str(stem),record_start_s=0.,record_length_frames=160,source_in_s=0.,
                  source_out_s=160/25,voice_isolation={'enabled':True})
        cues=[dict(speech_start_frame=30,speech_end_frame=47),dict(speech_start_frame=81,speech_end_frame=89)]
        effects,notes=self.place([prop(60)],frames=160,dialogue=[clip],cues=cues)
        self.assertEqual(notes[0]['status'],'pending_isolated_a1')
        self.assertEqual(effects[0]['isolation_original_effect']['origin'],'sync_tap')
        plan=dict(audio=effects,timeline_frames=160)
        self.assertEqual(resolve_isolated_effects(self.job,self.work,plan,stem,total_frames=160),set())
        silence=self.file('去声.wav',np.zeros_like(pcm),register=False)
        self.assertEqual(resolve_isolated_effects(self.job,self.work,plan,silence,total_frames=160),{0})

    def test_verified_digital_silence_allows_complete_short_hit_but_not_a_second_track(self):
        self.file('68 Dreamy Hit 4.mp3',seconds=.32)
        template=self.file('template.wav',register=False)
        self.job.update(ffmpeg=None,ffprobe=None,
            _selected_templates=dict(tail_has_audio=True,tail_source=str(template),tail_sha256='selected',
                                     tail_audio_level=dict(status='measured',gain_db=-15.)))
        with patch('sfx_spacing._tail_measurement',return_value=dict(safe_frames=31)):
            effects,notes=self.place([turn(181)],frames=200)
            self.assertEqual(effects[0]['attack_frame'],181)
            self.assertLessEqual(notes[0]['end_frame'],196)
            plan=new_plan(dict(audio=effects,timeline_frames=200),True)
            self.assertEqual(plan['audio'][0]['track'],5)
        with patch('sfx_spacing._tail_measurement',side_effect=ValueError()):
            self.assertEqual(self.place([turn(181)],frames=200)[0],[])


class SoundBoundaries(unittest.TestCase):
    def test_click_needs_a_real_speech_gap_and_quiet_shoulders(self):
        click=np.zeros(45*320)
        click[24*320+30:24*320+52]=.28
        self.assertTrue(prop_tap(click,0,20,[(0,10),(38,42)]))
        self.assertIsNone(prop_tap(click,0,20,[(0,26)]))
        self.assertIsNone(prop_tap(click,0,20,[]))
        self.assertIsNone(prop_tap(click+.09,0,20,[(0,10),(38,42)]))

    def test_late_peak_never_hides_a_quiet_fade_or_an_earlier_one_sided_attack(self):
        pcm=np.zeros((55*STEP,2))
        pcm[30*STEP:,1]=.4
        self.assertEqual(_tail_onset(pcm,-12.)['safe_frames'],29)
        pcm[:30*STEP,0]=np.linspace(0,.1,30*STEP)
        faded=_tail_onset(pcm,-12.)
        self.assertEqual(faded['safe_frames'],0)
        self.assertLess(faded['audible_onset_ms'],faded['crest_ms'])
        pcm[0,1]=.6
        self.assertEqual(_tail_onset(pcm,-12.)['audible_onset_ms'],0)
        with self.assertRaises(ValueError):
            _tail_onset(pcm[:-1],-12.)
        with self.assertRaises(ValueError):
            _tail_onset(np.zeros_like(pcm),-12.)

    def test_unmeasured_audio_falls_back_and_existing_protection_is_never_shifted(self):
        cfg=dict(tail_has_audio=True,_sfx_protected_ranges=[(33,69)])
        self.assertEqual(tail_protection(cfg,300)['protected_start'],277)
        self.assertEqual(protected_window(protected_ranges(cfg,300),150,300,'hit'),(81,265))
        self.assertIsNone(tail_protection({},300))


if __name__=='__main__':
    unittest.main()
