"""Narrative sound needs real support, independent of model windows and delivery mode."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sound_spotting as spotting
from sfx_rhythm import distinct_events
from sfx_spacing import Span,clash,protected_ranges,protected_window,recording_id,track_span
from sfx_visual import _switch


def event(at,effect='shock_line',family='hit',*,q='失踪',proof=None,kind='speech',level=2):
    return dict(id='A'+str(at),beat='B'+str(at),kind=kind,line=at//20,scene='客厅',actor='甲',
                frame=at,effect=effect,family=family,quote=q,proof=proof or q,strength=level,reason='实测候选')


def speech(text,at=100):
    chars=[(c,at+3*i) for i,c in enumerate(text)]
    return dict(kind='speech',frame=at,end=at+3*len(text),heard=text,words=text,source='a.mov',
                source_seconds=[1,2],actions='',scene='办公室',speaker='甲',line=1,
                char_frames=chars,timed_characters=[(c,t,90000+t*2) for c,t in chars])


class DramaPoints(unittest.TestCase):
    def test_dialogue_reaction_and_different_impact_families_across_window_boundary(self):
        prior=event(987)
        reaction=event(1027,'reaction_turn','whoosh_hit',kind='picture',q='',proof='她猛然转身惊呆')
        other=event(1065,'entrance','drum',kind='picture',q='',proof='新来的保镖令全场噤声')
        output=distinct_events([reaction,prior,other])
        self.assertEqual([x['frame'] for x in output],[987])
        self.assertEqual(spotting._earlier_events([prior,reaction,other],1000)[0]['t'],987)
        self.assertFalse(spotting._earlier_events([prior],1500))

    def test_breath_and_a_different_camera_do_not_turn_denial_into_a_new_event(self):
        first=event(53)
        reply=event(156,'reaction_turn','drop',kind='picture',q='',proof='他吃惊地张嘴')
        self.assertEqual(distinct_events([reply,first]),[first])
        release=dict(reply,evidence='impact',proof='杯子摔碎')
        self.assertEqual(distinct_events([release,first]),[first,release])

    def test_first_real_prop_wins_even_if_the_repeat_is_louder(self):
        first=event(200,'clue_ding','ding',kind='picture',q='合同',proof='第一次亮出合同',level=1)
        other=event(370,'clue_ding','ding',kind='picture',q='合同',proof='继续查看合同',level=3)
        new=event(1150,'clue_ding','ding',kind='picture',q='合同',proof='撕毁合同',level=1)
        self.assertEqual(distinct_events([other,new,first]),[first,new])

    def test_independent_decisions_not_limited_per_minute_and_quiet_gaps_stay_empty(self):
        facts=[event(i*155,q=name) for i,name in enumerate(['退婚','中毒','报警','怀孕','辞职','出庭'])]
        self.assertEqual(distinct_events(facts),facts)
        self.assertEqual(distinct_events([]),[])
        self.assertIn('没有数量目标',spotting.DRAMATIC_PROMPT)

    def test_service_reply_movement_and_rhetorical_questions_are_not_hits(self):
        cases=[('shock_line','hit','什么关系','这两人什么关系'),
               ('key_line','hit','开收据','我现在给您开收据'),
               ('reaction_turn','whoosh','你怎么在这','你怎么在这'),
               ('shock_line','hit','逼','你不就是想逼着我去吗'),
               ('shock_line','hit','我没有','我我没有'),
               ('shock_line','hit','原谅','我原谅你了')]
        for action,family,q,heard in cases:
            with self.subTest(heard=heard):
                item=event(30,action,family,q=q,proof=heard)
                self.assertFalse(distinct_events([dict(item,_support=speech(heard))]))
        allowed=event(48,q='偷',proof='这不会是被人偷了吧')
        correct=dict(allowed,_support=speech(allowed['proof']),reason='她当众质疑物品被偷')
        self.assertEqual(distinct_events([correct])[0]['frame'],48)

    def test_native_word_and_record_frame_both_follow_verified_decisive_word(self):
        line='这一份合同已经取消'
        item=event(200,'key_line','hit',q=line)
        actual,=distinct_events([dict(item,native_frame=90400,_support=speech(line,200))])
        self.assertEqual(actual['focus_word'],'取消')
        self.assertEqual(actual['frame'],200+line.index('取')*3)
        self.assertEqual(actual['native_frame'],90000+actual['frame']*2)
        self.assertEqual(actual['model_anchor_frame'],200)

    def test_same_transaction_cannot_be_pointed_twice_by_amount_and_bill(self):
        bill=event(355,'clue_ding','ding',kind='picture',q='账单',proof='账单首次展示合计金额')
        amount=event(190,q='七万八千元')
        self.assertEqual(distinct_events([amount,bill]),[amount])

    def test_two_modes_require_measured_amount_in_first_confirmed_settlement(self):
        prior=speech('本次一共消费',82)
        target=speech('八万三千元')
        order=speech('那份四千万的合同签了',180)
        for scoring in (False,True):
            for main,q in [(target,'八万三千元'),(order,'四千万')]:
                proof=main['words']
                nomination=dict(id='A',beat='A',q=q,proof=proof,cue='pressure_hit/hit',family='hit',
                                strength=2,basis='spoken',r='首次宣布了结果')
                rejected=[dict(id='A',fx='pressure_hit',q=q)]
                recovered=list(spotting._check_alternate_role({},dict(A=main),[nomination],rejected,[],
                    [prior,target,order],scoring=scoring))
                self.assertEqual(recovered[0]['effect'],'shock_line')
                self.assertEqual('native_frame' in recovered[0],scoring)
                self.assertEqual(rejected,[])
                self.assertEqual(nomination['cue'],'pressure_hit/hit')
        for bad in (dict(target,char_frames=[]),dict(target,words='如果能有八万三千元')):
            self.assertFalse(spotting._confirmed_value(bad,dict(q='八万三千元',proof=bad['words']),[prior]))
        self.assertFalse(spotting._confirmed_value(target,dict(q='八万三千元',proof=target['words']),[]))
        self.assertFalse(spotting._confirmed_value(target,dict(q='八万三千元',proof=target['words']),
                                                  [speech('八万三千元',10),prior]))

    def test_before_and_after_must_support_the_selected_action(self):
        def check(effect,family,q,proof,mean=45):
            item=event(70,effect,family,q=q,proof=proof,kind='picture')
            return distinct_events([dict(item,_support=dict(visual_change=dict(mean=mean,area=.01)))])
        self.assertFalse(check('reaction_turn','whoosh','','右图男子转身走向门口'))
        self.assertTrue(check('reaction_turn','whoosh','','女子一把甩开对方的手'))
        self.assertFalse(check('clue_ding','ding','手机','手机显示付款失败'))
        self.assertFalse(check('clue_ding','ding','戒指','她戴着戒指，随后摘下交给男方'))
        self.assertFalse(check('clue_ding','ding','我的戒指','我的戒指首次特写',mean=3))
        self.assertTrue(check('clue_ding','ding','我的戒指','我的戒指首次特写'))

    def test_picture_and_speech_are_separate_constrained_outputs(self):
        points=dict(A=dict(kind='speech'),B=dict(kind='picture'))
        shape=dict(id=dict(enum=['A','B']),cue=dict(enum=['pressure_hit/hit','shock_line/hit','clue_ding/ding']),
                   basis=dict(enum=['spoken','held_up']))
        sections=spotting._event_sections(shape,points,scoring=True)
        hits=sections['hits']['items']['properties']
        views=sections['actions']['items']['properties']
        self.assertEqual(hits['id']['enum'],['A'])
        self.assertEqual(views['id']['enum'],['B'])
        self.assertNotIn('shock_line/hit',views['cue']['enum'])
        self.assertNotIn('clue_ding/ding',hits['cue']['enum'])
        self.assertEqual(hits['basis']['enum'],['spoken'])
        self.assertNotIn('spoken',views['basis']['enum'])


class RhythmAndEvidence(unittest.TestCase):
    def test_only_new_local_onset_is_a_display_change(self):
        frame=np.zeros((24,144,96),dtype='uint8')
        frame[12:,60:105,15:44]=130
        self.assertEqual(_switch(frame),12)
        for case in (np.zeros_like(frame),np.roll(frame,8,axis=0),np.minimum(np.cumsum(frame>0,axis=0)*8,170),
                     np.broadcast_to(np.arange(24)[:,None,None]*10,frame.shape)):
            self.assertIsNone(_switch(case))

    def test_retained_native_name_and_aliases_are_checked_on_both_sides(self):
        previous=track_span(dict(record_start_s=8,record_length_frames=24,
            display_name='重击 · 亮击',path='叙事音效_000200_1234567890abcdef.wav'))
        following=track_span(dict(record_start_s=14,record_length_frames=26,event_type='drum',
            library_source='别处/亮击.wav'))
        self.assertIn('同一录音',clash(previous,[following]))
        self.assertIn('同一录音',clash(following,[previous]))
        self.assertFalse(clash(Span(950,950,975,'hit',following.recording),[previous]))
        self.assertIn('重击',clash(Span(285,282,318,'whoosh_hit'),[previous]))
        self.assertIn('间隔',clash(Span(309,241,314,'hit'),[previous]))

    def test_same_source_under_distinct_filenames_and_different_decode_limits(self):
        data=np.random.default_rng(29).normal(0,.2,(180000,2))
        self.assertEqual(recording_id(data),recording_id(np.pad(data[:120000],((340,0),(0,0)))))
        self.assertNotEqual(recording_id(data),recording_id(data[::-1]))

    def test_existing_clip_and_sounding_tail_protect_lead_and_release(self):
        cases=protected_ranges(dict(_sfx_protected_ranges=[[50,83]],tail_has_audio=True),300)
        self.assertEqual(protected_window(cases,60,300,'whoosh'),(60,60))
        self.assertEqual(protected_window(cases,28,300,'hit'),(0,38))
        self.assertEqual(protected_window(cases,110,300,'hit'),(95,265))
        self.assertEqual(protected_window(cases,268,300,'hit'),(268,268))
        self.assertFalse(protected_ranges(dict(tail_has_audio=False),300))


if __name__=='__main__':
    unittest.main()
