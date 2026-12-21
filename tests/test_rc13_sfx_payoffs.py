"""Use exact ASR and fake local replies. No model, input files or Resolve."""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sound_spotting as ss
from sfx_spacing import Span,clash,sync_action


def plan(groups,*,nominations=(),score=False,rate='30000/1001',bad_clock=False,
         missing=(),transitions=(),fail=False,step=3,rest=5):
    """groups are speaker, sequence of speech cues. Display times are unrelated."""
    cues=[]
    units=[]
    lines=[]
    clock=21
    replies=[]
    for line,(actor,parts) in enumerate(groups,1):
        if not score:
            lines.append(dict(text=''.join(parts),speaker=actor,scene='场1',
                              transition_before='闪回' if line in transitions else ''))
        for n,words in enumerate(parts,1):
            start=clock
            clock+=len(words)*step
            number=len(cues)+1 if score else line
            key=f'L{number}S' if score else f'L{line}S{n}'
            cue=dict(text=words,line=number,source='captured',start_s=0,end_s=99,
                     source_seconds=[start/25,clock/25],speech_start_frame=start,speech_end_frame=clock)
            if key not in missing:
                units.extend((ch,(start+i*step)/25,(start+i*step+step)/25) for i,ch in enumerate(words))
            if score:
                lines.append(dict(text=words,speaker=actor,scene='场1'))
                cue.update(evidence='asr' if key not in missing else 'caption_only')
                if key not in missing:
                    cue['timed_characters']=[(ch,t,91000+math.floor(t*Fraction(rate)/25))
                                             for i,ch in enumerate(words) for t in [start+i*step]]
            for target,q,fx in nominations:
                if target==key:
                    replies.append(dict(id=key,beat=key,q=q,proof=words,cue=fx+'/hit',strength=2,
                                        basis='spoken',r='当事人说清本次变化'))
            cues.append(cue)
            clock+=rest
    def answer(route,data):
        if fail:
            raise RuntimeError('offline')
        values=json.loads(data['messages'][0]['content'][0]['text'].splitlines()[-1])
        ids=values.get('points') if score else {k for b in values['active'] for k in b['points']}
        return dict(choices=[dict(message=dict(content=json.dumps(dict(
            hits=[r for r in replies if r['id'] in ids]))))])
    report={}
    if score:
        report['score_evidence']=dict(native_fps=rate,native_picture_frames=[91000 if not bad_clock else 90000,99000],
                                      planner_fps=25)
    job=dict(_score_workspace=score,model_root='offline',sfx_candidates=[{}])
    frames=clock+75
    with (patch.object(ss,'_sound_session',return_value=answer),patch.object(ss,'model_can_use_gpu',return_value=False),
          patch.object(ss,'task_model',side_effect=AssertionError('no inference')),
          patch.object(ss,'_pictures',return_value=(None,set())),patch('sfx_guide.model_palette',return_value=[])):
        ss.plan_editorial(job,'.',lines,cues,[],frames,report,rows=[dict(path='captured',units=units)],
                          dialogue=[dict(path='captured',source_in_s=0,source_out_s=frames/25,record_start_s=0,
                                         record_length_frames=frames)])
    result=report['editorial_sound_spots']
    if not fail:
        assert not result.get('unavailable_blocks'),result
    return result,cues


class Disclosures(unittest.TestCase):
    terms=('签下这份租约','期限延长至五年','分期每年结清','每年六十万','总额三百万元')

    def test_one_total_beats_terms_and_subtotals_even_across_a_long_explanation(self):
        for score in (False,True):
            with self.subTest(score=score):
                result,cues=plan([('顾问',self.terms)],score=score,step=5,rest=9,
                    nominations=[('L2S' if score else 'L1S2','五年','key_line'),
                                 ('L4S' if score else 'L1S4','六十万','shock_line')])
                event,=result['events']
                self.assertEqual(event['quote'],'三百万元')
                self.assertEqual(event['timing_basis'],'word_end')
                self.assertEqual(event['frame'],cues[-1]['speech_end_frame'])
                self.assertGreater(event['frame']-cues[1]['speech_start_frame'],125)
                if score:
                    self.assertEqual(event['native_frame'],91000+math.ceil(event['frame']*Fraction(30000,1001)/25))
                self.assertFalse(result.get('standby'))
                self.assertEqual(sum(w['accepted'] for w in result['density_40s']),1)
                self.assertEqual(sum(w['supplemented'] for w in result['density_40s']),1)

    def test_measured_total_is_not_reset_to_the_first_digit_by_model_or_script(self):
        for text,q in [('核实后发现损失十八万一千元','十八万一千元'),('总共欠款六十五万','六十五万')]:
            result,cues=plan([('审计员',[text])],nominations=[('L1S1',q,'shock_line')])
            event,=result['events']
            self.assertEqual(event['frame'],cues[0]['speech_end_frame'])
            self.assertEqual(event['model_anchor_frame'],21+text.index(q)*3)
            self.assertEqual(event['focus_word'],q)
            self.assertNotIn('origin',event)

    def test_same_cue_uses_word_stop_not_caption_stop(self):
        text='实际欠款十二万元而且全都逾期'
        result,cues=plan([('甲',[text])],nominations=[('L1S1','十二万元','shock_line')])
        event,=result['events']
        self.assertEqual(event['frame'],21+3*text.index('而'))
        self.assertLess(event['frame'],cues[0]['speech_end_frame'])

    def test_magnitude_split_across_subtitles(self):
        result,cues=plan([('甲',['订单已经签下','供货期限五年','合同总计六百','七十万元'])])
        event,=result['events']
        self.assertEqual((event['quote'],event['frame']),('六百七十万元',cues[-1]['speech_end_frame']))

    def test_independent_identical_length_turns_are_not_a_quota(self):
        groups=[('甲' if i%2 else '乙',['合同已经签下','供货期五年','总价'+n+'万元']) for i,n in
                enumerate('三四五六七八九')]
        result,_=plan(groups,step=6,rest=12)
        self.assertEqual(len(result['events']),7)
        self.assertEqual(len({s['disclosure_id'] for s in result['events']}),7)

    def test_no_speculation_prices_recaps_or_lost_audio(self):
        for lead in ('如果签下这份合同','合同没有签下','只是询价还没签下合同','假设签下合同','报价单上的合同',
                     '据说签下合同','这只是演练签下合同','合同还没改成','原本打算签下合同','建议签下合同',
                     '只是报价合同','给大家介绍合同签署流程','去年就签下这份合同'):
            result,_=plan([('甲',[lead,'期限延长至五年','总金额七十万'])])
            self.assertFalse(result['events'],lead)
        for actor in ('甲（内心）','乙录音VO','旁白','丙（打趣）'):
            self.assertFalse(plan([(actor,self.terms)])[0]['events'])
        for missing in [('L1S1',),('L1S5',)]:
            self.assertFalse(plan([('甲',self.terms)],missing=missing)[0]['events'])
        self.assertFalse(plan([('甲',self.terms)],fail=True)[0]['events'])
        self.assertFalse(plan([('甲',self.terms)],score=True,bad_clock=True)[0]['events'])

    def test_the_same_actor_continues_one_reveal_across_lines(self):
        for scoring in (False,True):
            result,cues=plan([('甲',['已签下新的合作协议','期限十年']),('甲',['每年二十万元','总额二百万元'])],
                             step=5,score=scoring,
                             nominations=[('L2S' if scoring else 'L1S2','十年','shock_line')])
            item,=result['events']
            self.assertEqual((item['quote'],item['frame']),('二百万元',cues[-1]['speech_end_frame']))
            self.assertFalse(result.get('standby'))

    def test_annual_payment_or_example_is_not_a_total(self):
        for text in ('签下这份新合同期限五年每年八十万','签下第二年合同预付定金五万元',
                     '双方报价合同改成十年总计四百万元','举例签下新合同期限五年总计三百万元'):
            self.assertFalse(plan([('甲',[text])])[0]['events'],text)

    def test_two_distinct_orders_with_their_own_terms(self):
        groups=[('甲',['已经签下租约','期限十年','总金额六百万']),
                ('甲',['第二份订单签下了','交货期限为两年','总价三百万元'])]
        result,cues=plan(groups,step=6,rest=8)
        self.assertEqual([e['frame'] for e in result['events']],[cues[2]['speech_end_frame'],cues[-1]['speech_end_frame']])

    def test_separate_foreign_decision_and_unrelated_amount_survive(self):
        result,_=plan([('甲',['现在立刻开除你']),('乙',['我已经查清实际欠款八十五万元'])],
                    nominations=[('L1S1','开除','pressure_hit'),('L2S1','八十五万元','shock_line')],step=6,rest=14)
        self.assertEqual([s['timing_basis'] for s in result['events']],['word_onset','word_end'])

    def test_unmeasured_transaction_cannot_join_across_speakers(self):
        self.assertFalse(plan([('甲',['合同已经签下','期限五年']),('乙',['总额八百万'])])[0]['events'])
        self.assertFalse(plan([('甲',['合同已经签下','期限五年','总额四百万件'])])[0]['events'])

    def test_already_approved_command_keeps_its_word(self):
        result,_=plan([('甲',['我决定解除婚约'])],nominations=[('L1S1','解除','key_line')])
        command,=result['events']
        self.assertEqual(command['frame'],21+3*3)
        self.assertEqual(command['timing_basis'],'word_onset')


class MeasuredConsequences(unittest.TestCase):
    def test_scope_negative_and_timing_checks(self):
        for body in ('这是关键物证我现在交给警方','他侵占公款后被公司当场开除',
                     '我们已依法执行逮捕','这次项目合作今后我只信任你'):
            result,cues=plan([('甲',[body])])
            item,=result['events']
            self.assertEqual(item['frame'],cues[0]['speech_end_frame'])
            self.assertEqual(item['origin'],'measured_turn')
            for lead in ('如果','听说','他说','从未','不可能','只是模拟'):
                self.assertFalse(plan([('甲',[lead+body])])[0]['events'],(lead,body))

    def test_evidence_handoff_needs_same_actor_scene_and_immediate_commitment(self):
        intro=['这是被告留下的物证']
        act=['现在正式移交警方']
        self.assertTrue(plan([('甲',intro),('甲',act)])[0]['events'])
        self.assertFalse(plan([('甲',intro),('乙',act)])[0]['events'])
        self.assertFalse(plan([('甲',intro),('甲',act)],transitions=(2,))[0]['events'])
        self.assertFalse(plan([('甲',intro),('甲',['暂时不要移交警方'])])[0]['events'])

    def test_accountability_and_psychological_change(self):
        cases=[('甲（哽咽愧疚）','爸对不起我冷落您了','drop'),
               ('乙（焦急恳求）','求你放过我我错了','drop'),
               ('乙','经过抢救伤情终于稳定了','hit')]
        for actor,text,family in cases:
            item,=plan([(actor,[text])])[0]['events']
            self.assertEqual(item['family'],family)
            self.assertEqual(item['strength'],1)
        for text in ('不是我','你别说我错了','抢救后病情并未好转','如果病情稳定了','请回去','这是个大订单',
                     '我只是来看看你','他只是问我是不是要报警','今后有机会还会合作','明早汇报项目预算'):
            self.assertFalse(plan([('甲',[text])])[0]['events'],text)

    def test_rebuttal_needs_two_real_people(self):
        question=['咱们不是已经约好了吗']
        reply=['那是你跟别人约定的不是我']
        self.assertTrue(plan([('甲',question),('乙',reply)])[0]['events'])
        self.assertFalse(plan([('甲',question),('甲',reply)])[0]['events'])
        self.assertFalse(plan([('甲',question),('乙',['不是我'])])[0]['events'])

    def test_direct_refusal_has_priority_over_the_following_insult(self):
        result,_=plan([('甲',['你得帮忙让他走后门']),('乙',['我们不招靠关系的']),
                       ('甲（愤怒）',['你个穷鬼'])])
        item,=result['events']
        self.assertEqual(item['quote'],'不招靠关系的')
        self.assertIn('direct_response',item)

    def test_formal_assessment_needs_a_real_question_and_adverse_result(self):
        question=['您对这份报告的评价怎么样']
        answer=['开始的分析很完整','但是关键一项有严重漏洞']
        self.assertTrue(plan([('甲',question),('乙',answer)])[0]['events'])
        self.assertFalse(plan([('乙',answer)])[0]['events'])
        self.assertFalse(plan([('甲',question),('乙',['只是建议改正格式'])])[0]['events'])

    def test_explicit_signing_and_false_future_or_retelling(self):
        heard=['合同的总金额有七十五万元','我们已经盖好章']
        result,cues=plan([('甲',heard)])
        item,=result['events']
        self.assertEqual(item['frame'],cues[-1]['speech_end_frame'])
        for body in ('有人说接下来要执行逮捕','我们现在申请批准逮捕','我们已经准备执行逮捕','建议当场带走拘留',
                     '这是关键证据但先别移交给警方','他侵占公款后未被开除'):
            self.assertFalse(plan([('甲',[body])])[0]['events'],body)


class SyncPriority(unittest.TestCase):
    def test_word_end_is_still_close_enough_to_hear_a_voiced_syllable(self):
        from audio_mix_preview import measured_accent
        result,cues=plan([('乙',['已经核实损失十八万元'])],nominations=[('L1S1','十八万元','shock_line')])
        spot,=result['events']
        at=spot['frame']
        self.assertEqual(at,cues[0]['speech_end_frame'])
        for pitch in (112,145,201):
            for frames in (2,3):
                t=np.arange(frames*320)/8000
                f=2*np.pi*pitch*t
                samples=np.zeros((at+15)*320)
                samples[(at-frames)*320:at*320]=.22*(np.sin(f)+.30*np.sin(2*f)+.12*np.sin(3*f))*np.exp(-9*t)
                self.assertIsNone(measured_accent(samples,0,at,'hit',speech=spot.get('spoken_end')==at))
        t=np.arange(8000)/8000
        impact=np.r_[np.zeros(at*320),.4*np.sin(2*np.pi*66*t)*np.exp(-9*t)]
        self.assertEqual(measured_accent(impact,0,at,'hit',speech=True)['feature'],'impact')

    def test_short_sync_click_is_protected_for_every_design_family(self):
        samples=np.zeros(60*320,dtype='float32')
        samples[30*320:30*320+80]=.36
        for family in ('hit','drop','drum','ding','whoosh_hit','whoosh'):
            evidence=sync_action(samples,0,25,family,[(0,11),(46,55)])
            self.assertEqual((evidence['feature'],evidence['peak_frame']),('existing_action',30))
            self.assertIsNone(sync_action(samples,0,25,family,[(10,37)]))
            self.assertIsNone(sync_action(samples,0,25,family,[]))
            self.assertIsNone(sync_action(samples,0,6,family,[(0,4)]))

    def test_drop_yields_to_a_real_multi_frame_action_and_not_sustained_sound(self):
        samples=np.zeros(60*320,dtype='float32')
        samples[25*320:28*320]=.23
        self.assertEqual(sync_action(samples,0,30,'drop',[(0,9)])['feature'],'existing_action')
        self.assertIsNone(sync_action(np.full_like(samples,.22),0,30,'drop',[(0,9)]))
        self.assertIsNone(sync_action(samples,0,30,'drop',[(20,36)]))

    def test_existing_action_has_room_even_for_a_very_short_drop(self):
        action=Span(10,10,11,'hit',editorial=False)
        soft=Span(20,20,21,'drop')
        self.assertTrue(clash(soft,[action]))
        self.assertTrue(clash(action,[soft]))
        self.assertFalse(clash(Span(40,40,42,'drop'),[action]))


if __name__=='__main__':
    unittest.main()
