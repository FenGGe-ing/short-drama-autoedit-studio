"""Evidence for reversals of treatment and against decorative job-title hits."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sound_spotting as ss
import sfx_rhythm as rhythm
from tests.test_rc11_spot_design import edit,paired,reply
from tests.test_score_evidence_spots import cue,hit,native
from tests.test_sound_events import clip


def review(*,name='苏文泽',address='苏文泽苏董',denial='你休想踏入会场',welcome='失敬了请您进来',
           read_as=None,scene='场1',speaker='接待',transition=False,scoring=False,
           missing=False,split=False,nomination=None,protected=False):
    lines=[dict(text=name+'你省省力气吧',speaker='门卫',scene='场1'),
           dict(text=denial,speaker='门卫',scene='场1'),
           dict(text='我有预约',speaker='访客',scene='场1'),
           dict(text='您就是'+address+'吧',speaker='接待',scene=scene),
           dict(text=welcome,speaker=speaker,scene=scene)]
    if transition:
        lines[3]['transition_before']='闪回'
    cues=[]
    units=[]
    start=17
    for i,row in enumerate(lines,1):
        text=row['text']
        parts=[text]
        if split and i==4:
            parts=[text[:-3],text[-3:]]
        for p,part in enumerate(parts):
            mark=cue(part,start,i)
            mark.update(source='take',evidence='asr')
            raw=part if i!=4 or read_as is None else part.replace(address,read_as)
            assert len(raw)==len(part)
            if missing and i==4:
                raw=raw[:-2]
                mark['timed_characters']=mark['timed_characters'][:-2]
            units.extend((char,(start+3*n)/25,(start+3*n+3)/25) for n,char in enumerate(raw))
            cues.append(mark)
            start=mark['speech_end_frame']+4
    inputs=dict(path='take',units=units)
    audio=[clip('take',length=start+70)]
    if protected:
        blocks=ss._points(lines,cues,[],start+70)
        addresses={}
        speech=[]
        for block in blocks:
            for key,mark in block['points'].items():
                mark.update(line=block['line'],scene=block['scene'],speaker=block['speaker'],
                            char_frames=ss._char_frames(mark,{'take':inputs},audio))
                addresses[id(mark)]=(key,block)
                speech.append(mark)
        actual=dict(frame=cues[-2]['speech_start_frame']+8,effect='reaction_turn',kind='picture',family='drop')
        return dict(events=list(ss._recognition_reversals(speech,addresses,{},False,[actual])))
    def send(_,request):
        data=json.loads(request['messages'][0]['content'][0]['text'].splitlines()[-1])
        keys=data['points'] if scoring else {k for b in data['active'] for k in b['points']}
        return reply(dict(views=[],hits=[nomination] if nomination and nomination['id'] in keys else []))
    report={}
    with (patch.object(ss,'_sound_session',return_value=send),
          patch.object(ss,'model_can_use_gpu',return_value=False),
          patch.object(ss,'_pictures',return_value=(None,set())),
          patch.object(ss,'task_model',side_effect=AssertionError('offline only')),
          patch('sfx_guide.model_palette',return_value=[])):
        ss.plan_editorial(dict(model_root='offline',sfx_candidates=[{}],_score_workspace=scoring),
                          '.',lines,cues,[],start+70,report,rows=[inputs],dialogue=audio)
    receipt=report['editorial_sound_spots']
    assert not receipt.get('unavailable_blocks'),receipt
    return receipt


class RecognizedGuest(unittest.TestCase):
    def test_exact_measured_title_and_independent_denial_and_welcome(self):
        for scoring in (True,False):
            with self.subTest(scoring=scoring):
                event,=review(scoring=scoring)['events']
                self.assertEqual(event['quote'],'苏董')
                self.assertEqual(event['strength'],1)
                self.assertEqual(event['timing_basis'],'word_onset')
                self.assertEqual(event['corroboration'],'recognition_after_refusal')
                proof=event['identity_correction']
                self.assertLess(proof['frame'],event['frame'])
                self.assertLess(event['frame'],proof['welcome_frame'])
                self.assertTrue(rhythm.worth_retrying(event))
                if scoring:
                    self.assertEqual(event['native_frame'],native(event['frame']))

    def test_new_delivery_with_different_titles_names_and_boundaries(self):
        for name,title in [('陈立','陈导'),('安文芳','安医生'),('王松林','王总监'),('吴秋','')]:
            event,=review(name=name,address=name+title,split=len(title)==2)['events']
            self.assertEqual(event['quote'],title or name)
            self.assertNotIn('_support',event)
        event,=review(welcome='不好意思刚才向院长汇报工作您快请进')['events']
        self.assertEqual(event['quote'],'苏董')

    def test_homophone_only_inside_name_never_substitutes_for_spoken_title(self):
        item,=review(read_as='苏闻泽苏董')['events']
        self.assertEqual(item['quote'],'苏董')
        self.assertTrue(item['identity_correction']['name_homophone'])
        for raw in ('苏闻泽苏东','苏蓝泽苏董','吴文泽苏董'):
            self.assertFalse(review(read_as=raw)['events'],raw)
        self.assertFalse(review(missing=True)['events'])
        self.assertFalse(review(scoring=True,missing=True)['events'])

    def test_decline_an_ordinary_welcome_and_unproven_reversals(self):
        for kw in (dict(denial='您待会就可以进去了'),dict(denial='谁说你不能进来'),
                   dict(denial='你说他不许进去吗'),dict(name='单敏'),dict(address='苏董'),
                   dict(address='苏文泽朱董'),dict(welcome='欢迎来到这里'),dict(welcome='请进行登记'),
                   dict(welcome='不能请您进来'),dict(welcome='这边请'),dict(speaker='门卫'),
                   dict(welcome='邹经理请进'),dict(denial='你不得进行操作'),dict(denial='你说他不许进去'),
                   dict(scene='场2'),dict(transition=True),dict(protected=True)):
            with self.subTest(**kw):
                self.assertFalse(review(**kw)['events'])

    def test_never_stack_heavy_model_hit_and_first_quiet_recognition(self):
        nominated=dict(hit('L4S1','苏董','您就是苏文泽苏董吧','shock_line/hit'),strength=3,r='身份揭晓')
        result=review(nomination=nominated)
        item,=result['events']
        self.assertEqual(item['strength'],1)
        self.assertTrue(item['identity_correction'])
        self.assertFalse(review(nomination=nominated,denial='请稍等一下')['events'])

    def test_recognition_precedes_a_second_model_hit_on_the_polite_followup(self):
        nominated=hit('L5S1','里面请','抱歉久等了里面请','shock_line/hit')
        result=review(nomination=nominated,welcome='抱歉久等了里面请')
        event,=result['events']
        self.assertEqual(event['quote'],'苏董')
        self.assertTrue(any(r.get('kept_id')==event['id'] and r.get('id')==nominated['id']
                            for r in result['rejected']))


class RoleAndForce(unittest.TestCase):
    def test_a_rank_alone_is_not_a_reversal(self):
        for title in ('业务负责人','副总经理','陈工','区里二把手','执行董事'):
            text='那是我们这里的'+title
            nomination=dict(hit('L1S1',title,text,'shock_line/hit'),strength=3,r='原来是重要人物')
            self.assertFalse(edit([text],[nomination])['events'])
        for text in ('周平才是负责人','我现在任命你为负责人'):
            event,=edit([text],[hit('L1S1','负责人',text,'shock_line/hit')])['events']
            self.assertEqual(event['quote'],'负责人')

    def test_detail_request_and_opinion_do_not_prove_a_new_fact(self):
        for word,text in [('报价标准','这个报价标准是怎么计算的'),('没本事','他就是没本事')]:
            nomination=hit('L1S1',word,text,'shock_line/hit')
            self.assertFalse(edit([text],[nomination])['events'])

    def test_a_real_decision_with_the_same_final_character_as_a_title_survives(self):
        text='我决定立即复工'
        event,=edit([text],[hit('L1S1','复工',text,'key_line/hit')])['events']
        self.assertEqual(event['quote'],'复工')

    def test_wrong_joy_does_not_erase_an_explicit_order_or_countermeasure(self):
        for text,q in [('卫兵马上把他押下去','押下去'),('我一定要把你们绳之以法','绳之以法')]:
            chosen,_=paired(text,q,'甲（怒斥）')
            event,=ss._distinct_events(chosen)
            self.assertTrue(event['direct_response'])
            self.assertFalse(event['script_link']['bright_confirmed'])
            self.assertEqual(event['strength'],1)
        for words in ('卫兵不能马上把他押下去','听说卫兵马上把他押下去','卫兵是否马上把他押下去'):
            chosen,_=paired(words,'押下去')
            self.assertFalse(chosen[0].get('direct_response'))

    def test_use_the_operative_word_in_a_complete_utterance(self):
        for text,q,kind,word in [('你再迟到就别怪我们换人','就别怪我们换人','pressure_hit/hit','换人'),
                                 ('合作协议生效','协议生效','shock_line/hit','生效')]:
            proposal=dict(hit('L1S1',q,text,kind),strength=3)
            event,=edit([text],[proposal])['events']
            self.assertEqual(event['frame'],15+3*text.index(word))
            self.assertEqual(event['focus_word'],word)
            if kind.startswith('pressure'):
                self.assertLess(event['strength'],3)


if __name__=='__main__':
    unittest.main()
