"""A model can quote two real utterances without establishing a dramatic setup."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sfx_story as story
import sound_spotting as spotting


def spoken(i,text,speaker,frame):
    point=dict(frame=frame,end=frame+2*len(text),kind='speech',source='voice',words=text,line=i,
               char_frames=[(c,frame+2*j) for j,c in enumerate(text)])
    return dict(line=i,scene='花园',speaker=speaker,heard=text,points={f'L{i}S1':point})


def pair(text,target,later,reply,*,speaker='甲',other='乙',feeling='心寒',middle=(),grouped=False,
         delay=5,missing=''):
    blocks=[spoken(1,text,speaker,20)]
    at=20+2*len(text)+delay
    for note in middle:
        blocks.append(spoken(len(blocks)+1,note,other,at))
        at+=2*len(note)+5
    blocks.append(spoken(len(blocks)+1,later,other,at))
    lines=[dict(text=b['heard'],speaker=b['speaker'],scene=b['scene']) for b in blocks]
    if missing:
        for b in blocks:
            for p in b['points'].values():
                p['char_frames']=[(c,t) for c,t in p['char_frames'] if c!=missing]
    receipt={}
    if grouped:
        item=dict(id='L1S1',ep=7,q=target,peer=reply,feel=feeling)
        entries=story.episode_entries([item],{7:lines},7,lines,blocks,blocks[0]['points'],(),receipt)
    else:
        raw=dict(a_line=1,b_word=target,c_other=reply,d_feel=feeling)
        entries=[story._evidence(raw,{7:lines},7,[],1,len(lines))]
    assert len(entries)==1 and entries[0] and entries[0]['relation']=='setup'
    result=story.anchor_story(entries,blocks,[],receipt,spoken=lines)
    return spotting._distinct_events(result),receipt


class SetupTests(unittest.TestCase):
    def test_two_measured_quotes_and_one_feeling_label_do_not_prove_a_turn(self):
        for grouped in (False,True):
            for feeling in ('心寒','心疼','羞辱','伏笔','反转'):
                with self.subTest(grouped=grouped,feeling=feeling):
                    events,trace=pair('要不我们周末去采风吧','周末去采风','我给你安排了课程','安排了课程',
                                      speaker='甲（恍然）',middle=['那边风景好', '你也爱画画'],grouped=grouped,feeling=feeling)
                    self.assertFalse(events)
                    self.assertEqual(trace['timed'],0)
                    self.assertEqual(trace['unconfirmed'],1)
                    self.assertEqual(trace['unconfirmed_setups'][0]['other_line'],4)
                    self.assertNotIn('unmatched_speech',trace)

    def test_casual_delivery_does_not_borrow_a_consequence_from_a_different_clause(self):
        for text,target in [('我把你那份蛋糕藏起来了','蛋糕藏起来'),('等他签字以后咱俩去吃点心','去吃点心'),
                            ('院子里的花都开了','花都开了')]:
            with self.subTest(text=text):
                events,trace=pair(text,target,'我已经预约了摄影师','预约了摄影师',speaker='甲（含笑打趣）')
                self.assertFalse(events)
                self.assertIn('unconfirmed_setups',trace)

    def test_ordinary_suggestion_cannot_anticipate_an_unrelated_later_loss(self):
        for later,reply in [('孩子们也想一起唱歌','也想一起唱歌'),('有人丢了工作被开除了','被开除了')]:
            events,_=pair('咱们一起唱歌吧','一起唱歌吧',later,reply,middle=['门口是谁','先接个电话'])
            self.assertFalse(events)

    def test_a_past_plan_or_inclusive_pronoun_does_not_make_a_transaction_playful(self):
        for text in ('刚才咱们谈妥的钱怎么付下周五打到这个账户',
                     '下次来不如坐车这次货款已经凑齐了下周五打到这个账户'):
            with self.subTest(text=text):
                events,_=pair(text,'打到这个账户','他们正等着这笔资金','这笔资金')
                self.assertEqual([e['quote'] for e in events],['打到这个账户'])

    def test_a_denial_or_joke_about_a_change_cannot_corroborate_an_offer(self):
        for later,reply in [('我没说要跟你分手','跟你分手'),('谁说我要辞职','我要辞职'),
                            ('我说退婚是开玩笑的','退婚'),('我不会跟你离婚的','跟你离婚')]:
            with self.subTest(later=later):
                events,_=pair('一起去看电影吧','看电影吧',later,reply)
                self.assertFalse(events)

    def test_relationship_and_concrete_choices_survive_even_when_spoken_gently(self):
        for text,target,later,reply in [
                ('我不许你再见她','不许你再见她','她是我的亲生母亲','亲生母亲'),
                ('别让他们知道我们的关系','别让他们知道','我们早就结婚了','结婚了'),
                ('这次咱们就领证吧','领证','我以为你在开玩笑','开玩笑'),
                ('你愿意做我女朋友吗','做我女朋友','我愿意','我愿意'),
                ('我没有开玩笑我们离婚吧','离婚','那孩子怎么办','孩子怎么办'),
                ('我们到此为止吧','到此为止','我想再试一次','再试一次'),
                ('这笔债我来承担吧','我来承担','你一直都在骗我','在骗我'),
                ('要不我现在就撤诉吧','撤诉','不用替我求情','替我求情')]:
            with self.subTest(text=text):
                events,trace=pair(text,target,later,reply,speaker='甲（温柔）')
                event,=events
                self.assertEqual(event['quote'],target)
                self.assertEqual(event['strength'],1)
                self.assertNotIn('unconfirmed_setups',trace)

    def test_a_question_particle_alone_cannot_overrule_a_performed_accusation(self):
        events,_=pair('原来你也把我当笑话了吧','当笑话','我只是想解释','想解释',speaker='甲（心寒质问）')
        self.assertEqual([e['quote'] for e in events],['当笑话'])
        events,_=pair('那我们明天见','明天见','我把门票带上','门票带上')
        self.assertFalse(events)

    def test_measured_answer_can_turn_a_gentle_request_into_a_real_setup(self):
        events,_=pair('等放假咱们再去看雪吧','看雪吧','我可能走不开了','走不开了')
        self.assertFalse(events)
        events,_=pair('等放假咱们再去看雪吧','看雪吧','我们分手吧','分手')
        self.assertEqual([e['quote'] for e in events],['看雪吧'])
        for kw in (dict(other='甲'),dict(delay=185),dict(middle=['先点餐','今天吃鱼'])):
            with self.subTest(**kw):
                events,_=pair('等放假咱们再去看雪吧','看雪吧','我们分手吧','分手',**kw)
                self.assertFalse(events)

    def test_a_later_reversal_can_repeat_a_real_object_across_several_lines(self):
        events,_=pair('咱们去挑婚纱吧','挑婚纱','婚纱退了我决定退婚','婚纱退了我决定退婚',
                      middle=['颜色想好了','白色的'])
        self.assertEqual([e['quote'] for e in events],['挑婚纱'])
        events,_=pair('咱们去挑婚纱吧','挑婚纱','婚纱挑好就发照片','婚纱挑好',middle=['选白色'])
        self.assertFalse(events)

    def test_an_immediate_reply_can_reveal_a_real_sacrifice_in_the_same_scene(self):
        events,_=pair('你自己选一张吧','自己选','她把仅有的一张票让给你了','仅有的一张票',speaker='甲（温柔）')
        self.assertEqual([e['quote'] for e in events],['自己选'])
        events,_=pair('你自己选一张吧','自己选','你手里还有一张票','一张票',speaker='甲（温柔）')
        self.assertFalse(events)

    def test_failed_second_alignment_is_not_a_tone_rejection(self):
        events,trace=pair('我来收拾吧','收拾吧','我带你去上课','去上课',missing='课')
        self.assertFalse(events)
        self.assertTrue(trace['unmatched_speech'])
        self.assertNotIn('unconfirmed_setups',trace)

    def test_a_verified_cross_episode_offer_is_not_a_local_unrelated_suggestion(self):
        line=dict(text='要不这个位置你先坐吧',speaker='老师（温柔）',scene='排练厅')
        peer=dict(text='她把最后一次上台的机会留给你',speaker='同学',scene='校园')
        script={3:[line],4:[peer]}
        calls=[((3,1),(4,1),'这个位置你先坐吧','最后一次上台的机会')]
        proposal=dict(a_line=1,b_word='你先坐吧',c_other='上台的机会',d_feel='心疼')
        entry=story._evidence(proposal,script,3,calls,1,1)
        original=spoken(1,line['text'],line['speaker'],30)
        events=story.anchor_story([entry],[original],[],{},spoken=script[3])
        event,=spotting._distinct_events(events)
        self.assertEqual(event['frame'],30+line['text'].index('你先')*2)
        self.assertEqual(event['script_link']['other_episode'],4)
        changed=dict(original,speaker='别人')
        self.assertFalse(story.anchor_story([entry],[changed],[],{},spoken=script[3]))


if __name__=='__main__':
    unittest.main()
