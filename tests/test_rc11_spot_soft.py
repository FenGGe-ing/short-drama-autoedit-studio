"""Personal requests in measured speech. No model, video decoder, network or project."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sfx_rhythm as rhythm
from tests import test_score_evidence_spots as score
from tests.test_rc11_spot_design import edit
from tests.test_rc11_spot_links import pair
from tests.test_rc11_spot_identity import review


def nomination(key,text,q,kind='key_line',strength=1):
    return dict(score.hit(key,q,text,kind+'/hit'),strength=strength,r='此刻暗藏戏剧性反转，揭穿对方动机')


def created(text,q,tone='温柔亲切',kind='key_line',strength=1):
    return edit([text],[nomination('L1S1',text,q,kind,strength)],speaker='角色甲（'+tone+'）')


class SoftRequestTests(unittest.TestCase):
    def test_daily_plans_need_more_than_an_invented_motive_or_emphasis(self):
        for text,q,tone in [('不如咱们今天早些收工吧','早些收工','恍然大悟'),
                           ('我只想再和你多住两晚','多住两晚','温柔亲切'),
                           ('我还想跟你多相处一阵子','多相处一阵子','温言'),
                           ('可不可以再留两个小时呀','再留两个小时','亲昵'),
                           ('你能不能留下来陪我一会儿','陪我一会儿','平静'),
                           ('你能再陪陪我吗','再陪陪我','微笑'),
                           ('你明天晚些来接我','晚些来接我','轻松自然'),
                           ('我想再跟你说几句话','再跟你说几句话','温柔'),
                           ('我们改天再去约个会吧','去约个会','欣喜')]:
            with self.subTest(text=text):
                result=created(text,q,tone)
                self.assertFalse(result['events'] or result.get('standby'),result)
                self.assertEqual(result['rejected'][0]['stage'],'editorial')

    def test_both_entry_points_and_remote_format_without_an_actor_annotation(self):
        text='要不咱俩明天晚点出发吧'
        q='晚点出发'
        for kind,level in [('key_line',1),('shock_line',3),('reaction_turn',2)]:
            with self.subTest(kind=kind):
                self.assertFalse(created(text,q,'平静',kind,level)['events'])
                for api in (True,False):
                    proposal=nomination('L1S',text,q,kind,level)
                    result=score.EvidenceSpots().review({},[score.cue(text)],[proposal],api=api)
                    self.assertFalse(result['events'] or result.get('standby'),result)
                    self.assertEqual(result['rejected'][0]['q'],q)

    def test_the_modal_can_be_in_an_earlier_caption_of_the_same_turn(self):
        text=['不如咱俩明天','提前收工']
        r=edit(text,[nomination('L1S2',''.join(text),text[1])],speaker='甲（思索）')
        self.assertFalse(r['events'],r)
        self.assertIn('日常安排',r['rejected'][0]['reason'])

    def test_the_actual_offer_can_still_be_a_verified_setup(self):
        text='不如咱俩下周再见面吧'
        original,_=pair(text,'再见面吧','我已经决定跟你分手了','分手',speaker='甲（温柔）')
        self.assertEqual([e['quote'] for e in original],['再见面吧'])
        self.assertFalse(created(text,'再见面吧')['events'])

    def test_decisions_threats_deadlines_and_ironic_reversals_keep_the_measured_word(self):
        for text,q,tone,kind in [
                ('我已经决定和你分手','和你分手','温柔','key_line'),
                ('我们分手吧','分手','平静决绝','key_line'),
                ('咱们以后再也不联系了','不联系了','认真','key_line'),
                ('我只剩下两天了你再陪我一会儿吧','陪我一会儿','轻声','key_line'),
                ('你再敢迟到我就开除你','开除你','威胁','key_line'),
                ('要不签完离婚协议再回家吧','再回家','平静','key_line'),
                ('不如等你出狱以后再回家吧','再回家吧','冷幽默','key_line'),
                ('恭喜你提前下班了因为你被开除了','开除','含笑打趣','shock_line'),
                ('你面前的司机才是亲生父亲','亲生父亲','含笑打趣','shock_line')]:
            with self.subTest(text=text):
                r=created(text,q,tone,kind)
                self.assertEqual(len(r['events']),1,r)
                self.assertEqual(r['events'][0]['frame'],15+3*text.index(q))

    def test_an_offer_does_not_veto_a_distinct_fact_or_a_confirmed_recognition(self):
        first=created('不如先睡觉吧但合同我已经签了','已经签了','温柔')
        self.assertEqual([e['quote'] for e in first['events']],['已经签了'])
        second=created('原来保安才是总经理要不今天提早收工吧','保安才是总经理','平静','shock_line')
        self.assertEqual([e['quote'] for e in second['events']],['保安才是总经理'])
        for scoring in (False,True):
            self.assertEqual([e['quote'] for e in review(scoring=scoring)['events']],['苏董'])

    def test_a_breakup_needs_a_real_decision_and_the_emphasis_must_be_on_the_turn(self):
        for text,tone in [('我们分手吧','撒娇'),('我不想分手','坚决'),('我们分手吗','严肃')]:
            with self.subTest(text=text):
                self.assertFalse(created(text,'分手',tone)['events'])
        text='恭喜你提前下班了因为你被开除了'
        event,=created(text,'被开除','含笑打趣','shock_line')['events']
        self.assertEqual((event['focus_word'],event['frame']),('开除',15+3*text.index('开除')))
        self.assertFalse(created('不如等你出狱以后再见面吧','再见面吧','冷幽默')['events'])

    def test_evidence_and_original_delivery_are_not_inferred_from_model_reason(self):
        text='我想跟你再住两晚'
        q='再住两晚'
        spot=dict(quote=q,effect='key_line',family='hit',kind='speech',reason='只是普通商量',frame=22)
        context=dict(heard=text,words=text,speaker='乙（亲昵）',char_frames=[(c,10+i*2) for i,c in enumerate(text)])
        self.assertTrue(rhythm._speech_issue(spot,context))
        self.assertFalse(rhythm._speech_issue(dict(spot,direct_response=True),context))
        self.assertFalse(rhythm._speech_issue(spot,dict(context,speaker='乙（哽咽绝望）')))
        self.assertFalse(rhythm._speech_issue(dict(spot,effect='reaction_turn',family='drop'),context))

    def test_a_real_scene_change_remains_when_the_speech_nomination_is_removed(self):
        text='不如咱俩早些收工吧'
        pic=score.hit('F00100V','','驾驶室叠化到病房','visual_transition/whoosh','place_change')
        result=score.EvidenceSpots().review({50:'驾驶室中有人转身',100:'驾驶室方向盘叠化至病房窗边'},
                [score.cue(text,start=12)],[nomination('L1S',text,'早些收工'),pic],cuts=[100])
        self.assertEqual(result['verified_scene_cuts'],[100])
        self.assertEqual([(e['effect'],e['native_frame']) for e in result['events']],
                         [('visual_transition',score.native(100))])


if __name__=='__main__':
    unittest.main()
