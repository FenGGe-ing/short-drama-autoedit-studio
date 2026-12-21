"""Regression checks for evidence spanning multiple model windows and isolated speech."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from audio_mix_preview import measured_accent,_sustained_bass
import sound_spotting as engine
from sfx_guide import VARIANTS,ranked_assets,unsuitable_tone
from sfx_rhythm import distinct_events


def spoken(text,at,line=1):
    timed=[(c,at+2*i,45000+2*(at+2*i)) for i,c in enumerate(text)]
    return dict(frame=at,end=at+2*len(text),words=text,heard=text,line=line,
                kind='speech',speaker='甲',scene='办公室',source='场次素材.mov',actions='',
                source_seconds=[1.,3.],timed_characters=timed,char_frames=[(c,t) for c,t,_ in timed])


class CrossWindowEvidence(unittest.TestCase):
    def setUp(self):
        self.intro=spoken('本次一共消费',58)
        self.value=spoken('二十六万七千元',73,2)
        self.detail=spoken('这边是明细您核对一下',91,3)
        self.spoken=[self.intro,self.value,self.detail]
        self.view=dict(frame=181,text='结账单特写，显示合计金额￥267,000.00元')
        self.item=dict(id='V',beat='V',cue='reaction_turn/whoosh',basis='reaction',
                       proof='V男子双眼瞪大',q='',r='男子突然震惊',strength=2,asset_id='bass')
        self.picture=dict(kind='picture',frame=138,seen='男子突然瞪大双眼',comparison=True)
        self.assets=[dict(id='bass',family='hit')]

    def replay(self,views=None,spoken_marks=None):
        rejected=[dict(id='V',fx='reaction_turn',proof=self.item['proof'])]
        proposals=list(engine._score_reactions(dict(V=self.picture),[self.item],rejected,self.assets))
        answer=list(engine._bill_disclosures(proposals,views if views is not None else [self.view],
            spoken_marks if spoken_marks is not None else self.spoken,rejected,self.assets))
        self.assertEqual(bool(answer),not rejected)
        return distinct_events(answer)

    def test_exact_bill_relocates_a_real_nomination_to_an_earlier_spoken_word(self):
        result,=self.replay()
        self.assertEqual((result['id'],result['frame'],result['native_frame']),('L2S',73,45146))
        self.assertEqual(result['model_anchor_frame'],138)
        self.assertEqual(result['total_observation'],self.view)
        self.assertEqual(result['quote'],self.value['words'])
        self.assertEqual(result['asset_id'],'bass')
        self.assertEqual(self.item['cue'],'reaction_turn/whoosh')

    def test_approximate_different_or_unlabelled_amount_does_not_qualify(self):
        for text in ('应付267.00元','总计26,700元','合计金额267,000.15元','账户编号267000元',
                     '合计26,700,0元','大约267000元'):
            with self.subTest(text=text):
                self.assertFalse(self.replay([dict(self.view,text=text)]))
        self.assertFalse(self.replay([dict(self.view,frame=450)]))
        self.assertFalse(self.replay([self.view,dict(self.view,text='总计345000元')]))
        self.assertFalse(self.replay([]))

    def test_bill_requires_same_exchange_measured_speech_and_no_prior_disclosure(self):
        cases=[[self.value,self.detail],[self.intro,self.value],
               [self.intro,dict(self.value,char_frames=[]),self.detail],
               [self.intro,self.value,dict(self.detail,source='别场.mov')],
               [spoken('假如本次一共消费',55),self.value,self.detail],
               [self.intro,self.value,spoken('还需补交五万元',90,4),self.detail],
               [spoken('原价二十六万七千元',10),*self.spoken]]
        for marks in cases:
            self.assertFalse(self.replay(spoken_marks=marks))

    def test_picture_and_candidate_must_both_support_a_strong_reaction(self):
        original=self.picture.copy()
        for change in (dict(comparison=False),dict(seen='男子在说话')):
            self.picture=dict(original,**change)
            self.assertFalse(self.replay())
        self.picture=original
        first=self.item.copy()
        for change in (dict(asset_id=''),dict(strength=1),dict(basis='place_change'),dict(r='他正常发言')):
            self.item=dict(first,**change)
            self.assertFalse(self.replay())

    def test_integer_group_boundaries_and_zeros_remain_explicit(self):
        self.assertIn('一亿零六百三十万零五元',engine._total_names('106,300,005'))
        self.assertIn('十二万元',engine._total_names('120000'))
        self.assertIn('12万元',engine._total_names('120000'))
        self.assertNotIn('一万八元',engine._total_names('18000'))

    def test_a_document_nomination_can_back_an_exact_signed_amount_but_never_an_estimate(self):
        picture=dict(frame=74,kind='picture',comparison=True,seen='男子手持棕色文件夹')
        action=dict(id='V',beat='V',q='协议',cue='clue_ding/ding',strength=2,
                    proof='男子递来文件夹',r='他手持协议走来',asset_id='bell')
        target=spoken('那笔八百万的项目谈成了',78,4)
        note=spoken('协议在这里',105,5)
        result=engine._document_result(picture,action,[target,note],[])
        self.assertEqual((result['effect'],result['quote'],result['native_frame']),('shock_line','八百万',45164))
        self.assertEqual(result['model_anchor_id'],'V')
        self.assertEqual(result['document_confirmation'],note['words'])
        for marks in ([target],[target,dict(note,source='不同场景.mov')],
                      [spoken('预计八百万的项目谈成了',78,4),note],[spoken('八百万的项目正在谈',78,4),note]):
            self.assertIsNone(engine._document_result(picture,action,marks,[]))
        self.assertIsNone(engine._document_result(dict(picture,seen='男子空手站在门口'),action,[target,note],[]))

    def test_timeline_camera_change_is_not_a_change_of_place(self):
        transition=dict(id='V',effect='visual_transition',kind='picture',evidence='place_change',
                        family='whoosh',frame=410,proof='镜头切换，画面空间发生了变化')
        def accepted(before,after):
            return bool(distinct_events([dict(transition,_support=dict(previous_view=before,seen=after))]))
        self.assertFalse(accepted('室内女方特写','室内，两人交谈的中景'))
        self.assertFalse(accepted('男子手持文件夹站在医院走廊','室内，同一名男子递出文件夹'))
        self.assertFalse(accepted('办公室前景手持平板','办公室桌旁出现另一位男子'))
        self.assertFalse(accepted('','会议室全景'))
        self.assertTrue(accepted('男子坐在餐桌旁','会议室全景'))
        self.assertTrue(accepted('室外两人握手','室内男子低头看书'))


class EditedReactionTests(unittest.TestCase):
    """Use a matching face, a failed sweep and a verified spoken exchange, never a quota."""
    def setUp(self):
        self.lead=spoken('我亲眼看见他进了那家公司',52,1)
        self.mark=spoken('他该不会被别人收买了啊',92,2)
        self.reply=spoken('你别乱讲',125,3)
        self.picture=dict(kind='picture',frame=88,comparison=True,seen='女人瞪大双眼明显震惊')
        self.asset=[dict(id='bass',family='hit')]
        self.event=dict(id='F00088V',beat='F00088V',kind='picture',effect='reaction_turn',family='whoosh',
                        frame=88,strength=1,evidence='reaction',quote='',reason='她突然吃惊',
                        proof='F00088V女人双眼圆睁，表情惊讶')

    def price(self):
        self.lead=spoken('这里的东西太贵了',60,1)
        self.mark=spoken('每件外套居然要两万元',88,2)
        self.reply=spoken('你想要什么颜色',126,3)
        self.event.update(reason='她对标出的价格十分震惊',strength=2,frame=115)
        self.picture.update(frame=115)

    def resolve(self,*,basis='reaction',asset='bass',same_window=True,near=True,duplicate=False,earlier=(),
                winner=None):
        event=dict(self.event,_support=dict(seen=self.picture['seen']))
        nearby=[dict(start=self.mark['frame'],end=self.mark['end'],words=self.mark['words'])] if near else []
        points={event['id']:dict(self.picture,nearby_spoken=nearby)}
        if same_window:
            points.update(L2S=self.mark)
        hit=dict(id=event['id'],proof=event['proof'],basis=basis,cue='reaction_turn/whoosh',asset_id=asset)
        engine._keep_spoken_context(event,points,[hit],self.asset)
        raw=[event]
        declined=[dict(id=event['id'],fx='reaction_turn',proof=event['proof'])]
        if duplicate:
            declined[0].update(kept_id='other')
        events=[winner] if winner else []
        before=engine._earlier_events(raw,150)
        engine._retime_score_reactions(raw,events,declined,[*earlier,self.lead,self.mark,self.reply],self.asset)
        self.assertEqual(before,engine._earlier_events(raw,150))
        recovered=[v for v in events if v is not winner]
        self.assertEqual(bool(recovered),not declined)
        return recovered

    def test_one_spoken_allegation_needs_both_witness_and_immediate_denial(self):
        event,=self.resolve()
        self.assertEqual((event['id'],event['frame'],event['native_frame']),('L2S',106,45212))
        self.assertEqual((event['quote'],event['focus_word'],event['model_picture_frame']),('被别人收买','收买',88))
        self.assertEqual((event['asset_id'],event['strength'],event['evidence']),('bass',1,'spoken'))
        self.assertEqual(event['spoken_exchange']['next_word_frame'],125)
        for text in ('他今天在哪儿','听说有人看到他了','我也不确定'):
            with self.subTest(text=text):
                self.lead=spoken(text,60)
                self.assertFalse(self.resolve())
        self.setUp()
        for text in ('不清楚','谢谢你','他回来了','是吗','我想回家了'):
            self.reply=spoken(text,125)
            self.assertFalse(self.resolve())
        self.reply=spoken('你别乱讲',260)
        self.assertFalse(self.resolve())

    def test_only_observed_face_and_reaction_nomination_with_real_spoken_support(self):
        for option in (dict(basis='impact'),dict(asset='air'),dict(same_window=False),dict(near=False),
                       dict(duplicate=True),dict(earlier=[spoken('他被别人收买了',10)])):
            with self.subTest(option=option):
                self.assertFalse(self.resolve(**option))
        for row,changes in (
                (self.picture,[dict(seen='她抬起手腕，嘴微张'),dict(seen='她惊讶地说话'),dict(comparison=False)]),
                (self.event,[dict(proof='F00088V她转身'),dict(reason='她继续说话'),dict(beat='F00001V')]),
                (self.lead,[dict(source='另一个房间.mov'),dict(timed_characters=[])]),
                (self.mark,[spoken('他该不会被别人夸了吧',92,2),dict(timed_characters=[]),
                            dict(timed_characters=self.mark['timed_characters'][:-1]),
                            dict(timed_characters=[(c,f,None) for c,f,n in self.mark['timed_characters']])]),
                (self.reply,[dict(timed_characters=[]),dict(source='其他房间.mov')])):
            for change in changes:
                with self.subTest(change=change):
                    old=row.copy()
                    row.update(change)
                    self.assertFalse(self.resolve())
                    row.clear()
                    row.update(old)

    def test_price_needs_an_exclaimed_unit_cost_with_a_matching_observation(self):
        self.price()
        event,=self.resolve()
        self.assertEqual((event['quote'],event['frame'],event['native_frame']),('两万元',102,45204))
        self.assertEqual(event['strength'],2)
        self.assertEqual(event['spoken_exchange']['next_word_frame'],126)
        self.assertFalse(self.resolve(earlier=[spoken('两万元',13)]))
        for text in ('每件外套估计要两万吧','一件外套要两万元吗','一件外套只要二十元',
                     '账单一共两万元','如果每件外套居然要两万元'):
            self.mark=spoken(text,88,2)
            self.assertFalse(self.resolve())
        self.price()
        self.event.update(reason='女子听到笑话，十分震惊')
        self.assertFalse(self.resolve())
        self.price()
        self.lead=spoken('给我看下',61)
        self.assertFalse(self.resolve())

    def test_previously_accepted_action_or_existing_beat_takes_precedence(self):
        self.price()
        kept=dict(id='L9S',effect='clue_ding',family='ding',frame=156,kind='picture',quote='手袋')
        self.assertFalse(self.resolve(winner=kept))
        self.assertFalse(self.resolve(winner=dict(kept,frame=398,beat=self.event['beat'])))
        self.assertTrue(self.resolve(winner=dict(kept,frame=398)))


class SplitResults(unittest.TestCase):
    def setUp(self):
        self.claim=spoken('名单已经公布',40)
        self.prior=spoken('没入选',63,2)
        self.first=spoken('考核第一名',95,3)
        self.last=spoken('全对',115,3)
        q=self.first['words']+self.last['words']
        for row in (self.first,self.last):
            row.update(heard=q,speaker='甲（看着试卷）')
        self.picture=dict(kind='picture',line=3,frame=123,earlier=116,comparison=True,
                          label='剪入镜头起点',visual_change=dict(mean=34,area=.36))
        self.item=dict(id='S',beat='S',cue='reaction_turn/whoosh',q=q,strength=2,
                       asset_id='knock',r='翻阅后发现考核结果与刚才的说法相反',
                       proof='甲低头读试卷念出'+q+'随后抬头看乙')
        self.pair=dict(self.item,id='V')
        self.palette=[dict(id='knock',family='hit')]

    def recover(self,*,pair=True,scoring=False,extra=()):
        points=dict(P=self.prior,A=self.first,S=self.last,V=self.picture)
        marks=[self.claim,self.prior,self.first,self.last,*extra]
        hits=[self.item,self.pair] if pair else [self.item]
        rejected=[dict(id='S',fx='reaction_turn',q=self.item['q'])]
        events=list(engine._check_alternate_role({},points,hits,rejected,self.palette,marks,scoring=scoring))
        self.assertEqual(bool(events),not rejected)
        return events

    def test_cited_result_is_one_quiet_attack_on_the_proven_reaction_cut(self):
        result,=self.recover()
        # Even a valid, separate reaction proposal may not double the same beat.
        other=dict(frame=124,id='elsewhere',beat='S',effect='reaction_turn',family='whoosh',kind='picture')
        event,=distinct_events([other,result])
        self.assertEqual((event['id'],event['kind'],event['frame'],event['effect']),('V','picture',123,'shock_line'))
        self.assertEqual((event['model_anchor_id'],event['model_anchor_frame'],event['quote']),('S',115,'全对'))
        self.assertEqual(event['split_evidence']['claim_frame'],63)
        self.assertEqual((event['strength'],event['asset_id']),(1,'knock'))
        self.assertEqual(self.item['cue'],'reaction_turn/whoosh')
        self.assertFalse(self.recover(pair=False))
        self.assertFalse(self.recover(scoring=True))
        self.assertFalse(self.recover(extra=[spoken('别走',128,4)]))
        self.claim=spoken(self.item['q'],40)
        self.assertFalse(self.recover())

    def test_unrelated_or_unmeasured_claim_line_or_picture_cannot_supply_the_other_half(self):
        for source,changes in (
                (self.prior,[dict(source='他处.mov'),dict(char_frames=[]),spoken('没想到',63),
                             spoken('如果没入选',63),spoken('没有落选',63)]),
                (self.first,[dict(line=2),dict(speaker='乙'),dict(source='他处.mov'),dict(char_frames=[]),
                             dict(end=98),dict(char_frames=self.first['char_frames'][::-1])]),
                (self.last,[dict(char_frames=[]),dict(heard='考核第一名大概全对'),dict(char_frames=[('全',115),('对',115)])]),
                (self.picture,[dict(comparison=False),dict(earlier=120),dict(line=9),dict(frame=139),
                               dict(scene_change={'after_scene':'他处'}),dict(visual_change=dict(mean=1,area=0.))]),
                (self.item,[dict(q='考核第一名'),dict(beat='A'),dict(asset_id=''),dict(r='交还作业'),
                            dict(proof='甲看通知书念出考核第一名全对随后抬头')]),
                (self.pair,[dict(beat='V'),dict(proof='甲看试卷念出考核第一名全对'),dict(q='全对')])):
            for change in changes:
                with self.subTest(change=change):
                    old=source.copy()
                    source.update(change)
                    self.assertFalse(self.recover())
                    source.clear()
                    source.update(old)

    def test_both_orders_qualify_but_never_routine_or_repeated_results(self):
        self.assertTrue(engine._result_reversal('不及格','复试满分','全校第一'))
        self.assertTrue(engine._result_reversal('落选','评比冠军','全票通过'))
        for terms in (('倒数第一','比赛第一','第一名'),('淘汰','目标第一','满分'),
                      ('没入选','倒数第一','满分'),('通过','班级第一','满分')):
            self.assertFalse(engine._result_reversal(*terms))


class ContextChecks(unittest.TestCase):
    def test_reverse_shot_during_routine_handoff_does_not_supply_motion(self):
        offer=spoken('你先披上这件外套',59)
        answer=spoken('谢谢你',116)
        shot=dict(id='V',frame=100,kind='picture',effect='reaction_turn',family='whoosh',
                  source=offer['source'],quote='衣服',proof='她猛地转头，推回衣服',
                  _support=dict(label='剪入镜头起点',visual_change=dict(mean=55,area=.4)))
        self.assertFalse(distinct_events([shot],speech=[offer,answer]))
        for words in ([offer], [offer,dict(answer,char_frames=[])],
                      [offer,dict(answer,source='别处.mov')],[spoken('这件衣服是我的',65),answer],
                      [spoken('快走你先披上这件外套',59),answer],
                      [offer,spoken('小心有危险我没事',116)]):
            self.assertTrue(distinct_events([shot],speech=words))
        for emergency in ('两人争抢时打翻茶杯','为抢救伤员递出绷带','挥手夺走衣服','水杯摔碎'):
            strong=dict(shot,proof=shot['proof']+emergency)
            self.assertTrue(distinct_events([strong],speech=[offer,answer]))
        direct=dict(shot,_support=dict(shot['_support'],label='镜头内实帧'))
        self.assertTrue(distinct_events([direct],speech=[offer,answer]))

    def test_picture_pressure_nomination_can_identify_directly_contradicted_spoken_role(self):
        previous=spoken('他是集团总监',50)
        answer=spoken('可他并非集团的员工啊',67,2)
        hit=dict(id='P',beat='D',cue='pressure_hit/hit',fx='pressure_hit',family='hit',
                 q='并非集团的员工',proof='D中可他并非集团的员工啊',strength=2,r='旁人质疑身份')
        picture=dict(kind='picture',line=2,comparison=True,frame=67)
        for mark,expect in [(picture,1),(dict(picture,line=1),0),(dict(picture,comparison=False),0),
                            (dict(picture,frame=1000),0)]:
            rejected=[dict(id='P',fx='pressure_hit',q=hit['q'])]
            candidates=list(engine._check_alternate_role({},dict(P=mark,D=answer),[hit],rejected,[],
                                                        [previous,answer]))
            self.assertEqual(len(candidates),expect)
            if candidates:
                revised,=distinct_events(candidates)
                self.assertEqual((revised['effect'],revised['frame'],revised['model_anchor_id']),('shock_line',71,'P'))
                self.assertEqual(revised['strength'],1)
                self.assertEqual(ranked_assets(VARIANTS,'hit',revised)[0]['id'],'hit_essential')

    def test_award_needs_an_actual_announcement_and_an_immediate_measured_echo(self):
        main=spoken('恭喜你获得国家奖学金',100,2)
        reply=spoken('奖学金',124,3)
        nomination=dict(id='L2S',beat='L2S',q='国家奖学金',cue='pressure_hit/hit',strength=2,proof='L2S台词',
                        r='她从难过到惊喜',family='hit',basis='spoken')
        for marks,expect in [([main,reply],1),([main],0),([main,spoken('我知道',124)],0),
                             ([main,spoken('奖学金',300)],0),([main,dict(reply,char_frames=[])],0),
                             ([spoken('如果你获得国家奖学金',100),reply],0),
                             ([spoken('奖学金和国家奖学金',23),main,reply],0)]:
            active=next(v for v in marks if v['frame']==100)
            rejected=[dict(id='L2S',fx='pressure_hit',q='国家奖学金')]
            result=list(engine._check_alternate_role({},dict(L2S=active),[nomination],rejected,[],marks,scoring=True))
            self.assertEqual(len(result),expect)
            if result:
                event,=distinct_events(result)
                self.assertEqual((event['quote'],event['frame'],event['award_response']['frame']),('国家奖学金',110,124))
                self.assertEqual(event['model_proof'],'L2S台词')
                self.assertEqual(ranked_assets(VARIANTS,'hit',event)[0]['id'],'hit_dreamy3')

    def test_explicit_affiliation_denial_needs_previous_timed_role(self):
        previous=spoken('她就是那家公司的经理',26)
        answer=spoken('可她并非公司的员工啊',50,2)
        hit=dict(id='D',beat='D',cue='shock_line/hit',fx='shock_line',family='hit',basis='spoken',
                 q='并非公司的员工',proof=answer['words'],strength=2,r='当面揭穿她的身份')
        for scoring in (True,False):
            for prior,expected in [([previous],True),([],False),([dict(previous,char_frames=[])],False),
                    ([spoken('公司什么时候开门',26)],False),([spoken('她不是公司的经理',26)],False),
                    ([dict(previous,source='其他地点.mov')],False)]:
                refused=[dict(id='D',fx=hit['fx'],q=hit['q'])]
                promoted=list(engine._check_alternate_role({},dict(D=answer),[hit],refused,[],prior+[answer],scoring=scoring))
                self.assertEqual(bool(promoted),expected)
                if expected:
                    self.assertEqual(promoted[0]['frame'],54)
                    self.assertIn('经理',promoted[0]['identity_correction']['words'])
                    self.assertEqual('native_frame' in promoted[0],scoring)

    def test_repeated_deflection_is_not_a_second_reveal(self):
        prior=spoken('他下单',24)
        item=dict(id='V',kind='speech',effect='shock_line',family='hit',frame=175,quote='是他下单的',
                  proof='是他下单的跟我无关',_support=spoken('是他下单的跟我无关',175))
        self.assertTrue(distinct_events([item]))
        self.assertFalse(distinct_events([item],speech=[prior]))
        self.assertTrue(distinct_events([item],speech=[dict(prior,char_frames=[])]))

    def test_rhetorical_appraisal_and_static_mouth_do_not_justify_a_notification(self):
        for line in ('这不是无理取闹吗','在她眼里我就是个废人','这个包也太漂亮了吧','他从小就会弹琴后来还拿了奖'):
            item=dict(id='D',frame=80,kind='speech',effect='shock_line',family='hit',quote=line,
                      proof=line,_support=spoken(line,80))
            self.assertFalse(distinct_events([item]))
        still=dict(id='V',frame=80,kind='picture',effect='inner_drop',family='drop',proof='她低头闭眼',
                   quote='',_support=dict(heard='这两天工作很忙',visual_change=dict(mean=1.,area=0.)))
        self.assertFalse(distinct_events([still]))
        self.assertTrue(distinct_events([dict(still,proof='她眼中落泪')]))

    def test_a_question_without_public_action_needs_more_than_a_description_of_a_face(self):
        question=dict(id='Q',frame=92,kind='speech',effect='pressure_hit',family='hit',proof='他直视镜头',
                      quote='你也配吗',_support=spoken('你也配吗',92))
        self.assertFalse(distinct_events([question]))
        self.assertTrue(distinct_events([dict(question,proof='他当众怒斥，你也配吗')]))

    def test_water_drop_requires_a_real_turn_and_space_before_the_next_word(self):
        item=dict(id='V',frame=100,kind='picture',effect='inner_drop',family='drop',proof='她闭眼轻轻叹气',
                  quote='',_support=dict(heard='明天再说',visual_change=dict(mean=22.,area=.3)))
        self.assertFalse(distinct_events([item]))
        change=dict(item,proof='她突然怔住，眼泪流了下来')
        self.assertFalse(distinct_events([change],speech=[spoken('我们先走',106)]))
        self.assertTrue(distinct_events([change],speech=[spoken('我们先走',130)]))

    def test_hostile_line_avoids_the_success_bell_when_an_alternative_exists(self):
        bright=dict(id='hit_dreamy3')
        self.assertTrue(unsuitable_tone(bright,dict(effect='pressure_hit')))
        self.assertTrue(unsuitable_tone(bright,dict(effect='shock_line',total_observation={'frame':78})))
        self.assertTrue(unsuitable_tone(bright,dict(effect='shock_line',quote='几十万',reason='听清报价后感叹价格太贵')))
        self.assertTrue(unsuitable_tone(bright,dict(effect='shock_line',proof='录取通知书到了')))
        self.assertFalse(unsuitable_tone(bright,dict(effect='shock_line',proof='录取通知书到了',
                                                     award_response={'frame':120})))
        self.assertFalse(unsuitable_tone(dict(id='hit_essential'),dict(effect='pressure_hit')))


class VocalOnsets(unittest.TestCase):
    def test_late_low_swell_is_distinct_from_one_vowel_or_steady_music(self):
        t=np.arange(24000)/8000
        bass=.20*np.sin(2*np.pi*57*t)
        voice=.06*np.sin(2*np.pi*167*t)
        swell=bass*np.clip((t-1.06)*12,0,1)*np.clip((1.69-t)*10,0,1)
        retained=measured_accent(voice+swell,0,25,'hit',speech=True)
        self.assertEqual(retained['feature'],'sustained_bass')
        self.assertGreater(retained['record_end_frame']-retained['record_frame'],8)
        self.assertIsNone(_sustained_bass(voice+bass,0,25,True))
        self.assertIsNone(_sustained_bass(voice+swell*(t<1.29),0,25,True))

    def test_sudden_vowel_and_a_real_bass_impact_are_distinguished(self):
        t=np.arange(8000)/8000
        envelope=np.exp(-9*t)
        for pitch in (112,145,201):
            fundamental=2*np.pi*pitch*t
            vowel=.22*(np.sin(fundamental)+.30*np.sin(2*fundamental)+.12*np.sin(3*fundamental))*envelope
            audio=np.r_[np.zeros(8000),vowel]
            self.assertIsNone(measured_accent(audio,0,25,'hit',speech=True))
        impact=np.r_[np.zeros(8000),.4*np.sin(2*np.pi*66*t)*envelope]
        self.assertEqual(measured_accent(impact,0,25,'hit',speech=True)['feature'],'impact')


if __name__=='__main__':
    unittest.main()
