"""Evidence of negotiation, changed stakes, and musical contrast on both clocks."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from tests.test_rc11_bgm_phrasing import part,spoken,play
import music_match
from music_sections import check_social_context, mark_business_context, plan_sections, Verdict


class ProductionContext(unittest.TestCase):
    def test_formal_bargaining_leads_to_pressure_only_with_evidence_in_same_scene(self):
        from music_sections import _negotiation_lead
        def kind(verified=True,topics=2,**kwargs):
            a=dict(kind='neutral',formal_context=verified,business_context=dict(topic_lines=topics,corporate_lines=1))
            b=dict(kind='argument',intensity=3,hard_boundary=True,start_frame=845,end_frame=1458)
            _negotiation_lead(a,{**b,**kwargs})
            return a['kind']
        self.assertEqual(kind(),'suspense')
        for x in [kind(False),kind(topics=1),kind(narrative_boundary='scene'),kind(narrative_boundary='time'),
                  kind(kind='warmth'),kind(hard_boundary=False),kind(end_frame=901),kind(intensity=1)]:
            self.assertEqual(x,'neutral')

    def test_business_opening_without_a_dialogue_label_stays_professional(self):
        for flag in ['business_context','formal_context']:
            section={'kind':'neutral',flag:True}
            for title in ('纯真日常','校园的抒情日常','浪漫约定','温馨日常'):
                self.assertTrue(music_match._pressure_mismatch(section,title))
            self.assertFalse(music_match._pressure_mismatch(section,'《温馨故事》观察'))
            self.assertFalse(music_match._pressure_mismatch(section,'城市工作日常'))
        self.assertFalse(music_match._pressure_mismatch(dict(kind='neutral'),'纯真日常'))

    def test_a_short_ambiguous_view_does_not_own_a_sustained_dispute(self):
        for at,end in ((24,1022),(39,864),(65,795)):
            parts=[part(0,at,'suspense',timing=dict(basis='edited_picture'),evidence_type='V'),
                   part(at,end,'argument',3,music_treatment='beat',evidence='我要当面把责任说清楚'),
                   part(end,end+476,'suspense',1,music_treatment='carry',evidence='下面请出示货单原件')]
            plan,_=play(parts)
            self.assertEqual([s['score_kind'] for s in plan['cues']],['argument','suspense'])
            self.assertEqual(plan['song_changes'][0]['dramatic_frame'],end)
            self.assertEqual(plan['narrative_analysis']['music_windows'][0]['opening_pickup']['frame'],at)

    def test_an_established_quiet_exchange_is_not_an_opening_accident(self):
        parts=[part(0,469,'suspense'),
               part(469,1340,'argument',3,music_treatment='enter',evidence='我们要求撤销新规')]
        plan,_=play(parts)
        self.assertEqual(plan['cues'][0]['score_kind'],'suspense')
        self.assertNotIn('opening_pickup',plan['narrative_analysis']['music_windows'][0])

    def test_one_neutral_introduction_builds_into_a_dispute_and_preserves_the_later_change(self):
        for page,lead,spoken_at in ((True,163,37),(False,132,8),(False,185,26)):
            turn=lead+784
            parts=[part(0,spoken_at,'neutral',0,score=False),
                   part(spoken_at,lead,'neutral',trigger_line=1,evidence='我带来了订购清单'),
                   part(lead,turn,'argument',3,music_treatment='enter',trigger_line=2,evidence='为何私自调低了价格'),
                   part(turn,turn+471,'suspense',1,music_treatment='carry',trigger_line=3,evidence='让我先翻翻旧账')]
            cues=[spoken(1,spoken_at,spoken_at+31,'我带来了'),spoken(1,spoken_at+33,lead-5,'订购清单'),
                  spoken(2,lead,lead+115,'为何私自调低了价格'),spoken(3,turn,turn+70,'让我先翻翻旧账')]
            plan,_=play(parts,cues=cues,page=page)
            self.assertEqual([c['score_kind'] for c in plan['cues']],['argument','suspense'])
            self.assertEqual(plan['cues'][0]['arc'],'build')
            self.assertEqual(plan['cues'][0]['section_shape'][1]['kind'],'neutral')
            self.assertEqual([c['frame'] for c in plan['song_changes']],[turn])
            pickup=plan['narrative_analysis']['music_windows'][0]['opening_pickup']
            self.assertEqual(pickup,dict(basis='spoken_setup',frame=lead,prior_kind='neutral',solo_frames=lead-15))
            self.assertFalse(plan['coverage']['uncovered_frames'])

    def test_a_brief_independent_scene_decision_or_reversal_keeps_its_own_music(self):
        for details in (dict(kind='reveal',score_kind='reveal',phase='discovery'),
                        dict(kind='warmth',score_kind='warmth'),dict(music_treatment='enter'),
                        dict(evidence='我决定辞职了'),dict(phase='release'),
                        dict(timing=dict(basis='speech',protected_action_frames=[[2,46]]))):
            opening=part(0,153,'neutral',evidence='我们两边各说一句')
            opening.update(details)
            plan,_=play([opening,part(153,1231,'argument',3,music_treatment='enter',evidence='你们根本没有权力')])
            self.assertEqual(plan['song_changes'][0]['frame'],153)
            self.assertNotIn('opening_pickup',plan['narrative_analysis']['music_windows'][0])

    def test_two_live_answers_and_a_long_establishing_view_each_keep_the_short_first_line(self):
        for lead,num in ((167,2),(308,1)):
            start=lead-116
            cues=[spoken(1,start,start+41,'他还没有来'),spoken(num,start+45,lead-8,'那就再等会儿')]
            parts=[part(0,start,'neutral',0,score=False),part(start,lead,'neutral',trigger_line=1),
                   part(lead,lead+643,'argument',3,music_treatment='enter',evidence='我们没有时间继续等了')]
            plan,_=play(parts,cues=cues)
            self.assertEqual(plan['song_changes'][0]['frame'],lead)
            self.assertNotIn('opening_pickup',plan['narrative_analysis']['music_windows'][0])

    def context(self,*,setting='会馆',third='明天去办股权转让手续',action='',
                caption=False,prior='menace',first='少来欺骗我',greeting='师兄，多谢您还惦记着我的事',
                fourth='其他股东还在等您签字',speaker='客人'):
        text=[first,greeting,third,fourth]
        places=[setting,'会馆','会馆','会馆']
        lines=[dict(text=t,scene=places[i],speaker=who,action_before=action if i==1 else '')
               for i,(t,who) in enumerate(zip(text,['工人',speaker,'钱庄掌柜',speaker]))]
        cues=[spoken(i+1,start,start+95,t,'caption_only' if caption else 'speech')
              for i,(start,t) in enumerate(zip([60,420,589,782],text))]
        parts=[part(0,420,prior,2,trigger_line=1,evidence=first,scene=setting),
               part(420,1020,'warmth',trigger_line=2,evidence=greeting,scene=places[1],music_treatment='enter')]
        return parts,lines,cues

    def test_courtesy_during_unresolved_pressure_preserves_the_stakes(self):
        parts,lines,cues=self.context()
        plan,_=play(parts,lines=lines,cues=cues)
        self.assertEqual(plan['sections'][1]['kind'],'warmth')
        self.assertEqual(plan['sections'][1]['score_kind'],'suspense')
        self.assertEqual(plan['cues'][1]['score_kind'],'suspense')
        self.assertIn('争议',plan['song_changes'][0]['change_reason'])

    def test_business_context_requires_an_independent_topic_and_real_delivery(self):
        for case in (dict(caption=True),dict(third='我们下次再聚吧',fourth='你带了什么好吃的'),
                     dict(action='两人握手言和'),dict(action='小心地抱住孩子，安慰她'),
                      dict(action='温柔地笑着',greeting='妈妈，您也过来看看啊'),
                     dict(greeting='对不起，刚才我错了',third='没关系，我原谅你了'),
                     dict(greeting='您辛苦了，喝口水再走吧')):
            with self.subTest(case=case):
                parts,lines,cues=self.context(**case)
                check_social_context(parts,lines,cues,[])
                self.assertEqual(parts[-1]['score_kind'],'warmth')
        parts,lines,cues=self.context(setting='室外',third='我等你上楼',fourth='还有三张订单没签字')
        check_social_context(parts,lines,cues,[])
        self.assertNotEqual(parts[-1]['score_kind'],'suspense')

    def test_verified_picture_cuts_separate_formal_topics_even_if_script_has_one_heading(self):
        for picture,kind in (([dict(start_frame=390,scene_change=True)],'neutral'),
                             ([dict(start_frame=0,scene_cut_frames=[565])],'warmth')):
            parts,lines,cues=self.context()
            check_social_context(parts,lines,cues,[],picture)
            self.assertEqual(parts[-1]['score_kind'],kind)

    def test_conversation_under_pressure_reaches_the_opening_score(self):
        lines=[dict(speaker=k,text=t,scene='拍卖会') for k,t in (
            ('店主','您先直说，还想改什么条款'),('客户','供货合同的落款和日期都不对'),
            ('买家','我们是老朋友，肯定优先考虑您的订单'),('店主','你们有本事就起诉我'))]
        points=[46,231,509,775]
        cues=[spoken(i+1,x,x+100,l['text']) for i,(x,l) in enumerate(zip(points,lines))]
        parts=[part(0,46,'neutral',0,score=False),part(46,231,'neutral',trigger_line=1),
               part(231,509,'suspense',2,trigger_line=2,music_treatment='enter'),
               part(509,775,'warmth',trigger_line=3),part(775,1324,'argument',3,trigger_line=4,music_treatment='enter')]
        plan,_=play(parts,cues=cues,lines=lines)
        self.assertEqual([c['score_kind'] for c in plan['cues']],['suspense','argument'])
        self.assertEqual(plan['song_changes'][0]['frame'],775)

    def test_cheerful_title_cannot_hide_behind_generic_bed_or_fallback(self):
        for context in (dict(kind='suspense'),dict(kind='neutral',formal_context=True),
                        dict(kind='neutral',requested_kind='menace')):
            with patch('music_match.analyze') as analyze:
                verdict=music_match.match_excerpt({},'童趣日常.wav',8.,context,'.')
                self.assertFalse(verdict['appropriate'])
                analyze.assert_not_called()
        self.assertFalse(music_match._pressure_mismatch(dict(kind='light'),'童趣日常'))
        self.assertFalse(music_match._pressure_mismatch(dict(kind='suspense'),'《童趣日常》暗影'))

    def test_valid_same_colour_entry_survives_early_semantic_merge(self):
        lines=[dict(speaker='朋友',text='我们坐下来聊聊',scene='亭子'),
               dict(speaker='朋友',text='从今天起就住在我家',scene='亭子')]
        cues=[spoken(i+1,k,k+80,line['text']) for i,(k,line) in enumerate(zip((0,556),lines))]
        decisions={i:Verdict('warmth',1,'确认这一阶段',line['text'],music=2,evidence_key=f'F{k:05d}/D')
                   for i,(k,line) in enumerate(zip((0,556),lines))}
        with patch('music_sections._semantic',return_value=(decisions,{0,1},{'windows':[]})):
            parts,_=plan_sections({},'.',lines,cues,[],1300)
        self.assertEqual([s['start_frame'] for s in parts],[0,556])
        plan,_=play(parts,lines=lines,cues=cues)
        self.assertEqual(plan['song_changes'][0]['frame'],556)

    def test_workplace_preference_follows_the_scene_and_not_family_or_period_music(self):
        parts=[part(0,410,'argument',scene='会议室'),
               part(410,840,'suspense',scene='王府大殿'),
               part(840,1210,'warmth',scene='董事办公室'),
               part(1210,1620,'suspense',scene='公司民乐演奏厅')]
        plan,_=play(parts,songs=('a','b','c','d'))
        windows=plan['narrative_analysis']['music_windows']
        self.assertEqual([w['start_frame'] for w in windows if w.get('business_context')],[0])
        self.assertEqual(windows[0]['business_context']['basis'],'workplace')
        explicit,_=play([part(0,680,'argument',scene='办公室')],songs=('a',),explicit=True)
        self.assertNotIn('business_context',explicit['narrative_analysis']['music_windows'][0])

    def test_unlabelled_negotiation_needs_real_local_evidence(self):
        for caption,ancient,second,expected in (
                (False,False,'我昨天收到了你们的投标邮件',True),
                (False,False,'下午我打算去买点茶',False),
                (True,False,'再查一下项目付款的邮件',False),
                (False,True,'公司拟出了新的合同条款',False)):
            words=['我看过你们公司的报价单',second]
            lines=[dict(text=t,speaker='王爷' if ancient else '来宾') for t in words]
            cues=[spoken(i+1,j,j+80,t,'caption_only' if caption else 'speech')
                  for i,(t,j) in enumerate(zip(words,[24,263]))]
            parts=[part(0,947,'suspense')]
            windows=[dict(parts[0])]
            mark_business_context(windows,parts,lines,cues,[])
            self.assertEqual('business_context' in windows[0],expected)

    def test_period_woodwind_hints_only_affect_modern_talks_and_never_veto_an_ost(self):
        from tests.test_music_context_light import recording
        def cost(path,office=True,explicit=False,**tags):
            window=dict(kind='argument',business_context=office)
            with patch('music_match.analyze',return_value=recording(**tags)):
                result=music_match.match_excerpt(dict(_single_requested_music=explicit),path,6.,window,'.',
                                                 description='言语对峙')
            self.assertTrue(result['appropriate'])
            self.assertTrue(result['alternatives'])
            return result['score_components'].get('setting_style',0.)
        penalty=cost('原声/竹笛对峙.wav')
        self.assertGreater(penalty,cost('古风影视原声/曲集/对峙.wav'))
        self.assertEqual(penalty,cost('take.wav',title='洞箫独奏'))
        self.assertEqual(cost('古风影视原声/曲集/弦乐对峙.wav'),0.)
        self.assertEqual(cost('古装/钢琴对峙.wav'),0.)
        self.assertEqual(cost('长笛对峙.wav'),0.)
        self.assertEqual(cost('竹笛对峙.wav',office=False),0.)
        self.assertEqual(cost('竹笛对峙.wav',explicit=True),0.)

    def test_setup_rewards_a_quiet_line_before_the_right_reply_and_updates_retries(self):
        from tests.test_music_context_light import recording
        early,later=(.25,.12),(.56,.32)
        self.assertLess(music_match._setup_cost([early,later],'argument'),
                        music_match._setup_cost([later,early],'argument'))
        profile=recording()
        for w in profile['windows'][:4]:
            w.update(activity=.12,attack_strength=.08)
        span=dict(kind='argument',render_start=27,opening_pickup=dict(basis='spoken_setup',frame=77),
                  section_shape=[dict(start_offset_frame=0,end_offset_frame=50,kind='neutral'),
                                 dict(start_offset_frame=50,end_offset_frame=150,kind='argument')])
        self.assertEqual(music_match._setup_bounds(span,6.).tolist(),[[0.,2.],[2.,6.]])
        with patch('music_match.analyze',return_value=profile):
            initial=music_match.measure_excerpt({},'test.wav',0.,6.,'.',section=span)
            replacement=music_match.measure_excerpt({},'test.wav',2.,6.,'.',section=span)
        self.assertLess(initial['section_shape'][0]['drive'],replacement['section_shape'][0]['drive'])

    def test_a_broad_mood_hint_needs_corroborating_sound(self):
        tags=music_match._business_tags(Path('take.mp3'),{},'温情·浪漫')
        weak=dict(drive=.36,impact=.17,low_motion=.02,speech_risk=.07,heavy_share=.01,
                  attack_coverage=.71,dynamic_std_db=3.)
        style,_=music_match._business_cost(weak,'suspense',tags)
        strong,_=music_match._business_cost(dict(weak,low_motion=.06),'suspense',tags)
        self.assertGreater(style,strong)
        self.assertEqual(strong,0.)


if __name__=='__main__':
    unittest.main()
