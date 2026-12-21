"""Isolated timeline passes. No Resolve, media files, model or transport."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sound_spotting as ss


def native(at):
    return 91000+at*30//25


def cue(text,start=31,line=1):
    end=start+3*len(text)
    return dict(text=text,line=line,source='test.mov',source_seconds=[start/25,end/25],
                speech_start_frame=start,speech_end_frame=end,
                timed_characters=[(c,t,native(t)) for i,c in enumerate(text) for t in [start+3*i]])


def hit(key,q,proof,kind='inner_drop/drop',basis='spoken'):
    return dict(id=key,beat=key,q=q,proof=proof,cue=kind,basis=basis,strength=2,r='核对当前变化')


class EvidenceSpots(unittest.TestCase):
    def review(self,views,cues=(),hits=(),*,cuts=(),quiet=(),sfx=True,api=False):
        def pictures(job,points):
            visual=set()
            for key,mark in points.items():
                if mark['kind']!='picture':
                    continue
                visual.add(key)
                delta=dict(mean=3,area=.001) if mark['frame'] in quiet else dict(mean=45,area=.23)
                mark.update(comparison=bool(mark.get('previous_image')),visual_change=delta)
            return 'local',visual

        observations=[dict(id=f'F{at:05d}V',seen=text) for at,text in views.items()]
        def respond(route,request):
            points=json.loads(request['messages'][0]['content'][0]['text'].splitlines()[-1])['points']
            payload=dict(views=[v for v in observations if v['id'] in points],
                         hits=[h for h in hits if h['id'] in points])
            return dict(choices=[dict(message=dict(content=json.dumps(payload)))])

        report={}
        job=dict(_score_workspace=True,model_root='offline',sfx_candidates=[{}] if sfx else [])
        if api:
            job['model_profile']=dict(provider='model_api',label='offline')
        picture=[dict(path='test.mov',start_frame=0,end_frame=220,source_shot_frames=cuts)]
        with (patch.object(ss,'_sound_session',return_value=respond),
              patch.object(ss,'model_can_use_gpu',return_value=False),
              patch.object(ss,'_pictures',side_effect=pictures),
              patch('score_evidence.picture_time',side_effect=lambda clip,frame:(native(frame),frame/25)),
              patch('sfx_guide.model_palette',return_value=[]),
              patch('api_episode.active',return_value=api),
              patch('api_episode.ask',return_value=dict(views=observations,hits=list(hits))) as ask,
              patch('api_episode.set_sound_context')):
            ss.plan_editorial(job,'.',[],cues,picture,220,report)
        self.assertEqual(ask.call_count,int(api))
        result=report['editorial_sound_spots']
        self.assertFalse(result.get('unavailable_blocks'),result)
        return result

    def test_quiet_establishing_cut_without_forcing_a_whoosh(self):
        views={50:'孩子在床头闭眼，手放在枕头上',100:'航拍海岸与城市楼群的晨曦'}
        nomination=hit('F00100V','','从房内切至户外','visual_transition/whoosh','place_change')
        for hits,sfx in (([],True),([nomination],True),([],False)):
            result=self.review(views,hits=hits,cuts=[100],sfx=sfx)
            self.assertEqual(result['verified_scene_cuts'],[100])
            self.assertEqual(result['rejected_scene_cuts'],[])
            self.assertFalse(result['events'])
            if hits:
                self.assertIn('空镜',result['rejected'][0]['reason'])

    def test_no_new_boundary_from_background_screen_face_or_stale_picture(self):
        for seen in ('夜景照片里是窗外远山与城市','男子背后是窗外远山的夜景',
                     '女子看向窗外夜景，远山在背景中','切到窗边女孩近景','屏幕上航拍城市夜景'):
            result=self.review({50:'客厅里男子坐在沙发上',100:seen},cuts=[100])
            self.assertFalse(result['verified_scene_cuts'],seen)
        views={50:'孩子侧卧盖被子',100:'窗外远山和城市夜景'}
        self.assertFalse(self.review(views,cuts=[100],quiet=[100])['verified_scene_cuts'])
        self.assertFalse(self.review(views,cuts=[80,100])['verified_scene_cuts'])

    def test_motion_label_alone_does_not_sweep_a_reverse_shot(self):
        h=hit('F00100V','','换到对方面部','visual_transition/whoosh','motion_cut')
        self.assertFalse(self.review({50:'餐厅里女子坐着',100:'切到男子侧脸'},hits=[h],cuts=[100])['events'])
        h=hit('F00100V','','男子抬头','inner_drop/drop','reaction')
        self.assertFalse(self.review({50:'白天的客厅',100:'男子抬头特写，背景窗外夜景'},hits=[h],cuts=[100])['events'])

    def test_measured_emotion_and_verified_picture_retain_native_clock(self):
        for api in (False,True):
            c=cue('我怎么又哭起来了')
            result=self.review({50:'男孩侧脸有泪水流下'},[c],[hit('L1S','又哭',c['text'])],api=api)
            event,=result['events']
            self.assertEqual((event['frame'],event['native_frame'],event['strength']),(40,native(40),1))
            self.assertEqual(event['corroboration_frame'],50)
            self.assertNotIn('_support',event)
            self.assertEqual(result['density_40s'][0]['supplemented'],0)
            if api:
                self.assertEqual(result['raw_proposals'],1)

    def test_comfort_is_not_deduced_from_a_word_or_a_held_object_alone(self):
        c=cue('你的手怎么这么凉')
        h=hit('L1S','凉',c['text'])
        self.assertEqual(len(self.review({50:'男孩双手被另一双手握住'},[c],[h])['events']),1)
        for seen in ('男孩握住一把椅子','男子抓住女子手腕按住','男孩低头双手交握'):
            self.assertFalse(self.review({50:seen},[c],[h])['events'])

    def test_small_facial_motion_needs_distinct_views_around_the_word(self):
        c=cue('我怎么又哭了',65)
        h=hit('L1S','又哭',c['text'])
        views={50:'男子落泪',100:'男子侧脸有泪水流下'}
        event,=self.review(views,[c],[h],quiet=[50,100])['events']
        self.assertEqual({event['corroboration_frame'],event['additional_frame']},{50,100})
        for bad in ({50:'男子落泪'},{50:'男子落泪',100:'男子落泪'}):
            self.assertFalse(self.review(bad,[c],[h],quiet=[50,100])['events'])

    def test_new_scene_and_next_speech_are_hard_boundaries(self):
        c=cue('我怎么哭了',79)
        h=hit('L1S','哭',c['text'])
        views={50:'男子坐在会议室',100:'餐厅内男子流泪'}
        result=self.review(views,[c],[h],cuts=[100])
        self.assertEqual(result['verified_scene_cuts'],[100])
        self.assertFalse(result['events'])
        self.assertFalse(self.review({100:'男子落泪'},[c,cue('怎么了',96,2)],[h])['events'])

    def test_unrelated_negated_unmeasured_or_wrongly_quoted_cannot_use_tears(self):
        for words,q,seen in (('我哭了','笑','男孩流泪'),('我哭了','哭','男子没有落泪'),
                             ('我没有哭','哭','男子流泪'),('我没有流泪','流泪','男子流泪'),('你别哭了','哭','男子流泪'),
                             ('假如我哭了','哭','男子流泪'),('我哭了','哭','女子含笑看着前方'),
                             ('我哭了','哭','F00060V 男子落泪'),('我哭了又哭','哭','男子流泪')):
            self.assertFalse(self.review({50:seen},[cue(words)],[hit('L1S',q,words)])['events'],words)
        c=cue('我又哭了')
        c['timed_characters'][2]=('哭',37,None)
        self.assertFalse(self.review({50:'男子流泪'},[c])['events'])
        self.assertFalse(self.review({100:'男子流泪'},[cue('我又哭了')])['events'])

    def test_header_has_to_name_the_actual_comparison_pair_and_prop(self):
        views={100:'F00100V 男子递出红色信封，女子接过'}
        def judge(proof):
            h=hit('F00100V','信封',proof,'clue_ding/ding','held_up')
            return self.review(views,hits=[h],cuts=[100])['events']
        event,=judge('F00100V 相对左图 F00099V 男子递出信封，女子接过')
        self.assertEqual(event['native_frame'],native(100))
        self.assertFalse(judge('F00100V 相对左图 F00098V 男子递出信封'))
        self.assertFalse(judge('F00100V 相对左图 F00101V 男子递出信封'))
        self.assertFalse(judge('F00100V 相对左图 F00099V 男子看向门口，F00112V 递出信封'))
        self.assertFalse(judge('F00100V 相对左图 F00099V 男子递出合同'))

    def test_no_hit_request_can_be_supplemented_without_a_second_call(self):
        result=self.review({50:'小孩流泪'},[cue('我又哭了')],api=True)
        event,=result['events']
        self.assertEqual(result['raw_proposals'],0)
        self.assertEqual(result['proposal_status'],'accepted')
        self.assertEqual(event['origin'],'evidence_pair')
        self.assertEqual(event['native_frame'],native(37))
        window=result['density_40s'][0]
        self.assertEqual([window[k] for k in ('proposed','supplemented','confirmed','accepted')],[0,1,1,1])
        self.assertFalse(self.review({50:'小孩流泪'},[cue('我又哭了')],sfx=False)['events'])

    def test_missing_decision_needs_measured_exchange_or_new_visible_shock(self):
        for words,q in (('我现在就辞退你','辞退'),('我决定辞职','辞职'),('原来他是凶手','凶手')):
            first=cue(words)
            reply=cue('怎么可能',first['speech_end_frame']+8,2)
            result=self.review({},[first,reply])
            event,=result['events']
            self.assertEqual(event['quote'],q)
            self.assertEqual(event['native_frame'],native(31+words.index(q)*3))
            self.assertEqual(event['corroboration'],'spoken_reply')
            self.assertFalse(self.review({},[first])['events'])
        result=self.review({50:'男子突然睁大眼睛'},[cue('我决定辞职')])
        self.assertEqual(result['events'][0]['corroboration'],'visible_response')

    def test_tentative_or_duplicate_decision_and_corrupt_reply_remain_quiet(self):
        for words in ('如果我现在就辞退你','我不会现在就辞退你','听说他已经失踪','我要不要辞职','我开玩笑说现在就辞退你'):
            self.assertFalse(self.review({},[cue(words),cue('怎么可能',75,2)])['events'])
        first=cue('我现在就辞退你')
        reply=cue('怎么可能',60,2)
        reply['timed_characters'].pop()
        self.assertFalse(self.review({},[first,reply])['events'])
        self.assertFalse(self.review({},[first,cue('我现在就辞退你',75,2),cue('怎么可能',110,3)])['events'])

    def test_primary_and_rejected_anchors_cannot_be_overwritten(self):
        c=cue('我现在就辞退你')
        reply=cue('怎么可能',60,2)
        for q in ('开除','辞退'):
            h=hit('L1S',q,c['text'],'pressure_hit/hit')
            result=self.review({},[c,reply],[h])
            self.assertEqual(len(result['events']),int(q=='辞退'))
            self.assertFalse(result['density_40s'][0]['supplemented'])
        h=hit('L1S','辞退',c['text'],'pressure_hit/hit')
        result=self.review({},[c,cue('我决定辞职',85,2),cue('怎么可能',110,3)],[h])
        self.assertEqual([e['id'] for e in result['events']],['L1S'])

    def test_first_prop_presentation_needs_the_same_name_in_real_speech(self):
        c=cue('这是那份合同')
        views={12:'男子推门',50:'男子摊开合同'}
        event,=self.review(views,[c])['events']
        self.assertEqual((event['corroboration'],event['native_frame']),('spoken_prop',native(50)))
        for seen in ('男子摊开相册','男子拿着合同','男子仍在展示合同','男子没有拿出合同','桌上放着合同，男子摊开相册'):
            self.assertFalse(self.review({12:'男子推门',50:seen},[c])['events'])
        self.assertFalse(self.review(views,[cue('别拿出合同')])['events'])
        self.assertFalse(self.review({12:'男子拿着合同',50:'男子摊开合同'},[c])['events'])

    def test_nonverbal_onset_requires_actual_change_in_a_speech_gap(self):
        views={12:'少年平静地读书',50:'少年抬头，神情转为惊愕'}
        event,=self.review(views)['events']
        self.assertEqual((event['family'],event['corroboration_frame']),('drop',12))
        self.assertFalse(self.review(views,quiet=[50])['events'])
        self.assertFalse(self.review(views,cuts=[50])['events'])
        self.assertFalse(self.review(views,[cue('再见',55)])['events'])
        self.assertFalse(self.review({50:views[50]})['events'])
        self.assertFalse(self.review({12:'孩子一直在哭',50:'孩子继续流泪'})['events'])
        caption=dict(evidence='caption_only',text='正在说话',start_s=1.5,end_s=2.5)
        self.assertFalse(self.review(views,[caption])['events'])

    def test_dissolve_needs_matching_origin_and_a_distinct_destination(self):
        h=hit('F00100V','','左右实景变化','visual_transition/whoosh','place_change')
        def judge(before,after):
            return self.review({50:before,100:after},hits=[h],cuts=[100])
        result=judge('驾驶室中有人转身','驾驶室方向盘叠化至病房窗边')
        self.assertEqual(result['verified_scene_cuts'],[100])
        self.assertEqual(result['events'][0]['native_frame'],native(100))
        for origin,target in (('办公室','车内叠化到室内人影'),('车内司机','车内叠化到车内乘客'),
                              ('卧室','卧室侧脸叠化到卧室正脸'),('车内司机','车内即将叠化到教室')):
            result=judge(origin,target)
            self.assertFalse(result['verified_scene_cuts'] or result['events'],target)

    def test_venue_bridge_stays_in_the_preceding_shot_and_does_not_force_scenery(self):
        wide={50:'礼堂台上有演讲者',62:'台上二人侧立',100:'山林里救援队跑向倒塌现场'}
        h=hit('F00100V','','换地','visual_transition/whoosh','place_change')
        result=self.review(wide,hits=[h],cuts=[50,100])
        self.assertEqual(result['verified_scene_cuts'],[100])
        self.assertEqual(result['events'][0]['corroboration_frame'],50)
        for views,cuts in ((wide,[50,62,100]),({**wide,62:'男演员站立'},[50,100]),
                           ({**wide,100:'舞台屏幕播放山林实景'},[50,100])):
            self.assertFalse(self.review(views,hits=[h],cuts=cuts)['verified_scene_cuts'])
        result=self.review({**wide,100:'山谷夜景空镜'},hits=[h],cuts=[50,100])
        self.assertEqual(result['verified_scene_cuts'],[100])
        self.assertFalse(result['events'])

    def test_orientation_needs_a_pair_of_measured_questions_and_visible_distress(self):
        first=cue('我到底是谁',30)
        reply=cue('我现在在哪里',60,2)
        views={50:'男孩额头流血，眼神迷茫'}
        h=hit('L1S','谁',first['text'],'shock_line/hit')
        for original in ([h],[]):
            result=self.review(views,[first,reply],original)
            event,=result['events']
            self.assertEqual((event['native_frame'],event['strength'],event['corroboration']),(native(42),1,'orientation_pair'))
        for seen in ('男孩抬头迷茫','身上有血迹','男孩流血，假装困惑'):
            self.assertFalse(self.review({50:seen},[first,reply],[h])['events'])
        for bad in (None,cue('你是谁呢',60,2),cue('这里是哪',95,2)):
            self.assertFalse(self.review(views,[first,bad] if bad else [first],[h])['events'])
        reply['timed_characters'][0]=('我',60,None)
        self.assertFalse(self.review(views,[first,reply],[h])['events'])

    def test_cross_scene_and_backwards_native_time_cannot_join_two_questions(self):
        first=cue('我叫什么名字',27)
        second=cue('这里是什么地方',76,2)
        bad=cue('这里是什么地方',76,2)
        bad['timed_characters']=[(c,at,n-100) for c,at,n in bad['timed_characters']]
        self.assertFalse(self.review({50:'脸上有血迹，神色恍惚'},[first,bad])['events'])
        views={12:'卧室内有人',50:'病房内男子受伤神情恍惚'}
        result=self.review(views,[first,second],cuts=[50])
        self.assertEqual(result['verified_scene_cuts'],[50])
        self.assertFalse(result['events'])

    def test_wrong_citation_or_third_person_never_supplies_an_identity_turn(self):
        views={50:'男孩受伤神情迷茫'}
        reply=cue('这里是哪',60,2)
        for line,q,proof in (('他是谁','谁','他是谁'),('我是谁','他','我是谁'),('我是谁','谁','你是谁')):
            h=hit('L1S',q,proof,'shock_line/hit')
            self.assertFalse(self.review(views,[cue(line,30),reply],[h])['events'])

    def test_first_discovery_and_confirmed_rescue_share_one_actual_visual_point(self):
        views={12:'湖边空镜',50:'渔民俯身发现落水的男童',100:'渔民救起男童',150:'渔民抱着男童'}
        event,=self.review(views)['events']
        self.assertEqual((event['native_frame'],event['corroboration_frame'],event['family']),(native(50),100,'drop'))
        for at,seen in ((50,'渔民俯身看见男童'),(100,'渔民救起老人'),(100,'渔民准备救起男童'),
                        (100,'渔民仍然抱着男童'),(12,'水边发现男童')):
            self.assertFalse(self.review({**views,at:seen})['events'],seen)
        self.assertFalse(self.review(views,cuts=[100])['events'])
        self.assertFalse(self.review(views,quiet=[50])['events'])
        self.assertFalse(self.review(views,[cue('有人吗',53)])['events'])

    def test_missing_focus_recovery_only_for_exact_measured_care_and_matching_subject(self):
        c=cue('你受苦了孩子',38)
        h=hit('L1S','',c['text'])
        views={50:'妇人低头搂紧幼童'}
        result=self.review(views,[c],[h])
        event,=result['events']
        self.assertEqual((event['quote'],event['native_frame'],event['corroboration_frame']),('受苦',native(41),50))
        self.assertEqual(len(result['recovered_proposals']),1)
        self.assertFalse(result['rejected'])
        for bad in (dict(h,proof='受苦了孩子'),dict(h,q='心疼'),dict(h,basis='reaction'),dict(h,id='L2S')):
            result=self.review(views,[c,cue('明天见',75,2)],[bad])
            self.assertFalse(result.get('recovered_proposals'))
            self.assertTrue(result['rejected'])
            self.assertFalse(result['events'])
        for seen in ('妇人抱怨孩子','妇人搂着老人','妇人微笑看着孩子','妇人搂着手中的玩偶孩子'):
            self.assertFalse(self.review({50:seen},[c],[h])['events'],seen)
        self.assertFalse(self.review(views,[c],[h,dict(h,q='乱填')])['events'])
        c['timed_characters'].pop()
        self.assertFalse(self.review(views,[c],[h])['events'])

    def test_reaction_at_edit_requires_three_views_of_same_subject_and_physical_reversal(self):
        views={50:'少年低头看书',100:'少年抬头，表情转为震惊',112:'少年神色惊讶，愣在原地'}
        event,=self.review(views,cuts=[100])['events']
        self.assertEqual((event['frame'],event['corroboration_frame'],event['additional_frame']),(100,50,112))
        for at,text in ((50,'少年正在看书'),(100,'少年近景，神情惊讶'),(112,'老人神情震惊'),
                        (112,'少年微笑'),(50,'女孩低头写字')):
            self.assertFalse(self.review({**views,at:text},cuts=[100])['events'],text)
        self.assertFalse(self.review({50:views[50],100:views[100]},cuts=[100])['events'])


if __name__=='__main__':
    unittest.main()
