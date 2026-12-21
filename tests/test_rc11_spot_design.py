"""Offline design decisions using synthetic evidence, no model, transport or Resolve."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sound_spotting as ss
import sound_events as se
import sfx_story as story
import sfx_spacing as spacing
from tests import test_score_evidence_spots as fx
from tests import test_sound_events as source


def reply(body):
    return dict(choices=[dict(message=dict(content=json.dumps(body)))])


def edit(texts,hits=(),*,same_line=True,missing=(),speaker='乙',overlap=False):
    """Feed selected character times through the real cut planning entry point."""
    clock=15
    lines=[]
    cues=[]
    units=[]
    for n,text in enumerate(texts):
        line=1 if same_line else n+1
        if n==0 or not same_line:
            lines.append(dict(speaker=speaker,scene='办公室',text=''.join(texts) if same_line else text))
        end=clock+len(text)*3
        cues.append(dict(line=line,text=text,source='take',source_seconds=[clock/25,end/25],
                         speech_start_frame=clock,speech_end_frame=end+int(overlap)))
        if n not in missing:
            units.extend((c,(clock+3*i)/25,(clock+3*i+3)/25) for i,c in enumerate(text))
        clock=end if overlap else end+5
    report={}
    def send(_,request):
        prompt=request['messages'][0]['content'][0]['text']
        assert ss.SPOT_POLICY in prompt and ss.DESIGN_PROMPT in prompt
        return reply(dict(hits=list(hits)))
    with (patch.object(ss,'_pictures',return_value=(None,set())),
          patch.object(ss,'_sound_session',return_value=send),
          patch.object(ss,'task_model',side_effect=AssertionError('offline test')),
          patch.object(ss,'model_can_use_gpu',return_value=False),
          patch('sfx_guide.model_palette',return_value=[])):
        ss.plan_editorial(dict(model_root='offline',sfx_candidates=[{}]),'.',lines,cues,[],clock+70,report,
                          rows=[dict(path='take',units=units)],dialogue=[source.clip('take',length=clock+70)])
    receipt=report['editorial_sound_spots']
    assert not receipt.get('unavailable_blocks'),receipt
    return receipt


def block(index,words,start,tone='甲'):
    mark=dict(kind='speech',words=words,frame=start,end=start+len(words)*3,source='test',
              char_frames=[(c,start+3*i) for i,c in enumerate(words)])
    return dict(line=index,speaker=tone,scene='会客室',heard=words,points={f'L{index}S1':mark})


def paired(text,word,speaker='甲',**kw):
    entry=dict(line=1,episode=3,other_episode=2,other_line=3,other_quote='他的愿望',
               relation='payoff',feeling='意外之喜',target=word)
    entry.update(kw)
    receipt={}
    events=story.anchor_story([entry],[block(1,text,12,speaker),block(2,'另一人回应',81)],[],receipt)
    return events,receipt


class WrittenAndMeasured(unittest.TestCase):
    def test_measured_consequence_across_both_layouts(self):
        for together in (True,False):
            texts=['病人刚刚经过紧急抢救','最终不幸去世']
            result=edit(texts,same_line=together)
            item,=result['events']
            self.assertEqual(item['corroboration'],'measured_exchange')
            self.assertEqual(item['frame'],15+3*len(texts[0])+5+12)
            self.assertEqual(item['quote'],'去世')
            self.assertNotIn('_support',item)
            self.assertEqual(result['spot_policy'],ss.SPOT_POLICY)

    def test_declared_execution_requires_evidence_beyond_an_object(self):
        texts=['我决定现在','把所有的','合作协议解除']
        item,=edit(texts,overlap=True)['events']
        self.assertEqual(item['quote'],'解除')
        self.assertEqual(item['frame'],15+3*(''.join(texts).index('解除')))
        for lead in ('我考虑现在','谁允许现在','我不会现在','如果我现在','请看看'):
            self.assertFalse(edit([lead,*texts[1:]])['events'],lead)
        self.assertFalse(edit(texts,missing={0})['events'])
        self.assertFalse(edit(texts,same_line=False)['events'])

    def test_witness_needs_a_substantive_fact_and_voice(self):
        quote='我愿意作证'
        hit=fx.hit('L1S1','作证',quote,'reaction_turn/whoosh')
        texts=[quote,'是他指使手下','伪造了全部材料']
        for hits in ([],[hit]):
            result=edit(texts,hits)
            event,=result['events']
            self.assertEqual((event['quote'],event['effect'],event['frame']),('作证','key_line',24))
            self.assertEqual(bool(result.get('recovered_proposals')),bool(hits))
        for rest in (['昨天天气晴朗'],['没有人伪造材料'],['很可能是','他们伪造了证据']):
            self.assertFalse(edit([quote,*rest],[hit])['events'])
        self.assertFalse(edit(texts,[hit],missing={2})['events'])
        self.assertFalse(edit(texts,[dict(hit,q='真假')])['events'])

    def test_actual_word_and_not_a_caption_start(self):
        text='我决定解除婚约'
        hit=fx.hit('L1S1',text,text,'key_line/hit')
        event,=edit([text],[hit])['events']
        self.assertEqual((event['frame'],event['focus_word'],event['timing_basis']),(24,'解除','word_onset'))
        self.assertFalse(edit([text],[hit],missing={0})['events'])
        self.assertIsNone(ss._word_point(dict(words='退婚',source_seconds=[0,1],frame=0,end=25,
                                               char_frames=[('退',0),('婚',23)]),'退婚',{},()))

    def test_judgement_without_a_present_consequence_is_not_pressure(self):
        for words in ('法务不会开除你','他不想开除员工','谁说要开除你','他会不会开除你'):
            hit=fx.hit('L1S1','开除',words,'pressure_hit/hit')
            self.assertFalse(edit([words],[hit])['events'],words)

    def test_dialogue_polarity_is_preserved(self):
        hit=fx.hit('L1S1','你并非亲生','你并非亲生','shock_line/hit')
        item,=edit(['你并非亲生'],[hit])['events']
        self.assertEqual((item['frame'],item['focus_word']),(18,'并非亲生'))

    def test_reward_needs_a_positive_voiced_fact_without_a_conflict(self):
        happy,trace=paired('恭喜你被录取了','被录取','姐姐（喜悦）')
        self.assertTrue(happy[0]['script_link']['bright_confirmed'])
        self.assertNotIn('tone_checks',trace)
        for words,q,tone in [('你确定要把他赶走','赶走','甲（质问）'),('恭喜你被录取了','被录取','甲（冷笑）'),
                             ('他并没有被录取','被录取','乙'),('先看看这份说明','说明','甲（开心）')]:
            events,trace=paired(words,q,tone)
            event,=events
            self.assertEqual(event['script_link']['reported_feeling'],'意外之喜')
            self.assertFalse(event['script_link']['bright_confirmed'])
            self.assertFalse(event['script_link']['feeling'])
            self.assertNotEqual(event['asset_id'],happy[0]['asset_id'])
            self.assertTrue(trace['tone_checks'])
        events,_=paired('先看看这份说明','说明')
        self.assertFalse(ss._distinct_events(events))

    def test_cross_reference_must_have_two_timed_lines(self):
        events,receipt=paired('我决定撤诉','撤诉',other_episode=3,other_line=2,other_quote='原谅')
        self.assertFalse(events)
        self.assertTrue(receipt['unmatched_speech'])

    def test_real_gap_for_retort_is_distinct_from_an_operative_word(self):
        events,_=paired('与我无关','与我无关',feeling='心寒',retort=True)
        self.assertGreater(events[0]['frame'],events[0]['reaction_after'])
        events,_=paired('我决定解约','决定解约',feeling='反击',retort=True)
        self.assertEqual(events[0]['frame'],21)
        self.assertNotIn('reaction_after',events[0])
        first=block(1,'与我无关',12)
        entry=dict(events[0]['script_link'],target='与我无关',retort=True)
        event,=story.anchor_story([entry],[first,block(2,'另一人抢话',23)],[],{})
        self.assertNotIn('reaction_after',event)

    def test_evaluation_waits_for_the_completed_thought_only(self):
        for words,tone,word,expected in (
                ('不过是个小跟班而已','甲（嘲讽）','小跟班',True),
                ('不过是个小跟班而已','甲（怒吼）','小跟班',False),
                ('不过是个小跟班而已','甲（平淡）','小跟班',False),
                ('别看他是个小跟班却是凶手','甲（冷笑）','小跟班',False),
                ('我当面宣布退婚','甲（冷笑）','退婚',False),
                ('你敢冒充我的身份','甲（轻蔑）','冒充',False)):
            with self.subTest(words=words,tone=tone):
                events,_=paired(words,word,tone,feeling='心寒')
                item,=events
                self.assertEqual(bool(item.get('reaction_after')),expected)
                if expected:
                    self.assertLess(item['reaction_after'],item['frame'])
                    self.assertLess(item['frame'],item['following_speech']-4)
                    self.assertLess(item['model_anchor_frame'],item['reaction_after'])

    def test_unsubtitled_syllable_or_scene_boundary_vetoes_a_breath(self):
        for scene in (True,False):
            events,_=paired('就这么点本事而已','本事','甲（挖苦）',feeling='心寒')
            e,=events
            at=e['frame']
            original=e['model_anchor_frame']
            blocks=[dict(points={'V':dict(frame=at-1,scene_change={'scene':'别处'})})] if scene else []
            units=[] if scene else [('唉',at/25,(at+2)/25)]
            ss._verify_pauses(events,[source.clip('test')],{'test':dict(units=units)},blocks)
            self.assertEqual(e['frame'],original)
            self.assertNotIn('reaction_after',e)
            self.assertTrue(e['pause_issue'])

    def test_caption_break_does_not_hide_a_short_retort(self):
        b=block(1,'说得倒是好听',10,'甲（讥讽）')
        b['points']['L1S2']=block(1,'罢了',28)['points']['L1S1']
        b['heard']+='罢了'
        later=block(2,'他不吭声',45)
        e=dict(line=1,episode=2,other_episode=1,other_line=3,other_quote='一言为定',
               target='说得倒是好听',relation='payoff',feeling='心寒',retort=True)
        item,=story.anchor_story([e],[b,later],[],{})
        self.assertEqual(item['reaction_after'],34)
        self.assertGreater(item['frame'],34)
        self.assertLess(item['frame'],41)

    def test_policy_key_in_story_request(self):
        sent=[]
        def ask(_,request):
            sent.append(request['messages'][0]['content'][0]['text'])
            return reply(dict(beats=[]))
        self.assertEqual(story._ask(ask,'script_links','台词',{},3,200),[])
        self.assertIn(ss.SPOT_POLICY,sent[0])


class TimelineEvidence(unittest.TestCase):
    @staticmethod
    def review(*args,**kwargs):
        return fx.EvidenceSpots().review(*args,**kwargs)

    def test_operative_word_has_the_measured_nonuniform_native_frame(self):
        words='我们今天正式辞职'
        cue=fx.cue(words)
        cue['timed_characters']=[(c,t,90000+2*t+i) for i,(c,t,_) in enumerate(cue['timed_characters'])]
        hit=fx.hit('L1S',words,words,'key_line/hit')
        for api in (True,False):
            event,=self.review({},[cue],[hit],api=api)['events']
            i=words.index('辞职')
            self.assertEqual((event['frame'],event['native_frame']),cue['timed_characters'][i][1:])
            self.assertEqual(event['focus_word'],'辞职')

    def test_scene_transitions_overlap_or_reversed_native_clock_cannot_form_pairs(self):
        a=fx.cue('发生火灾送医抢救',15,1)
        b=fx.cue('已经不幸身亡',55,2)
        item,=self.review({},[a,b])['events']
        self.assertEqual((item['quote'],item['frame'],item['native_frame']),('身亡',67,fx.native(67)))
        for other in [dict(b,source='elsewhere'),dict(b,line=4),fx.cue(b['text'],34,2),
                      dict(b,timed_characters=[(c,t,t+10) for c,t,_ in b['timed_characters']])]:
            self.assertFalse(self.review({},[a,other])['events'])
        self.assertFalse(self.review({12:'病房里的床铺',50:'室外晨曦城市街道远景'},[a,b],cuts=[50])['events'])

    def test_explicit_disclosure_is_not_a_generic_order(self):
        words='他居然敢伪造证据'
        event,=self.review({},[fx.cue(words)],[fx.hit('L1S','伪造',words,'pressure_hit/hit')])['events']
        self.assertEqual((event['effect'],event['model_effect']),('shock_line','pressure_hit'))
        for words in ('他不敢伪造证据','要是他居然敢伪造证据','难道他居然敢伪造证据吗'):
            hit=fx.hit('L1S','伪造',words,'pressure_hit/hit')
            self.assertFalse(self.review({},[fx.cue(words)],[hit])['events'])

    def test_mundane_direction_physical_move_and_ordinary_reply_remain_quiet(self):
        for words in ('我带你回宿舍','请大家先入座','好的','明天见','那我们先去吃饭吧','外面天气真好','我听到了'):
            self.assertFalse(self.review({},[fx.cue(words)],[fx.hit('L1S',words,words,'key_line/hit')])['events'],words)
        for proof in ('男子快速推开房门','女子翻开书页后低头','人物走过街道回头','男子喝水后点头','女子微笑点头'):
            item=fx.hit('F00050V','',proof,'inner_drop/drop','reaction')
            self.assertFalse(self.review({50:proof},hits=[item])['events'],proof)

    def test_role_call_needs_a_visible_response(self):
        name='陈安'
        heard=fx.cue(name,53)
        item=dict(fx.hit('L1S',name,name,'shock_line/hit'),r='报出姓名')
        views={12:'观众整齐落座',50:'前排青年突然怔住，瞪大双眼'}
        event,=self.review(views,[heard],[item])['events']
        self.assertEqual(event['corroboration'],'name_response')
        self.assertFalse(self.review({**views,50:'青年转头看向发言人'},[heard],[item])['events'])
        self.assertFalse(self.review({},[heard],[item])['events'])

    def test_unbroken_in_print_but_not_actually_consecutive_in_speech(self):
        cue=fx.cue('撤诉',32)
        cue['timed_characters'][1]=('诉',72,fx.native(72))
        cue['speech_end_frame']=79
        item=fx.hit('L1S','撤诉','撤诉','key_line/hit')
        self.assertFalse(self.review({},[cue],[item])['events'])

    def test_verified_script_context_is_scoped_to_recognized_source_words(self):
        row=dict(text='预约好了',speaker='真实姓名',scene='场3',transition_before='闪回',action_before='保密资料')
        cue=dict(fx.cue(row['text']),evidence='caption_and_asr')
        data=ss._score_points([cue],[],[row])[0]['points']
        self.assertEqual(ss._speech_context(data),dict(L1S=dict(speaker='角色1',scene='场3',transition_before='闪回')))
        for other in (dict(row,text='别的台词'),dict(row,text='')):
            self.assertFalse(ss._speech_context(ss._score_points([cue],[],[other])[0]['points']))
        self.assertFalse(ss._score_points([dict(cue,evidence='caption_only')],[],[row]))
        self.assertFalse(ss._score_points([dict(cue,timed_characters=[('预',31)])],[],[row]))

    def test_actual_impact_corrects_wrong_transition_and_stale_state_does_not(self):
        views={50:'公路上货车正在行驶',100:'货车突然撞上路边大树'}
        item=fx.hit('F00100V','','左图货车在路上，右图撞上大树','visual_transition/whoosh','impact')
        for nominated in ([],[item]):
            result=self.review(views,hits=nominated,cuts=[100])
            event,=result['events']
            self.assertEqual((event['frame'],event['native_frame'],event['evidence'],event['family']),
                             (100,fx.native(100),'impact','hit'))
            self.assertEqual(event['timing_basis'],'picture_change')
            self.assertEqual(bool(result.get('recovered_proposals')),bool(nominated))
        for right in ('货车停在大树下','货车即将撞上大树','屏幕中货车撞上路牌','路面上的货车翻车残骸'):
            self.assertFalse(self.review({50:views[50],100:right},hits=[item],cuts=[100])['events'],right)
        self.assertFalse(self.review(views,hits=[item],cuts=[100],quiet=[100])['events'])
        self.assertFalse(self.review(views,hits=[dict(item,proof='右图是驾驶员的脸')],cuts=[100])['events'])
        self.assertFalse(self.review(views,hits=[item],cuts=[100],sfx=False)['events'])

    def test_psychological_change_needs_reveal_reaction_and_consequence(self):
        frames={50:'诊断书特写',100:'女子眼眶发红，眼含泪光',150:'双手颤抖，指尖泛白'}
        event,=self.review(frames)['events']
        self.assertEqual((event['family'],event['frame'],event['additional_frame']),('drop',100,150))
        for changed in ({50:'窗外景色特写'},{100:'女子微笑眼含泪光'},{150:'女子转身走动'}):
            self.assertFalse(self.review({**frames,**changed})['events'])
        self.assertFalse(self.review(frames,[fx.cue('继续说下去',99)])['events'])


class SoundProtection(unittest.TestCase):
    def test_same_audio_is_allowed_again_after_nearby_turns(self):
        key=frozenset(['recording'])
        initial=spacing.Span(20,18,38,'hit',key)
        self.assertTrue(spacing.clash(spacing.Span(250,240,270,'hit',key),[initial]))
        self.assertFalse(spacing.clash(spacing.Span(360,350,381,'hit',key),[initial]))
        self.assertTrue(spacing.clash(spacing.Span(95,94,114,'drum'),[initial]))
        self.assertTrue(spacing.clash(spacing.Span(180,37,205,'drop'),[initial]))

    def test_verified_action_silence_does_not_generate_foley_even_with_isolation(self):
        for isolate in (False,True):
            take=dict(source.clip('s'),voice_isolation=dict(enabled=isolate))
            cues=[source.cue(1,'是谁',10,28,'s'),source.cue(2,'进来吧',90,110,'s')]
            lines=[source.line('是谁'),source.line('进来吧',before='来人敲门。')]
            row=dict(path='s',fps=25,sound_events=[source.source_event('door_knock',55,original='absent')])
            report={}
            with patch.object(se,'_matching_assets',side_effect=AssertionError('no Foley lookup')):
                tracks=se.render_events(dict(sfx_candidates=[{}]),'.',lines,cues,[],130,report,
                                        picture=[take],dialogue=[take],rows=[row])
            self.assertEqual(tracks,[])
            receipt,=report['sound_events']['events']
            self.assertEqual(receipt.get('reason_code'),'design_only')

    def test_physical_recordings_cannot_enter_by_a_mislabelled_accent(self):
        assets=[dict(path=name,event_type='reveal') for name in ('环境雷声.wav','翻纸揭晓.wav','Door Slam Hit.wav',
                                                                  '脚步声.wav','rain.wav','摔门.wav')]
        with patch.object(Path,'is_file',return_value=True):
            self.assertFalse(se._matching_assets(dict(sfx_candidates=assets),'reveal'))
            self.assertFalse(se._matching_assets(dict(sfx_candidates=assets),'door_slam'))

    def test_silent_pcm_has_no_added_knock_and_accepts_a_deliberate_reveal(self):
        wavs=source.SoundEventsTests()
        wavs.setUp()
        self.addCleanup(wavs.doCleanups)
        asset=wavs.wave('揭晓重音.wav',.52,tones=((.12,.16),))
        knock=wavs.wave('敲门.wav',.45,tones=((.025,.13),))
        silence=wavs.wave('安静片段.wav',6)
        controls=[dict(path=str(p)) for p in (asset,knock)]
        picture=source.clip(wavs.source)
        row=wavs.row(wav=silence,sound_events=[source.source_event('door_knock',75)])
        report={}
        tracks=se.render_events(dict(sfx_candidates=controls),wavs.work,wavs.story,wavs.cues,[],130,
                                report,picture=[picture],dialogue=[picture],rows=[row])
        self.assertFalse(tracks)
        self.assertEqual(report['sound_events']['added'],0)
        emotion=[source.line('真相就是这样'),source.line('等等',before='她如遭雷击。')]
        cue=dict(wavs.cues[0],text='真相就是这样')
        track,=se.render_events(dict(sfx_candidates=controls),wavs.work,emotion,[cue,wavs.cues[1]],[],130,
                                report,picture=[picture],dialogue=[picture],rows=[row])
        self.assertTrue(track['sfx_editorial'])
        self.assertEqual(track['event_type'],'reveal')
        self.assertEqual(track['attack_frame'],cue['speech_end_frame'])


if __name__=='__main__':
    unittest.main()
