"""Narrative evidence never schedules guessed timing or a sound just for density."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from contextlib import contextmanager

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from planner import get_dialogue
from sfx_story import (read_story, anchor_story, _slices, _evidence, _timed, _reaction_time,
                       _clarify_objects, _earlier_pledge, _earlier_setup, _voice)
from sound_spotting import plan_editorial, _distinct_events


def line(text,speaker='台长'):
    return dict(text=text,speaker=speaker,scene='礼堂')


def reply(beats):
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'beats':beats})}}]}


ACT='有空位你自己选吧'
CAST=[line('小顾，'+ACT+'，大家有空位也自己选吧'),line('先把窗关好','小顾')]
ENDING=[line('她把唯一的名额白让给你了','导师')]


def model(route,payload):
    name=payload['response_format']['json_schema']['name']
    text=payload['messages'][0]['content'][0]['text']
    if name=='script_links':
        if ENDING[0]['text'] in text:
            return reply([dict(a_now='唯一的名额',b_then=ACT,c_link='腾出名额给新人',d_type='牺牲')])
    elif name=='story_focus':
        if ENDING[0]['text'] in text:
            return reply([dict(a_line=1,b_word='自己选吧',c_other='唯一的名额',d_feel='伏笔',e_because='把自己的机会让给别人')])
    elif name=='sound_spots':
        return {'choices':[{'message':{'content':'{"hits":[]}'}}]}
    return reply([])


def utterance(text,at):
    return dict(frame=at,end=at+2*len(text),source='real.wav',source_seconds=[at/25,(at+2*len(text))/25],
                words=text,kind='speech',char_frames=[(v,at+i*2) for i,v in enumerate(text)])


def blocks():
    return [dict(line=1,speaker='台长',scene='礼堂',heard='小顾'+ACT+'大家有空位也自己选吧',
                 points={'L1S1':utterance('小顾',10),'L1S2':utterance(ACT,30),
                         'L1S3':utterance('大家有空位也自己选吧',70)})]


class NarrativeTests(unittest.TestCase):
    def setUp(self):
        self.script={6:CAST,7:[line('明天到后台集合')],8:ENDING}

    def test_read_neighbors_only_from_same_unambiguous_sequence(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'play.txt'
            path.write_text('\n'.join(f'第{i}集\n店长：样本{i}' for i in (1,2,3,4,5,6,7,7,8)),'utf8')
            near={}
            scenes,rows=get_dialogue(path,'4',True,neighbors=near)
            self.assertEqual(scenes,['店长：样本4'])
            self.assertEqual(len(rows),1)
            self.assertEqual(sorted(near),[2,3,5,6])
            near={}
            get_dialogue(path,'6',True,neighbors=near)
            self.assertEqual(sorted(near),[4,5])
            near={}
            get_dialogue(path,'4',True,neighbors=near,scope=('3','4','6'))
            self.assertEqual(sorted(near),[3])
            with self.assertRaises(ValueError):
                get_dialogue(path,'7',True,neighbors={})
            path.write_text('台长：先关好窗','utf8')
            near={}
            self.assertEqual(len(get_dialogue(path,'1',neighbors=near)[1]),1)
            self.assertFalse(near)

    def test_consequence_two_episodes_later_first_audible_choice_only(self):
        receipt={}
        entries=read_story(model,self.script,6,receipt)
        self.assertEqual(len(entries),1)
        self.assertEqual(entries[0]['other_episode'],8)
        self.assertEqual(entries[0]['relation'],'setup')
        spots=anchor_story(entries,blocks(),[{'id':'hit_essential'}],receipt)
        self.assertEqual(len(spots),1)
        self.assertEqual(spots[0]['frame'],30+ACT.index('选')*2)
        self.assertEqual(spots[0]['asset_id'],'hit_essential')
        self.assertEqual(spots[0]['strength'],1)
        got=_distinct_events([*spots,dict(spots[0],id='L1S3',beat='L1S3',frame=70,
                                         _support=blocks()[0]['points']['L1S3'])])
        self.assertEqual(len(got),1)
        self.assertEqual(got[0]['id'],'L1S2')

    def test_same_offer_without_a_payoff_does_not_trigger(self):
        # The dialogue at the cut is identical in both cases.
        self.script[8]=[line('窗子已经关了')]
        self.assertEqual(read_story(model,self.script,6,{}),[])

    def test_model_cannot_invent_an_echo_or_misassign_the_speaker(self):
        def forged(route,payload):
            if payload['response_format']['json_schema']['name']!='story_focus':
                return model(route,payload)
            default=dict(a_line=1,b_word='自己选',c_other='唯一的名额',d_feel='心寒',e_because='很伤心')
            return reply([dict(default,**edits) for edits in [
                dict(b_word='辞退'),dict(c_other='他刚刚离职'),dict(a_line=True),
                dict(a_line=2),dict(c_other='有空位'),dict(c_other='明天到后台'),
                dict(a_line=2,b_word='把窗关好'),dict(a_line=-1),dict(b_word='哦')]])
        self.assertEqual(read_story(forged,self.script,6,{}),[])

    def test_same_turn_subtitles_or_a_late_repetition_cannot_replace_missing_speech(self):
        entries=read_story(model,self.script,6,{})
        b=blocks()
        b[0]['points']['L1S2']['char_frames']=[]
        info={}
        self.assertFalse(anchor_story(entries,b,[],info))
        self.assertEqual(len(info['unmatched_speech']),1)
        self.assertFalse(anchor_story(entries,[],[],{}))

    def test_confirmation_is_not_a_new_flash_or_a_bigger_hit(self):
        # If the focus pass quoted another part of that same utterance, an
        # earlier, independently verified quote must still exist.
        self.script[8]=[line('坐下吧，她把唯一的名额白让给你了','导师')]
        def response(route,payload):
            if payload['response_format']['json_schema']['name']=='story_focus':
                return reply([dict(a_line=1,b_word='坐下吧',c_other='唯一的名额',d_feel='揭露',e_because='解释')])
            return model(route,payload)
        entries=read_story(response,self.script,8,{})
        self.assertEqual([(a['target'],a['other_episode']) for a in entries],[('唯一的名额',6)])
        self.assertFalse(read_story(response,{8:self.script[8]},8,{}))

    def test_bad_window_does_not_remove_earlier_proof_or_later_lines(self):
        start=1
        lines=[line('今天我一定会去看你'*7) for _ in range(110)]
        for first,last in _slices(lines):
            self.assertEqual(first,start)
            start=last+1
        self.assertEqual(start,len(lines)+1)
        def malformed(route,payload):
            if payload['response_format']['json_schema']['name']=='script_links':
                return {'choices':[{'finish_reason':'length','message':{'content':'{bad'}}]}
            return reply([])
        receipt={}
        self.assertFalse(read_story(malformed,self.script,6,receipt))
        self.assertEqual(len(receipt['incomplete']),2)

    def test_integrated_word_timing_is_from_asr_not_display_or_model(self):
        @contextmanager
        def server(*args):
            yield model
        job=dict(episode='6',model_root='.',model_profile={'provider':'local'},
                 sfx_candidates=[{'path':'missing.wav'}],_sound_script=self.script)
        cue=dict(line=1,text=ACT,start_s=0,end_s=2,source='r',speech_start_frame=20,
                 speech_end_frame=50,source_seconds=[.8,2.0])
        units=[(ch,1+i*.08,1+i*.08+.04) for i,ch in enumerate(ACT)]
        def place(rows):
            report={}
            with patch('sound_spotting.task_model',server):
                hits=plan_editorial(job,Path('.'),CAST,[cue],[],100,report,rows=rows,
                     dialogue=[dict(path='r',source_in_s=0,source_out_s=3,record_start_s=0)])
            return hits,report['editorial_sound_spots']
        placed,log=place([dict(path='r',units=units)])
        self.assertEqual([x['frame'] for x in placed],[25+ACT.index('选')*2])
        self.assertEqual(log['density_40s'][0]['accepted'],1)
        self.assertEqual(place([])[0],[])
        job.pop('_sound_script')
        plain,plain_log=place([dict(path='r',units=units)])
        self.assertEqual(plain,[])
        self.assertNotIn('script_story',plain_log)


class DifferentStories(unittest.TestCase):
    @staticmethod
    def block(i,text,at,speaker='护士'):
        return dict(line=i,speaker=speaker,scene='走廊',heard=text,points={str(i):utterance(text,at)})

    def test_cannot_cross_two_unrelated_parts_of_both_lines(self):
        script={1:[line('我去送资料，顺便买束花')],2:[line('资料上交了，可我不想回家')]}
        raw=dict(a_line=1,b_word='买束花',c_other='不想回家',d_feel='心疼')
        links=[((1,1),(2,1),'送资料','资料上交了')]
        self.assertIsNone(_evidence(raw,script,1,links,1,1))

    def test_earlier_public_pledge_points_to_a_different_person_paying(self):
        scene={1:[line('师傅说了，我负责。','领班'),line('工地今天出了事故。','工人'),
                  line('从员工的工资里扣。','领班')]}
        events=[dict(line=3,other_episode=3,target='工资里扣')]
        pledge,=list(_earlier_pledge(scene,1,events))
        self.assertEqual((pledge['target'],pledge['other_line']),('我负责',3))
        self.assertEqual(_voice(pledge,{'heard':'我负责'}),('hit_clean',1))
        scene[1][2]['speaker']='另一个人'
        self.assertFalse(list(_earlier_pledge(scene,1,events)))

    def test_repeated_object_replaces_the_lead_in_not_the_following_decision(self):
        lines=[line('那时我在学校留过一份珍贵的推荐信'),line('我把这封推荐信撤回。')]
        events=[dict(line=1,target='学校留过',relation='payoff',feeling='释怀'),
                dict(line=2,target='撤回',action_quote='把这封推荐信撤回',relation='setup')]
        _clarify_objects(events,lines)
        self.assertEqual([e['target'] for e in events],['推荐信','撤回'])
        events[0]['target']='学校留过'
        lines[1]['speaker']='经理'
        _clarify_objects(events,lines)
        self.assertEqual(events[0]['target'],'学校留过')

    def test_repeat_of_an_act_requires_an_actual_objection_and_audible_reply(self):
        scene={1:[line('下一步就转让股份','老板'),line('凭什么转让股份','会计')]}
        raw=dict(a_line=1,b_word='转让股份',c_other='下一步',d_feel='反转')
        event=_evidence(raw,scene,1,[],1,2)
        self.assertEqual(event['origin'],'challenge')
        first=self.block(1,'下一步就转让股份',40,'老板')
        reply=self.block(2,'凭什么转让股份',100,'会计')
        self.assertTrue(anchor_story([event],[first,reply],[],{}))
        self.assertFalse(anchor_story([event],[first],[],{}))
        scene[1][1]['text']='嗯好明天转让股份'
        self.assertIsNone(_evidence(raw,scene,1,[],1,2))

    def test_aggrieved_answer_straddling_a_heading_must_really_follow_the_question(self):
        scene={1:[line('我这么做是为你好','主任'),dict(line('为我好就撒谎，为我好就毁约','助理'),scene='下一幕')]}
        raw=dict(a_line=2,b_word='毁约',c_other='为你好',d_feel='心寒')
        # A shared pronoun is insufficient. An echoed two-syllable phrase is required.
        self.assertIsNone(_evidence(raw,scene,1,[],1,2))
        scene[1][0]['text']='我只是关心你'
        scene[1][1]['text']='关心我就撒谎，关心我就毁约'
        event=_evidence(dict(raw,c_other='关心你'),scene,1,[],1,2)
        self.assertTrue(event['immediate_reply'])
        first=self.block(1,'我只是关心你',10,'主任')
        reply=self.block(2,'关心我就撒谎关心我就毁约',28,'助理')
        self.assertTrue(anchor_story([event],[first,reply],[],{}))
        late=self.block(2,reply['heard'],200,'助理')
        self.assertFalse(anchor_story([event],[first,late],[],{}))

    def test_early_honor_needs_a_later_reversal_in_the_finished_dialogue(self):
        lines=[line('她是我们队第一名','教练')]+[line('去拿水') for _ in range(4)]+[line('她作弊了','裁判')]
        later=dict(line=6,other_line=1,episode=3,other_episode=3,relation='payoff',
                   target='作弊了',other_quote='我们队第一名',feeling='揭露')
        early,=_earlier_setup([later],lines,3)
        first=self.block(1,'她是我们队第一名',24,'教练')
        second=self.block(6,'她作弊了',720,'裁判')
        self.assertTrue(anchor_story([early],[first,second],[],{}))
        self.assertFalse(anchor_story([early],[first],[],{}))
        self.assertFalse(anchor_story([early],[first,self.block(6,'她作弊了',95)],[],{}))
        lines[0]['text']='如果她是我们队第一名'
        self.assertEqual(list(_earlier_setup([later],lines,3)),[])

    def test_speech_alignment_does_not_change_polarity_amount_or_actor(self):
        target={'target':'决定接受资助'}
        self.assertTrue(_timed(target,self.block(1,'决定接受新资助',30)))
        for modifier in ('不','没','无','两','你','他','2'):
            self.assertFalse(_timed(target,self.block(1,'决定'+modifier+'接受资助',30)))
        self.assertFalse(_timed({'target':'她的女儿出门了'},self.block(1,'她的女出门了',20)))
        block=self.block(1,'决定接受资助',20)
        block['points']['1']['end']=180
        block['points']['1']['char_frames'][-1]=('助',150)
        self.assertFalse(_timed(target,block))

    def test_long_rejoinder_waits_for_a_real_breath_only_at_its_end(self):
        quote='明天你肯定还能拿到奖金'
        entry=dict(feeling='心寒',target=quote,retort=True)
        block=self.block(1,quote,10)
        mark=block['points']['1']
        mark.update(end=61,char_frames=[(c,10+5*i) for i,c in enumerate(quote)])
        self.assertEqual(_reaction_time(entry,block,'1',10,mark,87),66)
        self.assertIsNone(_reaction_time(entry,block,'1',10,mark,66))
        self.assertIsNone(_reaction_time(dict(entry,target=quote[:6]),block,'1',10,mark,87))

    def test_private_guess_does_not_compete_with_the_actual_reversal(self):
        guess=dict(id='A',frame=220,line=6,scene='办公室',actor='小梅OS',effect='shock_line',kind='speech',
                   family='hit',quote='他改主意了',strength=2)
        truth=dict(id='B',frame=336,line=7,scene='办公室',actor='小周',effect='key_line',kind='speech',
                   family='hit',quote='解约书',strength=2,script_link=dict(episode=4,other_episode=4,
                   line=7,other_line=5,relation='payoff',feeling='反转'))
        self.assertEqual(_distinct_events([guess,truth]),[truth])
        self.assertEqual(len(_distinct_events([dict(guess,actor='小梅'),truth])),2)
        self.assertEqual(_distinct_events([guess]),[guess])


if __name__=='__main__':
    unittest.main()
