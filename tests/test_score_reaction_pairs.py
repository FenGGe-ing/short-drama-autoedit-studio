"""Independent score proposals, wire constraints and pose-change grounding."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import api_sound
import model_answer
import sound_spotting as ss


def picture(at):
    return dict(kind='picture',frame=at,native_frame=60000+at*30//25,line=0,label='镜头内实帧',
                comparison=True,visual_change=dict(mean=21,area=.15),image=dict(path='offline.mov'),
                previous_image=dict(start_frame=0),earlier=at-7)


def nomination(cue='reaction_turn/whoosh/reaction',proof='女子从躺卧变为坐起，面露惊愕'):
    return dict(id='F00075V',beat='F00075V',cue=cue,q='',proof=proof,r='同一人的动作突变。',strength=2)


def response(payload):
    return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(payload)))])


class GroundedStartle(unittest.TestCase):
    def judge(self,before='女子躺在床上闭眼',now='女子突然坐起，张嘴面露惊愕',
              proof='女子从躺卧变为坐起，面露惊愕',cue='reaction_turn/whoosh/reaction',
              prior=50,speech=(),**changes):
        points={'F00075V':dict(picture(75),**changes)}
        prior_views=[dict(frame=prior,native_frame=60000+prior*30//25,text=before)] if before else []
        receipt=dict(picture_observations=prior_views)
        payload=dict(views=[dict(id='F00075V',seen=now)],actions=[nomination(cue,proof)])
        result=ss._score_response({},points,set(points),payload,receipt,[],None,speech,None)
        return ss._distinct_events(result,receipt['rejected'],speech=speech)

    def test_sweep_without_fast_motion_gets_a_light_accent_and_native_position(self):
        event,=self.judge()
        self.assertEqual((event['frame'],event['native_frame'],event['family'],event['strength']),
                         (75,60090,'drop',1))
        self.assertEqual((event['model_family'],event['corroboration_frame']),('whoosh',50))
        self.assertNotIn('_support',event)

    def test_other_actors_and_actions(self):
        for before,now,proof in [('男孩抿着嘴','男孩吃惊地张开嘴，面露错愕','男孩震惊地张大嘴'),
                                 ('老人坐在椅上','老人惊讶地站起来','老人起身站立，神情惊愕')]:
            with self.subTest(now=now):
                event,=self.judge(before,now,proof)
                self.assertEqual(event['family'],'drop')

    def test_no_previous_state_or_weak_motion_cannot_establish_a_startle(self):
        for kw in (dict(before=''),dict(before='男子躺着'),dict(prior=20),dict(before='女子已经坐起'),
                   dict(before='女子惊醒躺着'),dict(before='女子躺在照片里'),dict(comparison=False),dict(native_frame=None),
                   dict(proof='男子坐起，满脸惊讶'),
                   dict(visual_change=dict(mean=2,area=.002)),dict(now='女子坐起张嘴说话'),
                   dict(now='女子好像坐起面露惊愕'),dict(now='女子并未坐起面露惊愕'),
                   dict(now='女子仍坐起张嘴面露惊愕'),dict(proof='女子坐起，可能惊愕'),
                   dict(proof='F00074V 女子坐起惊愕'),dict(proof='F00075V 相对 F00050V 女子坐起惊愕'),
                   dict(proof='左图女子坐起惊愕，右图女子平静'),
                   dict(speech=[dict(frame=78,end=99)]),dict(cue='reaction_turn/whoosh/held_up')):
            with self.subTest(kw=kw):
                self.assertFalse(self.judge(**kw))

    def test_matching_actual_left_frame(self):
        item,=self.judge(proof='F00075V 相对 F00068V 女子坐起，神情惊愕')
        self.assertEqual(item['native_frame'],60090)


class ScoredWireFormat(unittest.TestCase):
    def check(self,schema,section):
        item=schema['properties'][section]['items']
        props=item['properties']
        self.assertEqual(set(item['required']),set(props))
        self.assertFalse(item['additionalProperties'])
        self.assertNotIn('basis',props)
        options=props['cue']['enum']
        self.assertIn('reaction_turn/drop/reaction',options)
        self.assertIn('clue_ding/ding/held_up',options)
        self.assertIn('reaction_turn/hit/impact',options)
        self.assertNotIn('reaction_turn/whoosh/held_up',options)
        self.assertNotIn('visual_transition/whoosh/detail_insert',options)
        self.assertNotIn('reaction_turn/drop/impact',options)
        return options

    def test_local_window_uses_single_enum_and_no_second_request(self):
        points={'F00050V':picture(50),'F00075V':picture(75)}
        views=[dict(id='F00050V',seen='女子躺在床上'),dict(id='F00075V',seen='女子坐起，面露惊愕')]
        def reply(route,data):
            schema=data['response_format']['json_schema']['schema']
            options=self.check(schema,'hits')
            self.assertFalse(any(c.endswith('/spoken') for c in options))
            answer=response(dict(views=views,hits=[nomination()]))
            self.assertTrue(model_answer.assess(answer,data)['reusable'])
            return answer
        blocks=[dict(points=points,heard='',captions=[])]
        with patch.object(ss,'_pictures',return_value=('',set(points))), patch.object(ss,'task_model',side_effect=AssertionError):
            events=ss._score_request({},reply,blocks,[],[],[],{})
        self.assertEqual([e['family'] for e in events],['drop'])

    def test_mixed_api_schema_and_measured_speech_are_both_validated(self):
        words='我决定辞职'
        points={'F00075V':picture(75),'L1S':dict(kind='speech',frame=1,end=25,line=1,
                source='offline.mov',source_seconds=[.04,1.0],words=words,heard=words,actions='',speaker='',scene='',
                char_frames=[(v,t+1) for t,v in enumerate(words)])}
        _,schema,_=api_sound._request(points,[],[],{},None,True,True,[])
        choices=self.check(schema,'hits')
        self.assertIn('key_line/hit/spoken',choices)
        self.assertNotIn('visual_transition/whoosh/spoken',choices)
        speech=dict(nomination(),id='L1S',beat='L1S',q='辞职',proof=words,cue='key_line/hit/spoken')
        candidates=dict(views=[],hits=[speech,nomination()])
        data=dict(response_format=dict(type='json_schema',json_schema=dict(name='episode_sound',schema=schema)))
        self.assertTrue(model_answer.assess(response(candidates),data)['reusable'])
        unpacked=api_sound._validated(candidates,schema,points,{})
        self.assertEqual([(x['cue'],x['basis']) for x in unpacked['hits']],
                         [('key_line/hit','spoken'),('reaction_turn/whoosh','reaction')])
        candidates['hits'][0]=dict(speech,proof='我决定请假')
        self.assertEqual(len(api_sound._validated(candidates,schema,points,{})['hits']),1)


if __name__=='__main__':
    unittest.main()
