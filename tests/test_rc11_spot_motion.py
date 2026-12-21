"""Cross-camera changes, actual movement, and dialogue reactions are distinct evidence."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import api_sound
import sound_spotting as ss
import sfx_visual as visual
from tests import test_score_evidence_spots as fx


def moving():
    frames=np.full((6,144,96),30,dtype='uint8')
    for i,frame in enumerate(frames):
        frame[45:80,16+7*i:36+7*i]=202
    return frames


def nomination():
    return dict(id='L2V1',beat='L2V1',cue='reaction_turn/whoosh',fx='reaction_turn',family='whoosh',
                proof='青年一把夺走对方手中的合同',q='合同',strength=2,r='抢下证据后局势反转')


def point():
    return dict(kind='picture',frame=91,earlier=84,line=2,scene='大厅',speaker='甲',
                image=dict(path='test.mov',start_frame=0,end_frame=200,source_in_s=0,source_shot_frames=[91]),
                previous_image=dict(path='test.mov',start_frame=0,end_frame=200),
                comparison=True,label='剪入镜头起点',visual_change=dict(mean=58,area=.36),
                heard='放在这里',props=['合同'],actions=nomination()['proof'])


SEEN='右图蓝衣青年伸手夺走白衣人手中的合同'


class IncomingShot(unittest.TestCase):
    def test_static_face_blink_flash_and_exposure_changes_do_not_supply_motion(self):
        frames=np.zeros_like(moving())
        self.assertFalse(visual._movement(frames)['motion'])
        frames[1:4,58:61,44:54]=245
        self.assertFalse(visual._movement(frames)['motion'])
        frames[2]=205
        self.assertFalse(visual._movement(frames)['motion'])
        frames[4:]=moving()[4]
        self.assertFalse(visual._movement(frames)['motion'])
        self.assertTrue(visual._movement(moving())['motion'])
        self.assertIsNone(visual._movement(moving()[:3]))

    def test_uses_only_incoming_shot_and_decodes_once_for_shared_proposals(self):
        mark=point()
        mark['image']['source_shot_frames']=[91,95]
        hit=nomination()
        with patch.object(visual,'_frames',return_value=moving()[:4]) as decode:
            ss._measure_cut_actions(dict(ffmpeg='offline'),{'L2V1':mark},[hit,hit])
        self.assertEqual(decode.call_count,1)
        self.assertEqual(decode.call_args.args[-2:],(91/25,4))
        mark['image']['source_shot_frames']=[91,93]
        with patch.object(visual,'_frames',side_effect=AssertionError('must not borrow the next shot')):
            self.assertIsNone(visual.incoming_motion(dict(ffmpeg='offline'),mark))

    def test_script_cannot_be_used_as_both_observation_and_proof(self):
        hit=nomination()
        for seen in ('',hit['proof'],'右图男子张嘴，手垂在腰侧','左图男子夺走合同，右图黑衣男子开口',
                     '右图有人抢下钥匙','右图男子伸手，但没能夺走合同'):
            with self.subTest(seen=seen):
                mark=dict(point(),seen=seen,cut_motion=dict(motion=True))
                rejected=[]
                self.assertFalse(ss._accept({'L2V1':mark},[hit],{},[],rejected))
                self.assertTrue(rejected[0]['unproved_cut_motion'])
                self.assertFalse(list(ss._check_alternate_role({}, {'L2V1':mark},[hit],rejected,[],[])))
        for motion in (None,dict(motion=False)):
            mark=dict(point(),seen=SEEN,cut_motion=motion)
            self.assertFalse(ss._accept({'L2V1':mark},[hit],{},[]))

    def test_same_shot_control_and_verified_reverse_angle_action_survive(self):
        for change in (dict(seen=SEEN,cut_motion=visual._movement(moving())),
                       dict(frame=112,earlier=105,label='保留动作画格')):
            mark=dict(point(),**change)
            hit=nomination()
            chosen=ss._accept({'L2V1':mark},[hit],{},[])
            event,=ss._distinct_events(chosen)
            self.assertEqual((event['family'],event['frame']),('whoosh',mark['frame']))

    def test_measured_results_are_required_in_local_and_whole_episode_requests(self):
        for api in (False,True):
            for active in (False,True):
                with self.subTest(api=api,active=active):
                    mark=point()
                    block=dict(line=2,scene='大厅',speaker='甲',heard='放在这里',before=mark['actions'],
                               after='',points={'L2V1':mark})
                    hit=nomination()
                    receipt=dict(events=[],density_40s=[],rejected=[])
                    job=dict(ffmpeg='offline',model_root='offline',model_profile=dict(label='offline'),sfx_candidates=[{}])
                    raw={k:v for k,v in hit.items() if k not in ('fx','family')}
                    payload=dict(hits=[raw],views=[dict(id='L2V1',seen=SEEN)])
                    with (patch.object(ss,'_pictures',return_value=('local',{'L2V1'})),
                          patch.object(visual,'_frames',return_value=moving() if active else np.zeros_like(moving()))):
                        if api:
                            with patch('api_episode.ask',return_value=payload) as send:
                                chosen=api_sound.plan(job,'.',[],[block],None,[],receipt,{}, {},[],[],[],[],
                                                      scoring=False,has_sfx=True)
                            self.assertIn('views',send.call_args.args[-1]['properties'])
                        else:
                            def send(route,request):
                                content=request['messages'][0]['content'][0]['text']
                                self.assertIn(ss._CUT_OBSERVATION,content)
                                self.assertIn('views',request['response_format']['json_schema']['schema']['properties'])
                                return dict(choices=[dict(message=dict(content=json.dumps(payload)))])
                            points,hits=ss._request(job,send,[block],[],[],receipt=receipt)
                            chosen=ss._accept(points,hits,{},[],receipt['rejected'])
                    self.assertEqual(bool(chosen),active)
                    self.assertEqual(receipt['cut_observations'][0]['text'],SEEN)

    def test_clear_facial_reaction_and_actual_time_transition_need_no_hand_movement(self):
        mark=dict(point(),actions='双方对视',seen='女子突然怔住，瞪大眼睛')
        shock=dict(nomination(),cue='reaction_turn/drop',family='drop',proof=mark['seen'],q='')
        with patch.object(ss,'incoming_motion',side_effect=AssertionError('no motion probe')):
            ss._measure_cut_actions({}, {'L2V1':mark},[shock])
            event,=ss._distinct_events(ss._accept({'L2V1':mark},[shock],{},[]))
            self.assertEqual(event['family'],'drop')
            h=fx.hit('F00100V','','白天突然切到夜晚','visual_transition/whoosh','time_change')
            result=fx.EvidenceSpots().review({50:'白天办公室',100:'夜晚办公室'},hits=[h],cuts=[100])
            self.assertEqual(result['verified_scene_cuts'],[100])
            self.assertEqual(result['events'][0]['family'],'whoosh')

    def test_score_workspace_receives_the_same_motion_veto(self):
        item=fx.hit('F00100V','','右图男子突然夺走合同','reaction_turn/whoosh','reaction')
        views={50:'女子拿着文件',100:SEEN}
        for motion in (True,False):
            with patch.object(ss,'incoming_motion',return_value=dict(motion=motion)):
                result=fx.EvidenceSpots().review(views,hits=[item],cuts=[100])
            self.assertEqual(bool(result['events']),motion)


if __name__=='__main__':
    unittest.main()
