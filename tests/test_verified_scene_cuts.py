import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import sound_spotting as spotting


def transition(frame, basis='place_change'):
    anchor=f'F{frame:05d}V'
    return dict(id=anchor, beat=anchor, cue='visual_transition/whoosh', basis=basis,
                proof='左右两幅画面发生变化', q='', r='转场', strength=1)


class VerifiedSceneCuts(unittest.TestCase):
    def review(self, seen, nominations, *, sfx=True, cuts=(50,), tiny=()):
        """Replay observations through real spotting and rhythm decisions without a model."""
        def pictures(job, points):
            for mark in points.values():
                change=dict(mean=2, area=.005) if mark['frame'] in tiny else dict(mean=55, area=.45)
                mark.update(comparison=bool(mark.get('previous_image')), visual_change=change)
            return None,set(points)

        def respond(route, request):
            points=json.loads(request['messages'][0]['content'][0]['text'].splitlines()[-1])['points']
            views=[dict(id=key,seen=seen[mark['t']]) for key,mark in points.items() if mark['t'] in seen]
            hits=[hit for hit in nominations if hit['id'] in points]
            return dict(choices=[dict(message=dict(content=json.dumps(dict(views=views,hits=hits))))])

        job=dict(_score_workspace=True,model_root='fixture',sfx_candidates=[{}] if sfx else [])
        frames=cuts[-1]+40
        picture=[dict(path='scene.mov',start_frame=0,end_frame=frames,source_shot_frames=cuts)]
        report={}
        with patch.object(spotting,'_sound_session',return_value=respond), \
             patch.object(spotting,'model_can_use_gpu',return_value=False), \
             patch.object(spotting,'_pictures',side_effect=pictures), \
             patch('sfx_guide.model_palette',return_value=[]), \
             patch('score_evidence.picture_time',side_effect=lambda clip,frame:(90000+frame,frame/25)):
            spotting.plan_editorial(job,'.',[],[],picture,frames,report)
        result=report['editorial_sound_spots']
        self.assertFalse(result.get('unavailable_blocks'),result)
        return result

    def test_reverse_shots_and_unproved_time_changes_cannot_force_music(self):
        for basis in ('place_change','time_change'):
            for sfx in (True,False):
                with self.subTest(basis=basis,sfx=sfx):
                    result=self.review({12:'办公室桌旁女方特写',50:'办公室里男子转头'},
                                       [transition(50,basis)],sfx=sfx)
                    self.assertEqual(result['verified_scene_cuts'],[])
                    self.assertEqual(result['rejected_scene_cuts'],[50])
                    self.assertIn('前后实帧没有共同证实',result['rejected'][0]['reason'])
                    self.assertEqual(result['events'],[])

    def test_real_cut_survives_when_a_stronger_hit_wins_the_spacing_decision(self):
        control=dict(id='F00062V',beat='F00062V',cue='pressure_hit/hit',basis='control',q='',strength=3,
                     proof='左图男子站立，右图保安忽然上前按住他的肩膀',r='控制行动')
        result=self.review({12:'餐厅内男子坐在餐桌旁',50:'会议室全景',62:'保安上前按住男子的肩膀'},
                           [transition(50),control])
        self.assertEqual(result['verified_scene_cuts'],[50])
        self.assertEqual(result['rejected_scene_cuts'],[])
        self.assertEqual([(e['effect'],e['frame']) for e in result['events']],[('pressure_hit',62)])
        self.assertEqual(result['rejected'][0]['kept_frame'],62)

    def test_day_to_night_crosses_request_windows_and_music_only_keeps_evidence(self):
        for sfx in (True,False):
            result=self.review({140:'白天的客厅',160:'夜晚客厅亮起灯光'},
                               [transition(160,'time_change')]*2,cuts=tuple(range(20,161,20)),sfx=sfx)
            self.assertEqual(result['verified_scene_cuts'],[160])
            self.assertEqual(result['rejected_scene_cuts'],[])
            self.assertEqual(len(result['events']),int(sfx))

    def test_tiny_change_missing_image_and_stale_previous_view_do_not_prove_a_cut(self):
        for seen,cuts,tiny in (({12:'餐厅',50:'办公室'},(50,),(50,)),
                               ({12:'餐厅'},(50,),()),
                               ({12:'餐厅',50:'办公室'},(35,50),())):
            with self.subTest(seen=seen,cuts=cuts,tiny=tiny):
                result=self.review(seen,[transition(50)],cuts=cuts,tiny=tiny)
                self.assertEqual(result['verified_scene_cuts'],[])
                self.assertEqual(result['rejected_scene_cuts'],[50])
                self.assertEqual(result['events'],[])

    def test_motion_cut_is_still_an_effect_but_never_a_music_boundary(self):
        result=self.review({12:'客厅里女子转身',50:'客厅男子冲出画面'},[transition(50,'motion_cut')])
        self.assertEqual(result['verified_scene_cuts'],[])
        self.assertEqual(result['rejected_scene_cuts'],[])
        self.assertEqual(result['events'][0]['evidence'],'motion_cut')
