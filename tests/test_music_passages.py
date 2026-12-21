"""Offline evidence and boundaries for automatic music changes."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from tests.test_music_evidence_turns import part
from music_arrangement import continuous_windows
from music_turn import separate_reason


def score(rows,**kw):
    return continuous_windows(rows,[],0,**kw)


def positions(rows,**kw):
    return [(w['start_frame'],w['kind']) for w in score(rows,**kw)]


class PassageTests(unittest.TestCase):
    def test_new_place_does_not_inherit_a_short_audio_overhang(self):
        rows=[part(0,418,'light','我们第一轮赢了'),
              part(418,530,'suspense','空旷车站只剩一个黑影',view=(400,530),how='carry'),
              part(530,740,'suspense','站台的监控已经坏了')]
        picture=[dict(start_frame=400,scene_change=True)]
        start,end=score(rows,picture=picture)
        self.assertEqual((end['start_frame'],end['kind']),(400,'suspense'))
        self.assertEqual(end['scene_pickup']['overhang'],18)
        self.assertEqual(rows[0]['end_frame'],418)
        self.assertTrue(separate_reason(start,end))
        self.assertNotIn('scene_pickup',score(rows,picture=picture,protected=[(422,480)])[-1])
        rows[2]['timing']['basis']='caption_context'
        self.assertNotIn('scene_pickup',score(rows,picture=picture)[-1])

    def test_insert_keeps_first_timed_entry_and_unchanged_shape(self):
        for n in (5,18,31):
            rows=[part(0,222,'melancholy','球队已经解散了'),
                  part(222,464,'light','少年们重新走上球场',view=(222,464)),
                  part(464,464+n,'neutral','场边的长椅',view=(464,464+n)),
                  part(464+n,724,'light','队员们笑着围住教练',view=(464+n,724))]
            second=score(rows)[1]
            self.assertEqual((second['start_frame'],second['kind']),(222,'light'))
            self.assertIn('neutral',[v['kind'] for v in second['section_shape']])
            self.assertEqual(len(score(rows,protected=[(460,472)])),1)

    def test_real_activity_needs_motion_cut_and_continuity(self):
        rows=[part(0,350,'light','我帮你把谱子拿过来'),
              part(350,800,'light','舞台上乐队开始演奏',view=(350,400))]
        rows[1]['timing']['basis']='edited_picture_cut'
        views=[dict(frame=f,text=t,visual_change=dict(area=.4,mean=25))
               for f,t in [(265,'观众们坐在台下'),(327,'主持人介绍嘉宾'),(350,'舞台上乐队开始演奏'),
                           (385,'男孩在台上弹奏小提琴'),(445,'指挥挥手，女孩拉琴')]]
        picture=[dict(start_frame=350)]
        start,second=score(rows,picture=picture,observations=views)
        self.assertEqual(second['start_frame'],350)
        self.assertTrue(separate_reason(start,second))
        for kw in [dict(picture=[]),dict(observations=views[:-1]),dict(protected=[(360,400)]),
                   dict(observations=[dict(v,text='可能'+v['text']) for v in views])]:
            opts=dict(picture=picture,observations=views)
            opts.update(kw)
            self.assertEqual(len(score(rows,**opts)),1)
        self.assertNotIn('activity_phrase',rows[1])

    def test_a_spoken_turn_needs_actual_escalation_and_resolution(self):
        rows=[part(0,600,'light','又能一起出去玩了'),
              part(600,645,'melancholy','少年突然低头',view=(600,645)),
              part(645,700,'suspense','教练打开抽屉神情紧张',how='carry',intensity=2,view=(645,700)),
              part(700,725,'suspense','钥匙怎么会不见了'),
              part(725,775,'suspense','队员慌张翻动背包',how='carry',view=(725,775)),
              part(775,1150,'light','少年笑着拿出钥匙',view=(775,1150))]
        self.assertEqual(positions(rows),[(0,'light'),(600,'suspense'),(775,'light')])
        self.assertEqual(len(score(rows,protected=[(704,753)])),1)
        rows[3]['timing']['basis']='caption_context'
        self.assertEqual(len(score(rows)),1)
