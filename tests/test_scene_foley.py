"""Independent everyday-action checks without a model or a Resolve connection."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))

from scene_layers import _candidates, _events, _visible, render_layers
from native.clips import check_original_effect


def observed(*sequence, cuts=()):
    return dict(picture_observations=[dict(frame=f, text=s) for f, s in sequence],
                verified_scene_cuts=cuts)


class EverydayFoley(unittest.TestCase):
    def test_observed_ceramic_contact_needs_two_objects(self):
        for action in ('餐具轻轻相碰', '茶碗与瓷盘碰在一起', '瓷碟边轻碰旁边的饭碗'):
            self.assertEqual(list(_visible(action)),['dish_contact'])
        for static in ('茶碗与盘子并排', '女子拿着汤碗', '差点碰到汤碗', '两只碗尚未相碰',
                       '汤碗和瓷盘猛烈相撞', '镜头切到餐具', '演员说餐具轻轻相碰'):
            self.assertFalse(list(_visible(static)))

    def test_ordinary_visible_actions(self):
        for text, kind in [('旅客沿站台行走', 'steps'), ('孩子走进教室', 'steps'),
                           ('行人一前一后走出车站', 'steps'), ('她往厨房倒水', None),
                           ('他拉着银色拉杆箱走过大厅', 'luggage'), ('女子推开房门', 'door_open'),
                           ('医生轻轻关门', 'door_close'), ('他敲响木门', 'door_knock'),
                           ('男人拉开椅子', 'chair'), ('她翻动书页', 'page'),
                           ('男孩把汤碗放到桌上', 'dish_place'), ('两人碰杯', 'toast'),
                           ('她向玻璃杯里倒茶', 'pour'), ('学生拉开抽屉', 'drawer'),
                           ('她抖开毛毯', 'fabric'), ('女孩伸手接住瓷碗', 'dish_pass')]:
            with self.subTest(text=text):
                if kind:
                    self.assertIn(kind, _visible(text))
                else:
                    self.assertFalse(list(_visible(text)))

    def test_static_reported_uncertain_and_incompatible_actions(self):
        for text in ['旅客坐在行李箱旁', '卧室里门开着', '男子手扶门框', '女子扶住拉杆箱',
                     '手里捧着碗，碗中有汤', '拿着报纸', '关闭的木门', '打开的房门',
                     '她说“他们沿着小河行走”', '字幕显示：老人推开房门', '女人站着望向餐桌',
                     '男子走向不明', '定格在两人一起行走的背影', '疑似正在拉开抽屉',
                     '司机关上车门', '手正要拉开椅子', '女孩没有敲门', '护士尚未打开房门',
                     '不确定老人是否放下碗', '推开冰箱门', '他翻开手机', '狗追逐行人',
                     '听到敲门声', '他停止行走', '两人似乎推开门', '照片中女孩走下台阶',
                     '女孩站在步行街边', '男子说他推开门了', '他不可以敲门', '很难看出是否打开木门',
                     '一幅两人行走的画', '门被推开后一直敞开', '已经放下碗很久']:
            with self.subTest(text=text):
                self.assertFalse(list(_visible(text)))

    def test_door_state_needs_continuity_and_provenance(self):
        pair = [(10, '房门紧闭'), (24, '门开了，孩子站在门口')]
        event, = _events(observed(*pair), [], 100)
        self.assertEqual((event['type'], event['frame'], event['previous_frame']), ('door_open', 24, 10))
        self.assertFalse(_events(observed(*pair, cuts=[20]), [], 100))
        self.assertFalse(_events(observed(*pair), [dict(start_frame=0, end_frame=100,
                                                       source_shot_frames=[24])], 100))
        for before in ['电梯门紧闭', '门开着', '据说门紧闭', '镜头拍到房间', '门似乎紧闭']:
            self.assertFalse(_events(observed((10, before), pair[1]), [], 100))
        self.assertFalse(_events(observed(pair[0], (45, pair[1][1])), [], 100))
        closed, = _events(observed((10, '门敞开'), (24, '门紧闭')), [], 100)
        self.assertEqual(closed['type'], 'door_close')

    def test_walk_is_one_action_and_stops_at_confirmed_end(self):
        series = [(8, '两人向前行走'), (47, '顾客沿通道行走'), (66, '两人停下脚步')]
        walk, = _events(observed(*series), [], 100)
        self.assertEqual((walk['frame'], walk['last'], walk['end']), (8, 47, 66))
        self.assertEqual(len(_events(observed(*series, cuts=[30]), [], 100)), 2)

    def test_unsafe_file_substitutions_are_not_candidates(self):
        for kind, good, wrong in [
                ('door_open', '开木门', ['开车门', '踹开木门', '开关门', '电梯开门']),
                ('door_close', '关木门', ['车门关上', 'Big drum关门', 'Airplane OverheadDoorClosing']),
                ('dish_pass', '递碗', ['打碎碗', '摔碗', '放碗']),
                ('luggage', '行李箱轮子', ['开箱子', '医院病床轮子滚动', '车轮']),
                ('dish_place', '放碗', ['碗掉地上', '摔碗', '重重放下碗'])]:
            job = dict(sfx_candidates=[dict(path='文件夹/' + n + '.wav') for n in [good, *wrong]])
            self.assertEqual([Path(r['path']).stem for r in _candidates(job, kind)], [good])

    def test_original_preserved_and_speech_checked_on_door_state_change(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / '开木门.wav'
            sf.write(path, np.random.default_rng(44).normal(size=48000) * .05, 48000)
            job = dict(_score_workspace=True, sfx_candidates=[dict(path=str(path))])
            report = dict(editorial_sound_spots=observed((8, '门缝透出光亮'), (22, '门开，女子站着')))
            def render(cues):
                return render_layers(job, folder, [], cues, 90, report, tracks=[], dialogue=[])
            specs, receipts = render([])
            check_original_effect(specs[0])
            self.assertEqual(receipts[0]['previous_frame'], 8)
            self.assertEqual(receipts[0]['record_frame'], 22)
            self.assertFalse(render([dict(speech_start_frame=22, speech_end_frame=51)])[0])


if __name__ == '__main__':
    unittest.main()
