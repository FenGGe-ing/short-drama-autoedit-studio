from contextlib import contextmanager
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from sound_spotting import _accept_score, _distinct_events, _visual_choices, plan_editorial


def hit(anchor, effect, family, basis, proof, *, quote='', beat=None, asset=None):
    choice = dict(id=anchor, beat=beat or anchor, cue=effect+'/'+family, basis=basis,
                  proof=proof, q=quote, r=proof, strength=2)
    if asset:
        choice['asset_id'] = asset
    return choice


def view(frame, seen, nearby=()):
    return dict(kind='picture', frame=frame, native_frame=90000+frame, line=0, comparison=True,
                seen=seen, nearby_spoken=list(nearby), image=dict(path='clip.mov'))


def speech(line, start, text):
    return dict(line=line, source='clip.mov', source_seconds=[start/25, (start+len(text)*3)/25], text=text,
                speech_start_frame=start, speech_end_frame=start+len(text)*3,
                timed_characters=[(char, start+i*3, 90000+start+i*3) for i,char in enumerate(text)])


class SpottingDensityTests(unittest.TestCase):
    def test_standalone_requires_control_and_rejects_defense_under_the_same_grip(self):
        defensive = dict(words='快放开我啊', start=102, end=118)
        recognition = dict(words='是你', start=136, end=145)
        points = {
            'arrival': view(80, '花衬衫男子站在办公室门口'),
            'same_grip': view(100, '男子仍被保安按住肩膀，眼睛睁大', [defensive]),
            'recognition': view(130, '女人瞪大双眼，嘴微张', [recognition]),
            'escape': view(138, '男子推开保安挣脱，被按住的肩膀恢复活动'),
            'threat': view(170, '右图走入两名男子，一同盯住来客'),
            'warmth': view(200, '两人对视，女子停住后低头含泪'),
            'new_control': view(210, '保安上前按住男子的肩膀'),
            'old_control': view(225, '保安仍按住男子肩膀'),
        }
        choices = [hit('arrival', 'entrance', 'drum', 'entry', '左图是办公室，右图首次出现花衬衫男子'),
                   hit('same_grip', 'reaction_turn', 'whoosh_hit', 'reaction', '左被按住右仍被按住，男子睁大双眼'),
                   hit('recognition', 'reaction_turn', 'hit', 'reaction', '左正常望去，右图她突然睁大双眼'),
                   hit('escape', 'reaction_turn', 'whoosh_hit', 'reaction', '左图被按住，右图推开保安挣脱', quote='放开我'),
                   hit('threat', 'entrance', 'drum', 'entry', '右图两名男子首次入画，一同盯住来客'),
                   hit('warmth', 'inner_drop', 'drop', 'reaction', '先对视，随后低头含泪'),
                   hit('new_control', 'pressure_hit', 'hit', 'control', '左图男子站立，右图保安忽然上前按住他的肩膀'),
                   hit('old_control', 'pressure_hit', 'hit', 'control', '左图男子站立，右图保安仍按住其肩膀')]
        rejected = []
        accepted = _accept_score(points, choices, rejected)
        self.assertEqual([(spot['id'], spot['native_frame']) for spot in accepted],
                         [('recognition', 90130), ('escape', 90138), ('threat', 90170), ('warmth', 90200),
                          ('new_control', 90210)])
        self.assertEqual(accepted[-2]['strength'], 1)
        self.assertEqual([spot['id'] for spot in rejected], ['arrival', 'same_grip', 'old_control'])

    def test_pressure_requires_new_control_on_the_target_side_of_both_descriptions(self):
        onset = '左图两人分开，右图门卫突然拦住来客'
        for observation, proof, expected in (
            ('门卫拦住来客', onset, True),
            ('左图没有拦住，右图门卫突然拦住来客', onset, True),
            ('来客准备离开时门卫上前拦住来客', onset, True),
            ('门卫上前拦住来客', '左图门卫没有接触，右图他突然拦住来客', True),
            ('门卫没拦住来客', onset, False),
            ('看不清门卫是否拦住来客', onset, False),
            ('门卫准备拦住来客', onset, False),
            ('门卫正准备伸手拦住来客', onset, False),
            ('未见门卫拦住来客', onset, False),
            ('门卫没有把来客拦住', onset, False),
            ('门卫伸手拦住来客，未见其他人', onset, True),
            ('穿制服的门卫只是站着', onset, False),
            ('门卫始终拦住来客', onset, False),
            ('拦住来客的双手已经松开', onset, False),
            ('穿制服的门卫突然拦住来客', onset, True),
            ('未婚妻上前拦住来客', onset, True),
            ('左图门卫拦住来客，右图来客已经离开', onset, False),
            ('门卫拦住来客', '左图两人分开，右图门卫上前但并未拦住来客', False),
        ):
            with self.subTest(observation=observation, proof=proof):
                rejected = []
                selected = _accept_score({'V': view(84, observation)},
                    [hit('V', 'pressure_hit', 'hit', 'control', proof)], rejected)
                self.assertEqual(len(selected), int(expected))
                self.assertEqual(len(rejected), int(not expected))

    def test_one_motive_one_accent_even_when_the_model_names_different_anchors(self):
        def spot(anchor, frame, effect, quote, beat, asset):
            return dict(id=anchor, frame=frame, effect=effect, quote=quote, beat=beat, asset_id=asset, strength=2,
                        actor='', scene='', line=0, proof=quote)

        choices = [spot('V1', 250, 'clue_ding', '星体', 'V1', 'ding_dream'),
                   spot('S1', 251, 'key_line', '别碰', 'V1', 'hit_dreamy3'),
                   spot('S2', 260, 'key_line', '别碰', 'V1', 'hit_dreamy3'),
                   spot('S3', 345, 'shock_line', '这里会爆炸', 'S3', 'hit_dreamy3')]
        self.assertEqual([event['id'] for event in _distinct_events(choices)], ['V1', 'S3'])

    def test_full_edit_supplies_picture_on_both_sides_of_the_spoken_point(self):
        picture = [dict(start_frame=0, end_frame=100, source_shot_frames=[22, 36, 60])]
        chosen = _visual_choices(picture, 0, 99, 26, 47, {}, False)
        self.assertEqual([frame for frame,_ in chosen], [22, 49])

    def test_standalone_one_pass_can_select_a_ding_and_spoken_warning_with_assets_and_density(self):
        palette = [dict(id='ding_dream', family='ding', label='梦幻叮', uses=['clue_ding'], avoid='', shape='窄峰'),
                   dict(id='hit_dreamy3', family='hit', label='Dreamy Hit 3', uses=['key_line'], avoid='', shape='短')]
        cues = [speech(1, 175, '别碰那里面有毒素'), speech(2, 1010, '我信你')]
        picture = [dict(path='clip.mov', start_frame=0, end_frame=151, source_shot_frames=[100])]
        responses = []

        @contextmanager
        def model(*args):
            def answer(url, request):
                prompt = request['messages'][0]['content'][0]['text']
                evidence = json.loads(prompt.splitlines()[-1])
                self.assertNotIn('40 秒通常有 2–4 处', prompt)
                self.assertIn('没有数量目标', prompt)
                self.assertEqual(evidence['sound_assets'], palette)
                hits = request['response_format']['json_schema']['schema']['properties']['hits']
                asset_ids = hits['items']['properties']['asset_id']['enum']
                self.assertEqual(asset_ids, ['', 'ding_dream', 'hit_dreamy3'])
                points = evidence['points']
                choices = []
                observations = []
                if 'F00100V' in points and 'L1S' in points:
                    self.assertGreater(hits['maxItems'], 3)
                    choices = [hit('F00100V', 'clue_ding', 'ding', 'held_up', '右图举起发光的星体',
                                   quote='星体', asset='ding_dream'),
                               hit('L1S', 'key_line', 'hit', 'spoken', '别碰那里面有毒素',
                                   quote='别碰', beat='L1S', asset='hit_dreamy3')]
                    observations = [dict(id='F00100V', seen='举起发光的星体，镜头收近')]
                if 'L2S' in points:
                    choices.append(hit('L2S', 'inner_drop', 'drop', 'spoken', '我信你', quote='我信你',
                                       asset='hit_dreamy3'))
                responses.append(choices)
                return dict(choices=[dict(message=dict(content=json.dumps(dict(hits=choices, views=observations))))])
            yield answer

        with patch('sfx_guide.model_palette', return_value=palette), patch('sound_spotting.task_model', side_effect=model), \
                patch('score_evidence.picture_time', side_effect=lambda clip,frame: (90000+frame,frame/25)), \
                patch('sound_spotting._frame_image',
                      side_effect=lambda job,image,frame: Image.new('RGB', (144,216), (frame % 256, 150 if frame>=100 else 20, 10))):
            report = {}
            spots = plan_editorial(dict(model_root='local', model_profile={'label':'Qwen4'}, sfx_candidates=[{}],
                                        _score_workspace=True), ROOT, [], cues, picture, 1075, report)
        self.assertEqual(sum(len(hits) for hits in responses), 3)
        self.assertEqual([(spot['frame'], spot['native_frame'], spot.get('asset_id')) for spot in spots],
                         [(100, 90100, 'ding_dream'), (175, 90175, 'hit_dreamy3'), (1010, 91010, None)])
        windows = report['editorial_sound_spots']['density_40s']
        self.assertEqual([(window['speech_candidates'], window['proposed'], window['accepted']) for window in windows],
                         [(1, 2, 2), (1, 1, 1)])
        self.assertGreater(windows[0]['picture_candidates'], 0)


if __name__ == '__main__':
    unittest.main()
