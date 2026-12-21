"""A sustained warning can change one cue's contour without rewriting the scene."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import music_arrangement as ma
import music_match as mm
import music_sections as ms


def scene():
    talks = [(0, 60, '调查员', '还得再核对情况'),
             (600, 660, '店长', '新来的先登记下姓名'),
             (690, 795, '店员', '证件都带来了'),
             (850, 950, '店长', '库房纪律一向很严格，都得遵守'),
             (965, 1070, '店长', '没有许可严禁进入档案室，听明白了吗'),
             (1112, 1264, '店员', '我明白了，请放心'),
             (1350, 1376, '', '等他走了'),
             (1380, 1440, '店员（内心）', '我一定要查明包裹的去向')]
    lines, cues = [], []
    for n, (start, end, speaker, text) in enumerate(talks, 1):
        lines.append(dict(text=text, speaker=speaker, scene='门店' if n > 1 else '走廊'))
        cues.append(dict(line=n, text=text, speech_start_frame=start, speech_end_frame=end,
                         start_s=start/25, end_s=end/25, evidence='asr'))
    parts = []
    for start, end, kind, line, intensity in [(0, 600, 'suspense', 1, 1), (600, 1350, 'neutral', 2, 1),
                                               (1350, 1450, 'suspense', 7, 2)]:
        parts.append(dict(start_frame=start, end_frame=end, kind=kind, score_kind=kind, intensity=intensity,
                          trigger_line=line, reason='原始剧情', evidence=lines[line-1]['text'], score=True,
                          scene=lines[line-1]['scene'], carry=False, phase='', timing=dict(basis='speech'),
                          decision_source='local_model', music_treatment='enter', evidence_type='D'))
    views = [dict(frame=650, text='办公室内两人在交谈'), dict(frame=921, text='办公室内店长伸手指着对方'),
             dict(frame=1379, text='店员收起笑容')]
    return parts, lines, cues, views


def revised(data, blocked=()):
    sections, lines, cues, observations = data
    windows = ma.phrase_windows([sections[0], sections[1]], sections, cues, 0)
    w = windows[-1]
    ms_dialogue = ms._dialogue(lines, cues, [], sections[-1]['end_frame'])
    ma._warning_underscore(w, sections, ms_dialogue, observations, blocked)
    return w


def words(data, line, text):
    data[1][line-1]['text'] = data[2][line-1]['text'] = text


class WarningTests(unittest.TestCase):
    def test_one_recording_with_a_neutral_opening_then_pressure(self):
        data = scene()
        before = deepcopy(data)
        result = revised(data)
        self.assertEqual(before, data)
        self.assertEqual(('menace', 1, 'build', True),
                         (result['kind'], result['intensity'], result['arc'], result['formal_context']))
        self.assertEqual((600, 1450), (result['start_frame'], result['end_frame']))
        shape = result['section_shape']
        self.assertEqual([(600, 850, 'neutral'), (850, 1350, 'menace'), (1350, 1450, 'suspense')],
                        [(result['render_start'] + p['start_offset_frame'], result['render_start'] + p['end_offset_frame'],
                          p['kind']) for p in shape if result['render_start'] + p['start_offset_frame'] >= 600])
        self.assertEqual([0, result['render_end']-result['render_start']],
                         [shape[0]['start_offset_frame'], shape[-1]['end_offset_frame']])
        self.assertTrue(all(a['end_offset_frame'] == b['start_offset_frame'] for a, b in zip(shape, shape[1:])))
        self.assertEqual('neutral', shape[-2]['narrative_kind'])
        self.assertEqual(1380, result['turn_support']['intent_frame'])
        self.assertNotIn('包裹', result['reason'])
        self.assertTrue(mm._pressure_mismatch(result, '温馨日常'))
        self.assertFalse(mm._pressure_mismatch(result, '静静等待'))

    def test_planner_preserves_handles_and_does_not_split_a_four_second_coda(self):
        parts, lines, cues, views = scene()
        def plan(observations):
            return ma.continuous_windows(parts, cues, 0, lines=lines, observations=observations,
                recording_plan=dict(enabled=True, choices=[], available_frames=1450))
        original, actual = plan([]), plan(views)
        fields = ('start_frame', 'end_frame', 'render_start', 'render_end', 'hard_boundary', 'section_indexes')
        self.assertEqual([[w[k] for k in fields] for w in original], [[w[k] for k in fields] for w in actual])
        self.assertEqual(['suspense', 'neutral'], [w['kind'] for w in original])
        self.assertEqual(['suspense', 'menace'], [w['kind'] for w in actual])
        self.assertEqual(850, actual[-1]['turn_support']['warning_frame'])

    def test_live_direct_intent_and_different_language_for_the_prohibition(self):
        data = scene()
        data[1][7]['speaker'] = '店员'
        words(data, 4, '档案室向来有严格的规章')
        words(data, 5, '未经同意一律不准翻阅封存材料')
        words(data, 6, '我会遵守的')
        words(data, 8, '我们必须找出背后的人')
        self.assertEqual('menace', revised(data)['kind'])

    def test_unrelated_private_goal_and_moved_warning_use_the_measured_frame(self):
        data = scene()
        data[2][3]['speech_start_frame'] = 824
        words(data, 8, '我得找机会混进库房')
        result = revised(data)
        self.assertEqual('menace', result['kind'])
        self.assertEqual(824, result['turn_support']['warning_frame'])
        onset = next(x for x in result['section_shape'] if x['kind'] == 'menace')['start_offset_frame']
        self.assertEqual(824, onset + result['render_start'])

    def test_single_requested_recording_and_missing_visual_proof(self):
        parts, lines, cues, views = scene()
        windows = ma.continuous_windows(parts, cues, 0, lines=lines, observations=views,
                   recording_plan=dict(enabled=False, choices=[], available_frames=1450))
        self.assertEqual('neutral', windows[-1]['kind'])
        self.assertEqual('neutral', ma.continuous_windows(parts, cues, 0, lines=lines)[-1]['kind'])

    def test_no_generic_workplace_trigger_or_spoiler(self):
        for n, text in [(4, '请介绍一下相关经验'), (5, '欢迎你下周开始上班'), (5, '开会的时候要准时'),
                        (6, '我不同意也不会保证'), (6, '请再说明一下细节'), (8, '我要好好工作'),
                        (8, '我已经查明了事情经过'), (8, '经理打算调查这件事'), (8, '我不想调查这件事'),
                        (8, '听说他要查清此事'), (8, '我一定不会调查这件事')]:
            with self.subTest(line=n, text=text):
                data = scene()
                words(data, n, text)
                self.assertEqual('neutral', revised(data)['kind'])

    def test_no_family_care_safety_or_withdrawn_rule(self):
        for n, text in [(2, '妈妈陪你一起登记'), (3, '爸爸今天也来看看我'),
                        (4, '今天是安全培训，下面讲讲规定'), (4, '这是安全规定，大家要小心'),
                        (5, '严禁进入仓库的规定已经取消'), (5, '不是不许进入档案室'),
                        (5, '他刚才说过不能擅自查看档案'), (6, '我会遵守，先送你去医院')]:
            with self.subTest(line=n, text=text):
                data = scene()
                words(data, n, text)
                self.assertEqual('neutral', revised(data)['kind'])
        for view in ('他在安慰家属', '亲友在开玩笑'):
            data = scene()
            data[3].append(dict(frame=927, text=view))
            self.assertEqual('neutral', revised(data)['kind'])

    def test_requires_a_current_directed_gesture(self):
        for description in ('办公室内，店长在说话', '办公室内，店长准备伸手指着对方',
                            '办公室内，店长没有伸手指着对方', '电视上的店长伸手指着对方'):
            data = scene()
            data[3][1]['text'] = description
            self.assertEqual('neutral', revised(data)['kind'])
        for at in (825, 1132):
            data = scene()
            data[3][1]['frame'] = at
            self.assertEqual('neutral', revised(data)['kind'])

    def test_no_inferred_party_or_nonlocal_warning(self):
        for n, speaker in [(2, ''), (3, '客人'), (4, '旁人'), (5, ''), (5, '店长（画外）'),
                           (5, '店长（内心）'), (6, '店长'), (8, '店长'), (8, '陌生人'), (8, '')]:
            with self.subTest(line=n, speaker=speaker):
                data = scene()
                data[1][n-1]['speaker'] = speaker
                self.assertEqual('neutral', revised(data)['kind'])
        data = scene()
        data[1][4]['action_before'] = '在电话里转述'
        self.assertEqual('neutral', revised(data)['kind'])

    def test_no_cut_displaced_timing_short_restriction_or_protection(self):
        for n, field, value in [(4, 'evidence', 'caption_only'), (4, 'speech_end_frame', 866),
                                 (5, 'speech_start_frame', 1015), (6, 'speech_end_frame', 1200),
                                 (5, 'speech_start_frame', 910), (8, 'speech_end_frame', None)]:
            with self.subTest(line=n, field=field, value=value):
                data = scene()
                if value is None:
                    data[2][n-1].pop(field)
                else:
                    data[2][n-1][field] = value
                self.assertEqual('neutral', revised(data)['kind'])
        self.assertEqual('neutral', revised(scene(), [(891, 926)])['kind'])
        for field, value in [('scene', '次日'), ('transition_before', '切换场地')]:
            data = scene()
            data[1][4][field] = value
            self.assertEqual('neutral', revised(data)['kind'])

    def test_no_rewriting_an_explicit_cue_or_sustained_turn(self):
        for fields in (dict(decision_source='api_model'), dict(evidence_type='C'), dict(music_treatment='room'),
                       dict(phase='held_conflict'), dict(scene_change=True), dict(intensity=1), dict(score=False),
                       dict(kind='reveal', score_kind='reveal'), dict(end_frame=1620)):
            with self.subTest(fields=fields):
                data = scene()
                data[0][-1].update(fields)
                self.assertEqual('neutral', revised(data)['kind'])


if __name__ == '__main__':
    unittest.main()
