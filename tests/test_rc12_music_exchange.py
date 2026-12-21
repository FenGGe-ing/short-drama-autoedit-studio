"""Fragmented, directly witnessed local dialogue should not require invented names."""
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import music_sections as ms
import music_arrangement as ma


def row(frame, kind='argument', source='D', **kwargs):
    proposal = dict(e=f'F{frame:05d}/{source}', k=kind, i='firm', b='carry', r='现场针对同一争议提出异议')
    return dict(proposal, **kwargs)


def sample(named=False, *, updates=None, views=None, adjustments=None, split=None):
    if named:
        talks = [(40, 55, '顾客', '你们怎么能随便扣款'), (78, 96, '顾客', '我不同意这个方案'),
                 (138, 150, '', '听着'), (164, 189, '经理', '这是新的规定')]
        observations = {0: '柜台内外站着两人', 40: '顾客近景，神情激动', 78: '顾客近景，开口',
                        138: '经理正面，抬手说话', 164: '经理正面，继续说话'}
    else:
        talks = [(40, 60, '租户', '凭什么让我承担损失'), (76, 97, '', '合同明明写着'),
                 (115, 132, '租户', '这个费用应该免除'), (155, 178, '租户', '我不同意请给个说法'),
                 (226, 248, '', '无可奉告')]
        observations = {0: '柜台前承租人站着，对面坐着办事员', 40: '承租人近景，神情焦急', 76: '承租人特写，继续发言',
                        115: '承租人正面，发言', 155: '承租人近景，准备说话', 162: '承租人近景，正在说话',
                        226: '办事员特写，抬头', 252: '办事员特写，开口说话'}
    for at in range(0, 500, 25):
        observations.setdefault(at, '柜台和文件')
    observations.update(views or {})
    lines, cues = [], []
    for n, (at, end, speaker, text) in enumerate(talks, 1):
        line = dict(speaker=speaker, scene='', text=text)
        line.update((updates or {}).get(n, {}))
        lines.append(line)
        cue = dict(line=n, text=line['text'], speech_start_frame=at, speech_end_frame=end,
                   start_s=at/25, end_s=end/25, evidence='asr')
        cue.update((adjustments or {}).get(n, {}))
        cues.append(cue)
    edges = [0, split, 500] if split else [0, 500]
    picture = [dict(record_start_frame=lo, record_length_frames=hi-lo,
                    score_observations={k: v for k, v in observations.items() if lo <= k < hi})
               for lo, hi in zip(edges, edges[1:])]
    return ms._anchors(lines, cues, [], 500, ms._shots(picture, 500))


def decision(a, proposals=None, *, compact=True, thorough=True, full_plan=False, opening=None):
    job = dict(_score_workspace=True, analysis_mode='thorough' if thorough else 'quick',
               model_root='.', model_profile=dict(model='qwen4.gguf', label='test'))
    proposals = proposals if proposals is not None else [row(40), row(226)]
    answer = dict(first=opening or row(0, source='V'), turns=proposals)

    def request(*args):
        return dict(choices=[dict(message=dict(content=json.dumps(answer, ensure_ascii=False)))])

    with (patch.object(ms, 'model_paths', return_value=[]), patch.object(ms, 'model_can_use_gpu', return_value=False),
          patch.object(ms, 'task_model', return_value=nullcontext(request)),
          patch('model_policy.local_scoring', return_value=compact), patch('episode_context.music_background', return_value={}),
          patch('score_progress.report_window'), patch.object(ms, '_anchors', return_value=a)):
        if full_plan:
            return ms.plan_sections(job, '.', [], [], [], 500)
        return ms._semantic(job, '.', a)


class VisibleDisputeTests(unittest.TestCase):
    def test_shared_view_and_spoken_refusal_restore_only_the_actual_lines(self):
        anchors = sample()
        original = [(a.at, a.text, a.speaker) for a in anchors]
        accepted, covered, receipt = decision(anchors)
        self.assertEqual(['F00040/D', 'F00226/D'], [v.evidence_key for v in accepted.values()])
        self.assertEqual(['凭什么让我承担损失', '无可奉告'], [v.evidence for v in accepted.values()])
        self.assertEqual(original, [(a.at, a.text, a.speaker) for a in anchors])
        self.assertFalse(covered)
        window, = receipt['windows']
        self.assertEqual(['F00000/V'], window['rejected'])
        self.assertFalse(window['complete'])
        self.assertEqual({(155, 226, 'visible_refusal')}, {(v['challenge'], v['reply'], v['basis'])
                         for v in window['verified_exchanges']})

    def test_real_onset_and_opening_music_are_separate_decisions(self):
        parts, receipt = decision(sample(), full_plan=True)
        self.assertEqual(('neutral', False), (parts[0]['kind'], parts[0]['score']))
        self.assertEqual((40, 'argument', 'local_model'),
                         (parts[1]['start_frame'], parts[1]['kind'], parts[1]['decision_source']))
        self.assertEqual('argument', ma.continuous_windows(parts, [], 0)[0]['kind'])
        self.assertFalse(receipt['beat_cut_candidates'])

    def test_anonymous_reply_requires_both_speaking_views_and_the_pair(self):
        for changes in ({0: '柜台边有几个人'}, {0: '柜台前承租人站着，对面坐着路人'},
                        {162: '承租人沉默不语'}, {252: '办事员特写，开口前停顿'},
                        {252: '路人特写，正在回答'}, {252: '办事员特写，正在说话，电视画面'},
                        {226: '转向窗外'}, {162: '承租人特写，只是点头'}):
            with self.subTest(views=changes):
                self.assertFalse(decision(sample(views=changes))[0])

    def test_named_role_may_not_be_guessed_from_a_missing_or_duplicate_visual(self):
        for changes in ({1: dict(speaker='')}, {4: dict(speaker='')}, {5: dict(speaker='租户')},
                        {2: dict(speaker='第三人')}, {4: dict(text='要不要喝水')},
                        {5: dict(text='我先给你核对一下')}, {5: dict(text='不用了')},
                        {5: dict(text='他说无可奉告')}, {4: dict(text='给我讲一个故事')}):
            with self.subTest(changes=changes):
                a = sample(updates=changes)
                self.assertFalse(ms._fragmented_exchanges(a, 0, len(a)))

    def test_unknown_voice_is_not_sufficient_on_its_own(self):
        for changes in ({1: dict(speaker='租户（内心）')}, {2: dict(speaker='画外')},
                        {4: dict(speaker='租户（电话里）')}, {5: dict(speaker='VO')},
                        {2: dict(text='昨天我看到合同')}, {2: dict(text='听说合同已经改了')},
                        {2: dict(text='她说合同写着')}, {5: dict(speaker='甲（自言自语）')}):
            with self.subTest(changes=changes):
                a = sample(updates=changes)
                self.assertFalse(ms._fragmented_exchanges(a, 0, len(a)))

    def test_no_crossing_scene_private_quote_or_solo_context(self):
        for item in ('换到电话录音', '对着照片', '独自站在门口', '故意逗对方', '转述意见', '练习独白',
                     '回忆前几天', '旁白说明', '开玩笑', '隔着屏幕说话', '复述对方的话', '闪回校园', '想象自己在发言'):
            with self.subTest(view=item):
                self.assertFalse(decision(sample(views={125: item}))[0])
        for idx in (20, 83, 200):
            self.assertFalse(decision(sample(split=idx))[0])
        for changes in ({2: dict(transition_before='转场')}, {3: dict(scene='外景')}):
            self.assertFalse(decision(sample(updates=changes))[0])

    def test_caption_or_estimated_or_overlapping_turn_cannot_confirm(self):
        for changes in ({2: dict(evidence='caption_only')}, {5: dict(evidence='caption_only')},
                        {5: dict(speech_start_frame=None)}, {4: dict(speech_end_frame=None)},
                        {2: dict(speech_end_frame=126)}, {5: dict(speech_start_frame=170)},
                        {4: dict(speech_start_frame=115)}):
            with self.subTest(changes=changes):
                self.assertFalse(ms._fragmented_exchanges((a := sample(adjustments=changes)), 0, len(a)))

    def test_no_repair_of_an_incomplete_or_wrong_source_key(self):
        for wrong in (row(41), row(40, source='V'), row(40, source='C'), row(40, source='A1'),
                      row(40, r=''), row(40, b='beat'), row(40, b='bad'), row(40, i='bad'),
                      row(40, 'action'), row(40, 'menace'), row(40, 'danger')):
            with self.subTest(wrong=wrong):
                self.assertFalse(decision(sample(), [wrong])[0])

    def test_duplicate_out_of_order_and_out_of_window_evidence_are_protected(self):
        for rows in ([row(40), row(40)], [row(226), row(40)], [row(40), row(999)]):
            self.assertFalse(decision(sample(), rows)[0])
        a = sample()
        pos = next(i for i, h in enumerate(a) if h.at == 226)
        self.assertFalse(ms._fragmented_exchanges(a, 0, pos))
        self.assertFalse(ms._fragmented_exchanges(a, pos, len(a)))

    def test_recovered_turns_do_not_certify_omissions(self):
        a = sample(views={350: '旁人恍然大悟'})
        opening = row(0, 'suspense', 'V')
        got, covered, report = decision(a, opening=opening)
        self.assertEqual(3, len(got))
        self.assertFalse(covered)
        self.assertEqual([], report['windows'][0]['rejected'])
        self.assertFalse(report['windows'][0]['complete'])
        parts, _ = decision(a, opening=opening, full_plan=True)
        self.assertIn((350, 'reveal', 'context_fallback'),
                      [(s['start_frame'], s['kind'], s['decision_source']) for s in parts])

    def test_direct_ground_short_and_nonlocal_routes_keep_their_original_rules(self):
        a = sample()
        strict = ms._ground([row(40), row(226)], [ms._record(h) for h in a], a, 0, len(a))
        self.assertEqual(['F00040/D', 'F00226/D'], strict[1])
        self.assertFalse(decision(a, thorough=False)[0])
        self.assertFalse(decision(a, compact=False)[0])
        brief = [h for h in a if h.at in (0, 40, 76, 115, 155, 162, 226, 252, 300)]
        self.assertFalse(decision(brief)[0])


class NamedDisputeTests(unittest.TestCase):
    def test_same_actor_question_and_objection_with_named_response(self):
        a = sample(named=True, split=110)
        got, _, receipt = decision(a, [row(40, b='enter')])
        self.assertEqual(['F00040/D'], [v.evidence_key for v in got.values()])
        proof, = receipt['windows'][0]['verified_exchanges']
        self.assertEqual((78, 164, 'named_reply'), (proof['challenge'], proof['reply'], proof['basis']))

    def test_no_ordinary_request_or_borrowed_role(self):
        for changes in ({1: dict(text='你们周末什么时候上班')}, {1: dict(text='你们到底有几种')},
                        {2: dict(text='我想确认一下账单')}, {4: dict(speaker='顾客')}, {4: dict(speaker='')},
                        {3: dict(text='你刚才说了什么')}, {3: dict(text='这需要等下周再研究')},
                        {3: dict(speaker='路人（旁白）')}, {2: dict(action_before='自己对着镜子')},
                        {4: dict(action_before='正在通话')}):
            with self.subTest(changes=changes):
                a = sample(named=True, updates=changes, split=110)
                self.assertFalse(ms._fragmented_exchanges(a, 0, len(a)))

    def test_confirming_named_turn_cannot_cross_a_scene_or_time_change(self):
        for attrs in (dict(transition='切回'), dict(scene_entry=True), dict(picture_scene=1), dict(observation='录像回放')):
            a = sample(named=True, split=110)
            a = [replace(h, **attrs) if h.at == 125 else h for h in a]
            self.assertFalse(ms._fragmented_exchanges(a, 0, len(a)))
        self.assertFalse(decision(sample(named=True, split=150), [row(40)])[0])

    def test_separate_explicit_nominations_are_never_created(self):
        a = sample(named=True, split=110)
        got, _, _ = decision(a, [row(275, 'suspense', 'V')])
        self.assertEqual(['F00275/V'], [v.evidence_key for v in got.values()])

    def test_named_but_absent_or_silent_person_is_not_new_support(self):
        for view in ('经理坐着看文件', '经理没有说话', '经理沉默不说话', '经理说话前', '经理在电视上开口回答'):
            a = sample(named=True, views={164: view}, split=110)
            self.assertFalse(ms._fragmented_exchanges(a, 0, len(a)))

    def test_no_anonymous_crowd_or_ambiguous_roles(self):
        a = sample(updates={3: dict(speaker='')})
        self.assertFalse(ms._fragmented_exchanges(a, 0, len(a)))
        a = sample(views={250: '第三人近景，正在说话', 252: '承租人特写，正在说话'})
        self.assertFalse(ms._fragmented_exchanges(a, 0, len(a)))


if __name__ == '__main__':
    unittest.main()
