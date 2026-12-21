from contextlib import contextmanager
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from music_sections import LABELS, plan_sections


def lines(*rows, scene='1-1 大堂'):
    return [dict(speaker=actor, text=text, action_before=action, scene=scene)
            for actor, text, action in rows]


def cues(script, *spans):
    # Subtitles can lead or lag the speech. Sections must use the recorded speech anchors.
    return [dict(line=index, text=line['text'], start_s=(start - 5) / 25, end_s=(end + 5) / 25,
                 speech_start_frame=start, speech_end_frame=end)
            for index, (line, (start, end)) in enumerate(zip(script, spans, strict=True), 1)]


def picture(start, end, *, offset=0, edges=(), **fields):
    return dict(path='source.mxf', record_start_s=start/25, record_length_frames=end-start,
                source_in_s=offset, source_out_s=offset+(end-start)/25, source_fps=30,
                source_shot_frames=list(edges), **fields)


class SectionTests(unittest.TestCase):
    def setUp(self):
        self.work = Path('.')
        self.offline = dict(music_semantic=False)

    def section_at(self, timeline, frame):
        return next(row for row in timeline if row['start_frame'] <= frame < row['end_frame'])

    def assert_coverage(self, timeline, frames):
        self.assertEqual((0, frames), (timeline[0]['start_frame'], timeline[-1]['end_frame']))
        for index, row in enumerate(timeline):
            self.assertLess(row['start_frame'], row['end_frame'])
            self.assertIn(row['kind'], LABELS)
            self.assertIn(row['score_kind'], LABELS)
            self.assertTrue(row['reason'])
            if index:
                self.assertEqual(timeline[index-1]['end_frame'], row['start_frame'])

    def fixture(self):
        script = lines(
            ('顾客（据理力争）', '凭什么扣我的货款？', '顾客把发票平放在桌上。'),
            ('柜员（冷冷地）', '没有理由，这就是我的解释！', ''),
            ('旁边的人（鄙夷）', '别在这儿丢人现眼。', '他凑近来，拍了拍顾客的肩。'),
            ('柜员', '来人！把他赶出去。', '柜员拿起桌上的对讲机。'),
            ('警卫', '老实点。', '警卫从门口进来，架住顾客的双臂往外拖。'),
            ('顾客', '放开我！', '他奋力挣扎，踢翻身旁的椅子。'),
            ('店长（VO）', '住手。', '椅子已经倒在地上。'),
        )
        selected = cues(script, (20, 55), (65, 84), (90, 123), (135, 150), (195, 205), (212, 223), (247, 255))
        return script, selected

    def test_same_conflict_keeps_score_through_refusal_order_and_restraint(self):
        script, selected = self.fixture()
        timeline, receipt = plan_sections(self.offline, self.work, script, selected, [], 265,
            picture=[picture(0, 265, offset=6, edges=[8, 59, 84, 166, 184, 226])])
        self.assert_coverage(timeline, 265)
        self.assertEqual('evidence_fallback', receipt['mode'])
        self.assertEqual(20, self.section_at(timeline, 65)['start_frame'])
        self.assertEqual('ridicule', self.section_at(timeline, 90)['phase'])
        order = self.section_at(timeline, 150)
        self.assertEqual(('menace', 'argument', True), (order['kind'], order['score_kind'], order['carry']))
        contact = self.section_at(timeline, 166)
        self.assertEqual(('action', 'argument', True, 3),
                         (contact['kind'], contact['score_kind'], contact['carry'], contact['intensity']))
        self.assertEqual([150, 195], contact['timing']['between_frames'])
        self.assertEqual('approximate', contact['timing']['precision'])
        self.assertEqual('resistance', self.section_at(timeline, 212)['phase'])
        stop = self.section_at(timeline, 247)
        self.assertEqual(('aftermath', False, False), (stop['kind'], stop['score'], stop['carry']))

    def test_family_care_threat_inner_voice_and_actual_danger_use_distinct_evidence(self):
        family = lines(
            ('女儿（兴奋）', '妈我收到录取信了！', '她兴奋地拉开椅子，把信递给了母亲。'),
            ('母亲（温柔）', '房租你扛得住吗？', ''),
            ('女儿（OS）', '你们欠我的，我一定查清。', ''),
        )
        threat = lines(
            ('男人（低声）', '你敢把消息说出去，你全家都要付出代价。', '男人挡在对方身前。'),
            ('女人', '放我走。', ''),
            scene='1-2 门外')
        road = lines(
            ('司机（猛踩踏板）', '刹车怎么失灵了！', '她拼命踩踏板，踏板已经到底却毫无阻力。'),
            scene='1-3 公路')
        aftermath = lines(
            ('女儿', '上次他们打你了吗？', '桌上摊着几张泛黄旧照片。'),
            scene='1-4 病房')
        script = family + threat + road + aftermath
        selected = cues(script, (12, 34), (40, 62), (70, 90), (110, 137), (143, 157), (181, 199), (230, 248))
        timeline, _ = plan_sections(self.offline, self.work, script, selected, [], 261,
            picture=[picture(0, 99), picture(99, 173), picture(173, 220), picture(220, 261)])
        self.assert_coverage(timeline, 261)
        self.assertEqual('warmth', self.section_at(timeline, 40)['kind'])
        self.assertEqual('suspense', self.section_at(timeline, 70)['kind'])
        self.assertEqual('menace', self.section_at(timeline, 110)['kind'])
        self.assertEqual('danger', self.section_at(timeline, 173)['kind'])
        self.assertNotIn(self.section_at(timeline, 230)['kind'], ('action', 'danger', 'menace'))

    def test_reconciliation_changes_the_score_and_retained_fighting_can_restart_it(self):
        script = lines(
            ('甲（据理力争）', '我需要一个解释。', ''),
            ('乙', '对不起，是我误会你了。', ''),
            ('甲', '没关系。', '两人握手言和。'),
            ('丙', '小心！', '两人和袭来的人扭打，开始拳打脚踢。'),
        )
        selected = cues(script, (5, 25), (31, 55), (61, 70), (98, 115))
        timeline, _ = plan_sections(self.offline, self.work, script, selected, [], 125,
                                    picture=[picture(0, 125, edges=[86])])
        self.assertEqual('aftermath', self.section_at(timeline, 31)['kind'])
        fight = self.section_at(timeline, 98)
        self.assertEqual(('action', 'action', False, 4), (fight['kind'], fight['score_kind'], fight['carry'], fight['intensity']))

    def test_located_silent_action_uses_trimmed_native_clock(self):
        shot = picture(15, 90, offset=3, action_placement={
            'line': 1, 'source_frames': [111, 126], 'observation': '两个人在门边扭打。'})
        timeline, _ = plan_sections(self.offline, self.work, [], [], [], 90, picture=[shot])
        self.assert_coverage(timeline, 90)
        event = self.section_at(timeline, 33)
        self.assertEqual((33, 'action', 'located_action'), (event['start_frame'], event['kind'], event['timing']['basis']))
        self.assertFalse(self.section_at(timeline, 50)['score'])

    def test_local_model_cannot_end_conflict_on_refusal_or_count_a_pat_as_a_fight(self):
        script, selected = self.fixture()

        def request(route, payload):
            active = json.loads(payload['messages'][0]['content'].rsplit('\n', 1)[-1])['active']
            opening = dict(k='neutral', i='soft', b='room', e=next(iter(active[0]['evidence'])), r='交代位置')
            decisions = []
            for row in active[1:]:
                for code, evidence in row['evidence'].items():
                    if code.endswith('/D') and '没有理由' in evidence:
                        decisions.append(dict(k='neutral', i='soft', b='enter', e=code, r='语调平静，准备收尾'))
                    if '拍了拍' in evidence:
                        decisions.append(dict(k='action', i='peak', b='enter', e=code, r='发生肢体对抗'))
            return {'choices': [dict(message=dict(content=json.dumps(dict(first=opening, turns=decisions))))]}

        @contextmanager
        def local(*args):
            yield request

        with (patch('music_sections.model_paths', return_value=()), patch('music_sections.task_model', side_effect=local),
              patch('music_sections.model_can_use_gpu', return_value=False)):
            timeline, receipt = plan_sections({'model_root': 'mock'}, self.work, script, selected, [], 265,
                                               picture=[picture(0, 265, edges=[166])])
        self.assertTrue(receipt['model_used'])
        self.assertEqual(20, self.section_at(timeline, 65)['start_frame'])
        self.assertEqual('argument', self.section_at(timeline, 90)['kind'])

    def test_danger_requires_active_evidence_and_loss_news_can_keep_the_score(self):
        script = lines(('司机', '刹车失灵了！', '她踩着刹车，汽车在弯道上失控打滑。'), scene='1-1 公路')
        script += lines(
            ('发言人（哽咽）', '昨夜车辆失控撞断护栏。', '他通报昨夜车辆失控坠落的消息，胸前别着白花。'),
            ('发言人（哽咽）', '对方不幸身亡。', '他低头擦了擦眼角。'), scene='1-2 新闻发布厅')
        script += lines(('伤者', '这是哪里？', '车头仍冒着黑烟，伤者艰难地从破碎的车窗中爬出。'), scene='1-3 山坡下')
        selected = cues(script, (10, 35), (66, 95), (113, 129), (157, 182))

        def request(route, payload):
            active = json.loads(payload['messages'][0]['content'].rsplit('\n', 1)[-1])['active']
            rows = [dict(k='danger', i='peak', b='enter', e=next(iter(row['evidence'])), r='车辆失控的险情') for row in active]
            return {'choices': [dict(message=dict(content=json.dumps(dict(first=rows[0], turns=rows[1:]))))]}

        @contextmanager
        def local(*args):
            yield request

        with (patch('music_sections.model_paths', return_value=()), patch('music_sections.task_model', side_effect=local),
              patch('music_sections.model_can_use_gpu', return_value=False)):
            timeline, receipt = plan_sections({'model_root': 'mock'}, self.work, script, selected, [], 200,
                picture=[picture(0, 55), picture(55, 143), picture(143, 200)])
        self.assert_coverage(timeline, 200)
        self.assertEqual('danger', self.section_at(timeline, 10)['kind'])
        self.assertEqual('melancholy', self.section_at(timeline, 66)['kind'])
        loss_news = self.section_at(timeline, 113)
        self.assertEqual(('reveal', 'melancholy', True), (loss_news['kind'], loss_news['score_kind'], loss_news['carry']))
        self.assertEqual('aftermath', self.section_at(timeline, 143)['kind'])
        self.assertGreaterEqual(sum(len(window['rejected']) for window in receipt['windows']), 3)

    def test_hearing_a_name_uses_the_retained_reaction_cut_after_applause(self):
        script = lines(
            ('主持', '掌声欢迎许老师上台！', ''),
            ('讲者', '各位下午好。', '全场鼓掌。听见“许老师”的名字，一位听众的身体猛地一僵，猛地抬头看向台上。'),
            ('朋友', '你没事吧？', '她的瞳孔骤然放大，怔怔盯着台上。'),
        )
        timeline, _ = plan_sections(self.offline, self.work, script, cues(script, (10, 55), (148, 161), (175, 195)), [], 215,
                                    picture=[picture(0, 76), picture(76, 215, edges=[99, 133, 174])])
        reaction = self.section_at(timeline, 99)
        self.assertEqual((99, 'suspense', 'source_cut_estimate'),
                         (reaction['start_frame'], reaction['kind'], reaction['timing']['basis']))
        self.assertEqual(99, self.section_at(timeline, 181)['start_frame'])

    def test_hidden_grief_can_start_at_a_matched_speech_fragment_and_survive_courtesy(self):
        script = lines(
            ('孩子', '今天帮我的是金阿姨。她还说了很多事。', '孩子兴高采烈。'),
            ('母亲（OS，心痛如绞）', '怎么是她……', '听到“金阿姨”三个字，母亲面带震惊。'),
            ('母亲（强行压下颤抖的声音）', '我替你高兴。', '她强撑着一丝微笑。'),
        )
        selected = cues(script, (42, 148), (180, 201), (215, 238))
        selected[0] = dict(selected[0], text='今天帮我的是', speech_end_frame=56)
        selected.extend([dict(selected[0], text='金阿姨', speech_start_frame=62, speech_end_frame=78),
                         dict(selected[0], text='她还说了很多事', speech_start_frame=104, speech_end_frame=148)])
        timeline, _ = plan_sections(self.offline, self.work, script, selected, [], 253, picture=[picture(0, 253)])
        tender = self.section_at(timeline, 62)
        self.assertEqual((62, 'melancholy', 1, 'heard_trigger'),
                         (tender['start_frame'], tender['kind'], tender['trigger_line'], tender['timing']['basis']))
        self.assertEqual([62, 78], tender['timing']['between_frames'])
        self.assertEqual(62, self.section_at(timeline, 215)['start_frame'])

    def test_model_cannot_make_private_discovery_or_help_an_adversarial_exchange(self):
        script = lines(
            ('旅人', '老周，原来钥匙是你给他的。', '她独自盯着墙上的合照，指尖发抖。'), scene='1-1 长廊')
        script += lines(
            ('旅人（OS）', '我还得查清那天究竟出了什么事。', ''),
            ('同伴', '你喝点水。要不要去医院看看？', '他拿来一瓶水，递给旅人。'),
            ('旅人', '我没事。', '她轻轻推开水瓶。'), scene='1-2 门外')
        script += lines(
            ('陌生人', '你敢说出去，我就让你全家付出代价。', '他在门口堵住她的去路。'),
            ('目击者', '让我离开。', ''), scene='1-3 门口')
        selected = cues(script, (8, 28), (50, 74), (85, 111), (116, 137), (157, 184), (190, 207))
        bogus = {8: 'argument', 85: 'menace', 116: 'argument', 157: 'menace'}

        def request(route, payload):
            active = json.loads(payload['messages'][0]['content'].rsplit('\n', 1)[-1])['active']
            rows = [dict(k=bogus.get(int(row['id'][1:]), 'neutral'), i='firm', b='enter',
                         e=next(iter(row['evidence'])), r='模型的初步分类') for row in active]
            return {'choices': [dict(message=dict(content=json.dumps(dict(first=rows[0], turns=rows[1:]))))]}

        @contextmanager
        def local(*args):
            yield request

        with (patch('music_sections.model_paths', return_value=()), patch('music_sections.task_model', side_effect=local),
              patch('music_sections.model_can_use_gpu', return_value=False)):
            timeline, receipt = plan_sections({'model_root': 'mock'}, self.work, script, selected, [], 220,
                                              picture=[picture(0, 39), picture(39, 148), picture(148, 220)])
        self.assertEqual('reveal', self.section_at(timeline, 8)['kind'])
        self.assertEqual('suspense', self.section_at(timeline, 85)['kind'])
        self.assertEqual(self.section_at(timeline, 85), self.section_at(timeline, 116))
        self.assertEqual('menace', self.section_at(timeline, 157)['kind'])
        rejected = [item for window in receipt['windows'] for item in window['rejected']]
        self.assertEqual({'F00008', 'F00085', 'F00116'}, {code.split('/')[0] for code in rejected})

    def test_local_model_calls_are_bounded_and_bad_early_window_leaves_later_windows(self):
        script = lines(*(('独白者（OS）', f'封口信{number}。', '楼道空荡。') for number in range(29)))
        selected = cues(script, *((i*25, i*25+11) for i in range(29)))
        first_indices = []

        def request(route, payload):
            self.assertEqual('/v1/chat/completions', route)
            context = json.loads(payload['messages'][0]['content'].rsplit('\n', 1)[-1])
            self.assertLessEqual(len(context['active']), 12)
            first = context['active'][0]
            first_indices.append(first['id'])
            result = dict(first=dict(k='suspense', i='steady', b='carry', e=first['id']+'/D', r='新信件递次埋下疑问'), turns=[])
            content = json.dumps(result) if first['id'] != 'F00000' else '{"s":'
            return {'choices': [dict(message=dict(content=content))]}

        @contextmanager
        def local(*args):
            yield request

        with (patch('music_sections.model_paths', return_value=()), patch('music_sections.task_model', side_effect=local),
              patch('music_sections.model_can_use_gpu', return_value=False)):
            timeline, receipt = plan_sections({'model_root': 'mock'}, self.work, script, selected, [], 725)
        self.assert_coverage(timeline, 725)
        self.assertGreater(len(first_indices), 2)
        self.assertFalse(receipt['windows'][0]['complete'])
        self.assertTrue(receipt['windows'][-1]['complete'])
        self.assertEqual('local_context_with_fallback', receipt['mode'])
        self.assertEqual('suspense', self.section_at(timeline, 600)['kind'])


if __name__ == '__main__':
    unittest.main()
