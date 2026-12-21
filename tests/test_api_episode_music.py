"""Synthetic episode scoring. No model, credentials or source media needed."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import api_episode as ae
import model_transport
import music_sections as ms


def choice(frame, kind='suspense', key='D', treatment='carry', strength='steady'):
    return dict(e=f'F{frame:05d}/{key}', k=kind, i=strength, b=treatment, r='留意对方的反应')


def scene(count):
    lines = [dict(speaker='店员（低声）', scene='1-1 超市', text=f'未剪入原稿{i}', action_before='她整理货架。')
             for i in range(count)]
    cues = [dict(line=i+1, text=f'第{i}份清单', start_s=i-.2, end_s=i+.95,
                 speech_start_frame=i*25, speech_end_frame=i*25+15) for i in range(count)]
    return lines, cues


class EpisodeMusicTests(unittest.TestCase):
    def setUp(self):
        self.job = dict(model_profile=dict(provider='model_api', label='外接测试', model='test'),
                        _delivery={1: '未授权声学描述'}, _script_scope=('1',))
        self.job = ae.begin(self.job, '.', {})
        stub = patch.object(ae, 'ask')
        self.ask = stub.start()
        self.addCleanup(stub.stop)
        routing = patch.object(ms, 'task_model', side_effect=AssertionError('不应退回逐窗请求'))
        self.legacy = routing.start()
        self.addCleanup(routing.stop)

    def test_one_request_preserves_all_anchors_and_late_turns(self):
        lines, cues = scene(32)
        lines.append(dict(speaker='旁人', text='未剪入其他行'))
        lines[30]['scene'] = lines[31]['scene'] = '1-2 客厅'
        cues[5]['evidence'] = 'caption_only'
        self.ask.return_value = dict(first=choice(0),
            turns=[choice(i*25, 'reveal' if i%2 else 'suspense') for i in range(23, 32)])
        sections, receipt = ms.plan_sections(self.job, '.', lines, cues, [], 800)
        self.ask.assert_called_once()
        _, _, operation, prompt, schema = self.ask.call_args.args
        self.assertEqual(operation, 'episode_music')
        self.assertTrue(model_transport._matches(self.ask.return_value, schema))
        context = json.loads(prompt.rsplit('\n', 1)[1])
        rows = context['rows']
        self.assertEqual(len(rows), 32)
        self.assertEqual(rows[-1][0], 790)
        self.assertEqual(rows[30][1], '1-2 客厅')
        self.assertIn('F00125/C', rows[5][-1])
        self.assertNotIn('F00125/D', rows[5][-1])
        self.assertNotIn('未剪入', prompt)
        self.assertNotIn('未授权声学描述', prompt)
        fields = schema['properties']
        self.assertEqual(fields['first']['properties']['e']['enum'], list(rows[0][-1]))
        self.assertEqual(fields['turns']['items']['properties']['e']['enum'],
                         [key for row in rows[1:] for key in row[-1]])
        self.assertEqual(receipt['mode'], 'api_context')
        self.assertEqual(len(receipt['windows']), 1)
        self.assertEqual(receipt['windows'][0]['accepted'][-1], 'F00775')
        self.assertEqual((sections[0]['start_frame'], sections[-1]['end_frame']), (0, 800))
        self.assertTrue(all(a['end_frame'] == b['start_frame'] for a, b in zip(sections, sections[1:])))

    def test_unsupported_risk_and_caption_do_not_create_beats_or_repeat_requests(self):
        anchors = [ms.Anchor(start, start+18, text=words, basis=basis) for start, words, basis in [
            (0, '大家先听一下', 'speech'), (25, '上次事故已经解决', 'speech'),
            (50, '现在进行安全检查', 'speech'), (75, '拿到通知了', 'caption_context'),
            (100, '继续工作', 'speech')]]
        self.ask.return_value = dict(first=choice(0), turns=[
            choice(25, 'danger', treatment='beat', strength='peak'),
            choice(75, 'reveal', 'C', 'beat', 'peak')])
        decisions, covered, receipt = ms._semantic(self.job, '.', anchors)
        self.ask.assert_called_once()
        self.assertEqual(set(decisions), {0, 3})
        self.assertEqual(covered, {0, 3, 4})
        self.assertEqual(decisions[3].music, ms.TREATMENT['enter'])
        self.assertEqual(receipt['mode'], 'api_context_with_fallback')
        self.assertEqual(receipt['windows'][0]['rejected'], ['F00025/D'])

    def test_confirmed_screen_observations_and_no_path_or_unselected_context(self):
        lines, cues = scene(1)
        cues[0].update(speech_start_frame=40, speech_end_frame=65)
        lines[0]['action_before'] = r'参照 D:\素材\私人片段.mov'
        picture = [dict(path=r'D:\素材\镜头.mxf', record_start_s=0, record_length_frames=80,
                        score_observations={0: '远处是一条街道', 28: '灯光熄灭'})]
        job = dict(self.job, _score_workspace=True, _score_episode=1, _script_scope=(),
                   _score_neighbors={2: {1: dict(actor='店员', text='未选择的剧本')}})
        self.ask.return_value = dict(first=choice(0, 'neutral', 'V'), turns=[choice(28, key='V')])
        _, receipt = ms.plan_sections(job, '.', lines, cues, [], 80, picture=picture)
        self.ask.assert_called_once()
        prompt = self.ask.call_args.args[3]
        self.assertIn('灯光熄灭', prompt)
        self.assertEqual(receipt['windows'][0]['accepted'], ['F00000', 'F00028'])
        for marker in ('私人片段', '镜头.mxf', '未选择的剧本', 'D:', 'image_url'):
            self.assertNotIn(marker, prompt)

    def test_score_only_keeps_paired_frames_local(self):
        shots = [dict(start_frame=i*50, end_frame=i*50+50, score_picture={'first': i*50})
                 for i in range(24)]
        with patch('sound_spotting._pictures') as capture:
            ms.observe_timeline_scenes(dict(self.job, _score_workspace=True, model_root='test'), '.', shots, {})
        capture.assert_not_called()
        self.ask.assert_not_called()

    def test_only_selected_linked_script_evidence_is_context(self):
        def clues(text):
            return {'清单'} if '清单' in text else set()

        neighbors = {1: {0: dict(actor='店员', text='清单在这里', metadata='不应发送的附加字段')},
                     3: {0: dict(actor='店员', text='清单未来被发现')},
                     4: {0: dict(actor='店员', text='超出选集范围')}}
        job = dict(self.job, _score_episode=2, _script_scope=('1', '2', '3'), _score_neighbors=neighbors)
        self.ask.return_value = dict(first=choice(0))
        with patch('episode_context._clues', side_effect=clues):
            _, receipt = ms.plan_sections(job, '.', *scene(1), [], 25)
        prompt = self.ask.call_args.args[3]
        data = json.loads(prompt.rsplit('\n', 1)[1])
        self.assertEqual(data['prior'], [['店员', '清单在这里']])
        self.assertEqual(data['foreshadow'], ['清单'])
        self.assertEqual(receipt['windows'][0]['reference_counts'], dict(prior=1, foreshadow=1))
        for marker in ('不应发送的附加字段', '未来被发现', '超出选集范围', '未授权声学描述'):
            self.assertNotIn(marker, prompt)

    def test_no_evidence_and_disabled_tasks_send_nothing(self):
        ms.plan_sections(self.job, '.', [], [], [], 42)
        ms.plan_sections(dict(self.job, music_semantic=False), '.', *scene(1), [], 25)
        ms._semantic(self.job, '.', [ms.Anchor(0, 42, observation=r'\\server\shared\clip.mov')])
        self.ask.assert_not_called()

    def test_single_anchor_and_service_failure_never_retry(self):
        self.ask.return_value = dict(first=choice(0))
        _, receipt = ms.plan_sections(self.job, '.', *scene(1), [], 25)
        self.assertEqual(receipt['mode'], 'api_context')
        self.assertEqual(self.ask.call_args.args[4]['required'], ['first'])
        self.ask.reset_mock()
        self.ask.side_effect = RuntimeError('synthetic service error')
        with self.assertRaisesRegex(RuntimeError, 'synthetic service error'):
            ms.plan_sections(self.job, '.', *scene(32), [], 800)
        self.ask.assert_called_once()
        self.legacy.assert_not_called()

    def test_local_profile_cannot_enter_episode_routing(self):
        self.legacy.side_effect = OSError('离线')
        with patch.object(ms, 'model_paths', return_value=()), patch.object(ms, 'model_can_use_gpu', return_value=False):
            ms.plan_sections(dict(model_profile={'model': 'local'}, model_root='root'), '.', *scene(1), [], 25)
        self.legacy.assert_called_once()
        self.ask.assert_not_called()


class MusicSessionTests(unittest.TestCase):
    def test_real_session_replaces_all_windows_and_inherits_brief_and_sound(self):
        sent = []

        @contextmanager
        def session(job, work, gpu):
            def send(route, payload):
                sent.append(payload)
                schema = payload['response_format']['json_schema']['schema']
                fields = schema['properties']
                first = dict(choice(0), e=fields['first']['properties']['e']['enum'][0])
                answer = dict(first=first)
                if 'turns' in fields:
                    answer['turns'] = []
                return dict(choices=[dict(finish_reason='stop', message=dict(content=json.dumps(answer)))])
            yield send

        baseline = dict(model_profile=dict(provider='model_api', model='test', label='外接测试'))
        report = {}
        job = ae.begin(baseline, '.', report)
        ae.set_brief(job, dict(turns=[dict(event='已核实剧情')]))
        ae.set_sound_context(job, dict(scene_cuts=[500]))
        with patch.object(ms, 'task_model', session), patch.object(ae.local_evidence, 'task_model', session):
            ms.plan_sections(baseline, '.', *scene(32), [], 800)
            old = sent[:]
            sent.clear()
            ms.plan_sections(job, '.', *scene(32), [], 800)
        self.assertGreater(len(old), 2)
        self.assertEqual(len(sent), 1)
        self.assertLess(len(json.dumps(sent, ensure_ascii=False)), len(json.dumps(old, ensure_ascii=False)))
        self.assertNotIn('max_tokens', sent[0])
        parts = sent[0]['messages'][0]['content']
        self.assertTrue(all(block['type'] == 'text' for block in parts))
        self.assertIn('已核实剧情', parts[0]['text'])
        self.assertIn('scene_cuts', parts[0]['text'])
        self.assertEqual(report['api_episode']['rounds']['episode_music']['status'], 'ok')


if __name__ == '__main__':
    unittest.main()
