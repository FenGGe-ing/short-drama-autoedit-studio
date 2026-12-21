"""Offline tests of portable Qwen4 request boundaries. No executable, model, credential or socket."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
import local_evidence as evidence
import model_answer
import model_policy as policy
import model_transport as transport


ROUTE = '/v1/chat/completions'


def request_body(name='picture_cutaway', tokens=250, limit=80):
    note = dict(type='string', minLength=1, maxLength=limit)
    schema = dict(type='object', properties=dict(note=note), required=['note'], additionalProperties=False)
    return dict(messages=[dict(role='user', content='仅本次请求的提示词')], temperature=0, max_tokens=tokens,
                chat_template_kwargs=dict(enable_thinking=False, request_setting=True),
                response_format=dict(type='json_schema', json_schema=dict(name=name, strict=True, schema=schema)))


def reply(note='人物进门。', finish='stop'):
    message = dict(role='assistant', content=json.dumps(dict(note=note), ensure_ascii=False))
    return dict(choices=[dict(finish_reason=finish, message=message)])


class ModelPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        base = self.root / 'autoedit' / 'qwen4'
        profile = json.loads((ROOT / '模型实验/qwen4-profile.json').read_text('utf-8-sig'))
        profile.pop('verification', None)
        for field in ('server', 'model', 'projection'):
            path = base / profile[field]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture')
            profile[field] = str(path)
        args = profile['arguments']
        i = args.index('--ple') + 1
        self.shard = base / 'models' / Path(args[i]).name
        self.shard.write_bytes(b'shard')
        args[i] = '../models/' + self.shard.name
        self.impl = base / 'runtime' / 'llama-server-impl.dll'
        self.impl.write_bytes(b'runtime')
        self.job = dict(model_root=str(base.parent), model_profile=profile, episode='14',
                        evidence_cache=str(self.root / 'cache/source-v1'))
        self.api = dict(provider='model_api', protocol='responses', endpoint='https://fixture.invalid/v1/responses',
                        model='fixture', label='test', reasoningEffort='high')

    def send(self, data, job=None):
        with evidence.task_model(job or self.job, self.root, False) as ask:
            return ask(ROUTE, data)

    def cache_entries(self):
        return list((self.root / 'cache/model-requests-v3').glob('*.json'))

    @contextmanager
    def fake_host(self, *answers):
        sent = []

        def respond(request, timeout):
            if request.data is None:
                return io.BytesIO(b'{"status":"ok"}')
            sent.append(json.loads(request.data))
            return io.BytesIO(json.dumps(answers[len(sent)-1]).encode())

        with ExitStack() as stack:
            host = stack.enter_context(patch.object(evidence.subprocess, 'Popen'))
            host.return_value.poll.return_value = None
            sock = stack.enter_context(patch.object(evidence.socket, 'socket'))
            sock.return_value.__enter__.return_value.getsockname.return_value = ('127.0.0.1', 1234)
            opener = stack.enter_context(patch.object(evidence.urllib.request, 'build_opener'))
            opener.return_value.open.side_effect = respond
            stack.enter_context(patch.object(transport, 'request', side_effect=AssertionError('remote request')))
            yield sent, host

    def test_bundled_only_and_idempotent_even_on_mode_change(self):
        original = deepcopy(self.job)
        self.job['model_profile']['arguments'] += ['-c', '1024', '--ctx-size=4096', '--reasoning=off']
        previous = deepcopy(self.job['model_profile'])
        for mode, ctx, ceiling in [('balanced', '16384', '256'), ('thorough', '32768', '1280')]:
            self.job['analysis_mode'] = mode
            self.assertIs(policy.configure_job(self.job), self.job)
            profile = self.job['model_profile']
            self.assertIs(policy.configure_job(self.job)['model_profile'], profile)
            args = profile['arguments']
            for name, expected in (('--ctx-size', ctx), ('--reasoning', 'on'), ('--reasoning-budget', ceiling)):
                self.assertEqual(args.count(name), 1)
                self.assertEqual(args[args.index(name)+1], expected)
            self.assertNotIn('-c', args)
            self.assertNotIn('--ctx-size=4096', args)
        self.assertIn('--reasoning=off', previous['arguments'])
        for other in ('Q4_K_M', 'IQ1_S'):
            custom = deepcopy(original)
            custom['model_profile']['model'] = custom['model_profile']['model'].replace('IQ2_XXS', other)
            before = deepcopy(custom)
            self.assertEqual(policy.configure_job(custom), before)
        custom = dict(original, model_profile_file='experimental.json')
        self.assertIs(policy.configure_job(custom)['model_profile'], original['model_profile'])
        with self.assertRaises(ValueError):
            policy.configure_job(dict(original, analysis_mode='ultra'))
        with self.assertRaises(ValueError):
            policy.configure_job(dict(original, analysis_mode='unsupported'))

    def test_effort_matrix_keeps_answer_and_does_not_mutate_callers(self):
        source = self.job['model_profile']
        before = deepcopy(source)
        for name, tokens, balanced, thorough in (
                ('camera_decision', 250, 'off', 'high'), ('camera_detail', 250, 'low', 'high'),
                ('music_locations', 160, 'off', 'high'), ('heard_variants', 80, 'off', 'high'),
                ('sound_spots', 1450, 'low', 'high'), ('interior_choice', 260, 'low', 'high'),
                ('music_sections', 576, 'low', 'xhigh'), ('music_cues', 205, 'low', 'xhigh'),
                ('script_links', 800, 'low', 'xhigh'), ('story_focus', 1100, 'low', 'xhigh'),
                ('story_contrast', 820, 'low', 'xhigh'), ('new_judgment', 200, 'low', 'high')):
            for mode, expected in [('balanced', balanced), ('thorough', thorough)]:
                with self.subTest(name=name, mode=mode):
                    profile = policy.configure_job(dict(self.job, analysis_mode=mode))['model_profile']
                    raw = request_body(name, tokens)
                    actual = policy.prepare_request(profile, raw)
                    options = actual['chat_template_kwargs']
                    budget = {'off': 0, 'low': 256, 'high': 768, 'xhigh': 1280}[expected]
                    self.assertEqual(options['reasoning_effort'], expected)
                    self.assertEqual(options['enable_thinking'], bool(budget))
                    self.assertTrue(options['request_setting'])
                    self.assertEqual(actual['reasoning_budget_tokens'], budget)
                    self.assertEqual(actual['max_tokens'], tokens + budget + (64 if budget else 0))
                    self.assertEqual(raw, request_body(name, tokens))
        self.assertEqual(source, before)
        self.assertEqual(policy.prepare_request(profile, request_body(), critical=True)['reasoning_budget_tokens'], 1280)
        with self.assertRaises(ValueError):
            policy.prepare_request(profile, request_body(tokens=0))

    def test_actual_wire_has_one_budget_and_no_template_override(self):
        self.job['analysis_mode'] = 'thorough'
        good = reply()
        good['choices'][0]['message']['reasoning_content'] = '不要持久化推理正文'
        good['usage'] = dict(completion_tokens=814, prompt_tokens=705, extra='不可信字段',
                             completion_tokens_details=dict(reasoning_tokens=768))
        good['timings'] = dict(predicted_ms=19044.1, secret='不可信字段')
        with self.fake_host(good, reply(), reply()) as (sent, host):
            with evidence.task_model(self.job, self.root, False) as ask:
                ask(ROUTE, request_body('camera_decision'))
                ask(ROUTE, request_body('music_sections', 576))
                ask(ROUTE, request_body('script_links', 800))
            self.assertEqual(host.call_count, 1)
            self.assertEqual([d['max_tokens'] for d in sent], [1082, 1920, 2144])
            self.assertEqual([d['reasoning_budget_tokens'] for d in sent], [768, 1280, 1280])
            self.assertTrue(all(d['chat_template_kwargs']['enable_thinking'] for d in sent))
            self.assertIn('32768', host.call_args.args[0])
        log = (self.root/'模型请求测时.jsonl').read_text('utf8')
        self.assertFalse(any(text in log for text in ('不要持久化', '不可信字段', '仅本次请求', '人物进门')))
        entries = [json.loads(line) for line in log.splitlines()]
        self.assertEqual([e['answer_budget_tokens'] for e in entries], [250, 576, 800])
        self.assertEqual(entries[0]['usage']['completion_tokens'], 814)
        self.assertEqual(entries[0]['usage']['reasoning_tokens'], 768)
        self.assertEqual(entries[0]['think_chars'], len('不要持久化推理正文'))
        self.assertEqual(entries[0]['context_tokens'], 32768)
        self.assertEqual(entries[0]['timings']['predicted_ms'], 19044.1)
        self.assertEqual(len(self.cache_entries()), 2)

    def test_custom_request_overrides_profile_template_without_builtin_budget(self):
        self.job['model_profile_file'] = 'custom.json'
        self.job['model_profile']['template_options']['default_setting'] = 'keep'
        data = request_body()
        data['chat_template_kwargs'].update(enable_thinking=True, reasoning_effort='high')
        with self.fake_host(reply()) as (sent, _):
            self.send(data)
        self.assertEqual(sent[0]['chat_template_kwargs'], dict(data['chat_template_kwargs'], default_setting='keep'))
        self.assertNotIn('reasoning_budget_tokens', sent[0])
        self.assertEqual(sent[0]['max_tokens'], 250)

    def test_visual_schemas_have_no_global_cache_on_either_backend(self):
        with self.fake_host(*(reply() for _ in range(4))) as (sent, _):
            for name in ('camera_decision', 'camera_detail') * 2:
                self.send(request_body(name))
            self.assertEqual([d['reasoning_budget_tokens'] for d in sent], [0, 256, 0, 256])
        with patch.object(transport, 'request', return_value=reply()) as remote:
            for name in ('camera_decision', 'camera_detail') * 2:
                self.send(request_body(name), dict(self.job, model_profile=self.api))
            self.assertEqual(remote.call_count, 4)
        self.assertFalse(self.cache_entries())

    def test_cache_scope_api_identity_and_recheck_before_return(self):
        original = deepcopy(self.api)
        data = request_body()
        job = dict(self.job, analysis_mode='ultra', model_profile=self.api, _script_scope=('13', '14'))
        with patch.object(transport, 'request', return_value=reply()) as remote, \
                patch.object(transport, 'validate_cached_access') as auth, \
                patch.object(evidence, 'vision_session', side_effect=AssertionError):
            self.send(data, job)
            self.assertIs(remote.call_args.args[0], self.api)
            self.assertEqual(remote.call_args.args[1], {k:v for k,v in data.items() if k != 'max_tokens'})
            self.assertEqual(data['max_tokens'], 250)
            self.assertIs(job['model_profile'], self.api)
            self.assertEqual(self.api, original)
            self.send(dict(data, max_tokens=1, max_input_tokens=1, max_output_tokens=1, reasoning_budget_tokens=2),
                      dict(job, _script_scope=[14, 13]))
            self.assertEqual(remote.call_count, 1)
            auth.assert_called_once_with(self.root, self.api)
            auth.side_effect = transport.ModelApiError('credential')
            with self.assertRaises(transport.ModelApiError):
                self.send(data, job)
            self.assertEqual(remote.call_count, 1)
            auth.side_effect = None
            for change in (dict(analysis_mode='thorough'), dict(_script_scope=['14']),
                           dict(model_profile=dict(self.api, reasoningEffort='max')),
                           dict(model_profile=dict(self.api, endpoint='https://other.invalid/v1/responses')),
                           dict(model_profile=dict(self.api, model='other'))):
                self.send(data, dict(job, **change))
            self.assertEqual(remote.call_count, 6)
            self.assertEqual(len(self.cache_entries()), 6)
        self.assertNotEqual(evidence.model_identity(self.root, self.api, job=job),
                            evidence.model_identity(self.root, self.api, job=dict(job, _script_scope=[])))

    def test_selective_reuse_prompt_budget_scope_and_same_name_replacements(self):
        data = request_body()
        original = evidence.cache_path(self.job, 'performance-frames-v1', ['unchanged'])
        with self.fake_host(*(reply() for _ in range(8))) as (sent, _):
            self.send(data)
            self.send(data, dict(self.job, subtitle_style='other'))
            self.assertEqual(len(sent), 1)
            self.send(dict(data, messages=[dict(role='user', content='新提示词')]))
            self.send(request_body(tokens=251))
            self.send(request_body(limit=79))
            self.send(data, dict(self.job, _script_scope=('14',)))
            self.send(data, dict(self.job, analysis_mode='thorough'))
            self.shard.write_bytes(b'replaced shard')
            self.send(data)
            self.impl.write_bytes(b'replaced server')
            self.send(data)
            self.assertEqual(len(sent), 8)
        self.assertEqual(original, evidence.cache_path(dict(self.job, analysis_mode='thorough'),
                                                      'performance-frames-v1', ['unchanged']))

    def test_pool_reopens_after_runtime_or_argument_change(self):
        profile = policy.configure_job(self.job)['model_profile']
        with self.fake_host() as (_, host), evidence.ModelPool(self.root) as pool:
            for index in range(4):
                if index == 2:
                    self.impl.write_bytes(b'new runtime')
                if index == 3:
                    profile['arguments'].extend(['--threads', '1'])
                with pool.use(self.root, False, profile, None):
                    pass
            self.assertEqual(host.call_count, 3)

    def test_replacement_during_open_session_releases_the_previous_host(self):
        with self.fake_host(reply(), reply('改判。')) as (sent, host):
            with evidence.task_model(self.job, self.root, False) as ask:
                self.assertEqual(ask(ROUTE, request_body()), reply())
                self.assertEqual(ask(ROUTE, request_body()), reply())
                other = self.shard.with_suffix('.new')
                other.write_bytes(b'other')
                other.replace(self.shard)
                self.assertEqual(ask(ROUTE, request_body()), reply('改判。'))
            self.assertEqual(len(sent), 2)
            self.assertEqual(host.call_count, 2)

    def test_direct_session_uses_the_same_receipt_and_keeps_the_answer_reserve(self):
        profile = policy.configure_job(dict(self.job, analysis_mode='thorough'))['model_profile']
        cache = self.root / 'direct'
        with self.fake_host(reply(), reply(), reply()) as (sent, _):
            with evidence.vision_session(self.root, self.root, False, profile=profile, cache_root=cache) as ask:
                for name in ('music_sections', 'music_sections', 'camera_detail', 'camera_detail'):
                    ask(ROUTE, request_body(name, 576))
            self.assertEqual([o['max_tokens'] for o in sent], [1920, 1408, 1408])
            self.assertEqual(len(list(cache.glob('*.json'))), 1)

    def test_corrupt_optional_cache_does_not_discard_a_good_answer(self):
        broken = self.root / 'cache' / 'model-requests-v3'
        broken.parent.mkdir()
        broken.write_bytes(b'not a directory')
        with self.fake_host(reply()) as (sent, _):
            self.assertEqual(self.send(request_body()), reply())
            self.assertEqual(len(sent), 1)
        for raw in ('{"x":NaN}', '{"x":1e999}', '{"x":0,"x":1}'):
            broken.write_text(raw, encoding='utf8')
            self.assertIsNone(evidence.cached_json(broken))

    def test_receipts_reject_swaps_corruption_and_hide_reasoning(self):
        first = reply()
        first['choices'][0]['message']['reasoning_content'] = '内部推理'
        with self.fake_host(first, reply('乙。'), reply('丙。'), reply('丁。'), reply('戊。'), reply('己。')) as (sent, _):
            self.send(request_body())
            a, = self.cache_entries()
            self.assertNotIn('内部推理', a.read_text('utf8'))
            self.assertNotIn('仅本次请求', a.read_text('utf8'))
            self.send(request_body())
            self.assertEqual(len(sent), 1)
            self.send(request_body(tokens=260))
            b, = [p for p in self.cache_entries() if p != a]
            a.write_bytes(b.read_bytes())
            self.assertEqual(self.send(request_body()), reply('丙。'))
            a.write_text(a.read_text('utf8').replace('丙。', '错。'), encoding='utf8')
            self.assertEqual(self.send(request_body()), reply('丁。'))
            a.write_text('{"sha256":"old",' + a.read_text('utf8')[1:], encoding='utf8')
            self.assertEqual(self.send(request_body()), reply('戊。'))
            a.write_text('{"answer":', encoding='utf8')
            self.assertEqual(self.send(request_body()), reply('己。'))
            self.assertEqual(len(sent), 6)

    def test_truncated_invalid_and_field_cap_are_distinct_and_not_reused(self):
        data = request_body()
        at_cap = reply('甲' * 80)
        with self.fake_host(reply(finish='length'), dict(reply(), truncated=True), reply(''), at_cap, reply()) as (sent, _):
            for _ in range(3):
                with self.assertRaises(ValueError):
                    self.send(data)
            self.assertEqual(self.send(data), at_cap)
            self.assertFalse(self.cache_entries())
            self.assertEqual(self.send(data), reply())
            self.assertEqual(self.send(data), reply())
            self.assertEqual(len(sent), 5)
        entries = [json.loads(line) for line in (self.root/'模型请求测时.jsonl').read_text('utf8').splitlines()]
        self.assertEqual([entry['truncated'] for entry in entries], [True, True, False, False, False])
        self.assertFalse(entries[2]['valid'])
        self.assertEqual(entries[3]['field_limits'], {'note': 1})
        self.assertEqual(entries[3]['suspect_fields'], ['note'])
        self.assertTrue(model_answer.assess(reply('甲' * 79 + '。'), data)['reusable'])

    def test_reject_partial_refused_ambiguous_or_token_limited_answers(self):
        data = request_body()
        for invalid in (dict(reply(), status='incomplete'), dict(reply(), error='error'),
                        dict(reply(), stopped_limit=True), dict(reply(), stop_reason='max_tokens'),
                        dict(reply(), usage=dict(completion_tokens=250)), dict(reply(), choices=reply()['choices'] * 2),
                        dict(choices=[dict(finish_reason='stop', message=dict(content='{"note":"a","note":"b"}'))]),
                        dict(choices=[dict(finish_reason='stop', message=dict(content='{"note":"a"}', refusal='no'))])):
            with self.subTest(invalid=invalid):
                self.assertFalse(model_answer.assess(invalid, data)['reusable'])


if __name__ == '__main__':
    unittest.main()
