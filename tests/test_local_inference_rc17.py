"""No GPU, HTTP, media or real clock waits. Cover the deployed host's slow path."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'engine'))
sys.path.insert(0, str(ROOT/'tests'))
import local_evidence as ev
import local_inference as lm
import model_policy as policy
from native.state import CancelledError
import test_local_model_policy_v4 as fixture


def setup_job(case):
    template = fixture.ModelPolicyTests()
    template.setUp()
    case.addCleanup(template.doCleanups)
    template.job.update(analysis_mode='thorough')
    policy.configure_job(template.job)
    return template


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.fx = setup_job(self)
        self.job = self.fx.job
        self.profile = policy.host_profile(self.job)
        self.work = self.fx.root

    def test_only_bundled_edit_gets_adaptive_host(self):
        self.assertTrue(self.profile['_edit_local'])
        self.assertNotIn('_edit_local',self.job['model_profile'])
        for job in (dict(self.job,model_profile_file='custom'),
                    dict(self.job,model_profile=self.fx.api),dict(self.job,model_profile={}),
                    dict(self.job,model_profile=dict(self.job['model_profile'],projection='other'))):
            self.assertIs(policy.host_profile(job),job['model_profile'])
        score = policy.configure_job(dict(self.job,_score_workspace=True))
        self.assertFalse(policy.host_profile(score)['_edit_local'])
        self.assertTrue(policy.host_profile(score)['_score_local'])

    def test_memory_tiers_keep_precision_context_budget_and_both_tensor_rules(self):
        for mode, context in (('balanced',16384),('thorough',32768)):
            profile = policy.host_profile(policy.configure_job(dict(self.job,analysis_mode=mode)))
            original = deepcopy(profile)
            for free in (None, 1000, 3900, 4000, 4270, 4600, 4820, 5100, 5400, 5850, 11200):
                memory = (free,12288) if free is not None else None
                args,(limit,cpu) = lm.edit_arguments(profile,memory)
                self.assertTrue(512 <= limit <= 1536)
                self.assertEqual(cpu,mode=='thorough' and free is not None and free<4060)
                if free in (None, 5850, 11200):
                    self.assertEqual(limit,1536)
                if free in (4270,4600):
                    self.assertLessEqual(limit,512)
                self.assertEqual(cpu,'--no-mmproj-offload' in args)
                self.assertEqual(args.count('-ot'),1)
                self.assertEqual(args[args.index('-ot')+1],r'per_layer_token_embd=CPU,\.ffn_.*_exps\.=CPU')
                for field,expected in [('--ctx-size',str(context)),('--cache-type-v','q8_0'),
                        ('--cache-type-k','q8_0'),('--image-max-tokens','768'),('--batch-size','512'),
                        ('--ubatch-size','256'),('--reasoning','on'),('--moe-cache-cpu-share','0.0'),
                        ('--reasoning-budget','1280' if mode=='thorough' else '256')]:
                    self.assertEqual(args[args.index(field)+1],expected)
            self.assertEqual(profile,original)

    def test_never_raise_original_cache_or_override_existing_cpu_projector(self):
        args=self.profile['arguments']
        args[args.index('--moe-cache-mib')+1]='256'
        args.append('--no-mmproj-offload')
        applied,actual=lm.edit_arguments(self.profile,(7800,8192))
        self.assertEqual(actual,(256,True))
        self.assertEqual(applied.count('--no-mmproj-offload'),1)

    def test_real_wire_equals_old_request_and_reuse_is_a_hit_before_startup(self):
        raw=fixture.request_body('sound_spots',1450)
        expected=policy.prepare_request(self.profile,raw)
        frozen=deepcopy(raw)
        self.job['_cancel_file']=str(self.work/'cancel.requested')
        old=ev.model_identity(self.work,self.job['model_profile'])
        with self.fx.fake_host(fixture.reply()) as (sent,host), \
                patch.object(ev,'_gpu_memory_mib',return_value=(4350,8192)) as probe:
            with ev.task_model(self.job,self.work,True) as request:
                first=request(fixture.ROUTE,raw)
            with ev.task_model(self.job,self.work,True) as request:
                again=request(fixture.ROUTE,raw)
            self.assertEqual(first['choices'][0]['message']['content'],again['choices'][0]['message']['content'])
            self.assertEqual(sent,[expected])
            self.assertEqual(sent[0]['max_tokens'],2282)
            self.assertEqual(sent[0]['reasoning_budget_tokens'],768)
            self.assertEqual(host.call_count,1)
            self.assertEqual(probe.call_count,1)
            self.assertEqual(host.call_args.args[0].count('-ot'),1)
        self.assertEqual(ev.model_identity(self.work,policy.host_profile(self.job)),old)
        self.assertEqual(raw,frozen)
        self.assertEqual(len(self.fx.cache_entries()),1)
        entries=(self.work/'模型请求测时.jsonl').read_text('utf-8').splitlines()
        self.assertEqual(len(entries),1)
        self.assertEqual(json.loads(entries[0])['context_tokens'],32768)
        self.assertNotIn('提示词',entries[0])

    def trace(self, samples, memory):
        calls=[]
        active=[]
        @contextmanager
        def host(root,work,cuda,profile,cache,args):
            self.assertFalse(active)
            active.append(True)
            calls.append((int(args[args.index('--moe-cache-mib')+1]),'--no-mmproj-offload' in args))
            def ask(route,data):
                calls.append(route)
                return dict(timings=dict(prompt_n=data[0],prompt_per_second=data[1]))
            try:
                yield ask
            finally:
                active.pop()
                calls.append('end')
        with patch.object(ev,'_vision_process',host),patch.object(ev,'_gpu_memory_mib',side_effect=memory):
            with ev.vision_session(self.work,self.work,True,profile=self.profile) as ask:
                for i,sample in enumerate(samples):
                    self.assertEqual(ask(i,sample)['timings']['prompt_per_second'],sample[1])
        self.assertFalse(active)
        return calls

    def test_consecutive_slow_fresh_prompts_switch_between_requests_once_per_tier(self):
        fast=(5800,231)
        slow=(4000,49)
        samples=[(1400,41),(1400,119),fast,slow,slow,slow,slow,slow,slow,slow]
        high,low=(7100,8192),(280,8192)
        calls=self.trace(samples,[high,low,high,low,high])
        self.assertEqual(calls,[(1536,False),0,1,2,3,4,'end',(768,False),5,6,'end',(512,False),7,8,9,'end'])

    def test_no_projector_change_or_repeated_refresh_at_the_floor(self):
        low=(4000,45)
        self.assertEqual(self.trace([low]*7,[(4100,8192),(175,8192),(5850,8192)]),
                         [(512,False),0,1,'end',(512,False),2,3,4,5,6,'end'])

    def test_cache_boundary_when_projector_fits(self):
        for free,expected in ((4060,512),(4659,512),(4660,768),(5149,768),
                              (5150,1024),(5849,1024),(5850,1536)):
            args,placement=lm.edit_arguments(self.profile,(free,8188))
            self.assertEqual(placement,(expected,False))
            self.assertNotIn('--no-mmproj-offload',args)

    def test_tight_memory_moves_only_image_encoding_once(self):
        for free in (0, 3491, 4059):
            full, _ = lm.edit_arguments(self.profile,(4060,8192))
            tight, decision = lm.edit_arguments(self.profile,(free,8192))
            self.assertEqual(tight,full+['--no-mmproj-offload'])
            self.assertEqual(decision,(512,True))
        self.assertEqual(self.trace([(5500,68)]*4,[(3491,8192)]),
                         [(512,True),0,1,2,3,'end'])
        self.assertEqual(self.trace([(5500,68)]*4,[(5300,8192),(250,8192),(3890,8192)]),
                         [(1024,False),0,1,'end',(512,True),2,3,'end'])
        manual = dict(self.profile, arguments=self.profile['arguments']+['--mmproj-offload'])
        self.assertEqual(lm.edit_arguments(manual,(3000,8192))[1], (512,False))

    def test_telemetry_tracks_current_episode_on_a_reused_host(self):
        raw=fixture.request_body('sound_spots',1450)
        with self.fx.fake_host(*[fixture.reply() for _ in range(3)]) as (sent,host), \
                patch.object(ev,'_gpu_memory_mib',return_value=(3491,8192)), \
                ev.ModelPool(self.work) as pool:
            for ep in ('46','47','private text'):
                job=dict(self.job,episode=ep,evidence_cache=None,_model_pool=pool)
                with ev.task_model(job,self.work,True) as request:
                    request(fixture.ROUTE,raw)
            self.assertEqual(host.call_count,1)
            self.assertEqual(sent,[policy.prepare_request(self.profile,raw)]*3)
        content=(self.work/'模型请求测时.jsonl').read_text('utf8')
        entries=[json.loads(line) for line in content.splitlines()]
        self.assertEqual([x.get('episode') for x in entries],['46','47',None])
        self.assertEqual(len({x['host_id'] for x in entries}),1)
        self.assertEqual({(x['device'],x['image_device'],x['expert_cache_mib']) for x in entries},
                         {('gpu','cpu',512)})
        self.assertNotIn('private text',content)
        self.assertIsNone(ev._request_episode.get())

    def test_no_restart_on_short_cached_prompt_bad_telemetry_or_high_headroom(self):
        slow=(4000,49)
        self.assertEqual(self.trace([slow,(30,1),slow,(3500,None),slow,slow,slow],
                                    [(7000,8192),(1300,8192)]),
                         [(1536,False),0,1,2,3,4,5,6,'end'])

    def test_warm_host_can_act_on_first_sharp_drop_under_pressure(self):
        live=[(1498,176.9),(1445,169.8),(1739,182.3),(1852,44.99),(1467,231)]
        self.assertEqual(self.trace(live,[(6600,8192),(190,8192),(4800,8192)]),
                         [(1536,False),0,1,2,3,'end',(768,False),4,'end'])
        self.assertEqual(self.trace(live,[(6600,8192),(1550,8192)]),
                         [(1536,False),0,1,2,3,4,'end'])

    def test_caught_timeout_never_leaves_a_dead_server_for_the_next_shot(self):
        actions=[]
        @contextmanager
        def host(root,work,cuda,profile,cache,args):
            actions.append(int(args[args.index('--moe-cache-mib')+1]))
            def send(route,data):
                actions.append(route)
                if route=='first':
                    raise TimeoutError()
                return {}
            try:
                yield send
            finally:
                actions.append('end')
        with patch.object(ev,'_vision_process',host),patch.object(ev,'_gpu_memory_mib',return_value=(6700,8192)):
            with ev.vision_session(self.work,self.work,True,profile=self.profile) as ask:
                with self.assertRaises(TimeoutError):
                    ask('first',{})
                ask('second',{})
        self.assertEqual(actions,[1536,'first','end',1536,'second','end'])

    def test_cancel_during_host_startup_sends_no_generation_request(self):
        flag=self.work/'cancel.requested'
        self.job['_cancel_file']=str(flag)
        with self.fx.fake_host() as (sent,host),patch.object(ev,'_gpu_memory_mib',return_value=(6500,8192)):
            host.return_value.poll.side_effect=lambda: flag.touch()
            with self.assertRaises(CancelledError):
                with ev.task_model(self.job,self.work,True) as request:
                    request(fixture.ROUTE,fixture.request_body('sound_spots',1450))
            self.assertEqual(sent,[])
            self.assertEqual(self.fx.cache_entries(),[])
            host.return_value.terminate.assert_called_once_with()

    def test_payload_rejection_does_not_unload_a_responsive_host(self):
        bad=ev.urllib.error.HTTPError('http://127.0.0.1/',413,'payload rejected',{},None)
        @contextmanager
        def host(*args):
            yield Mock(side_effect=[bad,{}])
        with patch.object(ev,'_vision_process',host),patch.object(ev,'_gpu_memory_mib',return_value=(5000,8192)) as probe:
            with ev.vision_session(self.work,self.work,True,profile=self.profile) as ask:
                with self.assertRaises(ev.urllib.error.HTTPError):
                    ask('too-big',{})
                self.assertEqual(ask('second',{}),{})
        probe.assert_called_once()

    def test_no_graphics_probe_for_cpu_or_custom_profile(self):
        raw=fixture.request_body('sound_spots',1450)
        with self.fx.fake_host(fixture.reply(),fixture.reply()), \
                patch.object(ev,'_gpu_memory_mib',side_effect=AssertionError), \
                patch.object(lm,'request_with_progress',side_effect=AssertionError):
            for job,cuda in ((self.job,False),(dict(self.job,model_profile_file='custom'),True)):
                with ev.task_model(dict(job,evidence_cache=None),self.work,cuda) as request:
                    request(fixture.ROUTE,raw)

    def test_cpu_worker_checks_cancellation_without_probing_graphics(self):
        owned = dict(self.job, evidence_cache=None, _cancel_file=str(self.work/'cancel.requested'))
        with self.fx.fake_host(fixture.reply()), \
                patch.object(ev,'_gpu_memory_mib',side_effect=AssertionError), \
                patch.object(lm,'request_with_progress',wraps=lm.request_with_progress) as watch:
            with ev.task_model(owned,self.work,False) as request:
                request(fixture.ROUTE,fixture.request_body('sound_spots',1450))
        watch.assert_called_once()
        self.assertTrue(callable(watch.call_args.kwargs['check_cancel']))


class ProgressTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work=Path(temp.name)
        self.log=self.work/'vision_backend.log'
        self.log.write_bytes(b'1.23.456.789 I slot print_timing: id 0 | task 900 | n_gen =  91, tg = 39\n')

    def append(self, data):
        with self.log.open('ab') as f:
            f.write(data)

    def test_only_fresh_monotonic_frames_from_one_task_count(self):
        meter=lm.HostProgress(self.log)
        self.assertFalse(meter.advanced())
        self.append(b'1.01.500.876 I slot print_timing: id  0 | task 123 | prompt processing, n_tokens =   51')
        self.assertFalse(meter.advanced())
        self.append(b'2, progress = 0.08, t = 10.57 s / 49.67 tokens per second\r\n')
        self.assertTrue(meter.advanced())
        self.append(b'a | task 123 | prompt processing, n_tokens = 512, progress = 0.08\n')
        self.append(b'a | task 888 | n_gen = 200, tg = 30\n')
        self.assertFalse(meter.advanced())
        self.append(b'117.06.505.239 I slot print_timing: id  0 | task 123 | n_gen =   1147, tg =  28.93 t/s\n')
        self.assertTrue(meter.advanced())
        self.log.write_bytes(b'reset\n')
        self.assertFalse(meter.advanced())

    def simulate(self, end, *, motion=True, cancel=None):
        clock=SimpleNamespace(t=0)
        release=Event()
        sent=[]
        stops=[]
        def read_once(limit):
            sent.append(limit)
            self.assertTrue(release.wait(5))
            return 'complete'
        def check():
            if cancel is not None and clock.t>=cancel:
                raise CancelledError('cancel')
        def stop():
            stops.append(clock.t)
            release.set()
        def fake_wait(futures,timeout):
            clock.t+=timeout
            if motion and int(clock.t)%10==0:
                self.append(f'I slot print_timing: id 0 | task 100024 | n_gen = {int(clock.t*6)}, tg = 29\n'.encode())
            if clock.t>=end:
                release.set()
                futures[0].result(timeout=2)
            return SimpleNamespace(done=futures[0].done())
        self.stops, self.calls, self.clock=stops,sent,clock
        with patch.object(lm,'wait',fake_wait),patch.object(lm,'time',SimpleNamespace(monotonic=lambda:clock.t)):
            return lm.request_with_progress(read_once,work=self.work,timeout=190,stop=stop,check_cancel=check)

    def test_long_realistic_window_receives_one_answer_without_retry(self):
        self.assertEqual(self.simulate(247),'complete')
        self.assertEqual(self.calls,[600])
        self.assertEqual(self.stops,[])

    def test_stall_without_new_progress_obeys_original_deadline(self):
        with self.assertRaises(TimeoutError):
            self.simulate(230,motion=False)
        self.assertEqual(self.stops,[190])
        self.assertEqual(self.calls,[600])

    def test_hard_deadline_even_with_continuous_new_progress(self):
        with self.assertRaises(TimeoutError):
            self.simulate(1000)
        self.assertEqual(self.stops,[600])

    def test_cancellation_unblocks_only_the_pending_call(self):
        with self.assertRaises(CancelledError):
            self.simulate(400,cancel=42)
        self.assertEqual(self.stops,[42])
        self.assertEqual(self.calls,[600])

    def test_cancel_before_submit_or_at_completion_returns_no_answer(self):
        with self.assertRaises(CancelledError):
            self.simulate(55,cancel=0)
        self.assertEqual(self.calls,[])
        self.assertEqual(self.stops,[])
        with self.assertRaises(CancelledError):
            self.simulate(55,cancel=55)
        self.assertEqual(self.stops,[])


if __name__=='__main__':
    unittest.main()
