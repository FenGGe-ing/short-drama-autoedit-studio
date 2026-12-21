"""Offline checks of the packaged scoring path. No model, network or Resolve required."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
import local_evidence as le
import model_policy as policy
import music_sections as music
import sound_spotting as sfx


def bundled(mode='thorough'):
    p = json.loads((ROOT / '模型实验/qwen4-profile.json').read_text('utf-8-sig'))
    root = ROOT / 'dummy' / 'autoedit' / 'qwen4'
    for name in ('server', 'model', 'projection'):
        p[name] = str(root / p[name])
    args = p['arguments']
    args[args.index('--ple') + 1] = '../models/' + policy._SHARD
    job = dict(model_profile=p, _score_workspace=True, analysis_mode=mode)
    policy.configure_job(job)
    return job


class ScoreModel(unittest.TestCase):
    def test_preserves_context_budget_and_overrides(self):
        for mode, ctx, hit, turn in (('balanced', 16384, 256, 256), ('thorough', 32768, 768, 1280)):
            job = bundled(mode)
            self.assertTrue(policy.local_scoring(job))
            p = job['model_profile']
            self.assertTrue(p['_score_local'])
            args = p['arguments']
            self.assertEqual(ctx, int(args[args.index('--ctx-size')+1]))
            self.assertEqual('768', args[args.index('--image-max-tokens')+1])
            self.assertEqual(1, args.count('-ot'))
            self.assertIn('per_layer_token_embd=CPU,', args[args.index('-ot')+1])
            self.assertIn('exps', args[args.index('-ot')+1])
            self.assertIs(policy.configure_job(job)['model_profile'], p)
            for name, budget in (('timeline_sound_spots', hit), ('music_sections', turn)):
                data = dict(max_tokens=3000, response_format={'json_schema':dict(name=name)})
                ready = policy.prepare_request(p, data)
                self.assertEqual(ready['reasoning_budget_tokens'], budget)
                self.assertEqual(ready['max_tokens'], 3000+budget+policy.ANSWER_MARGIN)

    def test_separate_scope(self):
        p = bundled()['model_profile']
        for job in (dict(_score_workspace=False,model_profile=p),
                    dict(_score_workspace=True,model_profile_file='mine',model_profile=p),
                    dict(_score_workspace=True,model_profile=dict(p,model='other')),
                    dict(_score_workspace=True,model_profile=dict(provider='model_api')),
                    dict(_score_workspace=True), {}):
            self.assertFalse(policy.local_scoring(job))
        api = dict(provider='model_api')
        self.assertIs(api,policy.configure_job(dict(analysis_mode='ultra',_score_workspace=True,model_profile=api))['model_profile'])

    def test_headroom_does_not_change_another_episode(self):
        p = bundled()['model_profile']
        old = deepcopy(p)
        for mem in (None, (1800,8192), (4100,8192), (4510,8192), (5280,8192), (5800,8192), (9999,12288)):
            args, cache = le._scoring_arguments(p,mem)
            self.assertEqual(p,old)
            self.assertTrue(0 < cache <= int(p['arguments'][p['arguments'].index('--moe-cache-mib')+1]))
            self.assertEqual(int(args[args.index('--moe-cache-mib')+1]),cache)
            for name in ('--ctx-size','--image-max-tokens','--reasoning-budget','--cache-type-k','--cache-type-v'):
                self.assertEqual(args[args.index(name)+1],p['arguments'][p['arguments'].index(name)+1])
        self.assertIn('--no-mmproj-offload',le._scoring_arguments(p,(3200,8192))[0])
        self.assertNotIn('--no-mmproj-offload',le._scoring_arguments(p,(4100,8192))[0])
        self.assertNotIn('--no-mmproj-offload',le._scoring_arguments(p,(9000,12288))[0])
        self.assertIn('--no-mmproj-offload',le._scoring_arguments(p,(9000,12288),reserve=True)[0])

    @unittest.skipUnless(os.name=='nt','Windows-only NVIDIA adapter query')
    def test_only_single_valid_adapter(self):
        with patch.object(le.subprocess,'run') as run:
            for raw, expected in [(b'4500, 8192\n',(4500,8192)),(b'4096,8192\n5200,10240\n',None),
                                  (b'-3,8192',None),(b'9900,8192',None),(b'[N/A], 8192',None),
                                  (b'\xff',None),(b'',None)]:
                run.return_value.stdout=raw
                self.assertEqual(le._gpu_memory_mib(),expected)
                self.assertTrue(Path(run.call_args.args[0][0]).is_absolute())
            run.side_effect=subprocess.TimeoutExpired('nvidia-smi',3)
            self.assertIsNone(le._gpu_memory_mib())
            run.side_effect=FileNotFoundError
            self.assertIsNone(le._gpu_memory_mib())

    def test_limited_gpu_keeps_projection_and_one_host_override(self):
        p=bundled()['model_profile']
        medium,cache=le._scoring_arguments(p,(3600,8192))
        self.assertEqual(cache,256)
        self.assertEqual(medium.count('-ot'),1)
        override=medium[medium.index('-ot')+1]
        self.assertIn('per_layer_token_embd=CPU',override)
        self.assertIn('^output[.]weight=CPU',override)
        self.assertNotIn('--no-mmproj-offload',medium)
        normal,_=le._scoring_arguments(p,(3800,8192))
        self.assertNotIn('^output[.]weight=CPU',normal[normal.index('-ot')+1])
        self.assertNotIn('--no-mmproj-offload',normal)
        self.assertIn('--no-mmproj-offload',le._scoring_arguments(p,(3400,8192))[0])

    def test_ignore_corrupt_or_short_speed_samples(self):
        for result in (None,{},dict(timings={'prompt_n':2200,'prompt_per_second':'12'}),
                       dict(timings={'prompt_n':75,'prompt_per_second':12}),
                       dict(timings={'prompt_n':4500,'prompt_per_second':float('nan')})):
            self.assertFalse(le._slow_prefill(result))
        self.assertTrue(le._slow_prefill(dict(timings={'prompt_n':3700,'prompt_per_second':68})))

    def test_only_one_recovery_no_duplicate_and_no_concurrent_servers(self):
        calls=[]
        @contextmanager
        def server(*args):
            argv=args[-1]
            calls.append('cpu_proj' if '--no-mmproj-offload' in argv else 'gpu_proj')
            def send(route, data):
                calls.append(route)
                return dict(timings=dict(prompt_n=3500,prompt_per_second=data['speed']))
            try:
                yield send
            finally:
                calls.append('close')
        with patch.object(le,'_vision_process',server), patch.object(le,'_gpu_memory_mib',return_value=(7000,8192)):
            with le.vision_session(None,None,True,profile=bundled()['model_profile']) as ask:
                for i,rate in enumerate((70,240,63,61,69,26,8)):
                    self.assertEqual(ask(i,{'speed':rate})['timings']['prompt_per_second'],rate)
        self.assertEqual(calls,['gpu_proj',0,1,2,3,'close','cpu_proj',4,5,6,'close'])

    def test_unrelated_model_has_no_probe(self):
        @contextmanager
        def server(*args):
            self.assertEqual(args[-1],args[3]['arguments'])
            yield Mock()
        p=bundled()['model_profile']
        with patch.object(le,'_vision_process',server),patch.object(le,'_gpu_memory_mib') as probe:
            for cuda,profile in [(False,p),(True,dict(p,_score_local=False)),(True,dict(arguments=[]))]:
                with le.vision_session(None,None,cuda,profile=profile):
                    pass
            probe.assert_not_called()

    def test_text_pass_releases_image_memory_between_requests(self):
        calls=[]
        @contextmanager
        def server(*args):
            argv=args[-1]
            calls.append(('cpu' if '--no-mmproj-offload' in argv else 'gpu',int(argv[argv.index('--moe-cache-mib')+1])))
            def request(route,data):
                calls.append(route)
                return {}
            try:
                yield request
            finally:
                calls.append('close')
        body=dict(response_format=dict(json_schema=dict(name='music_sections')))
        with patch.object(le,'_vision_process',server),patch.object(le,'_gpu_memory_mib',return_value=(4096,8192)):
            with le.vision_session(None,None,True,profile=bundled()['model_profile']) as ask:
                ask('see',{})
                ask('next',{})
                ask('score',body)
                ask('tail',body)
        self.assertEqual(calls,[('gpu',384),'see','next','close',('cpu',768),'score','tail','close'])
        calls.clear()
        with patch.object(le,'_vision_process',server),patch.object(le,'_gpu_memory_mib',return_value=(4096,8192)):
            with le.vision_session(None,None,True,profile=bundled()['model_profile']) as ask:
                ask('score',body)
        self.assertEqual(calls,[('cpu',768),'score','close'])


class ScoreWindows(unittest.TestCase):
    def test_boundaries_are_contiguous_and_cover_all_cuts(self):
        blocks=[dict(first=60*i,points={str(4*i+j):dict(kind='picture') for j in range(4)}) for i in range(53)]
        spans=list(sfx._score_windows(blocks,scoring=True,compact=True))
        self.assertEqual([i for a,b in spans for i in range(a,b)],list(range(len(blocks))))
        self.assertLessEqual(max(4*(b-a) for a,b in spans),27)
        for scoring,count in ((False,6),(True,2)):
            windows=list(sfx._score_windows(blocks,scoring=scoring,compact=False))
            self.assertEqual(windows[0],(0,count))
        self.assertEqual(list(sfx._score_windows([],scoring=True,compact=True)),[])

    def test_oversize_single_block_and_silence(self):
        blocks=[dict(first=f,points={'a':dict(kind='speech',words='我'*n)}) for f,n in [(0,515),(40,10),(60,22),(1500,1)]]
        self.assertEqual(list(sfx._score_windows(blocks,scoring=True,compact=True)),[(0,1),(1,3),(3,4)])

    def test_pictures_keep_unique_keys_without_resizing(self):
        calls=[]
        def board(job,pts):
            calls.append(tuple(pts))
            return 'jpeg', set(pts)-{'F05V'}
        points={f'F{i:02d}V':dict(kind='picture') for i in range(27)}
        with patch.object(sfx,'_pictures',board):
            pages,seen=sfx._score_sheets({},dict(points,L1S=dict(kind='speech')),True)
        self.assertEqual(len(pages),3)
        self.assertEqual(list(map(len,calls)),[9]*3)
        self.assertEqual([v for part in calls for v in part],list(points))
        self.assertEqual(seen,set(points)-{'F05V'})

    def test_compact_preserves_character_times_for_grounding(self):
        speech=dict(kind='speech',frame=15,end=25,words='好',char_frames=[('好',16)])
        spoken=[dict(words='好',start=15,end=25),dict(words='啊',start=26,end=28)]
        picture=dict(kind='picture',frame=16,native_frame=400,comparison=True,label='实际剪点',nearby_spoken=spoken)
        block=dict(points={'L1S':speech,'F00016V':picture},heard='好',captions=[])
        def request(route,data):
            blob=data['messages'][0]['content']
            context=json.loads(blob[0]['text'].splitlines()[-1])
            self.assertEqual(len(blob),2)
            self.assertNotIn('char_frames',context['points']['L1S'])
            self.assertEqual(context['points']['F00016V']['nearby_spoken'],['L1S',spoken[1]])
            fields=data['response_format']['json_schema']['schema']['properties']
            self.assertEqual(list(fields)[0],'views')
            self.assertEqual(fields['views']['required'],['F00016V'])
            obj={'views':{'F00016V':'人物抬头'},'actions':[],'hits':[]}
            return dict(choices=[dict(message=dict(content=json.dumps(obj)))])
        with patch.object(sfx,'_pictures',return_value=('jpeg',{'F00016V'})),patch.object(sfx,'_score_response') as apply:
            sfx._score_request(bundled(),request,[block],[],[],[],dict(density_40s=[]))
            self.assertEqual(apply.call_args.args[1]['L1S']['char_frames'],speech['char_frames'])
            self.assertEqual(apply.call_args.args[3]['views'],[dict(id='F00016V',seen='人物抬头')])

    def test_music_windows_respect_context_without_losing_anchors(self):
        records=[dict(id=f'F{i:05d}',evidence={'V':'女子看向对面'}) for i in range(199)]
        for compact,thorough,limit in ((False,False,12),(True,False,56),(True,True,192)):
            groups=list(music._chunks(records,compact=compact,long_context=thorough))
            self.assertEqual(groups[0],(0,limit))
            self.assertEqual([i for a,b in groups for i in range(a,b)],list(range(len(records))))
            self.assertTrue(all(0<b-a<=limit for a,b in groups))
        rows=[{'evidence':'a'*8500},*records[:4]]
        self.assertEqual(list(music._chunks(rows,compact=True)),[(0,1),(1,5)])

if __name__=='__main__':
    unittest.main()
