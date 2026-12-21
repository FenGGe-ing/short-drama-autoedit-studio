"""Paid-round isolation, cache scope, fail-closed review replay and local parity."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from contextlib import ExitStack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import api_episode as ae
import cut_decisions
import dialogue_variants as dv
import local_evidence as le
import model_api
import model_policy
import model_transport as wire
import planner
import sound_spotting


SHAPE = dict(type='object', additionalProperties=False, required=['keep'],
             properties=dict(keep=dict(type='boolean')))


def payload(text='甲', name='interior_choice'):
    return dict(messages=[dict(role='user', content=text)], temperature=0,
                response_format=dict(type='json_schema',json_schema=dict(name=name,strict=True,schema=SHAPE)))


def result(data, finish='stop'):
    return dict(choices=[dict(finish_reason=finish, message=dict(role='assistant',
                                                                 content=json.dumps(data,ensure_ascii=False)))])


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        profile=model_api._new_task_profile(dict(enabled=True,model='deepseek-flash',protocol='responses',
                                               baseUrl='https://api.deepseek.com',reasoningEffort='max'))
        self.job=dict(model_profile=profile,model_root=str(self.root),episode='12',
                      _script_scope=('12','13'), evidence_cache=str(self.root/'cache'/'source'))
        self.validate=self.enterContext(patch.object(wire, 'validate_cached_access'))
        self.send=self.enterContext(patch.object(wire, 'request', return_value=result({'keep':True})))
        self.enterContext(patch.object(model_api,'_read',side_effect=AssertionError('no private settings')))
        self.enterContext(patch.object(le,'vision_session',side_effect=AssertionError('no Qwen inference')))
        self.note={'warnings':[]}
        self.episode=ae.begin(self.job,self.root,self.note)

    def ask(self,job,phrase='资料',name='episode_music'):
        return ae.ask(job,self.root,name,phrase,SHAPE)

    def test_non_serializable_session_cannot_be_injected_by_a_job_or_cross_workers(self):
        self.assertNotIn('_api_episode',self.job)
        self.assertIs(self.episode['model_profile'],self.job['model_profile'])
        self.assertFalse(ae.active(dict(self.job,_api_episode={'pending':{}})))
        local=dict(self.job,model_profile={'label':'Qwen4'})
        self.assertIs(ae.begin(local,self.root,{}),local)
        with self.assertRaises(ValueError):
            self.ask(local)
        self.assertFalse(ae.active(dict(self.episode,model_profile=None)))
        self.assertEqual(model_policy.cache_scope(local),['balanced',['12','13']])
        ae.set_brief(self.episode,{'turns':[{'quote':'保密原话'}]})
        ae.set_sound_context(self.episode,{'events':[[25,'entrance','drum',2]]})
        self.ask(self.episode)
        other=ae.begin(dict(self.job,episode='13'),self.root,{})
        self.ask(other)
        first,second=(json.dumps(c.args[1],ensure_ascii=False) for c in self.send.call_args_list)
        self.assertIn('保密原话',first)
        self.assertIn('entrance',first)
        self.assertNotIn('保密原话',second)
        self.assertNotIn('entrance',second)
        self.assertNotIn('保密原话',json.dumps(self.note,ensure_ascii=False))

    def test_no_user_token_caps_and_no_plain_paths_or_secrets_in_prompt_or_report(self):
        self.ask(self.episode,'资料 D:\\私有\\原片.mov。\n' + r'\\server\share\a.wav' + '\nsk-synthetic_only_12345')
        data=self.send.call_args.args[1]
        prompt=json.dumps(data,ensure_ascii=False)
        for part in ('私有','server','synthetic_only','max_tokens','max_output_tokens','reasoning_budget_tokens'):
            self.assertNotIn(part,prompt)
        self.assertNotIn('资料',json.dumps(self.note,ensure_ascii=False))
        self.assertFalse(self.note['api_episode']['rounds']['episode_music']['local_cache'])
        self.assertNotIn('max_output_tokens',wire.build_body(self.job['model_profile'],data))
        self.assertEqual(wire.build_body(self.job['model_profile'],data)['reasoning']['effort'],'low')

    def test_one_round_and_access_checked_on_exact_cache_replay(self):
        self.assertEqual(self.ask(self.episode),dict(keep=True))
        with self.assertRaises(ValueError):
            self.ask(self.episode,'不要复问')
        note={}
        self.ask(ae.begin(self.job,self.root,note))
        self.assertTrue(note['api_episode']['rounds']['episode_music']['local_cache'])
        self.send.assert_called_once()
        self.validate.assert_called_once()
        self.validate.side_effect=wire.ModelApiError('revoked')
        with self.assertRaises(wire.ModelApiError):
            self.ask(ae.begin(self.job,self.root,{}))
        self.send.assert_called_once()
        self.ask(ae.begin(dict(self.job,_script_scope=('12',)),self.root,{}))
        self.assertEqual(self.send.call_count,2)
        self.ask(ae.begin(dict(self.job,episode='13'),self.root,{}))
        self.assertEqual(self.send.call_count,3)

    def test_aggregate_picture_review_exact_replay_dedup_and_no_retimed_retry(self):
        self.send.return_value=result({'R1':{'keep':False},'R2':{'keep':True}})
        seen=[]
        ae.queue_review(self.episode,payload('原帧','camera_detail'),seen.append)
        ae.queue_review(self.episode,payload('原帧','camera_detail'),seen.append)
        def plan(job,work,rows,groups,lines,report):
            self.assertIs(groups[0]['row'],rows[0])
            self.assertFalse(rows[0].get('draft'))
            rows[0]['draft']=True
            with le.task_model(job,work,False) as request:
                if job['_api_episode'].collecting:
                    report['warnings'].append('草稿')
                    with self.assertRaises(ValueError):
                        request('/v1/chat/completions',payload())
                    return
                verdict=request('/v1/chat/completions',payload())
                self.assertTrue(json.loads(verdict['choices'][0]['message']['content'])['keep'])
                with self.assertRaises(ValueError):
                    request('/v1/chat/completions',payload('重新计时'))
            return 'ok'
        row={}
        self.assertEqual(ae.plan_picture(plan,self.episode,self.root,[row],[dict(row=row)],[],self.note),'ok')
        self.assertEqual(self.note['warnings'],[])
        self.assertEqual(self.note['api_episode']['unconfirmed'],1)
        self.assertEqual(seen,[dict(keep=False),dict(keep=False)])
        self.send.assert_called_once()
        self.assertEqual(model_policy.schema_name(self.send.call_args.args[1]),'episode_review')
        self.assertFalse(self.episode['_api_episode'].answers)
        self.assertFalse(self.episode['_api_episode'].pending)

    def test_optional_review_rejection_retains_original_without_new_paid_attempts(self):
        callback=Mock()
        ae.queue_review(self.episode,payload('局部','camera_detail'),callback)
        self.send.return_value=result({},'length')
        ae.flush_reviews(self.episode,self.root)
        self.assertTrue(self.note['api_episode']['review_incomplete'])
        callback.assert_not_called()
        self.send.assert_called_once()
        with le.task_model(self.episode,self.root,False) as ask:
            with self.assertRaises(ValueError):
                ask('/v1/chat/completions',payload('资料','camera_decision'))
        self.send.assert_called_once()

    def test_network_auth_failure_and_cancellation_do_not_turn_into_fallback_success(self):
        ae.queue_review(self.episode,payload())
        self.send.side_effect=wire.ModelApiError('auth',401)
        with self.assertRaises(wire.ModelApiError):
            ae.flush_reviews(self.episode,self.root)
        with self.assertRaises(ValueError):
            self.ask(self.episode,name='episode_review')
        self.send.assert_called_once()
        from native.state import CancelledError
        flag=self.root/'cancel.requested'
        flag.write_text('stop')
        with self.assertRaises(CancelledError):
            self.ask(ae.begin(dict(self.job,_cancel_file=str(flag)),self.root,{}))
        self.send.assert_called_once()

    def test_all_real_take_conflicts_use_a_single_preselection_pass(self):
        readings=[SimpleNamespace(text=text,candidate=SimpleNamespace(source=i)) for i,text in enumerate(('就这样啊','就这样呀'))]
        pairs=[SimpleNamespace(line=n,script_span=(4*(n-1)+3,4*n),readings=readings,
                               change=lambda i:'啊呀'[i]) for n in range(1,11)]
        lines=[dict(text='就这样吗') for _ in pairs]
        rows=[dict(path='a'),dict(path='b')]
        self.send.return_value=result({f'P{i}':dict(a='clear',b='clear',r='两种均可。') for i in range(1,11)})
        with patch.object(dv,'compare_readings',return_value=pairs):
            picked,receipts=dv.resolve_variants(self.episode,self.root,rows,None,None,lines,[])
        self.assertFalse(picked)
        self.assertEqual(len(receipts),10)
        self.assertTrue(all(r['choice']=='keep' for r in receipts))
        self.send.assert_called_once()
        data=self.send.call_args.args[1]
        self.assertEqual(model_policy.schema_name(data),'heard_variants')
        self.assertNotIn('max_tokens',data)
        self.assertEqual(wire.build_body(self.job['model_profile'],data)['reasoning']['effort'],'none')

    def test_current_batch_keeps_only_authorized_neighbors_and_reuses_only_matching_context(self):
        script=self.root/'script.txt'
        script.write_text('\n'.join(f'第{n}集\n甲：原词{n}开场\n乙：原词{n}结尾' for n in range(11,17)),encoding='utf8')
        job=dict(self.job,script=str(script),_script_scope=('12','13','15'),sfx_candidates=[dict(path='x.wav')])
        def select(rows,lines,report,**kw):
            lines[0]['text']=f'实录第{kw["job"]["episode"]}集首句'
            return []
        def assemble(job,work,rows,lines,report,**kw):
            cue=dict(line=1,text=lines[0]['text'],speech_start_frame=5,speech_end_frame=30,source='unused')
            sound_spotting.plan_editorial(job,work,lines,[cue],[],100,report)
            self.assertEqual(report['editorial_sound_spots']['script_story']['episodes'],[12,13])
            return dict(segments=[],subtitles=[cue],timeline_frames=100)
        self.send.return_value=result({'hits':[],'links':[]})
        with ExitStack() as stack:
            for key,val in [('planner.local_env',{}),('picture_join.observe_sources',None),
                            ('dialogue_prosody.annotate',None),('sfx_guide.model_palette',[])]:
                stack.enter_context(patch(key,return_value=val))
            stack.enter_context(patch.object(cut_decisions,'decisions',select))
            stack.enter_context(patch.object(cut_decisions,'assemble',assemble))
            for ep in ('12','13','12'):
                planner.plan(dict(job,episode=ep),self.root/ep,source_rows=[])
        self.assertEqual(self.send.call_count,2)
        for n,c in enumerate(self.send.call_args_list,12):
            data=c.args[1]
            self.assertEqual(model_policy.schema_name(data),'episode_sound')
            words=json.dumps(data,ensure_ascii=False)
            self.assertIn(f'实录第{n}集首句',words)
            self.assertNotIn(f'原词{n}开场',words)
            self.assertIn(f'原词{25-n}开场',words)
            for forbidden in ('原词11','原词14','原词15','原词16'):
                self.assertNotIn(forbidden,words)

    def test_empty_review_makes_no_call_and_user_effort_is_pinned(self):
        ae.flush_reviews(self.episode,self.root)
        self.send.assert_not_called()
        for name in ('episode_overview','episode_review','episode_music','episode_sound'):
            for setting in ('none','low','high','max','off'):
                profile=dict(self.job['model_profile'],reasoningEffort=setting)
                self.assertEqual(wire.request_effort(profile,name),setting)
