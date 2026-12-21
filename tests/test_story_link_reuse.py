"""Offline regression tests for exact screenplay request reuse and cut-local confirmation."""
from contextlib import ExitStack,nullcontext
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import local_evidence
import planner
import sound_spotting
from sfx_story import anchor_story,read_story


def answer(beats=()):
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'beats':beats})}}]}


def request_parts(payload):
    return payload['response_format']['json_schema']['name'],payload['messages'][0]['content'][0]['text']


class ExactRequestReuse(unittest.TestCase):
    def test_legacy_batch_reuses_authorized_windows_and_refreshes_focus(self):
        paid=[]
        def fake_transport(profile,payload,work):
            paid.append(request_parts(payload))
            return answer()

        def select(rows,lines,report,**kw):
            for i in range(4):
                lines[i]['text']=f'实录第{kw["job"]["episode"]}集第{i+1}句'
            return []

        def assemble(job,work,rows,lines,report,**kw):
            ep=int(job['episode'])
            self.assertIn(f'原词{ep}',job['_sound_script'][ep][0]['text'])
            self.assertIn('实录',lines[0]['text'])
            cue=dict(line=1,text=lines[0]['text'],speech_start_frame=5,speech_end_frame=30,source='unused')
            sound_spotting.plan_editorial(job,work,lines,[cue],[],100,report)
            self.assertEqual(report['editorial_sound_spots']['script_story']['incomplete'],[])
            self.assertIn('实录',lines[0]['text'])
            return dict(segments=[],subtitles=[cue],timeline_frames=100)

        with TemporaryDirectory() as folder,ExitStack() as stack:
            root=Path(folder)
            script=root/'play.txt'
            script.write_text('\n'.join(f'第{ep}集\n'+'\n'.join(f'甲：原词{ep}第{i}句' for i in range(1,7))
                                        for ep in range(11,17)),encoding='utf8')
            profile=dict(provider='model_api',protocol='chat',endpoint='https://offline.invalid',
                         model='offline',reasoningEffort='low')
            job=dict(model_root=folder,script=str(script),model_profile=profile,evidence_cache=str(root/'cache'),
                     _script_scope=('12','13','14','15'),sfx_candidates=[dict(path='unavailable.wav')])
            for name,value in [('planner.local_env',{}),('planner.visual',[]),('picture_join.observe_sources',None),
                               ('dialogue_prosody.annotate',None),('sound_spotting.model_can_use_gpu',False),
                               ('sound_spotting._request',[])]:
                stack.enter_context(patch(name,return_value=value))
            stack.enter_context(patch('cut_decisions.decisions',select))
            stack.enter_context(patch('cut_decisions.assemble',assemble))
            # Exercise the legacy window implementation explicitly. The current
            # planner coalesces these decisions, covered by test_api_episode.
            stack.enter_context(patch('api_episode.begin',side_effect=lambda job,*args:job))
            stack.enter_context(patch('api_overview.run',return_value={}))
            stack.enter_context(patch.object(local_evidence.model_transport,'request',fake_transport))
            validate=stack.enter_context(patch.object(local_evidence.model_transport,'validate_cached_access'))
            for ep in ('12','13'):
                result=planner.plan(dict(job,episode=ep),root/ep,source_rows=[])
                self.assertEqual(result['subtitles'][0]['text'],f'实录第{ep}集第1句')
            links=[p for name,p in paid if name=='script_links']
            self.assertEqual(len(links),3)  # Two repeated windows reached the existing authorized cache.
            self.assertGreaterEqual(validate.call_count,4)
            self.assertTrue(all('实录' not in text and '原词11' not in text and '原词16' not in text for text in links))
            for name in ('story_focus','story_contrast'):
                texts=[p for schema,p in paid if schema==name]
                self.assertEqual(len(texts),2)
                for ep,p in zip((12,13),texts):
                    self.assertIn(f'实录第{ep}集第4句',p)
                    self.assertNotIn(f'原词{ep}第4句',p)

            # Same original request, but revoked access must still fail on a cache hit.
            nearby={}
            _,nearby[12]=planner.get_dialogue(script,'12',True,neighbors=nearby,scope=job['_script_scope'])
            validate.side_effect=RuntimeError('revoked')
            with local_evidence.task_model(dict(job,episode='12'),root/'12',False) as send:
                with self.assertRaisesRegex(RuntimeError,'revoked'):
                    read_story(send,nearby,12,{})

    def test_no_neighbor_crosses_a_gap_or_disappears_into_a_larger_cached_context(self):
        script={n:[dict(speaker='甲',text=f'材料{n}')] for n in range(9,16)}
        for scope,allowed in [(('11','12','14'),[11,12]),(('11','12','13'),[11,12,13]),
                              (('11','13'),[12]),((),[12]),('12',[12])]:
            seen=[]
            def send(route,payload):
                seen.append(request_parts(payload))
                return answer()
            info={}
            read_story(send,script,12,info,scope=scope)
            self.assertEqual(info['episodes'],allowed)
            for _,text in seen:
                for n in script.keys()-set(allowed):
                    self.assertNotIn(f'材料{n}',text)

    def test_api_without_explicit_scope_cannot_send_a_neighbor_from_a_stale_snapshot(self):
        calls=[]
        def send(route,payload):
            calls.append(request_parts(payload))
            return answer()
        script={1:[dict(speaker='乙',text='其他集的内容')],2:[dict(speaker='甲',text='本集台词')]}
        job=dict(episode='2',model_root='.',model_profile={'provider':'model_api'},
                 _sound_script=script,sfx_candidates=[dict(path='unavailable.wav')])
        cue=dict(line=1,text='本集台词',speech_start_frame=10,speech_end_frame=30,source='unused')
        with (patch('sound_spotting.task_model',return_value=nullcontext(send)),
              patch('sound_spotting.model_can_use_gpu',return_value=False),
              patch('sound_spotting._request',return_value=[])):
            sound_spotting.plan_editorial(job,Path('.'),script[2],[cue],[],50,{})
        self.assertEqual([key for key,_ in calls],['story_focus'])
        self.assertNotIn('其他集的内容',calls[0][1])


class ConfirmActualDialogue(unittest.TestCase):
    def setUp(self):
        self.source={1:[dict(speaker='部门经理',text='我今天替他承担欠款五万'),
                        dict(speaker='助理',text='马上登记')],
                     2:[dict(speaker='助理',text='他根本没有还钱')]}

    def model(self,route,payload):
        name,text=request_parts(payload)
        if name=='script_links':
            return answer([dict(a_now='没有还钱',b_then='承担欠款',c_link='承诺承担后反悔',d_type='反悔')])
        if name=='story_focus':
            return answer([dict(a_line=1,b_word=self.target,c_other=self.peer,d_feel='心寒',e_because='反悔')])
        return answer()

    def read(self,ep,spoken):
        self.target,self.peer=('承担欠款','没有还钱') if ep==1 else ('没有还钱','承担欠款')
        self.receipt={}
        return read_story(self.model,self.source,ep,self.receipt,spoken=spoken)

    def test_changed_keyword_context_or_ownership_cannot_import_the_original_decision(self):
        original=deepcopy(self.source)
        live=deepcopy(original[1])
        live[1]['text']='请稍等'
        live[0]['text']='嗯，我今天替他承担欠款五万啊'
        self.assertEqual(self.read(1,live)[0]['target'],'承担欠款')
        for changes in (dict(text='我今天不替他承担欠款五万'),dict(text='我今天替她承担欠款五万'),
                        dict(text='我今天替他承担欠款六万'),dict(text='要是我今天替他承担欠款五万'),
                        dict(text='我今天替他承担欠款五万吗'),dict(text='我今天替他承担欠款五万？'),
                        dict(text='我今天替他付钱'),
                        dict(speaker='助理'),dict(speaker='')):
            self.assertEqual(self.read(1,[dict(live[0],**changes),live[1]]),[],changes)
            self.assertEqual(self.receipt['changed_links'],1)
        self.assertEqual(self.read(1,[live[0],dict(live[1],text='谁来承担欠款')]),[])
        self.assertEqual(self.read(1,list(reversed(live))),[])
        self.assertEqual(self.read(2,[dict(original[2][0],text='并非他根本没有还钱')]),[])
        self.assertEqual(self.source,original)

    def test_sign_or_percentage_change_is_not_hidden_by_character_cleanup(self):
        row=self.source[1][0]
        with patch.dict(row,text='我今天替他承担欠款50%'):
            self.assertTrue(self.read(1,[row,self.source[1][1]]))
            for value in ('50','-50%','5.0%'):
                current=dict(row,text='我今天替他承担欠款'+value)
                self.assertFalse(self.read(1,[current,self.source[1][1]]))

    def test_both_endpoints_require_unique_quotes_in_the_original_and_in_the_cut(self):
        for ep,word in ((1,'承担欠款'),(2,'没有还钱')):
            with self.subTest(ep=ep):
                row=self.source[ep][0]
                with patch.dict(row,text=row['text']+'重复'+word):
                    self.assertFalse(self.read(ep,self.source[ep]))
                    self.assertEqual(self.receipt['links'],0)

    def test_cross_episode_word_keeps_its_measured_position_and_needs_the_same_performer(self):
        spoken=deepcopy(self.source[2])
        entries=self.read(2,spoken)
        self.assertEqual(entries[0]['relation'],'payoff')
        text=spoken[0]['text']
        def check(at=43,actor='助理',words=text,heard=text):
            mark=dict(frame=at,end=at+30,kind='speech',source='unused.wav',words=words,
                      char_frames=[(c,at+2*i) for i,c in enumerate(heard)])
            block=dict(line=1,scene='门口',speaker=actor,heard=words,points={'L1S1':mark})
            return anchor_story(entries,[block],[],{},spoken=spoken)
        self.assertEqual(check()[0]['frame'],43+text.index('没有还钱')*2)
        self.assertEqual(check(at=100)[0]['frame'],100+text.index('没有还钱')*2)
        self.assertFalse(check(actor='别人'))
        self.assertFalse(check(heard='他并非根本没有还钱'))
        self.assertFalse(check(words='他并非根本没有还钱',heard='他并非根本没有还钱'))


if __name__=='__main__':
    unittest.main()
