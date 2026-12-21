"""Offline episode sound contracts. Exercise the real schema with a fixed local response."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'engine')]
import api_episode
import sound_spotting as ss
from tests.test_api_episode_sound import evidence,hit,line


SPOKEN='我现在就开除你'


def proposal(key='L1S',**changes):
    return hit(key,**dict({'basis':'spoken'},**changes))


class ApiSoundProposals(unittest.TestCase):
    def plan(self,texts,hits,*,scoring=True,prepare=None,palette=(),expect_call=True,links=None,**options):
        lines=[line(text) for text in texts]
        cues,rows,dialogue=evidence(lines)
        if prepare:
            prepare(cues)
        report={}
        job=api_episode.begin(dict(model_profile=dict(provider='model_api'),model_root='offline',
                              sfx_candidates=[{}],_score_workspace=scoring,episode='3',**options),ROOT,report)
        calls=[]
        def send(route,payload):
            calls.append(payload['response_format']['json_schema']['name'])
            response=dict(hits=hits)
            if links is not None:
                response['links']=links
            return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(response)))])
        with (patch('sfx_guide.model_palette',return_value=palette),
              patch('local_evidence.task_model',return_value=nullcontext(send)),
              patch('sound_spotting.task_model',side_effect=AssertionError('unexpected second route'))):
            events=ss.plan_editorial(job,ROOT,lines,cues,[],2000,report,rows=rows,dialogue=dialogue)
        self.assertEqual(calls,['episode_sound'] if expect_call else [])
        spots=report['editorial_sound_spots']
        self.assertIs(type(spots['raw_proposals']),int)
        self.assertEqual(spots['raw_proposals'],len(hits))
        self.assertEqual(events,spots['events'])
        if expect_call:
            self.assertEqual(job['_api_episode'].sound['events'],
                             [[e['frame'],e['effect'],e['family'],e['strength']] for e in events])
        self.warnings=report.get('warnings',[])
        return spots

    def test_quiet_episode_is_not_selection_or_transport_failure(self):
        result=self.plan([SPOKEN],[])
        self.assertTrue(result['model_used'])
        self.assertEqual(result['proposal_status'],'no_hits')
        self.assertIn('未进入音效选材',result['proposal_message'])
        self.assertFalse(result['rejected'] or result['events'] or self.warnings)
        self.assertEqual(result['density_40s'][0]['proposed'],0)

    def test_unmeasured_caption_does_not_request_or_create_a_hit(self):
        def caption(cues):
            cues[:]=[dict(text=SPOKEN,evidence='caption_only',start_s=0,end_s=3)]
        result=self.plan([SPOKEN],[],prepare=caption,expect_call=False)
        self.assertEqual(result['proposal_status'],'no_candidates')
        self.assertFalse(result['model_used'] or result['events'] or result['rejected'])

    def test_shortened_proof_uses_original_evidence_and_real_native_clock(self):
        def clock(cues):
            cues[0]['timed_characters']=[(c,t,72000+t*30//25) for c,t,_ in cues[0]['timed_characters']]
        item=proposal(proof='我就开除你',asset_id='impact1')
        result=self.plan([SPOKEN],[item],prepare=clock,palette=[dict(id='impact1',family='hit')])
        event,=result['events']
        self.assertEqual((event['frame'],event['native_frame'],event['asset_id']),(37,72044,'impact1'))
        self.assertEqual((event['proof'],event['quote']),(SPOKEN,'开除'))
        self.assertEqual(result['proof_restorations'][0]['model_proof'],'我就开除你')
        self.assertEqual(result['proposal_status'],'accepted')
        self.assertFalse(result['rejected'])
        window=result['density_40s'][0]
        self.assertEqual([window[k] for k in ('proposed','confirmed','accepted')],[1,1,1])

    def test_do_not_erase_meaning_or_invent_proof(self):
        for text,proof in [(SPOKEN,'马上开除你'),(SPOKEN,'我现在就'),('我不会开除你','我开除你'),
                           ('我可能开除你','我开除你'),('我现在不开除你','我不开除你'),
                           ('我要开除你们三个','我要开除你个'),
                           ('我开除他再开除你','开除你'),('我现在就开除他','我就开除你')]:
            with self.subTest(text=text,proof=proof):
                result=self.plan([text],[proposal(proof=proof)])
                self.assertEqual(result['rejected'][0]['stage'],'speech_evidence')
                self.assertEqual(result['proposal_status'],'rejected')
                self.assertFalse(result['events'] or result.get('proof_restorations'))
                window=result['density_40s'][0]
                self.assertEqual((window['proposed'],window['rejected'],window['accepted']),(1,1,0))

    def test_missing_word_invalid_clock_and_abbreviation_with_partial_time(self):
        for index,t,native,proof in [(4,55,90055,SPOKEN),(4,37,None,SPOKEN),(4,37,90003,SPOKEN),
                                     (1,28,None,'我就开除你')]:
            def broken(cues):
                chars=cues[0]['timed_characters']
                chars[index]=(chars[index][0],t,native)
            with self.subTest(index=index,t=t,native=native):
                result=self.plan([SPOKEN],[proposal(proof=proof)],prepare=broken)
                self.assertFalse(result['events'] or result.get('proof_restorations'))
                self.assertEqual(result['proposal_status'],'rejected')

    def test_raw_hits_in_two_windows_before_id_beat_and_proof_filters(self):
        result=self.plan([SPOKEN]*12,[proposal(),proposal('unknown'),proposal('L11S',beat='unknown'),
                                      proposal('L12S',proof='决定开除你')])
        self.assertEqual([r['stage'] for r in result['rejected']],['candidate','candidate','speech_evidence'])
        self.assertEqual([r['frame'] for r in result['rejected']],[None,1025,1125])
        self.assertEqual([(w['proposed'],w['rejected'],w['accepted']) for w in result['density_40s']],
                         [(1,0,1),(2,2,0)])
        self.assertEqual([e['id'] for e in result['events']],['L1S'])
        self.assertNotIn('proof_restorations',result)

    def test_grounding_editorial_and_duplicate_are_distinct(self):
        result=self.plan([SPOKEN]*4,[proposal(),proposal(),proposal('L2S',basis='entry'),
                                     proposal('L3S',cue='reaction_turn/whoosh')])
        self.assertCountEqual([r['stage'] for r in result['rejected']],['grounding','editorial','deduplication'])
        self.assertEqual(len(result['events']),1)
        window=result['density_40s'][0]
        self.assertEqual([window[k] for k in ('proposed','confirmed','rejected','accepted')],[4,3,3,1])

    def test_automatic_edit_retains_strict_literal_proof_and_counts_once(self):
        result=self.plan([SPOKEN]*2,[hit('L1S1'),hit('L2S1',proof='我就开除你')],scoring=False)
        self.assertEqual([e['frame'] for e in result['events']],[37])
        self.assertEqual(result['rejected'][0]['stage'],'speech_evidence')
        self.assertEqual(result['density_40s'][0]['proposed'],2)

    def test_a_story_link_is_not_an_api_hit_or_an_empty_plan(self):
        spoken='这个名额我让给你'
        script={3:[line(spoken)],4:[line('名额原来是他让出来的','新人')]}
        links=[dict(id='L1S1',q='我让给你',ep=4,peer='他让出来的',feel='伏笔')]
        result=self.plan([spoken],[],scoring=False,links=links,_sound_script=script,_script_scope=('3','4'))
        self.assertEqual(result['proposal_status'],'accepted')
        self.assertEqual(result['raw_proposals'],0)
        self.assertEqual(result['events'][0]['script_link']['other_episode'],4)

    def test_clipped_rationale_preserves_proposal_frame(self):
        receipt={}
        item=proposal(r='施'*ss.REASON_CHARS)
        self.assertFalse(ss._complete_hits([item],receipt,{'L1S':dict(frame=25)}))
        decline,=receipt['rejected']
        self.assertEqual((decline['stage'],decline['frame']),('rationale',25))


class ScoreVisualEvidence(unittest.TestCase):
    def judge(self,quote,proof,seen,*,basis='held_up',compare=True,change=True,speech=()):
        mark=dict(frame=120,native_frame=36144,kind='picture',image=dict(path='fixture.mov'),
                  line=0,seen=seen,comparison=compare,nearby_spoken=[],
                  visual_change=dict(mean=25 if change else 1,area=.19 if change else .001))
        item=proposal('F00120V',cue='clue_ding/ding' if quote else 'inner_drop/drop',
                      basis=basis,q=quote,proof=proof,r='首次可见的变化。')
        self.rejected=[]
        proposals=ss._accept_score({'F00120V':mark},[item],self.rejected)
        return ss._distinct_events(proposals,self.rejected,speech=speech)

    def test_colour_alias_requires_same_colour_object_and_real_display(self):
        result=self.judge('红围巾','女孩展开红色围巾','双手展开红色围巾')
        self.assertEqual([(e['quote'],e['native_frame']) for e in result],[('红围巾',36144)])
        for seen in ('双手展开蓝色围巾','展开红衣物','红色围巾仍在身上','没有展开红色围巾'):
            self.assertFalse(self.judge('红围巾','女孩展开红色围巾',seen))
        self.assertFalse(self.judge('红围巾','女孩展开红色围巾','展开红色围巾',compare=False))
        self.assertFalse(self.judge('红围巾','女孩展开红色围巾','展开红色围巾',change=False))
        self.assertFalse(self.judge('红围巾','女孩展开红色围巾','展开红色围巾',basis='spoken'))

    def test_container_design_contents_and_display_are_independently_required(self):
        proof='F00100V桌前空着，F00120V双手端一只蓝底金边盛粥撒葱花的大碗入画'
        q='蓝底金边粥碗'
        result=self.judge(q,proof,'端蓝底金边大碗，碗里盛粥')
        self.assertEqual([e['frame'] for e in result],[120])
        for seen in ('端蓝底红边大碗，碗里盛粥','端蓝底金边大碗，碗中盛汤',
                     '端蓝底金边大碗，旁边一盆盛粥','端蓝底金边杯，杯中盛粥'):
            self.assertFalse(self.judge(q,proof,seen))
        self.assertFalse(self.judge(q,'双手端蓝底金边大碗，碗里盛粥','端蓝底金边大碗碗里盛粥'))

    def test_another_frame_cannot_lend_its_object_or_reaction(self):
        self.assertFalse(self.judge('红围巾','F00100V展开红色围巾，F00120V转向门口','女孩展开红色围巾'))
        self.assertFalse(self.judge('','F00120V静坐，F00132V眼泪滑落','男子落泪',basis='reaction'))
        self.assertFalse(self.judge('','左图落泪，右图静坐','男子落泪',basis='reaction'))

    def test_visible_tears_still_need_both_views_and_clear_space_before_speech(self):
        def tears(seen,**kwargs):
            return self.judge('','右图老人眼泪滑落',seen,basis='reaction',**kwargs)
        self.assertEqual([e['native_frame'] for e in tears('老人边说边落泪')],[36144])
        self.assertFalse(tears('老人坐在窗前'))
        self.assertFalse(tears('老人没有落泪'))
        self.assertFalse(tears('老人落泪',speech=[dict(frame=124,end=145)]))
        self.assertIn('字头',self.rejected[0]['reason'])


if __name__=='__main__':
    unittest.main()
