"""Provider access, mode and scope are tested with no server and no credentials."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock,patch
import json

from PIL import Image

from tests.test_story_review_v4 import original,verdict
from tests.test_interior_edit import fixture
import model_transport
import performance_edit as perf
import shot_cache
import story_edit as story


def result(value):
    return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(value)))])


class ScopedEvidence(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work=Path(tmp.name)
        self.profile=dict(provider='model_api',protocol='synthetic',endpoint='offline',model='one')
        self.job=dict(model_profile=self.profile,model_root=tmp.name,ffmpeg='offline',
                      evidence_cache=self.work/'evidence'/'source-v1',episode=3)
        self.access=self.enterContext(patch.object(model_transport,'validate_cached_access'))
        self.request=Mock()
        self.opened=self.enterContext(patch.object(story,'open_story_model',return_value=self.request))
        self.enterContext(patch.object(story,'strip_frames',return_value=Image.new('RGB',(576,208))))

    def picture(self,**changes):
        return story.compose_picture(dict(self.job,**changes),self.work,*original(),dict(warnings=[]))

    def silent(self,**changes):
        row=dict(path='unused',fps=25,cache=self.work,units=[],visual={},n=50)
        report=dict(warnings=[])
        with patch.object(story,'shot_bounds',return_value=[0,50]):
            story.anchor_actions(dict(self.job,**changes),self.work,[row],
                                 [dict(line=1,row=dict(path='talking'))],[dict(action_before='打开信封')],report)
        return report

    def test_reaction_scope_and_revocation(self):
        self.request.return_value=result(verdict())
        for change in ({},{},dict(analysis_mode='thorough'),dict(analysis_mode='ultra'),
                       dict(_script_scope=[3,4]),dict(_script_scope=[4,3])):
            self.assertEqual(len(self.picture(**change)),3)
        self.assertEqual(self.request.call_count,4)
        self.assertEqual(self.access.call_count,2)
        self.assertFalse(self.opened.call_args.args[1]['evidence_cache'])
        self.access.side_effect=model_transport.ModelApiError('revoked')
        with self.assertRaises(model_transport.ModelApiError):
            self.picture()
        self.assertEqual(self.request.call_count,4)

    def test_partial_unknown_or_modified_reaction_gets_no_hit(self):
        self.request.side_effect=[result(verdict(note='字'*239+'。')),result(verdict(axis='uncertain')),
                                  result(verdict()),result(verdict())]
        self.assertEqual(len(self.picture()),1)
        self.assertEqual(len(self.picture()),1)
        self.assertEqual(len(self.picture()),3)
        path=next(self.work.glob('reaction_*.json'))
        stored=json.loads(path.read_text(encoding='utf8'))
        stored['decision']['note']='合同已签'
        path.write_text(json.dumps(stored),encoding='utf8')
        self.assertEqual(len(self.picture()),3)
        self.assertEqual(self.request.call_count,4)
        self.access.assert_not_called()

    def test_api_accepts_complete_note_at_old_local_budget_and_rejects_explicit_cutoff(self):
        note='合同'+'细'*189+'。'
        self.request.return_value=result(verdict(note=note))
        self.assertEqual(len(self.picture()),3)
        self.assertEqual(len(self.picture()),3)
        self.assertEqual(self.request.call_count,1)
        payload=self.request.call_args.args[1]
        self.assertEqual(payload['response_format']['json_schema']['schema']['properties']['note']['maxLength'],240)
        self.request.return_value=dict(result(verdict(note=note)),usage=dict(completion_tokens=payload['max_tokens']))
        self.assertEqual(len(self.picture(analysis_mode='thorough')),3)
        self.assertEqual(len(self.picture(analysis_mode='thorough')),3)
        self.assertEqual(self.request.call_count,2)
        self.request.return_value=dict(result(verdict(note=note)),stop_reason='max_tokens')
        self.assertEqual(len(self.picture(analysis_mode='ultra')),1)
        self.assertEqual(len(self.picture(analysis_mode='ultra')),1)
        self.assertEqual(self.request.call_count,4)

    def test_action_scope_model_and_grant(self):
        self.request.return_value=result(dict(shot=1,line=1,note='打开信封'))
        for change in ({},{},dict(model_profile=dict(self.profile,model='two')),dict(_script_scope=[3,5])):
            self.assertEqual(self.silent(**change)['action_placements'][0]['source_frames'],(0,50))
        self.assertEqual(self.request.call_count,3)
        self.access.assert_called_once_with(self.work,self.profile)
        self.access.side_effect=model_transport.ModelApiError('revoked')
        with self.assertRaises(model_transport.ModelApiError):
            self.silent()

    def test_action_fields_not_reused(self):
        self.request.side_effect=[result(dict(shot=0,line=0,note='不确定')),
                                  result(dict(shot=1,line=1,note='字'*50)),
                                  result(dict(shot=1,line=1,note='打开信封'))]
        self.assertFalse(self.silent()['action_placements'])
        self.assertFalse(self.silent()['action_placements'])
        self.assertTrue(self.silent()['action_placements'])
        self.assertEqual(self.request.call_count,3)
        self.access.assert_not_called()
        self.assertFalse(shot_cache.action(dict(note='字'*22,observed=['字'*22],line=1,
                                                role='match',shot=1,end_shot=1),False,[(0,50)],{1:'拿书'}))

    def test_local_object_cache_keeps_scope_and_does_not_reuse_unknown_states(self):
        scan,_,_,_=fixture()
        scan.row['hash']='source-hash'
        v=dict(a_object='信封',b_observed='合住又打开',c_end_a='open',d_end_b='closed',
               e_start_c='open',f_place='same',g_rest='resting')
        job=dict(self.job,model_profile={'label':'offline'})
        self.request.side_effect=[result(dict(v,g_rest='unclear')),result(v),result(v)]
        with patch('local_evidence.model_identity',side_effect=lambda p,a,*,job:job.get('analysis_mode')):
            def check(task):
                return perf._choose_bridge(task,self.work,scan,[(1,10),(10,20),(20,33)],'打开信封',dict(warnings=[]))
            self.assertFalse(check(job))
            self.assertTrue(check(job))
            self.assertTrue(check(job))
            self.assertTrue(check(dict(job,analysis_mode='thorough')))
        self.assertEqual(self.request.call_count,3)
        self.access.assert_called_once_with(self.work,job['model_profile'])
