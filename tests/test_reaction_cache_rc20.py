"""Complete local cutaway receipts. Synthetic strips and text-only host doubles."""
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from tests.test_story_review_v4 import base, cue, original, take, turn, verdict
from tests.test_shot_cache_v4 import result
import local_evidence as evidence
import model_policy
import reaction_cache
import shot_cache
import story_edit as story


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class LocalCutaways(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, XIAOZHI_AUTOEDIT_DEVICE='auto'))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        model = self.root/'autoedit'/'qwen4'
        profile = dict(server=str(model/'runtime'/'llama-server.exe'),
                       model=str(model/'models'/model_policy._MODEL),
                       projection=str(model/'models'/'mmproj-F16.gguf'),
                       arguments=['--ple', '../models/'+model_policy._SHARD])
        self.job = dict(model_profile=profile, model_root=str(model.parent), ffmpeg='reader',
                        evidence_cache=str(self.root/'evidence'/'source-v1'),
                        analysis_mode='thorough', episode=2, _script_scope=('2','3'))
        model_policy.configure_job(self.job)
        self.model_revision = 'A'
        def identity(root, profile=None, *, job):
            return [self.model_revision, model_policy.cache_scope(job)]
        self.enterContext(patch.object(evidence,'model_identity',side_effect=identity))
        self.states = {}
        self.enterContext(patch.object(evidence,'file_state',side_effect=self.states.__getitem__))
        self.decoder = self.enterContext(patch.object(evidence,'asset_identity',return_value=['reader',1]))
        self.strip = self.enterContext(patch.object(story,'strip_frames',return_value=Image.new('RGB',(576,208))))
        self.send = Mock(return_value=result(verdict()))
        self.real_open = story.open_story_model
        self.opened = self.enterContext(patch.object(story,'open_story_model',return_value=self.send))
        self.log = self.enterContext(redirect_stdout(StringIO()))
        self.output = {}

    def bind(self,row):
        name = row['path']
        state = self.states.setdefault(name, (101,202,303))
        row.update(hash=digest(name),source_state=state)
        if row.get('picture_evidence'):
            row['picture_evidence']['_source_key'] = row['hash']
        return row

    def work(self,name):
        path = self.root/name
        path.mkdir(exist_ok=True)
        return path

    def compose(self,name='one', *, modify=None, **changes):
        case = original()
        self.bind(case[0][0])
        if modify:
            modify(case[0][0])
        self.output = dict(warnings=[])
        return story.compose_picture(dict(self.job,**changes),self.work(name),*case,self.output)

    def test_repeat_rebuilds_same_board_but_does_not_reopen_model(self):
        cuts = self.compose()
        self.assertEqual(len(cuts),3)
        self.assertEqual(self.output['picture_cache']['miss'],1)
        first = deepcopy(self.output['picture_candidates'])
        self.assertFalse(self.opened.call_args.args[1]['evidence_cache'])
        payload = self.send.call_args.args[1]
        self.assertEqual(payload['max_tokens'],480)
        self.assertEqual(model_policy.prepare_request(self.job['model_profile'],payload)['max_tokens'],1312)
        for work,kind in [('one','work'), ('two','shared'), ('two','work')]:
            self.assertEqual(self.compose(work,_script_scope=['3','2']),cuts)
            self.assertEqual(self.output['picture_candidates'],first)
            self.assertEqual(self.output['picture_model_checks'],1)
            stats = self.output['picture_cache']
            self.assertEqual(stats[kind],1)
            self.assertGreaterEqual(stats['lookup_s'],0.)
            self.assertEqual(stats['request_s'],0.)
        self.assertEqual(self.send.call_count,1)
        self.assertEqual(self.opened.call_count,1)
        self.assertEqual(self.strip.call_count,4*4)
        self.assertEqual(self.log.getvalue().count('已复用'),3)
        self.assertNotIn('合同', self.log.getvalue())
        receipt = next((self.root/'evidence'/reaction_cache.REVISION).glob('*.json'))
        self.assertEqual(set(json.loads(receipt.read_text(encoding='utf8'))), {'decision','sha256'})

    def test_receipts_are_not_a_license_to_skip_editorial_rechecks(self):
        self.compose()
        with patch.object(story.review,'verify_return',return_value='原声无法接回') as guard:
            self.assertEqual(len(self.compose('two')),1)
            guard.assert_called_once()
        self.send.assert_called_once()
        with patch.object(story.review,'verify_cues',return_value='字幕已变动'):
            self.assertEqual(len(self.compose('three')),1)
            self.assertEqual(self.output['picture_model_checks'],0)
        with patch.object(story,'_grounded_picture',return_value=False):
            self.assertEqual(len(self.compose('four')),1)
            self.assertEqual(self.send.call_count,2)
            self.assertFalse(list(self.work('four').glob('reaction_*.json')))

    def turns(self,count):
        items=[]
        case=([],[],[],[],[])
        for i in range(count):
            row=self.bind(take('angle'+str(i)))
            cut=base(row,i*4)
            g,b=turn(row,i+1,i*4)
            [item]=story.shot_candidates([cut],[row],[g],[b],{})
            items.append((i,*item[1:]))
            for seq,x in zip(case,(row,g,cut,cue(row,b,.8,1.48),b)):
                seq.append(x)
        return case,items

    def test_unreadable_first_board_does_not_suppress_the_next_or_restart_a_failed_client(self):
        case,items=self.turns(2)
        with patch.object(story,'shot_candidates',return_value=items), \
             patch('shot_suggestions.suggestions',return_value=[]):
            self.strip.side_effect=[OSError('bad strip')]+[self.strip.return_value]*4
            report=dict(warnings=[])
            story.compose_picture(self.job,self.work('a'),*case,report)
            self.assertEqual(len(report['warnings']),1)
            self.assertEqual(report['picture_model_checks'],2)
            self.assertEqual(len(report['picture_edits']),1)
            self.strip.side_effect=None
            self.opened.reset_mock()
            self.opened.side_effect=RuntimeError('client unavailable')
            report=dict(warnings=[])
            story.compose_picture(dict(self.job,evidence_cache=None),self.work('b'),*case,report)
            self.opened.assert_called_once()
            self.assertEqual(report['picture_model_checks'],1)
            self.assertFalse(report['picture_edits'])

    def test_real_task_model_prepares_only_once_and_warm_batch_spends_same_slots(self):
        case,items=self.turns(8)
        self.opened.side_effect=self.real_open
        self.send.return_value=result(verdict(original='protect',choice='keep'))
        with patch.object(story,'shot_candidates',return_value=items), \
             patch('shot_suggestions.suggestions',return_value=[]), \
             patch.object(evidence,'vision_session',return_value=nullcontext(self.send)) as session:
            for name,kind in [('cold','miss'),('warm','shared')]:
                report=dict(warnings=[])
                out=story.compose_picture(self.job,self.work(name),*case,report)
                self.assertEqual(out,case[2])
                self.assertFalse(report['warnings'])
                self.assertEqual(report['picture_model_checks'],7)
                self.assertEqual(len(report['picture_budget_skipped']),1)
                self.assertEqual(report['picture_cache'][kind],7)
            session.assert_called_once()
            self.assertEqual(self.send.call_count,7)
            for call in self.send.call_args_list:
                payload=call.args[1]
                self.assertEqual((payload['max_tokens'],payload['reasoning_budget_tokens']),(1312,768))
                self.assertEqual(model_policy.schema_name(payload),'picture_cutaway')

    def test_model_scope_episode_mode_decoder_request_and_frame_changes(self):
        self.compose()
        self.compose(episode=3)
        self.compose(_script_scope=['2'])
        self.compose(analysis_mode='balanced')
        self.compose(_planning_cpu=True)
        self.model_revision='B'
        self.compose()
        self.decoder.return_value=['reader',2]
        self.compose()
        self.strip.return_value=Image.new('RGB',(576,208),'white')
        self.compose()
        with patch.object(shot_cache,'PICTURE_NOTE_LIMIT',216):
            self.compose()
        with patch.object(reaction_cache,'REVISION','other-revision'):
            self.compose()
        self.assertEqual(self.send.call_count,10)

    def test_every_consulted_source_and_time_base_is_bound(self):
        # Hold prompt and synthetic strips fixed. Change one piece of provenance at a time.
        rows = {x:self.bind(dict(path=x,n=100,fps=25)) for x in 'abcde'}
        def view(name):
            return dict(path=name,source_in_s=0.,source_out_s=1.,record_start_s=0.,record_length_frames=25)
        beat = dict(listener=view('e'),scene='大厅',speaker='甲',previous_speaker='',prior='',
                    heard='合同',text='合同',next_speaker='',following='',source_relation='同场')
        inputs = view('b'),view('c'),beat,view('a'),view('d')
        def run():
            return reaction_cache.decide(self.job,self.work('bound'),rows,
                evidence.model_identity('',job=self.job),inputs,story._picture_payload,
                lambda:self.send,story._reusable_picture,{})
        self.assertEqual(run(),run())
        self.assertEqual(self.send.call_count,1)
        for i,path in enumerate(rows,2):
            rows[path]['hash'] = digest('new'+path)
            run()
            self.assertEqual(self.send.call_count,i)
        rows['a']['fps'] = 50
        run()
        rows['b']['n'] += 1
        run()
        rows['c']['source_state'] = self.states['c'] = (101,205,303)
        run()
        inputs[0]['record_start_s'] += .04
        run()
        self.assertEqual(self.send.call_count,10)

    def test_no_reuse_if_incomplete_source_or_job_disallows_sharing(self):
        self.compose()
        for field in ('hash','source_state'):
            for _ in range(2):
                self.compose(modify=lambda row:row.pop(field))
                self.assertEqual(self.output['picture_cache']['bypass'],1)
        self.compose('custom1',model_profile_file='private')
        self.compose('custom2',model_profile_file='private')
        self.compose('disabled',evidence_cache=None)
        self.assertEqual(self.send.call_count,8)

    def test_changed_while_building_or_sending_never_commits(self):
        def during_read(*args):
            self.states['first']=(101,202,304)
            return self.strip.return_value
        self.strip.side_effect=during_read
        self.assertEqual(len(self.compose()),1)
        self.assertTrue(self.output['warnings'])
        self.send.assert_not_called()
        self.strip.side_effect=None
        def during_send(*args):
            self.states['first']=(101,202,305)
            return result(verdict())
        self.send.side_effect=during_send
        self.assertEqual(len(self.compose()),1)
        self.assertTrue(self.output['warnings'])
        self.assertFalse(list(self.root.rglob('*.json')))
        self.send.side_effect=None
        self.assertEqual(len(self.compose()),3)
        self.assertEqual(self.send.call_count,2)

    def test_change_during_cache_read_or_model_call_fails_closed(self):
        self.compose()
        restore=shot_cache.restore
        def race(*args):
            value=restore(*args)
            self.states['first']=(101,202,304)
            return value
        with patch.object(shot_cache,'restore',side_effect=race):
            self.assertEqual(len(self.compose('new')),1)
            self.assertTrue(self.output['warnings'])
            self.assertFalse(list(self.work('new').glob('reaction_*.json')))
        self.send.assert_called_once()
        def replace_model(*args):
            self.model_revision='another'
            return result(verdict())
        self.send.side_effect=replace_model
        self.assertEqual(len(self.compose('new')),1)
        self.assertTrue(self.output['warnings'])
        self.assertFalse(list(self.work('new').glob('reaction_*.json')))

    def test_old_or_damaged_work_record_cannot_fall_through_to_shared(self):
        with patch.object(story,'_picture_payload',wraps=story._picture_payload) as build:
            self.compose()
        _,cut,clip,beat,before,after=build.call_args.args
        old_key=json.dumps([9,shot_cache.PICTURE_NOTE_LIMIT,evidence.model_identity('',job=self.job),
                            digest('first'),digest('first'),None,cut,clip,before,after,beat],
                           sort_keys=True,ensure_ascii=False)
        work=self.work('one')
        receipt=next(work.glob('reaction_*.json'))
        legacy=work/('reaction_'+digest(old_key)[:20]+'.json')
        self.assertNotEqual(receipt,legacy)
        shot_cache.store(legacy,verdict(choice='keep'),shot_cache.picture)
        receipt.write_text('{}',encoding='utf8')
        self.assertEqual(len(self.compose()),3)
        self.assertEqual(self.send.call_count,2)
        shared=next((self.root/'evidence'/reaction_cache.REVISION).glob('*.json'))
        # A good signature at a different path is not valid in this namespace.
        shared.write_bytes(receipt.read_bytes())
        self.compose('two')
        self.assertEqual(self.send.call_count,3)
        for i,bad in enumerate((verdict(choice='keep',axis='invented'),verdict(cause='未来'),
                                verdict(axis='uncertain'),verdict(note='字'*240))):
            shot_cache.store(shared,bad,lambda v:True)
            self.compose('other'+str(i))
            self.assertEqual(self.send.call_count,4+i)

    def test_unfinished_or_unfounded_verdict_never_reused(self):
        for case in (dict(result(verdict()),stop_reason='max_tokens'),
                     dict(result(verdict()),usage=dict(completion_tokens=1312)),
                     result(verdict(note='字'*239+'。')),result(verdict(timing='uncertain')),
                     result(verdict(cause='未听到')),result(verdict(axis='crossed'))):
            self.send.return_value=case
            with self.subTest(count=self.send.call_count):
                self.assertEqual(len(self.compose()),1)
                self.assertFalse(list(self.root.rglob('*.json')))
        self.send.return_value=result(verdict(original='protect',choice='keep'))
        self.assertEqual(len(self.compose()),1)
        self.assertEqual(len(self.compose('two')),1)
        self.assertEqual(self.output['picture_cache']['shared'],1)
        self.assertEqual(self.send.call_count,7)

    def test_locked_caches_never_trigger_extra_inference_or_change_result(self):
        with patch.object(evidence,'cache_path',side_effect=PermissionError('locked')), \
             patch.object(shot_cache,'save',side_effect=PermissionError('locked')):
            self.assertEqual(len(self.compose()),3)
        self.send.assert_called_once()
        self.assertFalse(self.output['warnings'])

    def test_cancelled_job_cannot_reuse_a_receipt(self):
        from native.state import CancelledError
        self.compose()
        path=self.root/'cancel.requested'
        path.touch()
        with self.assertRaises(CancelledError):
            self.compose('other',_cancel_file=str(path))
        self.send.assert_called_once()
