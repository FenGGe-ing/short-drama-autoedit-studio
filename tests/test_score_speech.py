"""Speech worker lifetime, cache and safe-stop checks without loading speech weights."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import local_evidence as le
import score_speech as worker
from native.state import CancelledError


class SpeechWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp=Path(self.enterContext(TemporaryDirectory()))/'独立识别 1'
        self.temp.mkdir()
        self.cache=self.temp/'证据'
        self.cache.mkdir()
        self.row=dict(wav=self.cache/'source.wav',cache=self.cache,duration=2.,path='a/sample.wav')
        self.units=[['好',.6,.93]]
        self.job=dict(id='test',model_profile=dict(key='do-not-transfer'),_score_workspace=True)
        self.parse=worker.isolated(self.job,self.temp)

    def save(self):
        le._save_speech(self.cache/'speech_v1.json',self.units,le._speech_models(self.temp))

    def test_duplicate_and_cached_rows_do_not_launch_again(self):
        other=dict(self.row)
        with patch.object(worker,'_run',side_effect=lambda *a:self.save()) as child:
            le.speech([self.row,other],self.temp,transcriber=self.parse)
            self.assertEqual(len(child.call_args.args[2]),1)
            le.speech([other],self.temp,transcriber=self.parse)
            child.assert_called_once()
        self.assertEqual(other['units'],self.units)
        self.assertEqual(self.row['units'],self.units)

    def test_real_child_can_read_matching_cache_without_loading_a_model(self):
        self.save()
        worker._run(self.job,self.temp,[self.row],self.temp)
        self.assertEqual(le._speech_units(self.row,le._speech_models(self.temp)),self.units)

    def test_bad_result_or_failed_start_falls_back_without_trusting_unverified_output(self):
        for fault in [None,OSError('cannot start')]:
            with self.subTest(fault=fault),patch.object(worker,'_run',side_effect=fault),\
                    patch.object(le,'recognize',side_effect=lambda rows,*a,**kw:rows[0].update(units=self.units)) as fallback:
                self.parse([self.row],self.temp)
                fallback.assert_called_once()
                self.assertEqual(self.row.pop('units'),self.units)

    def test_fallback_respects_explicit_cpu(self):
        with patch.object(worker,'_run',side_effect=AssertionError),patch.object(le,'recognize') as fallback:
            self.parse([self.row],self.temp,force_cpu=True)
            fallback.assert_called_once_with([self.row],self.temp,force_cpu=True)

    def test_preexisting_cancel_does_not_start_child(self):
        (self.temp/'cancel.requested').touch()
        with patch.object(worker.subprocess,'Popen',side_effect=AssertionError),\
                patch.object(le,'recognize',side_effect=AssertionError),self.assertRaises(CancelledError):
            self.parse([self.row],self.temp)

    def test_pending_cancel_ends_owned_child_and_does_not_start_fallback(self):
        child=Mock(returncode=None)
        child.communicate.side_effect=subprocess.TimeoutExpired('asr',.5)
        child.poll.return_value=None
        with patch.object(worker.subprocess,'Popen') as constructor, \
                patch.object(worker,'check_cancel',side_effect=[None,CancelledError('stop')]),\
                patch.object(le,'recognize',side_effect=AssertionError):
            constructor.return_value.__enter__.return_value=child
            with self.assertRaises(CancelledError):
                self.parse([self.row],self.temp)
        child.terminate.assert_called_once()
        child.wait.assert_called_once()
        packet=json.loads(child.communicate.call_args.kwargs['input'])
        self.assertEqual(set(packet),{'items','root'})
        self.assertEqual(set(packet['items'][0]),{'name','duration','cache'})
        self.assertNotIn('do-not-transfer',str(packet))
        self.assertEqual(constructor.call_args.kwargs['env']['HF_HUB_OFFLINE'],'1')
        self.assertEqual(constructor.call_args.kwargs['creationflags'],getattr(subprocess,'CREATE_NO_WINDOW',0))

    def test_no_child_when_source_does_not_follow_cache_contract(self):
        with patch.object(worker,'_run',side_effect=AssertionError),patch.object(le,'recognize') as fallback:
            self.parse([dict(self.row,wav=self.temp/'external.wav')],self.temp)
            fallback.assert_called_once()
