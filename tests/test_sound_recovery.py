"""One slow local request must not silence the remaining scenes."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from native.state import CancelledError
from sound_spotting import plan_editorial


class SoundRecoveryTests(unittest.TestCase):
    def run_windows(self,fail,remote=False,script=False):
        self.calls=[]
        self.sessions=[]
        @contextmanager
        def server(*args):
            index=len(self.sessions)
            self.sessions.append('active')
            def reply(route,payload):
                schema=payload['response_format']['json_schema']['name']
                if schema.startswith(('story_','script_')):
                    line=schema
                else:
                    block=json.loads(payload['messages'][0]['content'][0]['text'].split('\n')[-1])
                    line=block['active'][0]['line']
                self.calls.append((index,line))
                if fail:
                    error=fail.pop(0)
                    if error:
                        raise error
                return {'choices':[{'message':{'content':'{"hits":[],"beats":[]}'}}]}
            try:
                yield reply
            except BaseException:
                self.sessions[index]='error'
                raise
            else:
                self.sessions[index]='finished'

        job=dict(model_root='.',model_profile={'provider':'model_api' if remote else 'local'},
                 sfx_candidates=[{'path':'missing.wav'}])
        lines=[dict(speaker='人',text='看海') for _ in range(14)]
        if script:
            job.update(episode='1',_sound_script={1:lines})
        cues=[dict(text='看海',line=i,speech_start_frame=i*25,speech_end_frame=i*25+12,
                   source='x',source_seconds=[i,i+.48]) for i in range(1,len(lines)+1)]
        self.report={}
        with patch('sound_spotting.task_model',server):
            plan_editorial(job,Path('.'),lines,cues,[],400,self.report)
        return self.report['editorial_sound_spots']

    def test_retry_exact_local_window_after_closing_busy_session(self):
        receipt=self.run_windows([None,TimeoutError('timeout')])
        self.assertEqual(self.calls,[(0,1),(0,7),(1,7),(1,13)])
        self.assertEqual(self.sessions,['error','finished'])
        self.assertNotIn('unavailable_blocks',receipt)
        self.assertNotIn('reason',receipt)
        self.assertEqual(receipt['timeout_retry'],'sound_spots')
        self.assertEqual(sum(x['speech_candidates'] for x in receipt['density_40s']),14)

    def test_persistent_timeout_releases_session_and_next_window_still_runs(self):
        receipt=self.run_windows([None,TimeoutError('timeout'),TimeoutError('timeout')])
        self.assertEqual(self.calls,[(0,1),(0,7),(1,7),(2,13)])
        self.assertEqual(self.sessions,['error','error','finished'])
        self.assertEqual(receipt['unavailable_blocks'],[dict(first_line=7,last_line=12,reason='timeout')])
        self.assertTrue(self.report['warnings'])
        self.assertTrue(receipt['model_used'])

    def test_remote_request_is_not_repeated(self):
        receipt=self.run_windows([TimeoutError('timeout')],remote=True)
        self.assertEqual(self.calls,[(0,1)])
        self.assertEqual(receipt['unavailable_blocks'][0]['last_line'],14)
        self.assertFalse(receipt['model_used'])

    def test_cancel_is_not_a_retryable_timeout(self):
        with self.assertRaises(CancelledError):
            self.run_windows([CancelledError('stop')])
        self.assertEqual(self.calls,[(0,1)])

    def test_failed_optional_script_backend_does_not_silence_picture_windows(self):
        for error in (ConnectionResetError('disconnected'), RuntimeError('server stopped')):
            log=self.run_windows([error],script=True)
            self.assertEqual(self.calls,[(0,'story_focus'),(1,1),(1,7),(1,13)])
            self.assertEqual(self.sessions,['error','finished'])
            self.assertNotIn('unavailable_blocks',log)
            self.assertTrue(log['script_story']['incomplete'])
            self.assertTrue(self.report['warnings'])

    def test_timeout_and_cancel_do_not_launch_a_followup_remote_request(self):
        log=self.run_windows([TimeoutError('request timed out')],script=True,remote=True)
        self.assertEqual(self.calls,[(0,'story_focus')])
        self.assertFalse(log['model_used'])
        self.assertTrue(log['unavailable_blocks'])
        with self.assertRaises(CancelledError):
            self.run_windows([CancelledError('stop')],script=True)
        self.assertEqual(self.calls,[(0,'story_focus')])

    def test_slow_script_can_retry_once_in_a_fresh_local_session(self):
        log=self.run_windows([TimeoutError('local')],script=True)
        self.assertEqual(self.calls[:3],[(0,'story_focus'),(1,'story_focus'),(1,'story_contrast')])
        self.assertEqual(self.sessions,['error','finished'])
        self.assertNotIn('unavailable_blocks',log)
        self.assertEqual(log['timeout_retry'],'story_focus')


if __name__=='__main__':
    unittest.main()
