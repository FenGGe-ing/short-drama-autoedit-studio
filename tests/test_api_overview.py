"""Small offline checks for the API overview. All requests and frame extraction are stand-ins."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import api_episode
import api_overview as overview


def clip(i, **extra):
    return dict(dict(id=f'V{i}', start='tight', end='normal', silent_use='keep',
                     note='女子手中拿着信。', review=[]), **extra)


def target(frame=0):
    return dict(frame=frame, region='center', kind='text', unclear=True,
                impact='story', question=f'第{frame}帧的信写了什么？')


def answer(frame, fact='信上写着辞职。'):
    return dict(frame=frame, status='visible', fact=fact, protect=True)


class ApiOverviewTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.rows = []
        for name in ('私密甲.mkv', '私密乙.mkv'):
            path = self.work / name
            path.write_bytes(b'original')
            self.rows.append(dict(path=str(path), source_state=overview.le.file_state(path),
                                  fps=25, n=100, duration=4))
        self.job = dict(ffmpeg='offline', episode=3, media=str(self.work), _script_scope=('2', '3'),
                        model_profile=dict(provider='model_api'), analysis_mode='ultra',
                        _scene_context={1: '隐私场景'}, _delivery={1: '原声韵律'})
        self.lines = [dict(speaker='小玉（急促）', text='未说剧本原文', action_before=r'抬手。C:\secret\道具.mov')]
        self.groups = [dict(row=self.rows[0], line=1, a=1, b=3, text='我拿到'),
                       dict(row=self.rows[0], line=1, a=3, b=3.5, text='辞职信了')]
        self.report = dict(warnings=[])
        self.api = Mock()
        self.api.active.return_value = True
        self.montage = Mock(return_value=b'board')
        self.views = Mock(return_value=[('png', b'full'), ('png', b'part')])
        for mocker in (patch.object(overview, 'ae', self.api),
                       patch.object(overview.le, 'montage', self.montage),
                       patch.object(overview.review, 'native_views', self.views)):
            mocker.start()
            self.addCleanup(mocker.stop)

    def collect(self, clips, turns=(), story=None):
        result = dict(clips=clips, turns=list(turns))
        self.api.ask.return_value = result
        intake = overview.run(self.job, self.work, self.rows, self.lines, self.groups, story, self.report)
        if self.api.ask.called:
            _, _, name, _, schema = self.api.ask.call_args.args
            self.assertEqual(name, 'episode_overview')
            self.assertTrue(overview.le.model_transport._matches(result, schema))
        return intake

    def test_single_call_scoped_text_and_images_binding_and_no_script_replay(self):
        story = {2: [dict(speaker='小玉', text='那封辞职信呢？', path='机密')],
                 4: [dict(speaker='小玉', text='未选集剧情')]}
        turn = dict(line=1, quote='辞职信', beat='小玉拿到辞职信。', pace='hold')
        with patch.object(overview.episode_context, '_clues', return_value={'辞职信'}):
            result = self.collect([clip(2, silent_use='drop'), clip(1)], [turn], story)
        self.api.ask.assert_called_once()
        self.api.queue_review.assert_not_called()
        self.api.set_brief.assert_called_once_with(self.job, dict(turns=[turn]))
        content = self.api.ask.call_args.args[3]
        self.assertEqual([c['type'] for c in content], ['text', 'text', 'image_url', 'text', 'image_url'])
        text = json.dumps(content, ensure_ascii=False)
        for denied in ('原声韵律', '隐私场景', '未说剧本原文', '私密', '机密', 'secret', '未选集剧情', '急促'):
            self.assertNotIn(denied, text)
        self.assertEqual(text.count('小玉'), 2)  # Current speaker and the related prior line.
        for included in ('我拿到辞职信了', '抬手', '那封辞职信呢'):
            self.assertEqual(text.count(included), 1)
        self.assertEqual(result['clips_confirmed'], 2)
        self.assertEqual(self.rows[0]['visual']['silent_use'], 'keep')
        self.assertEqual(self.rows[1]['visual']['silent_use'], 'drop')
        self.assertFalse(result['failed'])

    def test_deferred_out_of_order_answers_only_release_complete_verified_clips(self):
        with patch.object(overview.le, '_visual_samples',
                          side_effect=[[(0, 'H'), (99, 'T')], [(0, 'W')]]):
            intake = self.collect([clip(1, review=[target(), target(99)]),
                                   clip(2, silent_use='drop', review=[target()])])
        self.assertEqual(intake['clips_confirmed'], 0)
        self.api.ask.assert_called_once()
        requests = [call.args for call in self.api.queue_review.call_args_list]
        self.assertEqual(len(requests), 3)
        for job, payload, _ in requests:
            self.assertIs(job, self.job)
            self.assertEqual(payload['response_format']['json_schema']['name'], 'camera_detail')
            self.assertNotIn('max_tokens', payload)
            self.assertEqual(len(payload['messages'][0]['content']), 3)
        requests[1][-1](answer(99))
        self.assertEqual(self.rows[0]['visual'], {})
        requests[2][-1](answer(0, '信上印有公章。'))
        self.assertEqual(self.rows[1]['visual']['silent_use'], 'keep')
        self.assertEqual(self.rows[1]['visual']['note'], '信上印有公章。')
        self.assertEqual(intake['clips_confirmed'], 1)
        requests[0][-1](answer(0))
        self.assertEqual([d['frame'] for d in self.rows[0]['visual_details']], [0, 99])
        self.assertEqual(self.rows[0]['visual']['start'], 'hold')
        self.assertEqual(self.rows[0]['visual']['end'], 'hold')
        self.assertFalse(intake['failed'])
        self.api.ask.assert_called_once()

    def test_duplicate_or_missing_board_and_ungrounded_quote_stay_unconfirmed(self):
        turn = dict(line=1, quote='未说内容', beat='无依据', pace='fast')
        intake = self.collect([clip(1), clip(1)], [turn])
        self.assertEqual(intake['clips_confirmed'], 0)
        self.assertEqual([record['id'] for record in intake['clips']], ['V1', 'V2'])
        self.assertEqual(len(self.report['warnings']), 2)
        self.api.set_brief.assert_called_once_with(self.job, dict(turns=[]))

    def test_brief_rejects_ambiguous_overlapping_quotes_and_invented_timing(self):
        spoken = {1: '哈哈哈', 2: '辞职信', 3: '来了'}
        turns = [dict(line=1, quote='哈哈', beat='人物大笑。', pace='hold'),
                 dict(line=2, quote='辞职信', beat='第3秒插入文件。', pace='fast'),
                 dict(line=3, quote='来了', beat='人物到场。', pace='normal')]
        self.assertEqual(overview._brief(turns, spoken), dict(turns=turns[2:]))

    def test_wrong_source_frame_and_unseen_silent_shot_cannot_shorten(self):
        self.rows[1]['picture_evidence'] = dict(cuts=[dict(frame=35, confidence=.9)])
        with patch.object(overview.le, '_visual_samples', return_value=[(0, 'W')]):
            intake = self.collect([clip(1, review=[target(99)]), clip(2, silent_use='drop')])
        self.assertEqual(intake['clips_confirmed'], 0)
        self.views.assert_not_called()
        self.api.queue_review.assert_not_called()

    def test_stale_source_or_unclear_reply_before_second_pass_stays_unconfirmed(self):
        with patch.object(overview.le, '_visual_samples', return_value=[(0, 'W')]):
            intake = self.collect([clip(1, review=[target()]), clip(2, review=[target()])])
        Path(self.rows[0]['path']).write_bytes(b'changed after the first pass')
        first, second = self.api.queue_review.call_args_list
        first.args[-1](answer(0))
        second.args[-1](answer(0, '看不清。'))
        self.assertTrue(intake['failed'])
        self.assertEqual(intake['clips_confirmed'], 0)
        self.assertTrue(all(row['visual'] == {} for row in self.rows))

    def test_disabled_local_or_unapproved_job_cannot_read_a_frame(self):
        for changes in [dict(model_profile={}), dict(_script_scope=('4',)), dict(media_files=[])]:
            with self.assertRaises(ValueError):
                overview.run(dict(self.job, **changes), self.work, self.rows, self.lines,
                             self.groups, {}, self.report)
        self.api.active.return_value = False
        with self.assertRaises(ValueError):
            self.collect([])
        self.montage.assert_not_called()
        self.api.ask.assert_not_called()

    def test_failed_first_request_propagates_without_retry(self):
        self.api.ask.side_effect = RuntimeError('offline api error')
        with self.assertRaisesRegex(RuntimeError, 'offline api error'):
            self.collect([])
        self.api.ask.assert_called_once()
        self.api.queue_review.assert_not_called()

    def test_small_balanced_edit_needs_only_actual_dialogue(self):
        self.job['analysis_mode'] = 'balanced'
        self.groups[0]['a'] = 0
        intake = self.collect([])
        self.assertEqual(intake['clips_opened'], 0)
        self.assertEqual(len(self.api.ask.call_args.args[3]), 1)
        self.montage.assert_not_called()

    def test_silent_episode_has_no_invented_dialogue(self):
        self.groups = self.lines = []
        intake = self.collect([clip(1), clip(2)])
        self.assertEqual(intake['clips_confirmed'], 2)
        self.api.set_brief.assert_called_once_with(self.job, dict(turns=[]))

    def test_many_sources_use_one_overview_then_only_one_optional_round(self):
        for i in range(3, 41):
            path = self.work / f'private{i}.mp4'
            path.write_bytes(b'original')
            self.rows.append(dict(path=str(path), fps=25, n=100, duration=4))
        job = api_episode.begin(dict(self.job, model_root=str(self.work)), self.work, self.report)
        sent = []

        def send(profile, payload, work):
            spec = payload['response_format']['json_schema']
            sent.append(spec['name'])
            self.assertNotIn('max_tokens', payload)
            if spec['name'] == 'episode_overview':
                ids = spec['schema']['properties']['clips']['items']['properties']['id']['enum']
                self.assertEqual(ids, [f'V{i}' for i in range(1, 41)])
                result = dict(clips=[clip(1, review=[target()]), *[clip(i) for i in range(2, 41)]],
                              turns=[dict(line=1, quote='辞职信', beat='拿到辞职信。', pace='hold')])
            else:
                self.assertIn('拿到辞职信。', payload['messages'][0]['content'][0]['text'])
                result = dict(R1=answer(0))
            return dict(choices=[dict(finish_reason='stop', message=dict(content=json.dumps(result)))])

        with patch.object(overview, 'ae', api_episode), \
             patch.object(overview.le, '_visual_samples', return_value=[(0, 'H'), (99, 'T')]), \
             patch.object(overview.le.model_transport, 'request', side_effect=send):
            intake = overview.run(job, self.work, self.rows, self.lines, self.groups, {}, self.report)
            self.assertEqual(intake['clips_confirmed'], 39)
            api_episode.flush_reviews(job, self.work)
            self.assertEqual(intake['clips_confirmed'], 40)
            self.assertEqual(self.rows[0]['visual']['start'], 'hold')
        self.assertEqual(sent, ['episode_overview', 'episode_review'])
