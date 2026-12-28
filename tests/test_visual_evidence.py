"""CPU-only contact sheet, native view and camera decision checks."""
import base64
from contextlib import nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zlib

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import local_evidence as evidence
import model_transport
import shot_continuity as shots
import visual_review as review


def answer(content, finish='stop'):
    return dict(choices=[dict(finish_reason=finish, message=dict(content=json.dumps(content)))])


def question(frame=0, **changes):
    target = dict(frame=frame, region='bottom', kind='text', unclear=True, impact='story', question='封面标题是什么？')
    target.update(changes)
    return target


def first_pass(*items, **changes):
    fields = dict(start='tight', end='normal', silent_use='drop', note='桌上放着文件。', review=list(items))
    fields.update(changes)
    return answer(fields)


class SamplingTests(unittest.TestCase):
    def test_cut_off_note_keeps_original_decision_unconfirmed_without_automatic_retry(self):
        schema = review.decision_schema([(0, 'H')], 'thorough')
        send = Mock(return_value=first_pass(note='甲' * 30))
        with self.assertRaisesRegex(review.ReviewNeeded, '画面说明达到字数上限'):
            review.ask(send, 'camera_decision', '测试', schema, [], {})
        send.assert_called_once()
        send.return_value = dict(first_pass(note='甲' * 30), truncated=True)
        with self.assertRaisesRegex(review.ReviewNeeded, '未完整返回'):
            review.ask(send, 'camera_decision', '测试', schema, [], {})
        send.return_value = first_pass(note='甲' * 29 + '。')
        result = review.ask(send, 'camera_decision', '测试', schema, [], {})
        self.assertEqual(result['note'], '甲' * 29 + '。')

    def test_budget_on_quiet_and_multishot_clips_and_overlap(self):
        row = dict(fps=25, n=254)
        busy = dict(row, picture_evidence=dict(cuts=[dict(frame=f, confidence=.9) for f in range(25, 240, 25)]))
        for mode, quiet, maximum in [('balanced', 8, 12), ('thorough', 12, 16), ('ultra', 16, 24)]:
            for source, count in [(row, quiet), (busy, maximum)]:
                selected = evidence._visual_samples(source, [], mode, external=True)
                frames = [index for index, _ in selected]
                self.assertEqual(len(selected), count)
                self.assertEqual(frames, sorted(set(frames)))
                self.assertEqual((frames[0], frames[-1]), (0, row['n'] - 1))
                if source is busy:
                    self.assertEqual(set(range(10)), {min(9, f // 25) for f in frames})
        self.assertEqual(len(evidence._visual_samples(busy, [], 'ultra')), 16)
        for n in (1, 3, 7):
            selected = evidence._visual_samples(dict(n=n, fps=25), [dict(a=0, b=n/25)], 'thorough')
            self.assertEqual([f for f, _ in selected], list(range(n)))

    def test_cut_and_action_between_dialogue_handles(self):
        row = dict(n=120, fps=25, picture_evidence=dict(cuts=[
            dict(frame=f, confidence=.95) for f in [24, 60, 110]]))
        groups = [dict(a=.15, b=.79), dict(a=4.44, b=4.8)]
        selected = evidence._visual_samples(row, groups)
        self.assertEqual(len(selected), 11)
        self.assertEqual({label for _, label in selected}, {'H', 'M', 'T'})
        self.assertTrue(any(60 <= f < 68 and label == 'M' for f, label in selected))
        self.assertTrue(any(102 <= f < 110 and label == 'M' for f, label in selected))

    def test_brief_local_change_not_its_return_or_a_known_flash(self):
        n = 145
        grid = np.full((n, shots._SIGNATURE_SIZE), 128, dtype=np.uint8)
        grid[:, :shots._LUMA_SIZE].reshape(n, 36, 24)[60:64, 8:18, 7:13] = 239
        grid[32:34, :] = 255
        scan = dict(_signature=base64.b64encode(zlib.compress(grid.tobytes())).decode(), frame_count=n,
                    cuts=[], anomalies=[dict(in_frame=32, out_frame=34, confidence=.92, kind='flash_frame')])
        row = dict(n=n, fps=25, picture_evidence=scan)
        frames = {f for f, _ in evidence._visual_samples(row, [])}
        self.assertTrue(8 < len(frames) <= 12)
        self.assertTrue(frames.intersection(range(60, 64)))
        self.assertTrue(frames.isdisjoint({32, 33}))
        self.assertEqual(evidence._visual_samples(dict(row, frame_clock_drift=True), []), [])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / 'source.mkv'
        self.source.write_bytes(b'first')
        self.row = dict(path=str(self.source), cache=self.root, fps=25, n=100, duration=4.)
        self.job = dict(ffmpeg=sys.executable, model_root=str(self.root), media=str(self.root), episode=1,
                        evidence_cache=str(self.root / 'evidence'), _planning_cpu=True,
                        model_profile=dict(model='local', server=sys.executable, projection=sys.executable))
        self.sender = Mock()
        self.warnings = []
        self.fake_model = patch.object(evidence, 'task_model', return_value=nullcontext(self.sender))
        self.identity = patch.object(evidence, 'model_identity', return_value='offline')
        self.board = patch.object(evidence, 'montage', return_value=b'board')

    def run_visual(self, groups=None, script='台上有份文件。'):
        return evidence.visual(self.job, [self.row], script, self.root, self.warnings, groups=groups)

    def test_thin_handles_open_only_when_there_is_a_cut_or_a_gap(self):
        groups = [dict(row=self.row, a=0, b=4., line=1, text='我在这里。')]
        self.job['_scene_context'] = {1: '语气参考，与画面分开判断。'}
        with self.identity, self.fake_model, self.board:
            self.assertEqual(self.run_visual(groups)['clips_opened'], 0)
            self.row['picture_evidence'] = dict(cuts=[dict(frame=60, confidence=.94)])
            self.sender.return_value = first_pass(silent_use='keep')
            report = self.run_visual(groups)
            self.assertEqual(report['clips_confirmed'], 1)
            self.assertIn('语气参考', self.sender.call_args.args[1]['messages'][0]['content'][0]['text'])
            self.job['analysis_mode'] = 'ultra'
            with self.assertRaisesRegex(ValueError, '外接'):
                self.run_visual(groups)
            self.sender.assert_called_once()

    def test_no_unnecessary_checks_and_brand_needs_a_script_clue(self):
        items = [question(kind='brand'), question(kind='prop', question='表盘商标能看清吗？')]
        for item in [question(impact='none'), question(unclear=False), *items]:
            self.assertEqual(list(review.requests_for_details([item], '手腕戴表。')), [])
        self.assertEqual(list(review.requests_for_details(items, '品牌和身份无关。')), [])
        self.assertEqual(list(review.requests_for_details(items, '靠手表品牌确认身份。')), items[:1])
        with self.identity, self.fake_model, self.board, patch.object(review, 'native_views') as views:
            self.sender.return_value = first_pass(items[0], silent_use='keep', note='女子戴着手表。')
            self.assertEqual(self.run_visual()['clips_confirmed'], 1)
            self.assertEqual(self.row['visual']['silent_use'], 'keep')
            self.sender.assert_called_once()
            views.assert_not_called()

    def test_unreadable_logo_cannot_authorize_dropping_the_card(self):
        with self.identity, self.fake_model, self.board, patch.object(review, 'native_views') as views:
            for result in [first_pass(note='品牌文字看不清。'),
                           first_pass(question(kind='brand', question='表盘商标是什么？'))]:
                self.sender.return_value = result
                self.assertTrue(self.run_visual()['failed'])
                self.assertEqual(self.row['visual'], {})
            views.assert_not_called()
            self.assertFalse(list(self.root.glob('vision_*.json')))

    def test_uncertain_or_wrong_frame_cannot_drop_a_clip_or_seed_the_cache(self):
        missing = answer(dict(start='tight', end='tight', silent_use='drop', note='重复画面'))
        unsure = answer(dict(frame=0, status='unclear', fact='看不清', protect=False))
        wrong_frame = answer(dict(frame=1, status='visible', fact='已看见。', protect=True))
        truncated = dict(first_pass(), truncated=True)
        tests = [[missing], [truncated], [first_pass(question(1))], [first_pass(silent_use='uncertain')],
                 [first_pass(question()), unsure], [first_pass(question()), wrong_frame]]
        with self.identity, self.fake_model, self.board, patch.object(review, 'native_views', return_value=[]):
            for sequence in tests:
                self.sender.side_effect = sequence
                report = self.run_visual()
                self.assertEqual(report['clips_confirmed'], 0)
                self.assertTrue(report['failed'])
                self.assertEqual(self.row['visual'], {})
                self.assertEqual(self.row['visual_details'], [])
                self.assertFalse(list(self.root.glob('vision_*.json')))
            self.assertEqual(self.sender.call_count, sum(map(len, tests)))

    def test_a_sparse_board_must_not_discard_an_unseen_shot(self):
        self.row['picture_evidence'] = dict(cuts=[dict(frame=f, confidence=.95) for f in range(4, 100, 4)])
        with self.identity, self.fake_model, self.board:
            self.sender.return_value = first_pass()
            self.assertTrue(self.run_visual()['failed'])
            self.assertEqual(self.row['visual'], {})

    def test_source_change_between_first_pass_and_detail(self):
        self.row['source_state'] = evidence.file_state(self.source)
        with self.identity, self.fake_model, self.board, patch.object(
                review, 'native_views', side_effect=lambda *a: self.source.write_bytes(b'replaced')):
            self.sender.return_value = first_pass(question())
            self.assertTrue(self.run_visual()['failed'])
            self.sender.assert_called_once()
            self.assertFalse(list(self.root.glob('vision_*.json')))

    def test_crop_matches_native_pixels_and_same_frame_full_view(self):
        runtime = Path(os.environ.get('AUTOEDIT_TEST_RUNTIME', Path(__file__).resolve().parents[1] / 'runtime'))
        ffmpeg, ffprobe = runtime / 'ffmpeg.exe', runtime / 'ffprobe.exe'
        if not ffmpeg.is_file() or not ffprobe.is_file():
            self.skipTest('requires portable FFmpeg')
        # Only F1 has this fine pattern. A resized JPEG cannot pass pixel equality.
        frames = np.zeros((3, 854, 480, 3), np.uint8)
        frames[0, :, :, 0] = frames[1, :, :, 1] = frames[2, :, :, 2] = 255
        frames[1, 444:600:2, 120:350:2] = (170, 12, 89)
        subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                        '-s', '480x854', '-r', '25', '-i', 'pipe:0', '-c:v', 'ffv1', '-pix_fmt', 'bgr0',
                        '-threads:v', '1', self.source], input=frames.tobytes(), check=True, capture_output=True)
        self.job.update(ffmpeg=ffmpeg, ffprobe=ffprobe)
        self.row = evidence.probe_source(self.job, evidence.fingerprint(self.source), self.root)
        self.sender.side_effect = [first_pass(question(1)),
                                   answer(dict(frame=1, status='visible', fact='文件标题可见。', protect=True))]
        with self.identity, self.fake_model, patch.object(review, 'native_views', wraps=review.native_views) as read:
            self.assertEqual(self.run_visual()['clips_confirmed'], 1)
            self.assertEqual(self.run_visual()['clips'][0]['status'], 'cached')
            self.assertEqual(self.row['visual']['silent_use'], 'keep')
            self.assertEqual(self.row['visual_details'][0]['frame'], 1)
            self.assertEqual(self.sender.call_count, 2)
            read.assert_called_once()

        def pixels(part):
            data = base64.b64decode(part['image_url']['url'].split(',', 1)[1])
            with Image.open(BytesIO(data)) as im:
                return np.array(im)

        first, second = [call.args[1]['messages'][0]['content'] for call in self.sender.call_args_list]
        sheet = pixels(first[1])
        self.assertEqual(sheet.shape, (274, 864, 3))
        self.assertEqual([int(sheet[115, x].argmax()) for x in (108, 324, 540)], [0, 1, 2])
        self.assertEqual(len(second), 3)
        overview, crop = map(pixels, second[1:])
        self.assertEqual(overview.shape[0], 560)
        self.assertEqual(overview[15, 15].tolist(), [0, 255, 0])
        np.testing.assert_array_equal(crop, frames[1, 285:, 80:400])

    def api_job(self):
        self.job.update(analysis_mode='ultra', _script_scope=('1',), model_profile=dict(
            provider='model_api', protocol='responses', model='vision', reasoningEffort='high',
            endpoint='https://example.invalid/responses'))

    def test_unapproved_episode_or_card_never_decodes_or_reuses_a_cached_verdict(self):
        self.api_job()
        with self.board as board, patch.object(model_transport, 'request', return_value=first_pass()) as send, \
                patch.object(model_transport, 'validate_cached_access') as access:
            self.assertEqual(self.run_visual()['clips_confirmed'], 1)
            self.job['media_files'] = [str(self.root / 'other.mkv')]
            self.assertTrue(self.run_visual()['failed'])
            self.job['media_files'] = [str(self.source)]
            self.job['_script_scope'] = ('2',)
            self.assertTrue(self.run_visual()['failed'])
            self.assertEqual(self.row['visual'], {})
            access.assert_not_called()
            send.assert_called_once()
            board.assert_called_once()

    def test_image_capability_failure_keeps_original_without_retry(self):
        self.api_job()
        with self.board, patch.object(model_transport, 'request', side_effect=model_transport.CapabilityError('image')) as send:
            self.assertTrue(self.run_visual()['failed'])
            self.assertEqual(self.row['visual'], {})
            self.assertIn('图片', self.warnings[-1])
            send.assert_called_once()

    def test_access_and_actual_settings_bind_cache_even_when_pixels_match(self):
        self.api_job()
        self.row.update(n=3, duration=.12)
        self.job['_scene_context'] = {1: '本地语音摘要'}
        groups = [dict(row=self.row, a=0., b=.10, line=1, text='看这里。')]
        with self.board as board, patch.object(model_transport, 'request', return_value=first_pass(silent_use='keep')) as send, \
                patch.object(model_transport, 'validate_cached_access') as access:
            self.assertEqual(self.run_visual(groups)['clips'][0]['status'], 'confirmed')
            self.assertNotIn('本地语音摘要', json.dumps(send.call_args.args[1], ensure_ascii=False))
            self.assertEqual(self.run_visual(groups)['clips'][0]['status'], 'cached')
            access.assert_called_once()
            profile = self.job['model_profile']
            for obj, key, value in [(self.job, 'analysis_mode', 'thorough'), (profile, 'model', 'different'),
                                    (profile, 'reasoningEffort', 'low'), (profile, 'endpoint', 'https://other.invalid/'),
                                    (self.job, '_script_scope', ('1', '2')), (groups[0], 'text', '这里有字。')]:
                obj[key] = value
                self.assertEqual(self.run_visual(groups)['clips'][0]['status'], 'confirmed')
            self.source.write_bytes(b'other')
            self.assertEqual(self.run_visual(groups)['clips'][0]['status'], 'confirmed')
            with patch.object(review, 'DETAIL_PROMPT', 'different'):
                self.assertEqual(self.run_visual(groups)['clips'][0]['status'], 'confirmed')
            self.assertEqual((send.call_count, board.call_count), (9, 9))
            access.side_effect = model_transport.ModelApiError('revoked')
            with self.assertRaises(model_transport.ModelApiError):
                self.run_visual(groups)
            self.assertEqual(self.row['visual'], {})
            self.assertEqual(send.call_count, 9)

    def test_unclear_detail_does_not_hit_the_generic_request_cache(self):
        self.api_job()
        groups = [dict(row=self.row, a=.4, b=3., line=1, text='拿到了。')]
        failed = answer(dict(frame=0, status='unclear', fact='看不清', protect=False))
        success = answer(dict(frame=0, status='visible', fact='文件有印章。', protect=True))
        sequence = [first_pass(question(), silent_use='keep'), failed,
                    first_pass(question(), silent_use='keep'), success]
        with self.board, patch.object(review, 'native_views', return_value=[('png', b'full'), ('png', b'part')]), \
                patch.object(model_transport, 'request', side_effect=sequence) as send:
            self.assertTrue(self.run_visual(groups)['failed'])
            self.assertEqual(self.row['visual'], {})
            self.assertFalse(self.run_visual(groups)['failed'])
            self.assertEqual(self.row['visual']['start'], 'hold')
            self.assertEqual(send.call_count, 4)
            self.assertFalse(list(self.root.glob('model-requests-*/*.json')))


if __name__ == '__main__':
    unittest.main()
