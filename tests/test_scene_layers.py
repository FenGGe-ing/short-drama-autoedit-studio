"""Targeted checks for quiet original-media layers on the independent score path."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))

from native.clips import check_original_effect
from native.state import CancelledError
from plan_receipt import _check_audio
from scene_layers import _daylit_canopy, _events, _visible, render_layers


class SceneLayers(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = dict(_score_workspace=True, sfx_candidates=[])

    def asset(self, name, frames=100, gain=.1):
        path = self.root / (name + '.wav')
        signal = np.random.default_rng(len(name)).normal(size=frames * 1920) * gain
        sf.write(path, signal, 48000)
        self.job['sfx_candidates'].append(dict(path=str(path)))
        return str(path)

    def render(self, *observations, frames=200, cuts=(), picture=(), cues=(), tracks=(), dialogue=()):
        report = dict(editorial_sound_spots=dict(
            picture_observations=[dict(frame=f, native_frame=f + 90000, text=t) for f, t in observations],
            verified_scene_cuts=cuts))
        return render_layers(self.job, self.root, [], cues, frames, report, tracks=tracks,
                             dialogue=dialogue, picture=picture)

    def test_native_original_segment_stops_at_scene_change(self):
        rain = self.asset('下雨', frames=180)
        specs, receipts = self.render((30, '女子走在雨中'), (54, '大雨倾盆'), cuts=[92],
                                      picture=[dict(start_frame=18, end_frame=160)])
        self.assertEqual(len(specs), 1)
        spec, = specs
        check_original_effect(spec)
        _check_audio(dict(audio=specs, timeline_frames=200))
        self.assertEqual((spec['path'], spec['library_source']), (rain, rain))
        self.assertEqual(spec['record_start_s'], 18 / 25)
        self.assertEqual(spec['record_length_frames'], 92 - 18)
        self.assertEqual(receipts[0]['evidence_frame'], 30)
        self.assertEqual(receipts[0]['evidence_end_frame'], 54)
        self.assertLess(spec['layer_rms_dbfs'], -32)
        self.assertGreater(spec['native_fades']['fade_out'], 0)
        self.assertNotIn('sfx_peak_profile', spec)
        self.assertNotIn('attack_frame', spec)

    def test_action_family_cues(self):
        for view, expected in [('雷电划过夜空', 'thunder'), ('清晨明亮的庭院有树木', 'birds'),
                               ('台下众人交头接耳', 'crowd'), ('人群正在鼓掌', 'applause'),
                               ('他惊恐地捂住胸口', 'heartbeat'), ('轿车突然急刹', 'brake'),
                               ('老人双手抱头，面露痛苦', 'heartbeat'),
                               ('黑衣女子正向前行走', 'steps'), ('老人背向镜头，往花园深处走', 'steps')]:
            with self.subTest(view=view):
                self.assertIn(expected, set(_visible(view)))

    def test_no_invented_layers_from_lines_names_or_negated_views(self):
        self.asset('雨声')
        cues = [dict(start_s=0., end_s=3., text='快下雨了，掌声在哪里？')]
        for text in ['台词提到雨中', '墙上画着清晨的森林', '未见汽车急刹', '窗外树木，夜晚',
                     '她说“快步走过来”', '雨后撑伞', '掌心特写', '惊讶', '不确定众人正在鼓掌',
                     '男人停下脚步向远处张望', '女子转身，走向不明', '镜头向下移动']:
            with self.subTest(text=text):
                self.assertFalse(list(_visible(text)))
        self.assertEqual(self.render(cues=cues), ([], []))
        self.assertEqual(self.render((555, '大雨中'), cues=cues), ([], []))
        self.job['_score_workspace'] = False
        self.assertEqual(self.render((20, '大雨中')), ([], []))

    def test_ambience_prefers_a_fresh_take_with_same_specificity(self):
        first=self.asset('雨声')
        fresh=self.asset('下雨2')
        self.job['_batch_sfx_history']=[dict(status='added',library_source=first)]
        specs, _=self.render((10,'雨夜，车辆驶过'))
        self.assertEqual(specs[0]['library_source'],fresh)

    def test_no_reuse_of_unavailable_or_mismatched_original(self):
        self.asset('下雨', gain=0)
        self.asset('雨声', frames=9)
        self.asset('下雨2')
        self.job['sfx_candidates'][-1]['sha256'] = '0' * 64
        specs, receipts = self.render((10, '雨幕中'))
        self.assertEqual(specs, [])
        self.assertEqual(len(receipts[0]['rejected']), 3)
        self.assertEqual(receipts[0]['status'], 'skipped')

    def test_requested_applause_needs_timed_voice_and_visible_gesture_in_same_scene(self):
        self.asset('掌声')
        cue = dict(line=3, evidence='asr', start_s=0., end_s=.7,
                   timed_characters=[[ch, i * 2, 90000 + i * 2] for i, ch in enumerate('掌声欢迎')])
        gesture = (40, '台下众人抬起双手')
        self.assertEqual(self.render(gesture, cues=[dict(cue, evidence='caption_only')]), ([], []))
        self.assertEqual(self.render(gesture, cues=[cue], cuts=[27]), ([], []))
        self.assertEqual(self.render((40, '台下众人站立'), cues=[cue]), ([], []))
        specs, receipts = self.render(gesture, cues=[cue])
        self.assertEqual(specs[0]['event_type'], 'applause')
        self.assertEqual(receipts[0]['invitation_line'], 3)

    def test_crossfade_protection_and_reserved_effects(self):
        self.asset('掌声')
        self.job['_sfx_protected_ranges'] = [(25, 80)]
        self.assertFalse(self.render((30, '大家鼓掌'))[0])
        self.job['_sfx_protected_ranges'] = []
        self.job['_sfx_existing_effects'] = [dict(record_start_s=1, record_length_frames=24, path='原声.wav')]
        self.assertFalse(self.render((30, '大家鼓掌'))[0])
        self.job['_sfx_existing_effects'] = []
        self.assertFalse(self.render((30, '大家鼓掌'), cues=[dict(start_s=1., end_s=1.2)])[0])

    def test_mix_headroom_overlap_and_existing_bed(self):
        path = self.asset('下雨')
        track = dict(role='sfx', record_start_s=1., record_length_frames=50, path='另一音效.wav')
        self.assertFalse(self.render((35, '雨中'), tracks=[dict(track, path=path)])[0])
        self.assertFalse(self.render((35, '雨中'), tracks=[track, track])[0])
        with patch('scene_layers.effect_mix_window', side_effect=lambda j, t, a, b: np.zeros(((b-a)*1920, 2))):
            self.assertTrue(self.render((35, '雨中'), tracks=[track])[0])
            with patch('scene_layers.safe_accent_gain', return_value=-95.):
                self.assertFalse(self.render((35, '雨中'))[0])

    def test_native_source_with_prompt_action_prevents_doubling(self):
        self.asset('脚步')
        with patch('scene_layers.effect_mix_window', side_effect=lambda j, t, a, b: np.full(((b-a)*1920, 2), .31)):
            specs, receipts = self.render((10, '快步走来'), dialogue=[{}])
        self.assertFalse(specs)
        self.assertEqual(receipts[0]['status'], 'source_retained')

    def test_cancellation_is_not_a_skip(self):
        (self.root / 'cancel.requested').touch()
        with self.assertRaises(CancelledError):
            self.render((15, '雨中'))

    def test_clapping_after_introduction_requires_speech_and_actual_motion(self):
        self.asset('掌声')
        cue=dict(evidence='asr',line=3,timed_characters=[[ch, n*2, n*2] for n,ch in enumerate('掌声有请')])
        def placed(text,**kw):
            return self.render((255,text),frames=350,cues=[cue],**kw)[0]
        self.assertTrue(placed('台下女子坐席鼓掌，面带微笑'))
        self.assertFalse(placed('台下女子坐席鼓掌，面带微笑',cuts=[175]))
        self.assertFalse(placed('台下众人抬起双手'))
        self.assertFalse(placed('男子停止鼓掌'))
        self.assertFalse(list(_visible('男子双手抱头，神情平静')))

    def test_canopy_needs_overhead_texture_and_light(self):
        image = np.full((216, 144, 3), 165, dtype=np.uint8)
        image[:72] = [46, 104, 20]
        self.assertFalse(_daylit_canopy(image))  # big solid green fabric
        rng = np.random.default_rng(18)
        image[:72, :, 1] = rng.integers(71, 182, size=(72, 144))
        image[:72][rng.random((72, 144)) < .12] = 203
        self.assertTrue(_daylit_canopy(image))
        self.assertFalse(_daylit_canopy(image // 4))
        image[:72, :102] = 197  # a narrow patch at the side of the picture
        self.assertFalse(_daylit_canopy(image))

    def test_cached_canopy_requires_distinct_frames_and_outdoors(self):
        self.job.update(evidence_cache=str(self.root / 'source-v1'), ffmpeg='unavailable')
        (self.root / 'sound-frame-v1').mkdir()
        picture = [dict(start_frame=0, end_frame=190), dict(start_frame=190, end_frame=308)]
        def events(text, cuts=()):
            observations = [(4, text), (27, '人物交谈'), (190, '同一条户外山路'),
                            (271, '屋内近景')]
            return _events(dict(picture_observations=[dict(frame=f, text=t) for f, t in observations],
                                verified_scene_cuts=cuts), picture, 308, job=self.job)
        with patch('scene_layers._cached_canopy', side_effect=lambda job, p, at: at):
            for text in ['室内绿植', '绿色上衣', '显示器上的户外山路', '夜晚山路', '山路雨中', '屋内盆栽']:
                self.assertFalse(any(e['type'] == 'birds' for e in events(text)))
            birds, = events('户外山路全景')
            self.assertEqual(birds['canopy_frames'], [4, 27])
            self.assertEqual(birds['end'], 271)
            self.assertEqual(events('户外山路全景', [190])[0]['end'], 190)
            self.assertFalse(events('户外山路全景', [11]))
        with patch('scene_layers._cached_canopy', return_value='same-frame'):
            self.assertFalse(events('户外山路全景'))
        with patch('subprocess.check_output', side_effect=AssertionError('must never decode')):
            self.assertFalse(events('户外山路全景'))


if __name__ == '__main__':
    unittest.main()
