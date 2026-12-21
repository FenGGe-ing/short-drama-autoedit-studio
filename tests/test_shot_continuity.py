from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from shot_continuity import SCHEMA_VERSION, join_evidence, scan_source


_PORTABLE_FFMPEG = ROOT.parent / '发布' / '小吱自动剪辑优化版_0.1.0_免安装' / 'runtime' / 'ffmpeg.exe'
_FFMPEG = shutil.which('ffmpeg') or (_PORTABLE_FFMPEG if _PORTABLE_FFMPEG.is_file() else None)


def filmed_frame(position=12, other_angle=False):
    y, x = np.indices((72, 48))
    if other_angle:
        luma = np.where(y < 36, 198, 29)
        luma[19:46, position:position + 12] = 93
        chroma = np.stack([np.full_like(y, 174), np.full_like(y, 85)])
    else:
        luma = np.where(x < 23, 49, 122) + y // 4
        luma[19:46, position:position + 12] = 221
        chroma = np.stack([np.full_like(y, 109), np.full_like(y, 143)])
    return np.vstack([luma[None], chroma]).astype(np.uint8)


@unittest.skipIf(_FFMPEG is None, 'requires the existing FFmpeg runtime')
class ShotContinuityTests(unittest.TestCase):
    def setUp(self):
        media_directory = TemporaryDirectory()
        self.addCleanup(media_directory.cleanup)
        self.media = Path(media_directory.name)

    def source(self, name, frames, *, fps=30, cache=False):
        path = self.media / (name + '.mkv')
        subprocess.run([str(_FFMPEG), '-v', 'error', '-nostdin', '-f', 'rawvideo',
                        '-pixel_format', 'yuv444p', '-video_size', '48x72', '-framerate', str(fps),
                        '-i', 'pipe:0', '-c:v', 'ffv1', '-threads:v', '1', str(path)],
                       input=np.stack(frames).tobytes(), check=True, capture_output=True)
        row = dict(path=path, fps=Fraction(fps), n=len(frames))
        if cache:
            row['cache'] = self.media / name
        return row

    def test_real_decode_separates_one_frame_excursion_from_hard_cut(self):
        still = filmed_frame()
        other_angle = filmed_frame(other_angle=True)
        frames = [still] * 8 + [other_angle] + [still] * 11 + [other_angle] * 10
        row = self.source('原片', frames, fps='30000/1001')
        scan = scan_source(_FFMPEG, row)
        self.assertEqual('30000/1001', scan['source_fps'])
        self.assertEqual(30, scan['frame_count'])
        self.assertEqual([20], [cut['frame'] for cut in scan['cuts']])
        self.assertEqual([('flash_frame', 8, 9)],
                         [(item['kind'], item['in_frame'], item['out_frame']) for item in scan['anomalies']])
        self.assertEqual([(0, 8), (9, 20), (20, 30)],
                         [(span['in_frame'], span['out_frame']) for span in scan['spans']])
        for span in scan['spans']:
            self.assertLessEqual(span['in_frame'], span['stable_in_frame'])
            self.assertLess(span['stable_in_frame'], span['stable_out_frame'])
            self.assertLessEqual(span['stable_out_frame'], span['out_frame'])

    def test_repeat_before_hard_cut_does_not_imply_action_catchup(self):
        moving = [filmed_frame(position) for position in range(3, 29, 2)]
        # Position 15 should have advanced on this frame. Its place is held and the
        # following frame catches up by twice the usual displacement in the same shot.
        moving[6] = moving[5]
        new_shot = [filmed_frame(position, other_angle=True) for position in range(5, 21, 2)]
        row = self.source('holds', moving + [moving[-1]] + new_shot)
        scan = scan_source(_FFMPEG, row)
        repeated = {item['in_frame']: item for item in scan['anomalies'] if item['kind'] == 'repeated_frames'}
        self.assertGreaterEqual(repeated[6]['confidence'], .82)
        self.assertFalse(repeated[6]['near_scene_break'])
        self.assertEqual([14], [cut['frame'] for cut in scan['cuts']])
        self.assertTrue(repeated[13]['near_scene_break'])
        self.assertLess(repeated[13]['confidence'], .82)

    def test_a_global_light_pulse_preserves_the_continuous_span(self):
        frame = filmed_frame()
        frame[0] = frame[0] // 2
        pulse = frame.copy()
        pulse[0] += 73
        row = self.source('light', [frame] * 8 + [pulse] + [frame] * 8)
        scan = scan_source(_FFMPEG, row)
        self.assertEqual(['illumination_flash'], [item['kind'] for item in scan['anomalies']])
        self.assertEqual([dict(in_frame=0, out_frame=17, stable_in_frame=0, stable_out_frame=17)], scan['spans'])

    def test_regular_cadence_and_still_frames_do_not_remove_source_frames(self):
        moving = [filmed_frame(3 + (index * 2) % 28) for index in range(20)]
        frames = [moving[index * 4 // 5] for index in range(25)]
        row = self.source('cadence', frames)
        scan = scan_source(_FFMPEG, row)
        self.assertGreaterEqual(scan['regular_cadence_frames'], 4)
        self.assertFalse(any(item['kind'] == 'repeated_frames' for item in scan['anomalies']))

        row = self.source('deliberate-still', [filmed_frame()] * 17)
        scan = scan_source(_FFMPEG, row)
        self.assertEqual([], scan['anomalies'])
        self.assertEqual([dict(in_frame=0, out_frame=17, stable_in_frame=0, stable_out_frame=17)], scan['spans'])

    def test_a_repeat_of_advancing_frames_is_an_in_source_backtrack(self):
        moving = [filmed_frame(position) for position in range(3, 35, 2)]
        row = self.source('rewind', moving[:14] + moving[6:])
        scan = scan_source(_FFMPEG, row)
        events = [(item['kind'], item['in_frame']) for item in scan['anomalies']]
        self.assertIn(('picture_backtrack', 14), events)
        self.assertNotIn(14, [cut['frame'] for cut in scan['cuts']])

    def test_join_distinguishes_pose_jump_native_cut_overlap_and_missing_evidence(self):
        a = scan_source(_FFMPEG, self.source('a', [filmed_frame(position) for position in range(3, 15)]))
        b = scan_source(_FFMPEG, self.source('b', [filmed_frame(position) for position in range(25, 37)]))
        c = scan_source(_FFMPEG, self.source('c', [filmed_frame(other_angle=True)] * 12))
        jump = join_evidence(a, 12, b, 0)
        self.assertEqual('same_composition_jump', jump['kind'], jump)
        self.assertGreater(jump['action_distance'], jump['motion_before'] * 2)
        self.assertEqual('natural_cut', join_evidence(a, 12, c, 0)['kind'])
        self.assertEqual('source_contiguous', join_evidence(a, 7, a, 7)['kind'])
        self.assertEqual('picture_backtrack', join_evidence(a, 8, a, 4)['kind'])
        self.assertEqual('repeat_at_join', join_evidence(a, 8, a, 7)['kind'])
        self.assertIsNone(join_evidence(a, 13, b, 0))
        self.assertIsNone(join_evidence(a, 12, None, 0))

    def test_cache_roundtrip_and_native_frame_count_mismatch(self):
        drifting = [filmed_frame(position) for position in (*range(3, 15), *range(20, 32))]
        row = self.source('cache', drifting, cache=True)
        first = scan_source(_FFMPEG, row)
        self.assertTrue(any(item['kind'] == 'motion_jump' for item in first['anomalies']))
        with patch('shot_continuity._decode_signatures', side_effect=AssertionError('unexpected decode')):
            self.assertEqual(first, scan_source(_FFMPEG, row))
        cache = row['cache'] / f'shot_continuity_v{SCHEMA_VERSION}.json'
        import json
        cache.write_text(json.dumps(dict(first,clock_drift={'offset_ms':400})),encoding='utf-8')
        self.assertEqual(first, scan_source(_FFMPEG, row))
        cache.write_text('{', encoding='utf-8')
        self.assertEqual(first, scan_source(_FFMPEG, row))
        with self.assertRaisesRegex(ValueError, '解码帧数'):
            scan_source(_FFMPEG, dict(row, n=len(drifting) + 1))

    def test_local_timestamp_gap_is_not_hidden_by_matching_average_rate(self):
        from picture_join import observe_sources
        path = self.media / '局部帧率变化.mkv'
        subprocess.run([str(_FFMPEG), '-v', 'error', '-nostdin', '-f', 'lavfi',
                        '-i', 'testsrc2=size=96x96:rate=25', '-frames:v', '750',
                        '-vf', "settb=expr=1/1000,setpts='40*N+if(between(N,250,649),650-N,0)'",
                        '-c:v', 'ffv1', '-threads:v', '1', '-fps_mode', 'passthrough',
                        '-enc_time_base', '1/1000', str(path)], check=True, capture_output=True)
        row = dict(path=path, fps=Fraction(25), n=750, cache=self.media/'vfr', units=[],
                   action_placement={'source_frames': [260,750]})
        self.assertEqual(scan_source(_FFMPEG, row).get('clock_drift'), dict(index=250, offset_ms=400))
        row['picture_evidence'] = {'stale': True}
        cfr = self.source('另一条原片', [filmed_frame()] * 30, fps='30000/1001')
        report = dict(warnings=[])
        observe_sources(dict(ffmpeg=_FFMPEG), [row, cfr], report)
        self.assertNotIn('picture_evidence', row)
        self.assertIn('picture_evidence', cfr)
        self.assertEqual(len(report['warnings']), 1)
        self.assertIn('400 毫秒', report['warnings'][0])
        from story_edit import anchor_actions, shot_bounds
        self.assertNotIn('action_placement', row)
        self.assertEqual(shot_bounds(row,_FFMPEG), [0,750])
        with patch('story_edit.shot_bounds',side_effect=AssertionError('unreliable timebase')):
            anchor_actions(dict(ffmpeg=_FFMPEG,model_root=self.media), self.media, [row],
                           [dict(row=cfr,line=1)], [dict(action_before='门口转身')], report)
        self.assertNotIn('action_placement', row)

    def test_offset_rounding_and_unavailable_timestamps_are_not_drift(self):
        from shot_continuity import _clock_drift
        import io
        log = io.BytesIO(b'frameclock 0 3600000 1/1000\nframeclock 1 3600033 1/1000\n'
                         b'frameclock 2 N/A 1/1000\nframeclock 3 3600100 1/1000\n')
        self.assertIsNone(_clock_drift(log, Fraction(30000,1001)))


if __name__ == '__main__':
    unittest.main()
