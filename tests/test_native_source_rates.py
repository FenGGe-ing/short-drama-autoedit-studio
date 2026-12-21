"""Video and its linked dialogue must use the same measured timebase at writeback."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

ENGINE = Path(__file__).resolve().parents[1]/'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE/'resolve_components/scripts')]
from audio_track_contract import new_plan
from native import clips
from native_media_preflight import _source_facts


class SourceRateTests(unittest.TestCase):
    def test_native_ntsc_label_does_not_add_a_frame_at_a_trimmed_end(self):
        for numerator, first, length in ((24000, 5, 1639), (30000, 5, 1399), (60000, 12, 2599),
                                         (48000, 12, 3278), (120000, 24, 5198)):
            rate = Fraction(numerator, 1001)
            duration = int(length * 25 / rate)
            path = 'test-source.mp4'
            with self.subTest(fps=rate):
                source = _source_facts(dict(FPS=str(round(float(rate), 3)), Type='Video',
                                             Start='11', End=str(10+first+length), Frames=str(first+length)))
                spec = dict(path=path, has_audio=True, source_in_s=float(first/rate),
                            source_out_s=float((first+length)/rate), source_fps=float(rate),
                            record_start_s=0., record_length_frames=duration, gain_db=0.)
                plan = new_plan(dict(segments=[spec], dialogue_segments=[dict(spec)],
                                     audio=[], timeline_frames=duration), False)
                facts = {clips.file_key(path): source}
                rows, _, _, _ = clips.add_rows(plan, facts)
                self.assertEqual([r['kind'] for r in rows], ['video', 'audio'])
                for row in rows:
                    self.assertEqual((row['in'],row['out'],row['duration']),
                                     (11+first,11+first+length,duration))
                    self.assertEqual(row['source_fps'], float(rate))
                self.assertEqual(source['fps'], round(float(rate),3))
                # Actual media bounds and plan duration are still mandatory.
                with self.assertRaisesRegex(RuntimeError,'Invalid addressable range'):
                    clips.add_rows(plan,{clips.file_key(path):dict(source,out=source['out']-1)})
                with self.assertRaisesRegex(RuntimeError,'画面计划与素材原生时长不同'):
                    clips.add_rows(dict(plan,segments=[dict(spec,record_length_frames=duration+1)]),facts)

    def test_true_decimal_media_and_unrelated_rates_are_not_reinterpreted(self):
        video = dict(fps=29.97,media_kind='video')
        for value in (None, 29.97, 30., 29.9701, '30000/1001'):
            self.assertEqual(clips._conform_rate(video,dict(source_fps=value)),29.97)
        spec = dict(source_fps=30000/1001)
        self.assertEqual(clips._conform_rate(dict(video,media_kind='audio'),spec),29.97)
        self.assertEqual(clips._conform_rate(dict(video,fps=24),spec),24)
