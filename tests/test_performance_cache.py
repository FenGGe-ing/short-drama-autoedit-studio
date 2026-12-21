from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
import music_match
import sound_spotting


class AnalysisCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        decoder = self.root/'ffmpeg.exe'
        self.media = self.root/'素材.mp4'
        for path in (decoder,self.media):
            path.touch()
        self.job = dict(ffmpeg=str(decoder), evidence_cache=str(self.root/'source-v1'))

    def test_repeat_match_reuses_the_result_and_rechecks_modified_inputs(self):
        section = dict(kind='conflict', intensity=3)
        evidence = dict(mode='measured_excerpt', start_s=2., duration_s=6., score=.22,
                        appropriate=True, features={}, reason='候选评分')
        with patch.object(music_match, '_match_excerpt', return_value=evidence) as scorer:
            for _ in range(2):
                self.assertEqual(evidence, music_match.match_excerpt(self.job,self.media,6.,section,self.root))
            scorer.assert_called_once()
            music_match.match_excerpt(self.job,self.media,6.,dict(section,intensity=4),self.root)
            self.media.write_bytes(b'new media')
            music_match.match_excerpt(self.job,self.media,6.,section,self.root)
            self.assertEqual(scorer.call_count,3)

    def test_frame_cache_preserves_pixels_and_redecodes_replaced_media(self):
        clip = dict(path=str(self.media), source_in_s=0., source_out_s=1.)
        selection = dict(start_frame=0,clip=clip)
        pixels = bytes((17,63,94))*(144*216)
        with patch.object(sound_spotting.subprocess,'check_output',return_value=pixels) as decode:
            for _ in range(2):
                frame = sound_spotting._frame_image(self.job,selection,2)
                self.assertEqual(frame.tobytes(),pixels)
            decode.assert_called_once()
            self.media.write_bytes(b'replaced')
            sound_spotting._frame_image(self.job,selection,2)
            self.assertEqual(decode.call_count,2)
