import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
import audio_mix_preview as preview
import music_score


class MusicSources(TestCase):
    def test_mpeg2_layer3_requires_both_the_short_frame_and_the_seek_tag(self):
        import json
        from tempfile import TemporaryDirectory
        packet=dict(pts=0,duration=368640,pos=216,side_data_list=[dict(skip_samples=1105)])
        probe=dict(packets=[packet],streams=[dict(codec_name='mp3',sample_rate='22050',start_pts=707200,time_base='1/14112000')])
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'speech.mp3'
            for idx,(sync,magic,ans) in enumerate([(b'\xff\xf3',b'Info',1681),(b'\xff\xfb',b'Info',0),
                                                   (b'\xff\xf3',b'Fake',0),(b'\xff\xf3',b'Xing',1681)]):
                p.write_bytes(sync+bytes(19)+magic+bytes(230))
                with patch.object(preview.subprocess,'check_output',return_value=json.dumps(probe)):
                    self.assertEqual(preview._encoded_music_lead('probe',p,255,idx),round(ans*48000/22050))

    def test_video_is_not_standalone_original_audio(self):
        job=dict(music_candidates=[dict(path='OST.MP4'),dict(path='score.m4a'),dict(path='cue.MOV'),dict(path='song.flac')])
        def paths(items):
            return [r['path'].name for r in items]
        self.assertEqual(paths(music_score.candidate_paths(job)),['score.m4a','song.flac'])
        cache=music_score.BatchMusicPool()
        self.assertEqual(paths(cache.for_episode(job,set())),['score.m4a','song.flac'])
        with self.assertRaisesRegex(ValueError,'独立音频'):
            music_score.candidate_paths(dict(job,music_file='only.mp4'))

    def test_standalone_mix_and_native_audio_share_the_25fps_clock(self):
        def start(fps,method='resolve_reference',source_fps=None):
            job=preview.with_score_clock(dict(_score_workspace=True),
                dict(score_evidence=dict(audio_method=method,native_fps=fps)))
            row=dict(source_in_s=25.34,path='bed.mp3')
            if source_fps:row.update(source_fps=source_fps)
            with patch.object(preview,'_music_lead',return_value=0),patch.object(preview,'source_pcm',
                    return_value=np.zeros((1920,2),dtype='float32')) as read:
                preview._music_for_effect(job,row,0,1,dual_mono=False)
            return read.call_args.args[2]
        self.assertAlmostEqual(start(25),634/25)
        self.assertAlmostEqual(start('25.0'),634/25)
        self.assertAlmostEqual(start(25,source_fps=30),760/30)
        self.assertAlmostEqual(start(None),25.34)
        self.assertAlmostEqual(start(30),25.34)
        self.assertAlmostEqual(start(25,'unverified'),25.34)
