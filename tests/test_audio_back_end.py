"""Regressions for energetic score changes, exact accent timing and duplicate rejection."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))

from audio_mix_preview import matching_waveform,safe_accent_gain
from isolation_sound import resolve_isolated_effects
from music_arrangement import cue_windows,mark_conflict_escalation,prioritize_music
from music_gain import music_peak_envelope
from music_match import _mismatch,metadata_fit
from music_score import extend_closing_cue,fill_closing_music
from sound_spotting import _word_point


def section(start,stop,level,phase,kind='argument'):
    return dict(start_frame=start,end_frame=stop,kind=kind,score_kind=kind,intensity=level,phase=phase,
                score=True,carry=True,scene='大厅')


class SoundBackendTests(unittest.TestCase):
    def test_closing_music_extends_through_freeze_and_moves_the_fade(self):
        with TemporaryDirectory() as temp:
            work=Path(temp)
            original=work/'配乐.wav'
            cue=dict(start_s=20.,end_s=30.,library_source='music.wav',library_source_in_s=10.,
                     fade_in_s=.55,fade_out_s=.28,section_indexes=[0])
            output=dict(cue,path=str(original),source_out_s=10.)
            sections=[section(500,750,3,'challenge'),section(750,800,2,'aftermath')]

            def write(job,path,staging,at,duration,**options):
                self.assertEqual((at,duration,options['fade_out_s']),(500,332,.72))
                self.assertTrue(options['closing'])
                self.assertEqual(options['source_start'],10.)
                staging.write_bytes(b'audio')
                options['level_receipt'].update(contiguous_source_frames=duration)
                return duration

            with patch('music_score.write_cue',side_effect=write):
                self.assertEqual(extend_closing_cue({},work,cue,output,800,sections),(750,[1]))

            self.assertEqual(cue['closing_fade'],dict(start_frame=814,end_frame=832))
            self.assertEqual(cue['section_indexes'],[0,1])
            self.assertEqual(output['end_s'],33.28)
            self.assertEqual(output['source_out_s'],13.28)
            self.assertEqual(original.read_bytes(),b'audio')

    def test_short_closing_music_uses_the_same_music_instead_of_silence(self):
        audio=np.full((8*1920,2),.2,dtype='float32')
        source=np.concatenate((audio,np.zeros((5*1920,2),dtype='float32')))
        result,source_frames=fill_closing_music(source,17)
        self.assertEqual(source_frames,8)
        self.assertEqual(result.shape,(17*1920,2))
        np.testing.assert_allclose(result,.2)

    def test_public_escalation_enters_a_distinct_strong_cue_and_holds_through_retorts(self):
        rows=[section(0,350,2,'challenge'),section(350,575,3,'challenge'),section(575,650,2,'ridicule'),
              section(650,820,3,'command'),section(820,1120,3,'restraint')]
        mark_conflict_escalation(rows)
        cues=cue_windows(rows,[])
        self.assertEqual([(item['start_frame'],item['kind']) for item in cues],[(0,'argument'),(350,'conflict')])
        self.assertEqual(cues[-1]['end_frame'],1120)
        self.assertGreater(cues[-1]['fade_in_s'],.5)

    def test_music_budget_keeps_large_turns_and_the_strong_conflict(self):
        windows=[dict(start_frame=a,end_frame=b,kind=kind,intensity=power) for a,b,kind,power in
                 [(0,550,'warmth',2),(560,660,'suspense',1),(660,1230,'conflict',3),
                  (1240,1630,'melancholy',2),(1630,1770,'light',1)]]
        self.assertEqual(prioritize_music(windows),{0,2,3})

    def test_sustained_strong_excerpt_is_eligible_and_fast_comedy_metadata_is_rejected(self):
        drive=dict(drive=.75,impact=.58,heavy_share=.44,attack_coverage=.97,layered_rate=1.,speech_risk=.11)
        weak=dict(drive=.48,impact=.25,heavy_share=.04,attack_coverage=.70,layered_rate=.14,speech_risk=.18)
        self.assertFalse(_mismatch(drive,'conflict',.83,.15))
        self.assertTrue(_mismatch(weak,'conflict',.83,.15))
        self.assertLess(metadata_fit('反派搞笑 匈牙利舞曲 管弦','conflict'),0)
        self.assertGreater(metadata_fit('女频 冲突 古典弦乐','conflict'),.8)

    def test_replayed_fx_is_located_under_a_voice_mix_with_two_fingerprint_parts(self):
        rng=np.random.default_rng(101)
        asset=rng.normal(0,.18,6800)
        clip=rng.normal(0,.04,12000)
        clip[1560:1560+len(asset)]+=.65*asset
        found=matching_waveform(clip,asset,1500)
        self.assertTrue(found['matched'])
        self.assertEqual(found['offsets_ms'],[7.5,7.5])
        self.assertFalse(matching_waveform(clip,rng.normal(0,.18,6800),1500)['matched'])

    def test_isolation_uses_the_real_wav_before_adding_a_prospective_effect(self):
        rng=np.random.default_rng(981)
        signal=rng.normal(0,.05,(48000,2)).astype('float32')
        retained=np.zeros((96000,2),dtype='float32')
        retained[19200:67200]+=signal
        with TemporaryDirectory() as folder:
            work=Path(folder)
            wave=work/'after.wav'
            effect=work/'effect.wav'
            sf.write(effect,signal,48000,subtype='PCM_24')
            track=dict(role='sfx',path=str(effect),record_start_s=.4,source_in_s=0.,source_out_s=1.,
                       requires_isolated_a1_check=True,attack_frame=10)
            plan={'audio':[track]}
            self.assertEqual(resolve_isolated_effects({},work,plan,None,'source missing'),set())
            sf.write(wave,retained,48000,subtype='PCM_24')
            self.assertEqual(resolve_isolated_effects({},work,plan,wave),set())
            sf.write(wave,retained[5*1920:],48000,subtype='PCM_24')
            self.assertEqual(resolve_isolated_effects({},work,plan,wave,first_frame=5),set())
            sf.write(wave,np.zeros_like(retained),48000,subtype='PCM_24')
            self.assertEqual(resolve_isolated_effects({},work,plan,wave),{0})
            self.assertEqual(resolve_isolated_effects({},work,plan,wave,first_frame=11),set())

    def test_peak_window_ignores_one_outlier_and_sfx_headroom_uses_the_actual_summed_signal(self):
        signal=np.full((96000,2),.2)
        signal[20000:20100]=.8
        self.assertAlmostEqual(music_peak_envelope(signal)['p85_dbfs'],-13.979,places=2)
        tone=.60*np.sin(2*np.pi*180*np.arange(4800)/48000)[:,None]
        self.assertLess(safe_accent_gain(tone,.64*tone),0.)

    def test_dialogue_hit_uses_a_quoted_word_inside_a_measured_caption(self):
        chosen=dict(words='你能不能进来是我说了算',frame=250,end=300,source='a.mp4',source_seconds=[2.,3.64])
        pairs=[(letter,2.+i*.12,2.12+i*.12) for i,letter in enumerate(chosen['words'])]
        rows={'a.mp4':{'units':pairs}}
        album=[dict(path='a.mp4',record_start_s=10.,source_in_s=2.,source_out_s=4.)]
        first=chosen['words'].index('我说了算')
        self.assertEqual(_word_point(chosen,'我说了算',rows,album),(250+first*3,'我说了算'))
        self.assertIsNone(_word_point(chosen,'你违规了',rows,album))


if __name__=='__main__':
    unittest.main()
