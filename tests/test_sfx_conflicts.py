"""Exercise actual PCM selection, existing native sounds and post-isolation placement."""
import json
from pathlib import Path
from shutil import which
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from audio_mix_preview import effect_pcm,effect_peak,original_action
from editorial_audio import render_editorial
from isolation_sound import resolve_isolated_effects


RATE=48000
FRAME=RATE//25
FFMPEG=which('ffmpeg')


def spot(frame):
    return dict(id=f'S{frame}',beat=f'B{frame}',frame=frame,line=1,effect='shock_line',family='hit',
                kind='speech',reason='新事件',strength=2,quote='失踪')


class EffectsOnTimeline(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work=Path(tmp.name)
        self.rng=np.random.default_rng(4711)
        self.job=dict(ffmpeg=FFMPEG,evidence_cache=str(self.work/'cache'/'source-v1'))

    def wave(self,title,samples):
        path=self.work/title
        sf.write(path,samples,RATE,format='WAV',subtype='PCM_24')
        return str(path)

    def sample(self):
        t=np.arange(RATE*2)/RATE
        shape=np.where(t<.21,np.exp((t-.21)*21),np.exp((.21-t)*2))
        return shape*self.rng.normal(0,.12,len(t))

    def render(self,events,dialogue=(),*,retained=None,frames=950):
        tracks=[] if retained is None else [retained]
        report={'retained_mix':{'reference':retained}} if retained else {}
        return render_editorial(self.job,self.work,events,dialogue,tracks,[],frames,report)

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_later_rejected_hit_does_not_change_first_pcm_and_a_duplicate_alias_cannot_win(self):
        sample=self.sample()
        first=self.wave('68 Dreamy Hit 4.mp3',sample)
        alias=self.wave('Trailer Hit 06.wav',np.pad(sample,(0,720)))
        other=self.wave('Trailer Hit 24.wav',self.sample())
        self.job['sfx_candidates']=[dict(path=p) for p in [first,alias,other]]
        before=[Path(p).read_bytes() for p in (first,alias,other)]
        single,decisions=self.render([spot(50)])
        self.assertEqual(single[0]['path'],first)
        untouched=Path(single[0]['path']).read_bytes()
        accepted,decisions=self.render([spot(t) for t in (50,62,230,815)])
        reasons=[r['reason'] for r in decisions[1]['excluded_variants']]
        self.assertTrue(any('重击' in r for r in reasons))
        self.assertTrue(any('同一录音' in r for r in reasons))
        self.assertEqual([r['library_source'] for r in accepted],[first,other,first])
        self.assertEqual(untouched,Path(accepted[0]['path']).read_bytes())
        self.assertEqual(before,[Path(p).read_bytes() for p in (first,alias,other)])
        for row in accepted:
            pcm=effect_pcm(row,self.job)
            self.assertEqual(row['sfx_reference'],'original')
            self.assertEqual(row['path'],row['library_source'])
            self.assertEqual(sf.info(row['path']).subtype,'PCM_24')
            self.assertEqual(row['sfx_peak_profile'],'perceptual_sfx_v2')
            self.assertLess(row['sfx_target_dbfs'],-5.)
            self.assertAlmostEqual(effect_peak(pcm)+row['gain_db'],row['sfx_target_dbfs'],delta=.101)
            self.assertAlmostEqual(row['sfx_perception']['context_cut_db'],2.5)
            self.assertGreater(row['native_fades']['fade_out'],0)
            self.assertEqual(len(pcm),row['record_length_frames']*FRAME)
            self.assertTrue(np.allclose(pcm[-1],0,atol=2e-7))
        self.assertEqual(list(self.work.glob('叙事音效_*.wav')),[])

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_old_render_under_other_name_is_heard_even_if_it_is_excluded_from_new_placement(self):
        first=self.wave('68 Dreamy Hit 4.mp3',self.sample())
        other=self.wave('Trailer Hit 24.wav',self.sample())
        self.job['sfx_candidates']=[dict(path=p) for p in (first,other)]
        reference=self.render([spot(65)])[0][0]
        audio=effect_pcm(reference,self.job)
        start=round(reference['record_start_s']*25)
        frames=450
        bed=np.zeros((frames*FRAME,2))
        bed[start*FRAME:start*FRAME+len(audio)]=audio
        retained=dict(role='music',path=self.wave('已有分轨加配乐.wav',bed),
                      source_in_s=0.,source_out_s=frames/25,record_start_s=0.)
        self.job.update(_sfx_existing_effects=[dict(path='旧版另存.wav',display_name='已编辑的重点',
                        record_start_s=start/25,record_length_frames=len(audio)//FRAME)],
                        _sfx_protected_ranges=[[start,start+len(audio)//FRAME]])
        target=285
        accepted,notes=self.render([spot(target)],retained=retained,frames=frames)
        self.assertEqual(accepted[0]['library_source'],other)
        self.assertIn('波形',notes[0]['excluded_variants'][0]['reason'])
        # Same first recording is also baked into the voice source at the
        # target. The other allowed recording must not double that sound.
        source=np.zeros_like(bed)
        offset=(start+target-65)*FRAME
        source[offset:offset+len(audio)]=audio
        row=dict(record_start_s=0.,source_in_s=0.,source_out_s=frames/25,path=self.wave('旧动作.wav',source))
        accepted,notes=self.render([spot(target)],[row],retained=retained,frames=frames)
        self.assertFalse(accepted)
        self.assertEqual(notes[0]['status'],'source_retained')
        row['voice_isolation']={'enabled':True}
        pending,notes=self.render([spot(target)],[row],retained=retained,frames=frames)
        self.assertEqual(pending[0]['library_source'],other)
        self.assertEqual(pending[0]['isolation_match_reference']['path'],first)
        plan=dict(audio=pending,dialogue_segments=[row],sfx_mix_reference_tracks=[retained])
        self.assertEqual(resolve_isolated_effects(self.job,self.work,plan,row['path']),set())
        clear=self.wave('已分离.wav',np.zeros_like(source))
        self.assertEqual(resolve_isolated_effects(self.job,self.work,plan,clear),{0})
        self.assertEqual(pending[0]['sfx_peak_profile'],'perceptual_sfx_v2')
        self.assertLess(pending[0]['sfx_peak_dbfs'],-5.)
        self.assertIn('background_lufs_p80',pending[0]['sfx_perception'])

    def test_real_a1_result_observes_earlier_pending_and_later_fixed_effects_and_template(self):
        def row(frame,family,*,pending=True):
            path=self.wave(f'素材{frame}.wav',self.sample()[:RATE])
            return dict(path=path,role='sfx',record_start_s=frame/25,source_in_s=0,source_out_s=1.,
                        effect_family=family,attack_frame=frame,sfx_editorial=True,requires_isolated_a1_check=pending)
        choices=[row(20,'hit'),row(72,'drum'),row(200,'hit'),row(270,'whoosh_hit',pending=False),row(380,'ding')]
        plan=dict(audio=choices,timeline_frames=405)
        clear=self.wave('A1.wav',np.zeros(405*FRAME))
        keep=resolve_isolated_effects(dict(self.job,tail_has_audio=True),self.work,plan,clear,total_frames=405)
        self.assertEqual(keep,{0})
        receipt=json.loads((self.work/'隔离后音效核对.json').read_text('utf8'))
        self.assertEqual([e['status'] for e in receipt['events']],['added','held','held','held'])
        self.assertIn('片尾',receipt['events'][-1]['reason'])

    def test_action_in_a_real_speech_gap_is_not_a_loud_vowel_or_a_music_bed(self):
        mono=np.zeros(3*8000)
        mono[31*320:34*320]=self.rng.normal(0,.18,3*320)
        nearby=[[2,16],[47,65]]
        self.assertEqual(original_action(mono,0,25,'whoosh',nearby)['feature'],'existing_action')
        self.assertIsNone(original_action(mono,0,25,'whoosh',[[2,38]]))
        self.assertIsNone(original_action(mono,0,25,'whoosh',[]))
        self.assertIsNone(original_action(np.full_like(mono,.17),0,25,'hit',nearby))

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_long_impact_is_not_forced_into_the_last_fraction_of_a_second(self):
        self.job['sfx_candidates']=[dict(path=self.wave('68 Dreamy Hit 4.mp3',self.sample()))]
        self.job['tail_has_audio']=True
        clips,notes=self.render([spot(155)],frames=200)
        self.assertFalse(clips)
        self.assertIn('尾音',notes[0]['reason'])


if __name__=='__main__':
    unittest.main()
