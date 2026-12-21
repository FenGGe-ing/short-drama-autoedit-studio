"""Regression coverage for v0.2.10 original music and SFX reuse."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import editorial_audio as fx
import original_score as score
from audio_mix_preview import SAMPLES_PER_FRAME


class OriginalMusicMeter(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.song=self.root/'music.wav'
        self.song.write_bytes(b'original')
        self.ff=self.root/'ffmpeg.exe'
        self.ff.write_bytes(b'ffmpeg')
        self.job=dict(ffmpeg=str(self.ff),evidence_cache=str(self.root/'cache'/'source-v1'))
        self.measure=self.start(patch.object(score,'measure_audio',side_effect=self.reading))
        self.decode=self.start(patch.object(score,'window',side_effect=lambda job,rows,lo,hi: (hi-lo)*SAMPLES_PER_FRAME))
        self.start(patch.object(score,'music_peak_envelope',return_value=dict(p85_dbfs=-4.,active_windows=1)))

    def start(self,p):
        obj=p.start()
        self.addCleanup(p.stop)
        return obj

    @staticmethod
    def reading(count,ffmpeg):
        return dict(samples=count,sample_rate=48000,channels=2,true_peak_dbtp=-3.26,sample_peak_dbfs=-3.35)

    def run_song(self,offset=0.,fade=4,length=48):
        cues=[dict(start_s=0.,end_s=length/25,normalization={},fade_in_s=0.,fade_out_s=fade/25)]
        rows=[dict(path=str(self.song),record_start_s=0.,record_length_frames=length,score_cue=0,
                   source_in_s=offset,source_out_s=offset+length/25,native_fades={'fade_out':fade},gain_db=0.)]
        score.calibrate(self.job,cues,rows,[])
        self.assertEqual(rows[0]['gain_db'],cues[0]['normalization']['clip_gain_db'])
        return rows[0]['gain_db']

    def test_reuse_only_raw_measurement_with_matching_source_geometry_and_tool(self):
        self.assertEqual(self.run_song(),-6.8)
        self.assertEqual(self.run_song(),-6.8)
        self.assertEqual(self.measure.call_count,1)
        self.run_song(offset=.04)
        self.run_song(fade=5)
        self.run_song(length=49)
        self.assertEqual(self.measure.call_count,4)
        old=self.song.stat()
        self.song.write_bytes(b'modified')
        os.utime(self.song,ns=(old.st_atime_ns,old.st_mtime_ns))
        self.run_song()
        self.ff.write_bytes(b'upgraded')
        self.run_song()
        self.assertEqual(self.measure.call_count,6)
        with patch.object(score,'MUSIC_METER_PEAK_DBTP',-12.):
            self.assertEqual(self.run_song(),-8.8)
        self.assertEqual(self.measure.call_count,6)

    def test_damaged_or_wrong_receipts_are_measured_again(self):
        self.run_song()
        cache=next(self.root.rglob('*.json'))
        obj=json.loads(cache.read_text(encoding='utf-8'))
        obj['result']['meter']['true_peak_dbtp']=-60.
        cache.write_text(json.dumps(obj),encoding='utf-8')
        self.assertEqual(self.run_song(),-6.8)
        cache.write_text('{broken',encoding='utf-8')
        self.assertEqual(self.run_song(),-6.8)
        self.assertEqual(self.measure.call_count,3)
        self.job.pop('evidence_cache')
        self.assertEqual(self.run_song(),-6.8)
        self.assertEqual(self.measure.call_count,4)

    def test_changed_music_during_decode_does_not_publish_receipt(self):
        def mutate(*args,**kwargs):
            self.song.write_bytes(b'longer source')
            return self.reading(*args,**kwargs)
        self.measure.side_effect=mutate
        with self.assertRaisesRegex(ValueError,'发生变化'):
            self.run_song()
        self.assertFalse(list(self.root.rglob('*.json')))

    def test_overlap_is_metered_again_only_if_either_song_was_trimmed(self):
        cues=[dict(start_s=a/25,end_s=(a+30)/25,normalization={},fade_in_s=.2,fade_out_s=.2)
              for a in (0,25,50)]
        rows=[dict(path=str(self.song),record_start_s=a/25,record_length_frames=30,score_cue=i,
                   source_in_s=0.,source_out_s=1.2,native_fades={'fade_out':5,'fade_in':5},gain_db=0.)
              for i,a in enumerate((0,25,50))]
        joins=[]
        for i,a in enumerate((25,50)):
            join=dict(kind='crossfade',id=f'fade{i}',start_frame=a,end_frame=a+5)
            joins.append(join)
            rows[i]['transition_out']=rows[i+1]['transition_in']=join.copy()
        seen=[]
        def decode(job,selected,lo,hi):
            if len(selected)==2:
                seen.append((lo,[r['gain_db'] for r in selected]))
            return (lo,hi)
        def read(bounds,ffmpeg):
            a,b=bounds
            data=self.reading((b-a)*SAMPLES_PER_FRAME,ffmpeg)
            if b-a==5:
                data.update(true_peak_dbtp=-9.71 if len(seen)==2 else -10.5,sample_peak_dbfs=-10.8)
            return data
        self.decode.side_effect=decode
        self.measure.side_effect=read
        score.calibrate(self.job,cues,rows,joins)
        self.assertEqual(seen,[(25,[-6.8,-6.8]),(50,[-6.8,-6.8]),(25,[-6.8,-7.2]),(50,[-7.2,-7.2])])
        for join in joins:
            self.assertEqual(join['meter']['true_peak_dbtp'],-10.5)
        for row in rows:
            row['gain_db']=0.
        score.calibrate(self.job,cues,rows,joins)
        self.assertEqual(len(seen),4)

    def test_sfx_retries_keep_all_attempts_and_never_share_different_mixes(self):
        detail=dict(wav_peak_dbfs=-8.,wav_max_momentary_lufs=-20.,brightness=.5)
        choices=[(name,dict(first=20,lead=0,data=np.ones((n*SAMPLES_PER_FRAME,2)),measured={},
                             sfx_perception=detail)) for name,n in [('a',2),('b',3)]]
        def background(job,mix,start,stop):
            return np.zeros(((stop-start)*SAMPLES_PER_FRAME,2))
        with patch.object(fx,'window',side_effect=background) as decode, \
             patch('audio_mix_preview.metered_effect_gain',side_effect=ValueError('不足')) as budget:
            for tracks in ([],[dict(role='sfx')]):
                with self.assertRaisesRegex(ValueError,'不足'):
                    fx._fit_in_mix({},tracks,choices,80)
            # Replaying a shifted in-memory copy is not an editable source trim.
            self.assertEqual(budget.call_count,4)
            # Both options fit the same two-second context and reuse one decode per mix.
            self.assertEqual(decode.call_count,2)
            self.assertEqual([c.args[2:] for c in decode.call_args_list],[(0,45)]*2)


if __name__=='__main__':
    unittest.main()
