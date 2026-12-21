"""Offline checks for episode-local shortlist reuse and original-song continuity."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import music_score
import local_evidence
import music_match
from music_arrangement import AuditionOrder
from music_passage import SAMPLES_PER_FRAME


def candidate(name, tag='', *, previous=False, explicit=False):
    return dict(path=Path(name),description=tag,previous=previous,explicit=explicit)


class AuditionOrderTests(unittest.TestCase):
    def test_refresh_folder_quota_and_recording_exclusions_on_each_pass(self):
        pool=[candidate('chosen/x',-1,explicit=True),candidate('a/1',1),candidate('a/2',.95),
              candidate('b/3',.8),candidate('c/4',.7),candidate('d/5',.7,previous=True),
              candidate('e/6',0),candidate('f/7',-.5)]
        order=AuditionOrder(pool,'warmth',1,lambda value,kind:value)
        self.assertEqual(order.shortlist(5),[pool[i] for i in (0,1,3,6,2)])
        blocked={pool[i]['path'] for i in (0,1,3,6)}
        self.assertEqual(order.shortlist(5,blocked),[pool[i] for i in (2,4,5)])
        self.assertEqual(order.shortlist(1),pool[:1])
        self.assertEqual(order.shortlist(0),[])

    def test_repeated_scenes_share_ranking_but_keep_separate_auditions_and_songs(self):
        pool=[candidate(f'{i%3}/{i}.wav',i) for i in range(45)]
        spans=[dict(kind='warmth',intensity=1,start_frame=i*100,end_frame=(i+1)*100,
                    render_start=i*100,render_end=(i+1)*100,hard_boundary=True) for i in range(3)]
        catalog=music_score.MusicCatalog({})
        catalog.eligible=lambda path: True
        catalog.recording=lambda path: None
        catalog.select=lambda path: catalog.selected.add(path)
        seen=[]

        def evaluate(job,work,section,rows,match):
            paths={r['path'] for r in rows}
            self.assertFalse(paths & catalog.selected)
            if len(seen)%2:
                self.assertFalse(paths & seen[-1])
            seen.append(paths)
            return [(r,dict(score=0.,appropriate=len(seen)%2==0)) for r in rows]

        with patch('music_match.metadata_fit',return_value=1.) as score, \
                patch('music_arrangement.evaluate',side_effect=evaluate), \
                patch('music_score._try_stem',side_effect=lambda job,work,w,r,*args:dict(row=r)):
            stems=music_score._pick_windows({'episode':3},Path('.'),spans,pool,catalog,
                                            {'warmth':'温情'},[],[],[])
        self.assertEqual(score.call_count,len(pool))
        self.assertEqual([len(batch) for batch in seen],[12,8]*3)
        self.assertEqual(len({s['row']['path'] for s in stems}),3)

    def test_distinct_strength_scales_and_history_never_share_rankings(self):
        pool=[candidate('a/x','日常 轻松'),candidate('b/y','轻松 搞笑')]
        spans=[dict(kind='light',intensity=value,hard_boundary=True,start_frame=i*100,end_frame=(i+1)*100)
               for i,value in enumerate((1,1.,1))]
        picks=[]

        def choose(job,work,w,order,*args):
            picks.append(order.shortlist(1)[0]['path'])
            return dict(found=True)

        def fit(description,kind,*,intensity):
            return 1. if type(intensity) is float or description=='日常 轻松' else .8

        with patch('music_match.metadata_fit',side_effect=fit),patch('music_score._choose_stem',side_effect=choose):
            for episode in (1,2):
                pool[0]['previous']=episode==1
                pool[1]['previous']=episode==2
                music_score._pick_windows({'episode':episode},Path('.'),spans,pool,music_score.MusicCatalog({}),
                                          {'light':'轻松'},[],[],[])
        a,b=[r['path'] for r in pool]
        self.assertEqual(picks,[a,b,a,a,a,a])


class OriginalPassageTests(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.track=self.root/'song.wav'
        self.track.write_bytes(b'original')
        self.decoder=self.root/'ffmpeg'
        self.decoder.write_bytes(b'decoder')
        self.job=dict(_music_originals=True,ffmpeg=str(self.decoder),evidence_cache=str(self.root/'source-v1'))
        pcm=np.full((140*SAMPLES_PER_FRAME,2),.16,dtype='float32')
        decoder=patch.object(music_score,'decode',return_value=pcm)
        self.decode=decoder.start()
        self.addCleanup(decoder.stop)

    def passage(self, *, offset=.5, length=100, duration=100, bpm=None, start=20):
        window=dict(start_frame=start,end_frame=start+duration,render_start=start,render_end=start+duration,
                    dialogue_density=.5)
        row=dict(path=self.track,explicit=False)
        match=dict(start_s=offset,source_passage_frames=length,bpm=bpm)
        return music_score._try_stem(self.job,self.root,window,row,match,self.root/'out.wav',[])

    def test_reuse_only_same_content_geometry_and_decoder_across_different_story_positions(self):
        first=self.passage()
        second=self.passage(start=800)
        self.assertEqual(first['level'],second['level'])
        self.assertEqual(second['start'],800)
        self.assertEqual(self.decode.call_count,1)
        self.passage(offset=.54)
        self.passage(length=101,duration=101)
        loop=self.passage(duration=135,bpm=120)
        self.assertEqual(loop['level'],self.passage(duration=135,bpm=120)['level'])
        self.assertIsNotNone(loop['level']['phrase_join'])
        self.passage(duration=135,bpm=140)
        self.passage(duration=136,bpm=120)
        self.assertEqual(self.decode.call_count,6)
        old=self.track.stat()
        self.track.write_bytes(b'new song')
        os.utime(self.track,ns=(old.st_atime_ns,old.st_mtime_ns))
        self.passage()
        self.decoder.write_bytes(b'changed decoder')
        self.passage()
        self.assertEqual(self.decode.call_count,8)

    def test_damaged_receipt_is_remeasured_and_cache_is_optional(self):
        self.passage()
        receipt=next(self.root.rglob('*.json'))
        data=json.loads(receipt.read_text(encoding='utf-8'))
        data['result']['source_passage_frames']=25
        receipt.write_text(json.dumps(data),encoding='utf-8')
        self.assertEqual(self.passage()['level']['source_passage_frames'],100)
        receipt.write_text('{',encoding='utf-8')
        self.passage()
        self.job.pop('evidence_cache')
        self.passage()
        self.assertEqual(self.decode.call_count,4)

    def test_changed_or_silent_song_cannot_publish_a_success(self):
        def changed(*args,**kwargs):
            self.track.write_bytes(b'changed during inspection')
            return self.decode.return_value
        self.decode.side_effect=changed
        with self.assertRaisesRegex(ValueError,'发生变化'):
            self.passage()
        self.decode.side_effect=None
        self.decode.return_value.fill(0.)
        with self.assertRaisesRegex(ValueError,'静音'):
            self.passage()
        self.assertEqual(list(self.root.rglob('*.json')),[])

    def test_one_source_hash_per_render_including_native_metering(self):
        from original_score import _meter_sources
        with patch.object(local_evidence,'fingerprint',wraps=local_evidence.fingerprint) as digest:
            for _ in range(2):
                self.job['_music_source_fingerprints']={}
                self.passage()
                _meter_sources(self.job,[dict(path=str(self.track))])
            self.assertEqual(digest.call_count,2)
            self.track.write_bytes(b'changed before calibration')
            with self.assertRaisesRegex(ValueError,'发生变化'):
                _meter_sources(self.job,[dict(path=str(self.track))])

    def test_missing_intro_fingerprint_is_not_a_valid_song_identity(self):
        key=[local_evidence.asset_identity(self.track),local_evidence.asset_identity(self.decoder),'intro']
        cache=local_evidence.cache_path(self.job,'music-signatures-v1',key)
        local_evidence.save(cache,dict(signature=None,energy=.8))
        intro=np.ones((12,128),dtype='float32')
        with patch.object(music_score,'probe_music',return_value=(intro,.4)) as probe:
            for _ in range(2):
                signature,energy=music_score.MusicCatalog(self.job).read(self.track)
                self.assertEqual(energy,.4)
                self.assertTrue(signature.any())
            probe.assert_called_once()

    def test_wrong_duration_or_damaged_retry_offsets_are_rescored(self):
        section=dict(kind='warmth',intensity=1)
        good=dict(mode='measured_excerpt',appropriate=True,features={},reason='measured',
                  start_s=1.,duration_s=4.,analyzed_seconds=7.,score=.1,
                  alternatives=[dict(appropriate=True,start_s=2.,score=.2)])
        args=(self.job,self.track,4.,section,self.root)
        with patch.object(music_match,'_match_excerpt',return_value=good) as scorer:
            music_match.match_excerpt(*args)
            cache=next(self.root.rglob('*.json'))
            for fault in (dict(start_s=3.1),dict(duration_s=3.),dict(alternatives=[{}]),
                          dict(alternatives=[dict(start_s=4.,appropriate=True,score=.2)])):
                local_evidence.save(cache,dict(good,**fault))
                self.assertEqual(music_match.match_excerpt(*args),good)
            self.assertEqual(music_match.match_excerpt(*args),good)
            self.assertEqual(scorer.call_count,5)


if __name__=='__main__':
    unittest.main()
