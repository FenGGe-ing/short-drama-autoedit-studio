import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import music_score as ms
from score_outcome import remember_music


class StandaloneRecordingHistory(unittest.TestCase):
    def setUp(self):
        self.pool=ms.BatchMusicPool()
        self.job={'_score_workspace':True,'_previous_music_paths':set(),'_batch_music_pool':self.pool}
        rng=np.random.default_rng(104)
        self.head,self.middle,self.other=(rng.random((18,128)).astype('float32') for _ in range(3))
        self.source=dict(role='music',path='original.wav',music_identity=dict(version=1,
                         head=ms.pack_signature(self.head),middle=ms.pack_signature(self.middle)))
        remember_music(self.job,[self.source,dict(self.source),dict(role='sfx')])

    def choice(self, alternative=.04,*,explicit=False,previous=False,other_middle=False):
        job=dict(self.job)
        if explicit:job['music_file']='copy.mp3'
        cat=ms.MusicCatalog(job)
        rows=[dict(path=Path('copy.mp3'),previous=previous,explicit=explicit)]
        if alternative is not None:rows.append(dict(path=Path('other.mp3'),previous=False,explicit=False))
        cat.probe=lambda path:(self.head*1.01 if path==rows[0]['path'] else self.other,.5)
        cat.middle=lambda path:self.other if other_middle else self.middle
        class Rank:
            def shortlist(self,count,blocked,**kwargs):return [r for r in rows if r['path'] not in blocked][:count]
        def evaluate(job,work,window,choices,matcher):
            return [(r,dict(appropriate=True,score=0. if r==rows[0] else alternative,
                            metadata_fit=0.,acoustic_score=0.)) for r in choices]
        attempts=[]
        window=dict(start_frame=0,end_frame=50,render_start=0,render_end=50,kind='warmth')
        with patch('music_arrangement.evaluate',side_effect=evaluate),patch('music_match.dialogue_weight',return_value=0.),\
             patch.object(ms,'_try_stem',side_effect=lambda job,work,window,row,*a:dict(row=row)):
            answer=ms._choose_stem(job,Path('.'),window,Rank(),cat,1,'demo',attempts)
        return answer['row']['path'].name,attempts[0]['candidates'][0]

    def test_comparable_distinct_music_wins_against_other_encoding(self):
        title,trial=self.choice()
        self.assertEqual(title,'other.mp3')
        self.assertTrue(trial['previous_recording'])
        self.assertAlmostEqual(trial['selection_cost'],.08)

    def test_only_or_clearly_better_recording_stays_available(self):
        for score in (.15,None):
            self.assertEqual(self.choice(score)[0],'copy.mp3')

    def test_no_double_penalty(self):
        picked,trial=self.choice(.1,previous=True)
        self.assertEqual(picked,'copy.mp3')
        self.assertAlmostEqual(trial['selection_cost'],.08)

    def test_explicit_music_overrides_history(self):
        title,trial=self.choice(explicit=True)
        self.assertEqual(title,'copy.mp3')
        self.assertNotIn('previous_recording',trial)

    def test_introduction_alone_does_not_confuse_two_distinct_middles(self):
        self.assertEqual(self.choice(other_middle=True)[0],'copy.mp3')

    def test_no_workspace_or_no_batch(self):
        for key in ('_score_workspace','_batch_music_pool'):
            self.assertFalse(ms.MusicCatalog({k:v for k,v in self.job.items() if k!=key}).last_recordings)

    def test_clips_collapse_retain_on_empty_and_roll_over_once(self):
        self.assertEqual(len(self.pool.last_recordings),1)
        remember_music(self.job,[])
        self.assertEqual(len(self.pool.last_recordings),1)
        newer=dict(self.source,path='other.wav',music_identity=dict(self.source['music_identity'],head=ms.pack_signature(self.other)))
        remember_music(self.job,[newer])
        self.assertEqual(len(self.pool.last_recordings),1)
        self.assertEqual(self.choice()[0],'copy.mp3')

    def test_external_neighbors_stay_strict(self):
        cat=ms.MusicCatalog(dict(self.job,adjacent_music=[self.source]))
        cat.probe=lambda path:(self.head,.5)
        cat.middle=lambda path:self.middle
        self.assertFalse(cat.eligible(Path('other-name.m4a')))
