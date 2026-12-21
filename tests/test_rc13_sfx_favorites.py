"""Production selection never promotes suggestions, names or stale votes."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import sfx_favorites as shelf
from sfx_guide import bound_assets, model_palette


class Favorites(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.clip=self.root/'moved.wav'
        self.clip.write_bytes(b'local approved sample')
        self.digest=hashlib.sha256(self.clip.read_bytes()).hexdigest()
        self.index=shelf.collection()
        self.good=dict(self.index['favorites'][1],sha256=self.digest,bytes=self.clip.stat().st_size,
                       label='approved.wav',in_ms=145,out_ms=2075)
        self.enterContext(patch.object(shelf,'collection',return_value=dict(collection='test',favorites=[self.good])))

    def scope(self,**kwargs):
        self.report={}
        return shelf.for_planning(kwargs,self.report)

    def test_alias_full_hash_and_replaced_namesake(self):
        duplicate=self.root/self.good['label']
        duplicate.write_bytes(self.clip.read_bytes())
        job=self.scope(sfx_candidates=[dict(path=str(p)) for p in (self.clip,duplicate)])
        self.assertEqual([r['path'] for r in bound_assets(job)],[self.clip])
        self.assertEqual([a['id'] for a in model_palette(job)],['hit_compact'])
        duplicate.write_bytes(b'x'*self.good['bytes'])
        job=self.scope(sfx_file=str(duplicate),_sfx_index='unused',music_candidates=['original'])
        self.assertFalse(bound_assets(job))
        self.assertNotIn('sfx_file',job)
        self.assertNotIn('_sfx_index',job)
        self.assertEqual(job['music_candidates'],['original'])
        self.assertTrue(self.report['warnings'])

    def test_virtual_canonical_alone_is_not_interval_identity(self):
        other='b'*64
        key=os.path.normcase(str(self.clip))
        for digest,canonical in [(other,self.digest),(self.digest,other)]:
            row=dict(path=str(self.clip),sha256=digest,canonical_sha256=canonical)
            job=self.scope(sfx_candidates=[row],_virtual_audio={'sfx':{key:(digest,canonical)}})
            self.assertEqual(len(bound_assets(job)),int(digest==self.digest))
            invalid=self.scope(sfx_candidates=[row],_virtual_audio={'sfx':{}})
            self.assertFalse(bound_assets(invalid))

    def test_same_path_conflict_is_excluded(self):
        candidate=dict(path=str(self.clip),sha256=self.digest)
        job=self.scope(sfx_candidates=[candidate,dict(candidate,sha256='d'*64)])
        self.assertFalse(bound_assets(job))

    def test_source_both_edges_and_identity_are_checked_before_saving(self):
        job=self.scope(sfx_file=str(self.clip))
        spec=dict(path=str(self.clip),role='sfx',sfx_reference='original',source_in_s=.16,source_out_s=2.04,
                  record_length_frames=47,sfx_source_version={'sha256':self.digest})
        shelf.verify_output(job,[spec])
        self.assertEqual(spec['sfx_audition']['source_ms'],[145,2075])
        for change in (dict(source_in_s=.12,record_length_frames=48),dict(source_out_s=2.08,record_length_frames=48),
                       dict(record_length_frames=49),dict(sfx_source_version={'sha256':'0'*64}),dict(sfx_reference='wav')):
            with self.subTest(change=change),self.assertRaises(ValueError):
                shelf.verify_output(job,[dict(spec,**change)])
        shelf.verify_output(job,[{'role':'music','path':'song.wav'}])

    def test_no_library_expansion_when_no_favorite_is_available(self):
        import sound_events
        from cut_decisions import sound
        blocked=self.root/'10 Essential Hit 10.mp3'
        blocked.write_bytes(b'not approved')
        job=self.scope(sfx_file=str(blocked),_sfx_index='unused')
        self.assertFalse(model_palette(job))
        self.assertFalse(sound_events._matching_assets(job,'reveal'))
        with patch('sound_library.catalog_family',side_effect=AssertionError('unapproved fallback')):
            report={}
            self.assertEqual(sound(job,self.root,[],[],50,report,include_music=False),[])
            self.assertEqual(report['favorite_sfx']['available'],0)

    def test_frozen_votes_are_unique_and_trimmed(self):
        records=self.index['favorites']
        self.assertEqual((self.index['collection'],len(records)),('8b72a8b471b5f9a3',45))
        for key in ('id','sha256','number','catalog_id'):
            self.assertEqual(len({r[key] for r in records}),45)
        self.assertFalse(any('10 Essential Hit 10' in r['label'] for r in records))
        for item in records:
            first,stop=shelf.frames(item)
            self.assertGreaterEqual(40*first,item['in_ms'])
            self.assertLessEqual(40*stop,item['out_ms'])
            self.assertTrue(first*40<=item['peak_ms']<stop*40)
        self.assertEqual([shelf.frames(r) for r in records if r['kind']=='bgm'],[(0,46)])

    def test_use_context_without_inventing_a_reward(self):
        bank=[dict(row,uses=['key_line','shock_line']) for row in self.index['favorites']]
        def choices(**kwargs):
            spot=dict(kind='speech',effect='key_line',**kwargs)
            return [item['id'] for item in shelf.rank(bank,'hit',spot,1)]
        self.assertEqual(choices(quote='已经移交警方')[0],'drum_down')
        self.assertEqual(choices(quote='三千万',final_disclosure=True)[0],'hit_clean')
        self.assertEqual(choices(quote='损失三千万')[0],'hit_compact')
        self.assertEqual(choices(quote='病人体征平稳了')[0],'ding_glint')
        self.assertNotIn('ding_chime',choices(quote='没给你发奖金'))
        self.assertNotIn('hit_dreamy3',choices(quote='惊喜吗'))
        self.assertEqual(choices(quote='我明白了',script_link={'feeling':'心寒','relation':'payoff'})[0],'drop_bead')
