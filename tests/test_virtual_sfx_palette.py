"""Virtual-library editorial SFX, using generated files and no Resolve/API."""
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import editorial_audio
import sfx_guide
from sound_library import bind_palette, palette_hint


RATE=48000


def spot(frame=75,family='hit',effect='shock_line'):
    return dict(id='anchor',beat='beat',line=1,kind='speech',frame=frame,
                family=family,effect=effect,strength=2,priority=2,
                quote='变化',proof='确认变化',reason='已核实落点')


class VirtualSfxPaletteTests(unittest.TestCase):
    def setUp(self):
        self.work=Path(self.enterContext(TemporaryDirectory(dir=os.environ.get('SFX_PALETTE_TEST_ROOT'))))
        self.rng=np.random.default_rng(20261217)

    def effect(self,name,kind='hit',seconds=1.8):
        path=self.work/name
        path.parent.mkdir(parents=True,exist_ok=True)
        t=np.arange(round(RATE*seconds))/RATE
        if kind=='hit':
            envelope=np.where(t<.2,np.exp((t-.2)*18),np.exp((.2-t)*3.8))
            samples=(.18*np.sin(2*np.pi*90*t)+.09*self.rng.normal(size=len(t)))*envelope
        elif kind=='whoosh':
            envelope=np.where(t<.45,np.exp((t-.45)*8),np.exp((.45-t)*4))
            samples=.14*self.rng.normal(size=len(t))*envelope
        elif kind=='ding':
            envelope=np.where(t<.08,np.exp((t-.08)*30),np.exp((.08-t)*4))
            samples=.18*np.sin(2*np.pi*1100*t)*envelope
        elif kind=='voice':
            envelope=np.where(t<.08,t/.08,np.where(t<1.,1.,np.maximum(0,1-(t-1.)*4)))
            samples=envelope*(.14*np.sin(2*np.pi*160*t)+.07*np.sin(2*np.pi*320*t)
                              +.05*np.sin(2*np.pi*480*t)+.03*np.sin(2*np.pi*640*t))
        else:
            samples=.12*np.sin(2*np.pi*140*t)
        sf.write(path,samples,RATE,format='WAV',subtype='PCM_24')
        return path

    def render(self,rows,event=None,*,frames=200,extra=None):
        job=dict(sfx_candidates=rows,**(extra or {}))
        report={'editorial_sound_spots':{'events':[]}}
        tracks,receipts=editorial_audio.render_editorial(
            job,self.work,[event or spot()],[],[],[],frames,report)
        return tracks,receipts,report['editorial_sound_mix']

    def test_category_and_exact_directory_are_hints_with_precise_families(self):
        hit=self.effect('重击/001.wav')
        whoosh=self.effect('sweeps/001.wav','whoosh')
        ding=self.effect('bells/001.wav','ding')
        rows=[dict(path=str(hit),category='重音'),dict(path=str(whoosh),category='转场'),
              dict(path=str(ding),category='提示音')]
        banks=bind_palette(rows)
        self.assertEqual(banks['hit'],[hit])
        self.assertEqual(banks['whoosh'],[whoosh])
        self.assertEqual(banks['ding'],[ding])
        self.assertEqual(palette_hint(dict(path=str(hit),category=''),'hit'),'directory_hint')
        neutral=self.effect('neutral/001.wav')
        for category,family in (('音效 冲击 反转重音','hit'),('重音 出场鼓','drum'),
                                ('转场 重音 扫风重击','whoosh_hit'),('提示音 心理下沉','drop')):
            with self.subTest(category=category):
                matching=bind_palette([dict(path=str(neutral),category=category)])
                self.assertEqual([key for key,value in matching.items() if value],[family])
        self.assertFalse(any(bind_palette([dict(path=str(neutral),category='提示音 水滴')]).values()))
        for row,family,effect in ((rows[0],'hit','shock_line'),
                                  (rows[1],'whoosh','visual_transition'),
                                  (rows[2],'ding','clue_ding')):
            with self.subTest(family=family):
                tracks,receipts,report=self.render([row],spot(family=family,effect=effect))
                self.assertEqual(len(tracks),1,receipts)
                self.assertEqual(receipts[0]['reason_code'],'added')
                self.assertEqual(report['reason_counts'],{'added':1})
                self.assertEqual(tracks[0]['library_provenance']['match'],'category_hint')
                self.assertEqual(tracks[0]['library_provenance']['sha256'],sha256(Path(row['path']).read_bytes()).hexdigest())
                self.assertEqual(tracks[0]['library_sha256'],tracks[0]['library_provenance']['sha256'])

    def test_ambiguous_coarse_history_conflicts_and_foley_are_not_promoted(self):
        path=self.effect('001.wav')
        for category in ('音效','历史分类提示：打击与重音','重音 提示音','门声','脚步','拍桌'):
            with self.subTest(category=category):
                self.assertFalse(any(bind_palette([dict(path=str(path),category=category)]).values()))
        named=self.effect('轻扫风.wav','whoosh')
        self.assertFalse(any(bind_palette([dict(path=str(named),category='重音')]).values()))
        environment=self.effect('长环境/001.wav')
        self.assertFalse(any(bind_palette([dict(path=str(environment),category='重音')]).values()))
        foley=self.effect('拍桌.wav')
        self.assertFalse(any(bind_palette([dict(path=str(foley),category='重音')]).values()))

    def test_voice_long_and_wrong_shape_are_screened(self):
        speech=self.effect('Trailer Hit 06.wav','voice')
        long=self.effect('long/001.wav',seconds=8)
        steady=self.effect('steady/001.wav','steady')
        for path,expected in ((speech,'voice_risk'),(long,'duration'),(steady,'no_attack')):
            with self.subTest(path=path):
                tracks,notes,report=self.render([dict(path=str(path),category='重音')])
                self.assertFalse(tracks,notes)
                self.assertEqual(notes[0]['reason_code'],expected)
                self.assertEqual(report['excluded_counts'].get(expected),1)

    def test_missing_candidate_tail_space_and_protected_are_distinct(self):
        path=self.effect('001.wav')
        rows=[dict(path=str(path),category='重音')]
        _,missing,r1=self.render([])
        _,tail,r2=self.render(rows,spot(98),frames=100)
        _,blocked,r3=self.render(rows,spot(75),extra={'_sfx_protected_ranges':[(70,80)]})
        self.assertEqual(missing[0]['reason_code'],'no_candidate')
        self.assertEqual(tail[0]['reason_code'],'tail_space')
        self.assertEqual(blocked[0]['reason_code'],'protected')
        for report,code in ((r1,'no_candidate'),(r2,'tail_space'),(r3,'protected')):
            self.assertEqual(report['reason_counts'].get(code),1)

    def test_verified_equivalent_keeps_real_and_canonical_hashes(self):
        original=self.effect('known.wav')
        alias=self.work/'001.wav'
        alias.write_bytes(original.read_bytes()+b'harmless trailing test metadata')
        np.testing.assert_array_equal(sf.read(str(original))[0],sf.read(str(alias))[0])
        canonical=sha256(original.read_bytes()).hexdigest()
        actual=sha256(alias.read_bytes()).hexdigest()
        self.assertNotEqual(actual,canonical)
        variant=dict(sfx_guide.VARIANTS[0],id='test_hit',sha256=canonical,
                     label='known.wav',family='hit',uses=['shock_line'],seconds=1.8)
        row=dict(path=str(alias),category='',sha256=actual,canonical_sha256=canonical)
        registry={'sfx':{os.path.normcase(str(alias)):(actual,canonical)}}
        with patch.object(sfx_guide,'VARIANTS',(variant,)):
            self.assertEqual(sfx_guide.bound_assets({'sfx_candidates':[row]}),[])
            bound=sfx_guide.bound_assets({'sfx_candidates':[row],'_virtual_audio':registry})
            self.assertEqual(bound[0]['identity_proof'],'verified_canonical')
            tracks,notes,report=self.render([row],extra={'_virtual_audio':registry})
        self.assertEqual(len(tracks),1,notes)
        self.assertEqual(tracks[0]['library_sha256'],actual)
        self.assertEqual(tracks[0]['library_canonical_sha256'],canonical)
        self.assertEqual(tracks[0]['library_provenance']['sha256'],actual)
        self.assertEqual(tracks[0]['library_provenance']['canonical_sha256'],canonical)
        self.assertEqual(report['palette_evidence']['hit'][0]['match'],'verified_canonical')

    def test_stale_registered_file_and_conflicting_rows_are_rejected(self):
        path=self.effect('001.wav')
        actual=sha256(path.read_bytes()).hexdigest()
        stale='0'*64
        row=dict(path=str(path),category='重音',sha256=stale,canonical_sha256=stale)
        registry={'sfx':{os.path.normcase(str(path)):(stale,stale)}}
        tracks,notes,report=self.render([row],extra={'_virtual_audio':registry})
        self.assertFalse(tracks)
        self.assertEqual(notes[0]['reason_code'],'candidate_unavailable')
        self.assertNotEqual(actual,stale)
        duplicate=dict(row,category='提示音')
        tracks,notes,report=self.render([row,duplicate])
        self.assertFalse(tracks)
        self.assertEqual(report['candidate_counts']['conflicting_paths'],1)
        # A conflicting path cannot re-enter through a known recording ID.
        known=dict(sfx_guide.VARIANTS[0],id='conflicting_hit',sha256=actual,
                   label='known.wav',family='hit',uses=['shock_line'],seconds=1.8)
        row=dict(path=str(path),category='重音',sha256=actual,canonical_sha256=actual)
        duplicate=dict(row,category='提示音')
        registry={'sfx':{os.path.normcase(str(path)):(actual,actual)}}
        with patch.object(sfx_guide,'VARIANTS',(known,)):
            tracks,notes,report=self.render([row,duplicate],extra={'_virtual_audio':registry})
        self.assertFalse(tracks)
        self.assertEqual(report['candidate_counts']['conflicting_paths'],1)
        self.assertEqual(report['candidate_counts']['verified_recordings'],0)

    def test_same_name_distinct_verified_recordings_do_not_share_title_identity(self):
        first=self.effect('a/001.wav')
        second=self.effect('b/001.wav')
        rows=[]
        registered={}
        for path in (first,second):
            digest=sha256(path.read_bytes()).hexdigest()
            rows.append(dict(path=str(path),category='重音',sha256=digest,canonical_sha256=digest))
            registered[os.path.normcase(str(path))]=(digest,digest)
        one=spot(75)
        two=dict(spot(230),id='next',beat='next')
        report={'editorial_sound_spots':{'events':[]}}
        tracks,notes=editorial_audio.render_editorial(
            dict(sfx_candidates=rows,_virtual_audio={'sfx':registered}),
            self.work,[one,two],[],[],[],400,report)
        self.assertEqual(len(tracks),2,notes)
        self.assertEqual({track['path'] for track in tracks},{str(first),str(second)})

    def test_verified_existing_sound_keeps_source_provenance(self):
        path=self.effect('001.wav')
        digest=sha256(path.read_bytes()).hexdigest()
        row=dict(path=str(path),category='重音',sha256=digest,canonical_sha256=digest)
        registry={'sfx':{os.path.normcase(str(path)):(digest,digest)}}
        proof=dict(matched=True,correlations=[.99,.98],offsets_ms=[0.,0.])
        with patch.object(editorial_audio,'matching_accent',return_value=proof):
            tracks,notes,report=self.render([row],extra={'_virtual_audio':registry})
        self.assertFalse(tracks)
        self.assertEqual(notes[0]['status'],'source_retained')
        self.assertEqual(notes[0]['library_provenance']['sha256'],digest)
        self.assertEqual(notes[0]['library_provenance']['canonical_sha256'],digest)
        self.assertEqual(report['reason_counts'],{'source_retained':1})


if __name__=='__main__':
    unittest.main()
