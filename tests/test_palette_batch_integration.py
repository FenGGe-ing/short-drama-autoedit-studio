"""Cross-timeline editorial SFX selection, with generated local audio only."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import editorial_audio as audio
import sfx_guide
import sound_library

RATE=48000


def spot(asset=None):
    row=dict(id='turn',beat='beat',line=1,kind='speech',frame=75,
             family='hit',effect='shock_line',strength=2,priority=2,
             quote='变化',proof='局势发生变化',reason='确认信息变化')
    if asset: row['asset_id']=asset
    return row


class BatchSelectionTests(unittest.TestCase):
    def test_single_tick_source_trim_moves_preroll_not_attack(self):
        anchor=audio.STEP*5//2
        facts=dict(onset=0,impact=anchor,arrival=anchor,state={},recording_id='synthetic')
        with patch.object(audio,'release_span',return_value=(55,70)), patch.object(
                audio,'select_effect',return_value={'measured':{}}) as select:
            self.assertTrue(audio._excerpt((None,facts),40,0,100,'hit',2))
            args=select.call_args.kwargs
            self.assertEqual(args['begin'],0)
            self.assertEqual(args['first']+args['lead'],40)
            self.assertEqual(args['anchor'],anchor)
            self.assertIsNone(audio._excerpt((None,facts),40,38,100,'hit',2))
            select.assert_called_once()

    def setUp(self):
        self.work=Path(self.enterContext(TemporaryDirectory(dir=os.environ.get('SFX_PALETTE_TEST_ROOT'))))

    def effect(self,name,seed):
        path=self.work/name;path.parent.mkdir(parents=True,exist_ok=True)
        rng=np.random.default_rng(seed);t=np.arange(RATE*2)/RATE
        envelope=np.where(t<.12,np.exp((t-.12)*26),np.exp((.12-t)*4.2))
        pcm=(.15*np.sin(2*np.pi*(80+seed*7)*t)+.055*rng.normal(size=len(t)))*envelope
        sf.write(path,pcm,RATE,format='WAV',subtype='PCM_24')
        return path

    def render(self,job,event=None):
        report={'editorial_sound_spots':{'events':[],'standby':[]}}
        tracks,notes=audio.render_editorial(dict(job),self.work,[event or spot()],[],[],[],200,report)
        return tracks,notes[0],report['editorial_sound_mix']

    def test_measured_headroom_rejection_is_not_a_decoder_failure(self):
        path=self.effect('sample/001.wav',1)
        job={'sfx_candidates':[dict(path=str(path),category='重音')]}
        for error,code in ((audio.MixHeadroomError('超出真峰上限'),'mix_headroom'),
                           (ValueError('预览解码失败'),'preview_error')):
            with patch.object(audio,'metered_effect_window',side_effect=error):
                tracks,note,_=self.render(job)
                self.assertEqual(tracks,[])
                self.assertEqual(note['reason_code'],code)

    def test_five_timelines_use_distinct_available_recordings_before_reuse(self):
        paths=[self.effect(f'{n}/001.wav',n) for n in (1,2,3)]
        history=[];job={'sfx_candidates':[dict(path=str(p),category='重音') for p in paths],
                       '_batch_sfx_history':history}
        chosen=[]
        for _ in range(5):
            before=deepcopy(history)
            tracks,note,_=self.render(job)
            self.assertEqual(history,before)
            self.assertEqual(note['status'],'added')
            self.assertEqual(len(tracks),1)
            self.assertEqual(note['library_provenance']['sha256'],tracks[0]['library_sha256'])
            self.assertTrue(note.get('recording_id'))
            chosen.append(note['library_source'])
            history.append(note)
        self.assertEqual(len(set(chosen[:3])),3)
        self.assertTrue(all(p in chosen[:3] for p in chosen[3:]))

    def test_single_good_recording_can_repeat_with_reason(self):
        path=self.effect('only/001.wav',1)
        history=[];job={'sfx_candidates':[dict(path=str(path),category='重音')],
                       '_batch_sfx_history':history}
        _,first,_=self.render(job);history.append(first)
        tracks,second,_=self.render(job)
        self.assertEqual(len(tracks),1)
        self.assertEqual(second['library_source'],str(path))
        self.assertEqual(second['batch_selection']['previous_uses'],1)
        self.assertEqual(second['batch_selection']['match'],'content_hash')
        self.assertIn('保留',second['batch_selection']['reason'])

    def test_renamed_same_bytes_do_not_count_as_a_fresh_recording(self):
        first=self.effect('a/001.wav',1);alias=self.work/'b'/'001.wav';alias.parent.mkdir()
        alias.write_bytes(first.read_bytes())
        other=self.effect('c/001.wav',2)
        rows=[dict(path=str(p),category='重音') for p in (first,alias,other)]
        job={'sfx_candidates':rows,'_batch_sfx_history':[]}
        _,one,_=self.render(job);job['_batch_sfx_history'].append(one)
        _,two,_=self.render(job)
        self.assertEqual(two['library_source'],str(other))

    def test_verified_virtual_alias_avoids_a_previously_used_canonical_recording(self):
        first=self.effect('a/001.wav',1);alias=self.work/'b'/'001.wav';alias.parent.mkdir()
        alias.write_bytes(first.read_bytes()+b'test-only-tag')
        other=self.effect('c/001.wav',2)
        canonical=sha256(first.read_bytes()).hexdigest()
        rows=[];registered={}
        for path,target in ((first,canonical),(alias,canonical),(other,sha256(other.read_bytes()).hexdigest())):
            actual=sha256(path.read_bytes()).hexdigest()
            rows.append(dict(path=str(path),category='重音',sha256=actual,canonical_sha256=target))
            registered[os.path.normcase(str(path))]=(actual,target)
        job={'sfx_candidates':rows,'_virtual_audio':{'sfx':registered},'_batch_sfx_history':[]}
        _,one,_=self.render(job);job['_batch_sfx_history'].append(one)
        _,two,_=self.render(job)
        self.assertEqual(two['library_source'],str(other))
        self.assertEqual(two['library_provenance']['canonical_sha256'],sha256(other.read_bytes()).hexdigest())

    def test_registered_virtual_use_hint_must_still_pass_source_and_waveform_checks(self):
        path=self.effect('unlabeled/001.wav',1)
        digest=sha256(path.read_bytes()).hexdigest()
        row=dict(path=str(path),category='历史分类提示：打击与重音',sha256=digest,canonical_sha256=digest)
        registration={'sfx':{os.path.normcase(str(path)):(digest,digest)}}
        with patch.object(sound_library,'_reference_uses',return_value={digest:'hit'}):
            without,note,_=self.render({'sfx_candidates':[row]})
            self.assertFalse(without)
            tracks,note,_=self.render({'sfx_candidates':[row],'_virtual_audio':registration})
            self.assertEqual(len(tracks),1,note)
            self.assertEqual(note['library_provenance']['match'],'reference_use_hint')
            path.write_bytes(path.read_bytes()+b'changed')
            tracks,note,_=self.render({'sfx_candidates':[row],'_virtual_audio':registration})
            self.assertFalse(tracks)
            self.assertEqual(note['reason_code'],'candidate_unavailable')

    def test_first_choice_rejection_and_fallback_are_traceable(self):
        first=self.effect('10 Essential Hit 10.mp3',1)
        other=self.effect('Trailer Hit 24.wav',2)
        variants=[dict(v,path=p) for ident,p in [('hit_essential',first),('hit_trailer24',other)]
                  for v in sfx_guide.VARIANTS if v['id']==ident]
        original=audio._profile
        def profile(job,path):
            if path==first: raise ValueError('测试首选波形不可读')
            return original(job,path)
        job={'sfx_candidates':[dict(path=str(p)) for p in (first,other)]}
        with patch.object(audio,'bound_assets',return_value=variants),patch.object(audio,'_profile',side_effect=profile):
            tracks,note,_=self.render(job,spot('hit_essential'))
        self.assertEqual(tracks[0]['library_source'],str(other))
        pref=note['preferred_selection']
        self.assertEqual((pref['status'],pref['stage']),('rejected','candidate_unavailable'))
        self.assertIn('测试首选波形不可读',pref['reason'])

    def test_batch_avoidance_of_preferred_is_explained(self):
        first=self.effect('10 Essential Hit 10.mp3',1)
        other=self.effect('Trailer Hit 24.wav',2)
        variants=[dict(v,path=p) for ident,p in [('hit_essential',first),('hit_trailer24',other)]
                  for v in sfx_guide.VARIANTS if v['id']==ident]
        job={'sfx_candidates':[dict(path=str(p)) for p in (first,other)],'_batch_sfx_history':[]}
        with patch.object(audio,'bound_assets',return_value=variants):
            _,one,_=self.render(job,spot('hit_essential'))
            self.assertEqual(one['library_source'],str(first))
            job['_batch_sfx_history'].append(one)
            _,two,_=self.render(job,spot('hit_essential'))
        self.assertEqual(two['library_source'],str(other))
        self.assertEqual(two['preferred_selection']['stage'],'batch_history')
        self.assertIn('已用',two['preferred_selection']['reason'])

    def test_original_model_request_is_preserved_after_reclassification(self):
        selected=self.effect('67 Dreamy Hit 3.mp3',2)
        variants=[dict(v,path=selected) for v in sfx_guide.VARIANTS if v['id']=='hit_dreamy3']
        event=spot('hit_dreamy3');event['model_asset_id']='hit_essential'
        event['award_response']={'frame':75}
        with patch.object(audio,'bound_assets',return_value=variants):
            _,note,_=self.render({'sfx_candidates':[dict(path=str(selected))]},event)
        self.assertEqual(note['model_asset_id'],'hit_essential')
        self.assertEqual(note['preferred_selection']['asset_id'],'hit_essential')
        self.assertEqual(note['preferred_selection']['filename'],'10 Essential Hit 10.mp3')
        self.assertEqual(note['preferred_selection']['status'],'unavailable_or_unverified')

    def test_mix_attempts_record_the_actual_failure(self):
        choices=[(Path('one.wav'),dict(first=0,stop=5,lead=0,data=np.zeros((9600,2)),
                                      sfx_perception={'wav_peak_dbfs':-4})),
                 (Path('two.wav'),dict(first=0,stop=5,lead=0,data=np.zeros((9600,2)),
                                      sfx_perception={'wav_peak_dbfs':-4}))]
        levels=dict(sfx_mix_peak_dbtp=-1.0,sfx_peak_dbfs=-4.0,sfx_target_dbfs=-4.0)
        attempts=[]
        with patch.object(audio,'metered_effect_window',side_effect=[ValueError('首选混音空间不足'),levels]):
            path,_,_=audio._fit_in_mix({},[],choices,10,attempts=attempts)
        self.assertEqual(path,Path('two.wav'))
        self.assertEqual(attempts[0]['reason'],'首选混音空间不足')
        self.assertEqual(attempts[0]['stage'],'mix')
        self.assertEqual(attempts[1]['result'],'measured')

    def test_reuse_is_allowed_when_a_fresh_option_has_worse_mix_headroom(self):
        fresh=(Path('fresh.wav'),{},dict(sfx_mix_peak_dbtp=-.2,sfx_peak_dbfs=-4.,sfx_target_dbfs=-4.))
        reused=(Path('reused.wav'),{},dict(sfx_mix_peak_dbtp=-1.,sfx_peak_dbfs=-4.,sfx_target_dbfs=-4.))
        trace=[]
        with patch.object(audio,'_fit_in_mix',side_effect=[fresh,reused]):
            path,_,_=audio._fit_batches({},[],[[('fresh',{})],[('reused',{})]],100,
                                        diversify=True,attempts=trace)
        self.assertEqual(path,Path('reused.wav'))
        self.assertEqual(trace[0]['result'],'deferred')

    def test_all_tight_mix_options_keep_the_best_existing_fallback(self):
        a=(Path('a.wav'),{},dict(sfx_mix_peak_dbtp=-.1,sfx_peak_dbfs=-6.,sfx_target_dbfs=-4.))
        b=(Path('b.wav'),{},dict(sfx_mix_peak_dbtp=-.2,sfx_peak_dbfs=-5.,sfx_target_dbfs=-4.))
        with patch.object(audio,'_fit_in_mix',side_effect=[a,b]):
            path,_,_=audio._fit_batches({},[],[[('a',{})],[('b',{})]],100,diversify=True)
        self.assertEqual(path,Path('b.wav'))


if __name__=='__main__':unittest.main()
