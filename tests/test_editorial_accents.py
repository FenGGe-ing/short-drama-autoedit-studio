"""Regression checks for fixed SFX bindings, dramatic anchors and retained original sound."""
from contextlib import closing,contextmanager
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
from audio_mix_preview import measured_accent, window
from editorial_audio import _profile, _same_foley, render_editorial
from isolation_sound import resolve_isolated_effects
from sound_library import apply_libraries, bind_palette, preferred_assets
from sound_spotting import _ground_speech, _points, _unsupported, plan_editorial


FFMPEG=shutil.which('ffmpeg') or next((str(p/'runtime/ffmpeg.exe') for p in Path(sys.executable).parents
                                      if (p/'runtime/ffmpeg.exe').is_file()),None)
RATE=48000


def clip(path,frames):
    return dict(path=str(path),record_start_s=0.,record_length_frames=frames,
                source_in_s=0.,source_out_s=frames/25,has_audio=True)


def spot(frame,kind,family,strength=2):
    return dict(id=f'S{frame}',beat=f'B{frame}',line=1,kind='speech',effect=kind,family=family,strength=strength,
                priority=strength,frame=frame,reason='具体威胁与随后独立的反应',quote='不可能')


class EditorialAccents(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work=Path(temp.name)
        self.job=dict(ffmpeg=str(FFMPEG),evidence_cache=str(self.work/'cache'/'source-v1'))
        self.rng=np.random.default_rng(6567)

    def wave(self,name,values):
        path=self.work/name
        sf.write(path,values,RATE,format='WAV',subtype='PCM_24')
        return path

    def asset(self,name,crest):
        t=np.arange(2*RATE)/RATE
        amp=np.where(t<=crest,np.exp((t-crest)*10),np.exp((crest-t)*2.5))
        signal=self.rng.normal(0,.15,len(t))*amp
        return self.wave(name,signal),signal

    def test_model_sees_real_picture_pairs_and_true_word_frames_without_script_keywords(self):
        lines=[dict(scene='大厅',speaker='甲',text='冻结你的账户'),dict(scene='大厅',speaker='乙',text='不可能')]
        cues=[dict(line=1,text='冻结你的账户',speech_start_frame=15,speech_end_frame=55,source='selected.mp4',
                   source_seconds=[.6,2.2]),dict(line=2,text='不可能',speech_start_frame=64,speech_end_frame=80,
                                                 source='selected.mp4',source_seconds=[2.56,3.2])]
        source=clip('selected.mp4',100)
        picture=[dict(source,start_frame=0,end_frame=100,source_shot_frames=[14,63])]
        letters=[(char,.6+i*.2,.8+i*.2) for i,char in enumerate(cues[0]['text'])]
        letters += [(char,2.56+i*.2,2.76+i*.2) for i,char in enumerate(cues[1]['text'])]
        seen=[]
        @contextmanager
        def model(*args):
            def answer(url,payload):
                content=payload['messages'][0]['content']
                self.assertEqual(content[1]['type'],'image_url')
                evidence=json.loads(content[0]['text'].splitlines()[-1])
                live=evidence['active']
                self.assertIn(['账',35],live[0]['points']['L1S1']['char_frames'])
                available=payload['response_format']['json_schema']['schema']['properties']['hits']['items']['properties']
                self.assertIn('reaction_turn/whoosh_hit',available['cue']['enum'])
                self.assertNotIn('pressure_hit/drum',available['cue']['enum'])
                self.assertEqual(evidence['measured_moves'][0]['q'],'冻结')
                def row(anchor,beat,kind,family,q):
                    proof='冻结你的账户' if kind=='pressure_hit' else '不可能'
                    return dict(id=anchor,beat=beat,cue=kind+'/'+family,q=q,proof=proof,strength=2,r=q+'改变了权力关系')
                result=dict(hits=[row('L1S1','L1S1','pressure_hit','hit','账户'),
                                  row('L2S1','L2S1','reaction_turn','whoosh_hit','不可能'),
                                  row('L1S1','L1S1','pressure_hit','hit','冻结')],clues=[])
                seen.append(True)
                return dict(choices=[dict(message=dict(content=json.dumps(result,ensure_ascii=False)))])
            yield answer

        with patch('sound_spotting.task_model',side_effect=model),patch('sound_spotting._frame_image',
                side_effect=lambda job,picture,frame:Image.new('RGB',(144,216),(frame,23,10))):
            report={}
            chosen=plan_editorial(dict(model_root='local',model_profile={'label':'Qwen4'},sfx_candidates=[{}]),
                                  self.work,lines,cues,picture,100,report,rows=[dict(path='selected.mp4',units=letters)],
                                  dialogue=[source])
        self.assertEqual([True],seen)
        self.assertEqual([(s['beat'],s['family'],s['frame']) for s in chosen],[('L1S1','hit',15)])
        self.assertTrue(any(row['frame']==64 and row['id']=='L2S1'
                            for row in report['editorial_sound_spots']['rejected']))
        self.assertEqual(report['editorial_sound_spots']['model'],'Qwen4')

    def test_fixed_palette_precedes_substitutes_and_strength_selects_the_named_file(self):
        names=['zzz Trailer Hit.wav','68 Dreamy Hit 4.mp3','Trailer Hit 06.wav','Trailer Hit 24.wav',
               '鼓－霸气.wav','故障whoosh重击带回响拖尾.aac','08 Shaker Whoosh.wav']
        for name in names:
            (self.work/name).touch()
        banks=bind_palette([dict(path=str(self.work/name)) for name in names])
        self.assertEqual([preferred_assets(banks,'hit',n)[0].name for n in (1,2,3)],
                         ['Trailer Hit 06.wav','68 Dreamy Hit 4.mp3','Trailer Hit 24.wav'])
        self.assertEqual([p.name for p in banks['whoosh']],['08 Shaker Whoosh.wav'])
        self.assertEqual([p.name for p in banks['whoosh_hit']],['故障whoosh重击带回响拖尾.aac'])

    def test_claimed_pressure_requires_a_real_exercised_power_or_direct_humiliation(self):
        for heard,quote in [('这里的费用你扛得住吗','扛得住吗'),('我刚投了科远集团','科远集团'),
                            ('不能去顶层董事长办公室','顶层董事长办公室'),('公司规定违者开除','开除'),
                            ('放开我','放开我'),('没有理由这就是我的解释','这就是我的解释')]:
            mark=dict(heard=heard,actions='',speaker='甲',props=[])
            self.assertTrue(_unsupported('pressure_hit',mark,dict(q=quote,proof=quote)),heard)
        for heard,proof in [('从现在起冻结你的账户','冻结你的账户'),('你算个什么东西还敢顶嘴','什么东西')]:
            self.assertFalse(_unsupported('pressure_hit',dict(heard=heard,actions='',speaker='甲'),
                                          dict(q=proof,proof=proof)))

    def test_malformed_dialogue_quote_requires_proof_inside_the_selected_cue_and_a_measured_onset(self):
        mark=dict(words='你这穷酸样儿',source='x',source_seconds=[0,1],frame=100,end=125,
                  char_frames=[(c,100+i*3) for i,c in enumerate('你这穷酸样儿')])
        self.assertEqual(_ground_speech(mark,dict(q='',proof='穷酸样儿'),{},()),(106,'穷酸样儿','proof'))
        self.assertIsNone(_ground_speech(mark,dict(q='全校第一',proof='赶出去'),{},()))
        mark=dict(mark,words='赶出去',char_frames=[('赶',100),('出',104),('去',109)])
        self.assertEqual(_ground_speech(mark,dict(q='保安赶',proof='给我赶出去'),{},()),(100,'赶出去','proof'))

    def test_scene_boundary_cannot_disappear_behind_other_cut_candidates(self):
        lines=[dict(scene='7-1 出租屋 夜内'),dict(scene='7-2 总部 日外')]
        cues=[dict(line=1,text='我收到通知',speech_start_frame=5,speech_end_frame=20,source='7-1-1.mp4'),
              dict(line=2,text='就是这里',speech_start_frame=181,speech_end_frame=193,source='7-2-1.mp4')]
        p1=dict(clip('7-1-1.mp4',97),start_frame=0,end_frame=97,source_shot_frames=[12,24,47,79])
        p2=dict(clip('7-2-1.mp4',103),start_frame=97,end_frame=200,source_shot_frames=[116,143,159,186])
        blocks=_points(lines,cues,[p1,p2],200)
        [edge]=[mark for block in blocks for mark in block['points'].values() if mark.get('scene_change')]
        self.assertEqual(edge['frame'],97)
        self.assertEqual(edge['scene_change']['before_scene'],'7-1 出租屋 夜内')
        self.assertEqual(edge['scene_change']['after_source'],'7-2-1.mp4')

    def test_same_bucket_kick_under_a_picture_anchor_is_one_physical_event(self):
        event=dict(type='object_impact',line=12,record_frame=1714,
                   evidence=dict(source='a.mp4',shot_record_frames=[1698,1746],prop='垃圾桶'))
        visual=dict(frame=1698,line=12,kind='picture',source='a.mp4',proof='一脚踢翻垃圾桶',reason='桶被踢倒')
        self.assertTrue(_same_foley(visual,event,'hit'))
        self.assertFalse(_same_foley(dict(visual,proof='保安另抓住一人',reason='新角色被制服'),event,'hit'))
        self.assertFalse(_same_foley(dict(visual,kind='speech'),event,'hit'))

    def test_external_sqlite_binds_only_small_palette_and_reuses_unchanged_index(self):
        (self.work/'data').mkdir()
        readme=self.work/'README.md'
        readme.write_text('`data/audio_index.sqlite`',encoding='utf8')
        with closing(sqlite3.connect(self.work/'data/audio_index.sqlite')) as db, db:
            db.execute('create table assets(filename,rel_path,kind,available,playable,category,subcategory,sfx_types)')
            for name in ('鼓－霸气.wav','68 Dreamy Hit 4.mp3','唰1 (fcp2).wav','故障whoosh重击带回响拖尾.aac',
                         '梦幻叮.mp3','16 Note Hit B.wav','水滴.mp3','任意无关环境音.wav'):
                (self.work/name).touch()
                db.execute('insert into assets values(?,?,?,1,1,?,?,?)',(name,name,'sfx','','',''))
        job=dict(self.job,sfx_file=str(readme))
        with patch('sound_library.indexed_candidates',side_effect=AssertionError('应仅按固定用途查外置索引')):
            apply_libraries(job)
            self.assertEqual(len(job['sfx_candidates']),6)
            self.assertNotIn('水滴.mp3',[Path(c['path']).name for c in job['sfx_candidates']])
            with patch('sound_library.sqlite3.connect',side_effect=AssertionError('索引未变应复用')):
                repeat=dict(self.job,sfx_file=str(readme))
                apply_libraries(repeat)
        self.assertEqual(job['sfx_candidates'],repeat['sfx_candidates'])

    def test_native_fades_use_clip_relative_sample_positions_in_sliced_mix_windows(self):
        row=dict(clip('a',25),native_fades=dict(fade_in=5,fade_out=5),record_start_s=.4)
        def constant(job,path,start,duration,**kwargs):
            return np.ones((round(duration*kwargs['rate']),1 if kwargs['mono'] else 2),dtype='float32')
        with patch('audio_mix_preview.source_pcm',side_effect=constant):
            whole=window({},[row],10,35,mono=True,rate=8000)
            for a,b in [(11,14),(13,22),(29,34)]:
                part=window({},[row],a,b,mono=True,rate=8000)
                np.testing.assert_allclose(part,whole[(a-10)*320:(b-10)*320],atol=1e-7)
            self.assertAlmostEqual(whole[2*320,0],.4,places=3)
            self.assertAlmostEqual(whole[-2*320,0],.4,places=3)
            original=dict(row)
            del original['native_fades']
            np.testing.assert_equal(window({},[original],10,35,mono=True,rate=8000),np.ones((8000,1)))
            original['transition_in']=dict(start_frame=10,end_frame=15)
            self.assertAlmostEqual(window({},[original],10,14,mono=True,rate=8000)[640,0],.4,places=3)

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_heavy_sweep_needs_space_and_keeps_its_preroll_and_editable_name(self):
        hit,_=self.asset('68 Dreamy Hit 4.mp3',.22)
        sweep,_=self.asset('故障whoosh重击带回响拖尾.aac',.49)
        self.job['sfx_candidates']=[dict(path=str(p)) for p in (hit,sweep)]
        report={}
        rows,receipts=render_editorial(self.job,self.work,[spot(50,'pressure_hit','hit'),
                                spot(64,'reaction_turn','whoosh_hit'),spot(230,'reaction_turn','whoosh_hit')],
                                [],[],[],320,report)
        self.assertEqual([r['attack_frame'] for r in rows],[50,230])
        self.assertEqual(receipts[1]['status'],'skipped')
        self.assertIn('重击',receipts[1]['reason'])
        self.assertEqual([r['display_name'] for r in rows],['重击 · 68 Dreamy Hit 4','扫风重击 · 故障whoosh重击带回响拖尾'])
        for r in rows:
            t=r['asset_timing']
            self.assertEqual(r['sfx_reference'],'original')
            self.assertEqual((r['path'],r['source_in_s'],r['source_out_s']),
                             (r['library_source'],r['library_source_in_s'],r['library_source_out_s']))
            self.assertAlmostEqual(r['record_start_s']+t['source_anchor_s']-r['source_in_s'],
                                   r['attack_frame']/25,delta=.020001)
            self.assertEqual(r['record_length_frames'],round((r['source_out_s']-r['source_in_s'])*25))
        self.assertGreater(rows[1]['asset_timing']['lead_frames'],5)
        self.assertGreater(rows[1]['record_start_s'],rows[0]['record_start_s']+rows[0]['record_length_frames']/25)
        self.assertGreater(rows[0]['record_length_frames'],64-50)
        with patch('editorial_audio._measure',side_effect=AssertionError('应复用实测时序')):
            _profile(self.job,sweep)

    @unittest.skipUnless(FFMPEG,'requires FFmpeg')
    def test_source_with_same_trimmed_effect_on_a_spoken_word_is_retained_before_and_after_isolation(self):
        asset,signal=self.asset('68 Dreamy Hit 4.mp3',.22)
        self.job['sfx_candidates']=[dict(path=str(asset))]
        _,timing=_profile(self.job,asset)
        a1=self.rng.normal(0,.008,5*RATE)
        begin=2*RATE-timing['impact']
        # Only the audible attack and a short tail survived the hand edit.
        a1[begin:begin+RATE]+=signal[:RATE]*.7
        source=self.wave('同期.wav',a1)
        row=clip(source,125)
        cues=[dict(speech_start_frame=47,speech_end_frame=65)]
        event=spot(50,'pressure_hit','hit')
        report={}
        placed,receipt=render_editorial(self.job,self.work,[event],[row],[],[],125,report,cues=cues)
        self.assertFalse(placed)
        self.assertEqual(receipt[0]['status'],'source_retained')
        row['voice_isolation']={'enabled':True}
        placed,receipt=render_editorial(self.job,self.work,[event],[row],[],[],125,report,cues=cues)
        self.assertEqual(receipt[0]['status'],'pending_isolated_a1')
        plan=dict(audio=placed,dialogue_segments=[row])
        self.assertEqual(resolve_isolated_effects(self.job,self.work,plan,source),set())
        clear=self.wave('隔离后.wav',np.zeros_like(a1))
        self.assertEqual(resolve_isolated_effects(self.job,self.work,plan,clear),{0})

    def test_different_source_sweep_is_recognized_but_a_voiced_syllable_is_not(self):
        rate=8000
        times=np.arange(rate*2)/rate
        envelope=np.where(times<1,np.exp((times-1)*9),np.exp((1-times)*17))
        effect=self.rng.normal(0,.16,len(times))*envelope
        evidence=measured_accent(effect,0,25,'whoosh')
        self.assertEqual(evidence['feature'],'sweep')
        speech=.15*np.sin(2*np.pi*175*times)*envelope
        self.assertIsNone(measured_accent(speech,0,25,'whoosh',speech=True))
        self.assertIsNone(measured_accent(speech,0,25,'hit',speech=True))

    def test_isolated_a1_keeps_a_different_audible_sweep_on_the_same_event(self):
        alternative,_=self.asset('补声.wav',.48)
        t=np.arange(3*RATE)/RATE
        env=np.where(t<1.4,np.exp((t-1.4)*10),np.exp((1.4-t)*18))
        actual=self.wave('原有另一条扫风.wav',self.rng.normal(0,.26,len(t))*env)
        pending=dict(role='sfx',path=str(alternative),record_start_s=.92,source_in_s=0.,source_out_s=2.,
                     effect_family='whoosh',event_type='visual_transition',attack_frame=35,
                     requires_isolated_a1_check=True)
        plan=dict(audio=[pending])
        self.assertEqual(resolve_isolated_effects(self.job,self.work,plan,actual),set())
        check=json.loads((self.work/'隔离后音效核对.json').read_text(encoding='utf8'))
        self.assertEqual(check['events'][0]['measurement']['feature'],'sweep')
        silent=self.wave('已去除扫风.wav',np.zeros_like(t))
        self.assertEqual(resolve_isolated_effects(self.job,self.work,plan,silent),{0})


if __name__=='__main__':
    unittest.main()
