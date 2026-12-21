"""Regression checks for the shipped listening index, pickup timing and mix choices."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
import editorial_audio as editorial
import sfx_hearing as hearing
from score_outcome import remember_effects
from sfx_batch_history import history_index, close_history
from sfx_guide import confirmed_joy, unsuitable_tone, VARIANTS
from sfx_perception import attack_contrast
from sound_library import _palette_match


class ListeningIndex(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.hit = next(k for k,v in hearing.index().items() if v and v.family == 'hit')
        self.denied = next(k for k,v in hearing.index().items() if v is None)
        self.file = self.work/'001.wav'
        self.row = dict(path=str(self.file), sha256=self.hit, canonical_sha256=self.hit)

    def test_inventory_covers_known_negatives(self):
        rows = hearing.index()
        self.assertEqual(len(rows), 5365)
        self.assertEqual(sum(bool(v) for v in rows.values()), 92)
        for fingerprint in ('21f6ead9c2d00640156107a3c620dd01e4ee90ad90c0f812e0d365ca82ce0cda',
                            '43a1f4224711b06f7770312d28bb9a09cfa173e28d700eb761a054d556ad8d73'):
            self.assertIsNone(rows[fingerprint])
        self.assertEqual(rows['e1aa28ef724d9c0864fd62d7cc2d8ef356baacd2713ee9a2ae21e32c8dfae43a'].family,'hit')
        self.assertEqual({v.family for v in rows.values() if v}, {'hit','whoosh'})
        self.assertEqual(_palette_match(dict(path='Trailer Hit 08.wav', sha256=self.denied)), (None,None))

    def test_corrupt_index_is_not_used(self):
        bad = self.work/'index.gz'
        bad.write_bytes(hearing.INDEX.read_bytes()[:-4])
        self.addCleanup(hearing.index.cache_clear)
        with patch.object(hearing,'INDEX',bad):
            hearing.index.cache_clear()
            self.assertEqual(hearing.index(), {})
            self.assertEqual(_palette_match(self.row), (None,None))
            self.assertEqual(_palette_match(dict(path='Trailer Hit 08.wav'))[0], 'hit')

    def test_relocated_recording_and_untrusted_alias(self):
        register = {os.path.normcase(str(self.file)):(self.hit,self.hit)}
        self.assertEqual(_palette_match(self.row, registered=register), ('hit','clap_audio_v1'))
        foreign = dict(self.row,sha256='f'*64)
        self.assertEqual(hearing.lookup(foreign,None), (False,None))
        self.assertEqual(hearing.lookup(foreign,register), (False,None))
        certified = {os.path.normcase(str(self.file)):('f'*64,self.hit)}
        self.assertEqual(hearing.lookup(foreign,certified)[1].family, 'hit')
        # Known excluded bytes take precedence over a canonical alias.
        excluded = dict(foreign,sha256=self.denied)
        pair = {os.path.normcase(str(self.file)):(self.denied,self.hit)}
        self.assertEqual(hearing.lookup(excluded,pair), (True,None))

    def test_mismatched_file_is_never_used(self):
        self.file.write_bytes(b'unrelated')
        reg = {os.path.normcase(str(self.file)):(self.hit,self.hit)}
        for job in ({},dict(_virtual_audio={'sfx':reg})):
            with self.assertRaises(ValueError):
                editorial._verify_candidate(job, self.file, self.row,{})
        self.assertEqual(hearing.representatives([self.row],reg,set()), [])

    def test_specific_foley_and_family_conflicts(self):
        for p in ('Whoosh_Door.wav','扫风_翻纸.wav','Trailer Hit Fire.wav','WHOOSH_扫地.wav',
                  'Trailer Hit_关门.wav','Whoosh water-drop.wav','Whoosh_挥剑.wav','Shot_狗叫重音.wav',
                  'Trailer Hit Paper.wav','Dramatic hit_脚步.wav'):
            with self.subTest(name=p):
                self.assertEqual(_palette_match(dict(path=p)), (None,None))
        self.assertEqual(_palette_match(dict(self.row,category='转场')),(None,None))
        self.assertEqual(_palette_match(dict(self.row,category='实物与日常拟音')),(None,None))
        self.assertNotIn('drop_water', [v['id'] for v in VARIANTS])

    def test_preroll_and_avoid_bound_the_search(self):
        fast,slow,other = [self.work/f'{n}.wav' for n in (1,2,3)]
        for p in (fast,slow,other):
            p.touch()
        bank = {fast:hearing.Sound('whoosh',7,950,100,190,100,1300,780),
                slow:hearing.Sound('whoosh',8,950,450,560,120,1320,1140)}
        bank[other] = bank[fast]
        self.assertEqual(hearing.scene_options(bank,{},3,2,40),[fast])
        self.assertEqual(hearing.scene_options(bank,{},3,20,40,avoid={fast}),[slow])
        self.assertEqual(hearing.scene_options(bank,{},3,20,40,limit=1),[slow])
        slow.unlink()
        self.assertEqual(hearing.scene_options(bank,{},3,20,40),[fast])

    def test_different_dynamics_get_different_hits(self):
        paths = [self.work/f'{n}.wav' for n in (1,2)]
        for p in paths:
            p.touch()
        bank = {p:hearing.Sound('hit',5,890,80,110,bass,300,800) for p,bass in zip(paths,(792,935))}
        self.assertEqual(hearing.scene_options(bank,{},1,10,40)[0],paths[0])
        self.assertEqual(hearing.scene_options(bank,{},3,10,40)[0],paths[1])
        self.assertEqual(hearing.scene_options(bank,{'effect':'key_line'},3,10,40)[0],paths[0])


class TimingAndMix(unittest.TestCase):
    def test_speech_prior_covers_legacy_and_localized_sections(self):
        from music_match import dialogue_weight
        self.assertEqual(dialogue_weight({'kind':'紧张对峙'}),.85)
        self.assertEqual(dialogue_weight({'kind':'conflict','dialogue_density':float('nan')}),.85)
        self.assertEqual(dialogue_weight({'kind':'warmth'}),.55)
        self.assertEqual(dialogue_weight({'kind':'conflict','dialogue_density':0}),0.)

    @staticmethod
    def sweep(env):
        mono = np.repeat(np.array(env,dtype=np.float32), editorial.HOP)
        return np.column_stack([mono,mono])

    def test_long_continuous_rise_is_not_cut_at_two_seconds(self):
        env = np.r_[np.zeros(70),np.linspace(.035,.85,230),np.linspace(.85,.012,55)]
        measure = editorial._measure(self.sweep(env))
        self.assertLessEqual(abs(measure['arrival']/editorial.RATE-3.0),.09)

    def test_two_passes_do_not_pull_second_take_onto_the_beat(self):
        env = np.r_[np.linspace(.03,.55,40),np.linspace(.55,.01,15),np.zeros(45),
                    np.linspace(.04,.99,30),np.linspace(.99,0.,20)]
        measure = editorial._measure(self.sweep(env))
        self.assertLess(measure['arrival']/editorial.RATE,.48)
        self.assertLess(measure['impact']/editorial.RATE,.48)

    def test_voice_risk_precedes_family_match(self):
        raw = self.sweep(np.linspace(.45,.0,85))
        with patch.object(editorial,'_voiced_attack',return_value=True):
            issue = editorial._untrusted_tone((raw,editorial._measure(raw)),'hit')
        self.assertEqual(issue[0],'voice_risk')

    def test_masked_crowding_and_bright_transient(self):
        time = np.arange(24000)/48000
        def note(freq,gain):
            chan = np.sin(2*np.pi*time*freq)*gain
            return np.column_stack([chan,chan])
        bed = note(800,.11)
        self.assertEqual(attack_contrast(note(700,.10),bed,9000,-29,True)['risk'],'masked')
        self.assertEqual(attack_contrast(note(700,.40),bed,9000,0,True)['risk'],'crowds_speech')
        self.assertFalse(attack_contrast(note(700,.40),bed,9000,0,False)['risk'])
        self.assertFalse(attack_contrast(note(7200,.034),bed,9000,0,True)['risk'])
        self.assertFalse(attack_contrast(note(70,.034),bed*0,9000,-2,True)['risk'])

    def test_clear_alternate_beats_masked_primary_without_turning_it_up(self):
        def result(p,risk):
            return p,{},dict(sfx_perception={'attack_contrast':{'risk':risk}},sfx_mix_peak_dbtp=-6.,
                             sfx_peak_dbfs=-18.,sfx_target_dbfs=-18.)
        primary,alt = result('low','masked'),result('mid','')
        with patch.object(editorial,'_fit_in_mix',side_effect=[primary,alt]) as fit:
            winner = editorial._fit_batches({},None,[[1],[2]],250,on_speech=True)
            self.assertEqual(fit.call_count,2)
            self.assertEqual(winner,alt)
        with patch.object(editorial,'_fit_in_mix',side_effect=[alt,primary]) as fit:
            self.assertEqual(editorial._fit_batches({},None,[[1],[2]],250),alt)
            self.assertEqual(fit.call_count,1)

    def test_false_reward_and_heavy_hit_are_rejected(self):
        self.assertTrue(unsuitable_tone(dict(id='hit_dreamy3'),dict(effect='shock_line',quote='死扛')))
        ambiguous = dict(effect='shock_line',script_link={'feeling':'意外之喜'})
        bright = dict(id='hit_dreamy3')
        self.assertFalse(confirmed_joy(ambiguous))
        self.assertTrue(unsuitable_tone(bright,ambiguous))
        self.assertTrue(unsuitable_tone(dict(id='hit_impact'),ambiguous))
        ambiguous['script_link']['bright_confirmed']=True
        self.assertTrue(confirmed_joy(ambiguous))
        self.assertFalse(unsuitable_tone(bright,ambiguous))

    def test_wide_impact_is_not_a_default_spoken_accent(self):
        attack = dict(id='hit_impact')
        line = dict(effect='shock_line', kind='speech', strength=2)
        self.assertTrue(unsuitable_tone(attack, line))
        self.assertFalse(unsuitable_tone(attack, dict(line, strength=3)))
        self.assertFalse(unsuitable_tone(attack, dict(line, kind='picture')))

    def test_first_close_crest_is_not_moved_to_a_louder_bass_lobe(self):
        rate=editorial.RATE
        seconds=np.arange(rate)/rate
        raw=(.92*np.exp(-((seconds-.194)/.008)**2)+np.exp(-((seconds-.252)/.008)**2))
        stereo=np.column_stack((raw,raw))
        pick=editorial._first_impact_sample(stereo,round(.25*rate),len(stereo))
        self.assertAlmostEqual(pick/rate,.194,delta=.004)
        # A barely audible prefix must not become the chosen impact.
        stereo[:round(.22*rate)]*=.07
        pick=editorial._first_impact_sample(stereo,round(.25*rate),len(stereo))
        self.assertAlmostEqual(pick/rate,.252,delta=.004)

    def test_history_moves_forward_even_on_a_quiet_timeline(self):
        history = []
        job = {'_batch_sfx_history': history}
        specs = [dict(role='sfx',attack_frame=950,record_start_s=37.76,library_source='D:/Test/one.wav')]
        remember_effects(job,specs,{},frames=1000)
        self.assertEqual(history[0]['frames_to_next'],50)
        idx = history_index(history)
        self.assertEqual(len(close_history(idx,history,249,300)),1)
        self.assertFalse(close_history(idx,history,250,300))
        remember_effects(job,[],{},frames=500)
        self.assertFalse(close_history(idx,history,0,300))
        self.assertEqual(history[0]['frames_to_next'],550)

    def test_heavy_tail_and_bright_metal_do_not_win_a_quiet_beat(self):
        bank={Path(__file__):hearing.Sound('hit',3,981,55,140,743,601,1720)}
        self.assertFalse(hearing.scene_options(bank,dict(effect='key_line'),2,20,63))
        self.assertTrue(hearing.scene_options(bank,dict(effect='pressure_hit'),3,20,63))
        bank[Path(__file__)]=hearing.Sound('hit',3,981,20,120,904,170,3900)
        self.assertFalse(hearing.scene_options(bank,dict(effect='shock_line'),1,20,63))

    def test_light_without_contact_avoids_knocks(self):
        from sfx_guide import ranked_assets
        spot=dict(effect='reaction_turn',family='hit',corroboration='visible_activation',
                  proof='光从手心向外扩散',strength=2,asset_id='hit_knock')
        assets=ranked_assets(VARIANTS,'hit',spot)
        self.assertEqual(assets[0]['id'],'hit_clean')
        self.assertTrue(unsuitable_tone(dict(id='hit_knock'),spot))

    def test_actual_clashing_word_uses_a_lower_checked_gain(self):
        time = np.arange(48000)/48000
        effect = np.sin(2*np.pi*880*time)*.8
        effect = np.column_stack((effect,effect)).astype('float32')
        def background(job,tracks,lo,hi):
            x = np.sin(2*np.pi*500*np.arange((hi-lo)*1920)/48000)*.049
            return np.column_stack((x,x)).astype('float32')
        choice = dict(first=5,stop=30,lead=5,data=effect,sfx_perception=dict(
            wav_peak_dbfs=-8.,brightness=0.,wav_max_momentary_lufs=-14.,nominal_clip_gain_db=-6.1))
        with patch.object(editorial,'window',side_effect=background):
            _,_,result = editorial._fit_in_mix({},[],[(Path('cue.wav'),choice)],50,on_speech=True)
        self.assertGreater(result['sfx_perception']['speech_trim_db'],0)
        self.assertLess(result['gain_db'],-6.1)
        self.assertFalse(result['sfx_perception']['attack_contrast']['risk'])


if __name__=='__main__':
    unittest.main()
