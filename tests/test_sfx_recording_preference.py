"""Recording-specific fallback with generated local media, no model or Resolve."""
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import editorial_audio as audio
import sfx_guide


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class RecordingPreferenceTests(unittest.TestCase):
    def sample(self, name, seed):
        path = self.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        time = np.arange(96000) / 48000
        envelope = np.where(time < .12, np.exp((time-.12)*26), np.exp((.12-time)*4.2))
        pcm = (.15*np.sin(2*np.pi*(80+seed*7)*time)+.055*np.random.default_rng(seed).normal(size=time.size))
        sf.write(path, pcm*envelope, 48000, format='WAV', subtype='PCM_24')
        return path

    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory(dir=os.environ.get('SFX_PALETTE_TEST_ROOT'))))
        self.low = self.sample('a/001.wav', 1)
        self.other = self.sample('b/001.wav', 2)
        sha = digest(self.low)
        identities = dict(hit_essential=sha, hit_trailer24=digest(self.other))
        catalog = tuple(dict(row, sha256=identities.get(row['id'], row['sha256'])) for row in sfx_guide.VARIANTS)
        self.enterContext(patch.object(sfx_guide, 'VARIANTS', catalog))
        self.enterContext(patch.object(audio, '_LOW_PRIORITY_HIT', sha))
        self.spot = dict(id='turn', beat='turn', line=1, kind='speech', frame=75, family='hit',
                         effect='shock_line', strength=2, priority=2, quote='真相', proof='真相揭晓',
                         reason='当事人亲口确认', asset_id='hit_essential')

    def render(self, paths, *, virtual=None, dialogue=(), event=None, **kw):
        rows = [dict(path=str(p), category='重音', sha256=digest(p)) for p in paths]
        if virtual is not None:
            registry = {}
            for row in rows:
                row['canonical_sha256'] = virtual.get(Path(row['path']), row['sha256'])
                registry[os.path.normcase(row['path'])] = (row['sha256'], row['canonical_sha256'])
            kw['_virtual_audio'] = dict(sfx=registry)
        job = dict(sfx_candidates=rows, **kw)
        tracks, receipts = audio.render_editorial(job, self.work, [event or self.spot], dialogue,
                                                 [], [], 200, {}, cues=[])
        return tracks, receipts[0]

    def test_model_pick_is_a_fallback_and_the_attack_stays_fixed(self):
        tracks, note = self.render([self.low, self.other])
        self.assertEqual(note['model_asset_id'], 'hit_essential')
        self.assertEqual(note['preferred_selection']['stage'], 'recording_preference')
        self.assertEqual(note['deferred_recordings'], [str(self.low)])
        self.assertEqual(tracks[0]['library_sha256'], digest(self.other))
        self.assertEqual(tracks[0]['attack_frame'], self.spot['frame'])
        self.assertEqual(tracks[0]['event_type'], self.spot['effect'])
        self.assertEqual(len(note['mix_attempts']), 1)

    def test_renamed_local_copy_and_same_title_different_bytes(self):
        alias = self.work / 'renamed.wav'
        alias.write_bytes(self.low.read_bytes())
        namesake = self.sample('10 Essential Hit 10.mp3', 3)
        choices = [(p, dict(state=audio.file_state(p))) for p in (alias, namesake, self.low, self.other)]
        self.assertEqual(audio._fallback_hits(choices, None), {alias, self.low})
        self.assertFalse(audio._fallback_hits([choices[0], choices[2]], None))
        self.assertFalse(audio._fallback_hits([choices[1], choices[3]], None))

    def test_verified_virtual_alias_and_unregistered_canonical_claim(self):
        alias = self.sample('c/001.wav', 4)
        with patch.object(audio, 'source_digest', side_effect=AssertionError('redundant read')):
            tracks, note = self.render([alias, self.other], virtual={alias: digest(self.low)})
        self.assertEqual(note['deferred_recordings'], [str(alias)])
        self.assertEqual(tracks[0]['library_sha256'], digest(self.other))
        choices = [(p, dict(state=audio.file_state(p), canonical_sha256=digest(self.low)))
                   for p in (alias, self.other)]
        self.assertFalse(audio._fallback_hits(choices, None))

    def test_explicit_single_file_and_only_option_are_kept(self):
        single = self.work / '10 Essential Hit 10.mp3'
        single.write_bytes(self.low.read_bytes())
        for rows, kw in (([single, self.other], dict(sfx_file=str(single))), ([self.low], {})):
            tracks, note = self.render(rows, **kw)
            self.assertEqual(tracks[0]['library_sha256'], digest(self.low))
            self.assertNotIn('deferred_recordings', note)

    def test_no_eligible_alternative_is_not_a_reason_to_omit_a_cue(self):
        with patch.object(audio, 'unsuitable_tone', side_effect=lambda row, *_:
                          '叙事用途冲突' if row['id']=='hit_trailer24' else ''):
            tracks, note = self.render([self.low, self.other])
        self.assertEqual(tracks[0]['library_sha256'], digest(self.low))
        self.assertEqual(note['excluded_variants'][0]['code'], 'tone_mismatch')
        self.assertNotIn('deferred_recordings', note)

    def test_same_timeline_spacing_can_make_the_fallback_necessary(self):
        rows = [dict(path=str(p), category='重音', sha256=digest(p), canonical_sha256=digest(p))
                for p in (self.low, self.other)]
        registered = {os.path.normcase(r['path']): (r['sha256'], r['canonical_sha256']) for r in rows}
        job = dict(sfx_candidates=rows, _virtual_audio=dict(sfx=registered))
        second = dict(self.spot, id='reply', beat='reply', line=2, frame=275, proof='当场反击')
        tracks, notes = audio.render_editorial(job, self.work, [self.spot, second], [], [], [], 400, {})
        self.assertEqual([x['attack_frame'] for x in tracks], [75, 275])
        self.assertEqual({x['library_sha256'] for x in tracks}, {digest(self.low), digest(self.other)})
        self.assertTrue(any('邻近已用同一录音' in r['reason'] for n in notes
                            for r in n.get('excluded_variants', [])))

    def test_short_light_exchange_keeps_one_hit_without_losing_a_stronger_turn(self):
        first=dict(self.spot,effect='key_line',strength=1,priority=1,quote='带你去看海',proof='带你去看海',
                   asset_id='hit_essential',frame=50)
        answer=dict(first,frame=158,id='answer',line=3,beat='b',quote='陪我就好',proof='陪我就好')
        other=self.sample('c/knock.wav',2)
        identities=dict(hit_essential=digest(self.low), hit_knock=digest(other))
        catalog=tuple(dict(row,sha256=identities.get(row['id'],row['sha256'])) for row in sfx_guide.VARIANTS
                      if row['id']!='hit_trailer24')
        rows=[dict(path=str(p),category='重音',sha256=digest(p)) for p in (self.low,other)]
        with patch.object(sfx_guide,'VARIANTS',catalog):
            tracks,notes=audio.render_editorial(dict(_score_workspace=True,sfx_candidates=rows),
                self.work,[first,answer],[],[],[],350,{},cues=[])
        self.assertEqual([x['attack_frame'] for x in tracks],[50])
        self.assertEqual(tracks[0]['library_sha256'],digest(self.other))
        self.assertEqual(notes[1].get('kept_frame'),50,notes[1])
        self.assertIsNone(audio._light_reply(dict(answer,strength=2),[first]))
        self.assertIsNone(audio._light_reply(dict(answer,scene='B'),[dict(first,scene='A')]))
        self.assertIsNone(audio._light_reply(dict(answer,frame=320),[first]))
        independent=dict(answer,quote='我辞职了',proof='我辞职了')
        self.assertIsNone(audio._light_reply(independent,[first]))
        self.assertIsNone(audio._light_reply(dict(independent,quote='好',proof='好，我辞职了'),[first]))
        self.assertEqual(audio._light_reply(dict(answer,quote='好啊',proof='好啊'),[first]),first)

    def test_risky_or_rejected_alternative_cannot_displace_the_original(self):
        actual = audio._fit_in_mix
        for issue in ('masked', 'crowds_speech', 'no_headroom', 'quiet', 'rejected'):
            with self.subTest(issue=issue):
                def measure(job, mix, choices, frames, **kwargs):
                    path, choice, level = actual(job, mix, choices, frames, **kwargs)
                    if path == self.other:
                        if issue == 'rejected':
                            raise audio.MixHeadroomError('余量不足')
                        if issue == 'no_headroom':
                            level['sfx_mix_peak_dbtp'] = audio.BUS_HEADROOM_DBTP-.01
                        elif issue == 'quiet':
                            level['sfx_peak_dbfs'] = level['sfx_target_dbfs']-3
                        else:
                            level['sfx_perception']['attack_contrast'] = dict(risk=issue)
                    return path, choice, level
                with patch.object(audio, '_fit_in_mix', side_effect=measure):
                    tracks, note = self.render([self.low, self.other])
                self.assertEqual(tracks[0]['library_sha256'], digest(self.low))
                self.assertEqual(note['preferred_selection']['status'], 'selected')

    def test_existing_sync_and_isolation_match_outweigh_preference(self):
        proof = dict(matched=True, offsets_ms=[0., 0.])
        dialogue = [dict(record_start_s=0., record_length_frames=200, voice_isolation=dict(enabled=True))]
        with patch.object(audio, 'window', return_value=np.zeros(64000)), \
             patch.object(audio, 'matching_accent', return_value=proof):
            tracks, note = self.render([self.low, self.other])
            self.assertEqual((tracks, note['status']), ([], 'source_retained'))
            tracks, note = self.render([self.low, self.other], dialogue=dialogue)
            self.assertEqual(tracks[0]['library_sha256'], digest(self.low))
            self.assertEqual(tracks[0]['source_effect_match'], proof)
            self.assertNotIn('deferred_recordings', note)

    def test_isolation_choice_must_still_be_checked(self):
        dialogue = [dict(record_start_s=0., record_length_frames=200, voice_isolation=dict(enabled=True))]
        def silence(job, tracks, first, stop, *, mono=False, rate=48000):
            return np.zeros(((stop-first)*rate//25,) if mono else ((stop-first)*rate//25, 2))
        fit = audio._fit_batches
        def preview(*args, **kwargs):
            path, choice, level = fit(*args, **kwargs)
            return path, choice, dict(level, gain_db=-55., sfx_mix_peak_dbtp=-54.)
        with patch.object(audio, 'window', side_effect=silence), \
             patch.object(audio, '_fit_batches', side_effect=preview) as compare:
            tracks, note = self.render([self.low, self.other], dialogue=dialogue)
        compare.assert_called_once()
        self.assertEqual(tracks[0]['library_sha256'], digest(self.other))
        self.assertEqual(note['status'], 'pending_isolated_a1')
        self.assertTrue(tracks[0]['requires_isolated_a1_check'])
        self.assertNotEqual(tracks[0]['gain_db'], -55.)
        self.assertNotEqual(tracks[0]['sfx_mix_peak_dbtp'], -54.)
        self.assertNotIn('attack_contrast', tracks[0]['sfx_perception'])

    def test_missing_preview_keeps_model_choice_pending_for_isolation(self):
        dialogue = [dict(record_start_s=0., record_length_frames=200, voice_isolation=dict(enabled=True))]
        with patch.object(audio, 'window', return_value=np.zeros(64000)), \
             patch.object(audio, '_fit_in_mix', side_effect=ValueError('混音预览不可用')):
            tracks, note = self.render([self.low, self.other], dialogue=dialogue)
        self.assertEqual(tracks[0]['library_sha256'], digest(self.low))
        self.assertEqual(note['status'], 'pending_isolated_a1')
        self.assertIn('混音预览不可用', note['pre_isolation_mix_issue'])
        self.assertTrue(tracks[0]['requires_isolated_a1_check'])


if __name__ == '__main__':
    unittest.main()
