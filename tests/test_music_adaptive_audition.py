"""Audition breadth should only cost extra work on a weak scene."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import music_audition as policy
from music_arrangement import AuditionOrder
import music_features
import music_match
import music_score as score
import music_vocal


def candidate(i):
    return dict(path=Path(f'folder{i%7}/track{i}.wav'),description=f'track{i}',explicit=False,previous=False)


def window(kind='argument'):
    return dict(kind=kind,intensity=2,start_frame=0,end_frame=200,render_start=0,render_end=200,
                dialogue_density=.6,arc='steady',section_shape=[])


class AdaptiveAuditionTests(unittest.TestCase):
    def test_vocal_model_reused_without_retaining_the_cpu_arena(self):
        runtime = Mock()
        options = runtime.SessionOptions.return_value
        session = runtime.InferenceSession.return_value
        session.get_providers.return_value = ['CPUExecutionProvider']
        inp = Mock(shape=[1, 4, 2048, 256])
        inp.name = 'input'
        session.get_inputs.return_value = [inp]
        self.addCleanup(music_vocal._session.cache_clear)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, onnxruntime=runtime):
            path = Path(tmp)/'test.onnx'
            first = music_vocal._session(path, 'version-one')
            second = music_vocal._session(path, 'version-one')
            self.assertIs(first, second)
            runtime.InferenceSession.assert_called_once_with(str(path), sess_options=options,
                                                            providers=['CPUExecutionProvider'])
            self.assertIs(options.enable_cpu_mem_arena, False)
            self.assertEqual(options.inter_op_num_threads, 1)
            self.assertEqual(options.intra_op_num_threads, min(4, music_vocal.os.cpu_count() or 1))
            self.assertEqual(dict(c.args for c in options.add_session_config_entry.call_args_list),
                             {'session.intra_op.allow_spinning': '0', 'session.inter_op.allow_spinning': '0'})
            self.assertEqual(first[2].sr, 44100)
            self.assertEqual(first[2].frames, 256)
            music_vocal._session(path, 'version-two')
            self.assertEqual(runtime.InferenceSession.call_count, 2)

    def choose(self,mode,scores,*,explicit=False,fail_first=False,count=130,external=True):
        pool=[candidate(i) for i in range(count)]
        pool[0]['explicit']=explicit
        order=AuditionOrder(pool,'argument',2,lambda description,kind:.8)
        catalog=score.MusicCatalog({})
        catalog.eligible=lambda path:True
        catalog.recording=lambda path:None
        catalog.select=lambda path:catalog.selected.add(path)
        calls=[]
        verified=[]
        receipts=[]
        def evaluate(job,work,section,rows,matcher):
            calls.append([r['path'] for r in rows])
            cost=scores[len(calls)-1]
            return [(row,dict(score=cost,acoustic_score=cost,confidence=.85,appropriate=True)) for row in rows]
        def verify(job,work,section,row,match,*args):
            verified.append(row['path'])
            if fail_first and row['path'] in calls[0]:
                raise ValueError('拟用乐段的人声突出')
            return dict(row=row,match=match)
        job=dict(analysis_mode=mode)
        if external:
            job.update(model_profile=dict(provider='model_api'))
        with patch('music_arrangement.evaluate',side_effect=evaluate),patch('music_score._try_stem',side_effect=verify):
            stem=score._choose_stem(job,Path('.'),window(),order,catalog,1,'转折',receipts)
        self.assertEqual(len(catalog.selected),1)
        self.assertEqual(len(verified),1 if not fail_first else 1+len(calls[0]))
        self.assertEqual(len(set().union(*calls)),sum(map(len,calls)))
        self.assertEqual(receipts[0]['recordings_checked'],sum(map(len,calls)))
        return stem,[len(c) for c in calls],receipts[0]

    def test_good_first_round_and_single_file_do_not_expand(self):
        for mode,(first,cap) in policy.AUDITION_LIMITS.items():
            stem,sizes,receipt=self.choose(mode,[.04])
            self.assertEqual((sizes,receipt['recording_limit']),([first],cap))
            self.assertNotIn('expand_reason',receipt)
            self.assertEqual(self.choose(mode,[.25],count=1)[1],[1])
        self.assertFalse(policy.weak_reason(dict(score=.16,acoustic_score=.09,confidence=.64,
                                                  speech_masking_proxy=.14)))

    def test_a_weak_match_competes_with_replacements_without_early_reservation(self):
        for mode,(first,cap) in policy.AUDITION_LIMITS.items():
            for pair in ((.34,.05),(.23,.28)):
                with self.subTest(mode=mode,scores=pair):
                    stem,sizes,record=self.choose(mode,pair)
                    self.assertEqual(stem['match']['score'],min(pair))
                    self.assertEqual(sizes,[first,cap-first])
                    self.assertIn('expand_reason',record)

    def test_explicit_wins_and_unverified_music_is_not_committed(self):
        stem,sizes,_=self.choose('balanced',[.29],explicit=True)
        self.assertTrue(stem['row']['explicit'])
        self.assertEqual(sizes,[12])
        stem,sizes,record=self.choose('balanced',[.05,.12],fail_first=True)
        self.assertEqual(stem['match']['score'],.12)
        self.assertIn('人声',record['expand_reason'])
        self.assertEqual(sizes,[12,12])

    def test_only_an_external_profile_can_request_the_ultra_sample(self):
        self.assertEqual(self.choose('ultra',[.03],external=False)[1],[policy.AUDITION_LIMITS['thorough'][0]])
        self.assertEqual(self.choose('ultra',[.03])[1],[policy.AUDITION_LIMITS['ultra'][0]])

    def test_vocal_gate_checks_the_selected_ten_seconds_and_retries_only_clear_vocals(self):
        self.assertEqual(music_vocal._probe_windows(10.),[(.15,4.),(5.9,4.)])
        span=dict(window(),render_end=250,dialogue_density=.90)
        match=dict(start_s=47.,alternatives=[dict(appropriate=True,start_s=83.)])
        alternate=dict(bpm=None,bpm_confidence=0.,bpm_status='unknown')
        for first,expected in (('possible',47.),('prominent',83.)):
            def check(job,path,start,duration,work):
                self.assertEqual(duration,10.)
                status=first if start==47. else 'low'
                return dict(prominent=status=='prominent',vocal_activity=status)
            with (patch('music_vocal.vocal_profile',side_effect=check),
                  patch('music_match.measure_excerpt',return_value=alternate),
                  patch('original_score.verify_passage',return_value={}) as verify):
                result=score._try_stem(dict(_music_originals=True),Path('.'),span,candidate(1),match,
                                       Path('unused.wav'),[])
            self.assertEqual(result['match']['start_s'],expected)
            self.assertEqual(verify.call_args.args[2],expected)

    def test_candidate_budget_includes_local_rescue_and_cannot_add_music_windows(self):
        pool=[candidate(i) for i in range(120)]
        examined=[]
        def fail(job,work,section,rows,matcher):
            examined.extend(r['path'] for r in rows)
            return [(row,dict(appropriate=False)) for row in rows]
        receipts=[]
        labels={kind:kind for kind in ('argument','menace','suspense','neutral')}
        with patch('music_arrangement.evaluate',side_effect=fail):
            stems=score._pick_windows(dict(analysis_mode='balanced'),Path('.'),[window()],pool,
                                      score.MusicCatalog({}),labels,receipts,[],[])
        self.assertEqual(stems,[None])
        self.assertEqual(len(set(examined)),policy.AUDITION_LIMITS['balanced'][1])
        self.assertGreater(len(receipts),1)
        self.assertTrue(all(r['record_frames']==[0,200] for r in receipts))

    def test_style_hints_and_title_variants_do_not_displace_an_explicit_or_blocked_choice(self):
        rows=[dict(candidate(i),path=Path(f'folder{i}/{name}.mp3'),description=name)
              for i,name in enumerate(('钢琴曲','钢琴曲_H','钢琴曲 (1)','钢琴练习','钢琴慢板','电子快节奏','室内乐弦乐','管弦乐队'))]
        selected=policy.spread(rows,4,[])
        self.assertIn(rows[0],selected)
        self.assertFalse(any(r in selected for r in rows[1:3]))
        self.assertTrue(any(r in selected for r in rows[5:]))
        rows[1]['explicit']=True
        ranking=AuditionOrder(rows,'warmth',2,lambda description,kind:.75)
        first=ranking.shortlist(4,{rows[-1]['path']},diversify=True)
        self.assertEqual(first[0],rows[1])
        self.assertNotIn(rows[-1],first)
        self.assertEqual(first,ranking.shortlist(4,{rows[-1]['path']},diversify=True))

    def test_changing_the_dramatic_role_reuses_only_complete_waveform_evidence(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            audio=root/'piece.wav'
            tool=root/'decoder'
            audio.touch()
            tool.touch()
            job=dict(ffmpeg=str(tool),evidence_cache=str(root/'source-v1'))
            t=np.arange(6*8000)/8000
            wave=(.15*np.sin(2*np.pi*220*t)).astype('<f4').tobytes()
            run=Mock(return_value=Mock(stdout=wave,stderr=b'',returncode=0))
            with patch('music_features.subprocess.run',run):
                music_match.match_excerpt(job,audio,4,window('warmth'),root)
                music_features._read_profile.cache_clear()
                music_match.match_excerpt(job,audio,4,window('neutral'),root)
                self.assertEqual(run.call_count,1)
                cache=next((root/'music-analysis').glob('*.json'))
                for field in ('windows','low_onset_series'):
                    saved=json.loads(cache.read_text(encoding='utf-8'))
                    saved[field]=saved[field][:1]
                    cache.write_text(json.dumps(saved),encoding='utf-8')
                    music_features._read_profile.cache_clear()
                    music_features.analyze(job,audio,root)
                self.assertEqual(run.call_count,3)
                audio.write_bytes(b'replacement')
                music_features.analyze(job,audio,root)
                self.assertEqual(run.call_count,4)


if __name__=='__main__':
    unittest.main()
