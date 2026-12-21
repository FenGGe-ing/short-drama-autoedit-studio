"""Regression coverage for repeated song selection and per-timeline receipts."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from music_arrangement import AuditionOrder
from music_match import metadata_fit
from music_score import BatchMusicPool, candidate_paths
from score_outcome import describe_sources, remember_effects, remember_music, selection_summary, result_details


def batch(rows):
    return dict(_batch_music_pool=BatchMusicPool(), _previous_music_paths=set(), music_candidates=rows)


class SelectionTest(unittest.TestCase):
    def test_effects_follow_native_results_only(self):
        recorded=[]
        events=[dict(status='added',library_source=k+'.wav',library_provenance={'recording':k})
                for k in ('old','a','b')]
        report=dict(sound_events=dict(events=events))
        job={'_batch_sfx_history':recorded}
        remember_effects(job,[],report)
        self.assertEqual(recorded,[])
        specs=[dict(role='sfx',path='b.wav',record_start_s=3.,event_type='clue',attack_frame=80),
               dict(role='music',path='ignored.wav',record_start_s=0),
               dict(role='sfx',path='derived.wav',library_source='a.wav',record_start_s=1,scene_layer=True)]
        remember_effects(job,specs,report)
        self.assertEqual([r['library_provenance']['recording'] for r in recorded],['a','b'])
        self.assertEqual(recorded[1]['record_frame'],80)
        self.assertNotIn('record_frame',events[-1])

    def test_layers_are_counted_separately_from_accent_proposals(self):
        specs=[dict(role='sfx',scene_layer=True)]
        summary=selection_summary(dict(editorial_sound_spots=dict(model_used=True,raw_proposals=0)),
                                  dict(sfx={'candidates':30}),specs)
        note=result_details(summary,specs)['sfx_note']
        self.assertIn('1 段环境声或动作声',note)
        self.assertNotIn('0 个落点',note)

    def test_same_recordings_keep_their_order_after_rename(self):
        originals = [dict(path=f'原目录/{i}.wav', sha256=f'{i+9:064x}',
                          canonical_sha256=f'{i+1:064x}', category='历史分类提示：温情·浪漫') for i in range(48)]
        renamed = [dict(r,path=f'异机/{100-i}.wav',sha256=f'{i+120:064x}') for i,r in enumerate(originals)]
        def top(rows,source):
            order=AuditionOrder(candidate_paths(batch(rows)),'warmth',source,metadata_fit)
            return [row['recording_id'] for row in order.shortlist(12)]
        expected=top(originals,'a')
        self.assertEqual(len(expected),12)
        self.assertEqual(expected,top(list(reversed(renamed)),'a'))
        self.assertNotEqual(expected,top(originals,'b'))

    def test_history_does_not_overrule_title_or_exclude_untitled(self):
        hint='历史分类提示：温情·浪漫 '
        self.assertGreater(metadata_fit(hint+'001','warmth'),0)
        self.assertLess(metadata_fit(hint+'001','warmth'),metadata_fit('温情','warmth'))
        self.assertLess(metadata_fit(hint+'失恋','warmth'),0)
        self.assertLess(metadata_fit(hint+'浪漫约会','warmth'),0)
        self.assertEqual(metadata_fit('历史分类提示：欢快·搞笑 001','melancholy'),0)
        self.assertEqual(metadata_fit('历史分类提示：紧张·悬疑 亲情','warmth'),metadata_fit('亲情','warmth'))

    def test_completed_song_is_deprioritized_but_available(self):
        job=batch([dict(path=f'{i}.wav') for i in range(3)])
        first=candidate_paths(job)
        remember_music(job,[dict(role='music',path='tmp.wav',library_source='0.wav'),
                            dict(role='sfx',path='1.wav')])
        second=candidate_paths(job)
        self.assertFalse(any(row['previous'] for row in first))
        self.assertEqual([r['previous'] for r in second],[True,False,False])
        order=AuditionOrder(second,'neutral','test',metadata_fit)
        self.assertEqual(order.shortlist(3)[-1]['path'],Path('0.wav'))
        solo=batch([])
        solo['music_file']='0.wav'
        remember_music(solo,[dict(role='music',path='0.wav')])
        self.assertTrue(candidate_paths(solo)[0]['explicit'])
        self.assertFalse(candidate_paths(solo)[0]['previous'])

    def test_receipt_distinguishes_songs_from_clips_and_manual_from_virtual(self):
        sources=describe_sources({'music_file':'picked','sfx_file':'saved'},dict(_virtual_audio={'sfx':{}}),([1,2],[3]))
        self.assertEqual(sources['music']['mode'],'manual')
        self.assertEqual(sources['sfx']['mode'],'virtual')
        actual=describe_sources({'music_file':'saved'},dict(_library_sources=dict(music='virtual',sfx='manual')),([1],[3]))
        self.assertEqual(actual['music']['mode'],'virtual')
        self.assertEqual(actual['sfx']['mode'],'manual')
        report=dict(music_plan=dict(sections=[{},{}],song_count=1,narrative_analysis=dict(
            music_windows=[{}],continued_turns=[{}])),editorial_sound_spots=dict(
                model_used=True,raw_proposals=2,rejected=[{},{}],events=[]))
        clips=[dict(role='music',library_source='same',path=f'{i}.wav') for i in range(2)]
        summary=selection_summary(report,sources,clips)
        result=result_details(summary,clips)
        self.assertEqual(result['music_songs'],1)
        self.assertIn('续用',result['music_note'])
        self.assertIn('2 个提名',result['sfx_note'])
        self.assertNotIn('same',str(summary))

    def test_no_sfx_reasons_and_source_isolation(self):
        sources=describe_sources({'include_music':False},{},([],['clip']))
        def note(spots,events=None,planned=0):
            report=dict(editorial_sound_spots=spots,sound_events=events or {})
            summary=selection_summary(report,sources,[dict(role='sfx')]*planned)
            result=result_details(summary,[])
            self.assertNotIn('music_songs',result)
            return result['sfx_note']
        self.assertIn('没有提名',note(dict(model_used=True,raw_proposals=0)))
        self.assertIn('没有提名',note(dict(model_used=True,raw_proposals=0,rejected=[dict(group='views')])))
        self.assertIn('1 个提名',note(dict(model_used=True,raw_proposals=1,rejected=[{},dict(group='views')])))
        self.assertIn('3 个提名',note(dict(model_used=True,mode='qwen_editorial',rejected=[{}, {}, {}],
                                        density_40s=[dict(proposed=2),dict(proposed=1)])))
        self.assertIn('未完成',note(dict(model_used=False)))
        valid=dict(events=[{}],model_used=True)
        self.assertIn('相符音色',note(valid,dict(events=[dict(status='skipped',reason_code='no_candidate')])))
        self.assertIn('余量不足',note(valid,dict(events=[dict(status='skipped',reason_code='mix_headroom')])))
        self.assertIn('保留已有声音',note(valid,dict(source_retained=1)))
        self.assertIn('原声复核',note(valid,planned=1))
