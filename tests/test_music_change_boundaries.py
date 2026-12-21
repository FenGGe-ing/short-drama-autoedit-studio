"""Local score edits with real catalog fingerprints, native trim and handoff logic."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np

from tests.test_music_continuity import section, stem
from audio_track_contract import checked_transitions
import music_score as score
from music_sections import LABELS


def layout(edges,kinds,hard):
    sections=[section(a,b,kind) for a,b,kind in zip(edges,edges[1:],kinds)]
    windows=[]
    for i,s in enumerate(sections):
        a,b=s['start_frame'],s['end_frame']
        if i==len(sections)-1:
            b+=32
        windows.append(dict(s,end_frame=b,hard_boundary=i in hard,change_reason=f'情节{i}',
                            render_start=max(0,a-15),render_end=min(edges[-1]+32,b+15),
                            dialogue_density=.5,section_indexes=[i],section_shape=[]))
    return sections,windows


class MusicBoundaries(unittest.TestCase):
    def render(self,edges,kinds,hard,available,*,aliases=None,adjacent=(),explicit=False,retained=()):
        sections,windows=layout(edges,kinds,hard)
        numbers={p:i for i,p in enumerate([*available,*adjacent])}
        def signature(job,path,part):
            wave=np.zeros((12,128),dtype=np.float32)
            wave[:,numbers[(aliases or {}).get(path.stem,path.stem)]]=1
            return (wave,.5) if part=='intro' else wave
        def match(job,path,seconds,w,work,**kwargs):
            allowed=available[path.stem].get(w['kind'])
            if allowed is None:
                return dict(appropriate=False,reason='不适合此段')
            return dict(appropriate=True,score=allowed,start_s=1.,duration_s=seconds,kind=w['kind'])
        def select(job,work,w,row,match,target,voices):
            return dict(stem(w,row['path'].stem),row=row,target=target,match=match)
        job=dict(music_candidates=[dict(path=p+'.mp3') for p in available],
                 adjacent_music=[dict(library_source=p+'.mp3') for p in adjacent])
        if explicit:
            job['music_file']=next(iter(available))+'.mp3'
        report=dict(warnings=[])
        with TemporaryDirectory() as folder,patch('music_sections.plan_sections',return_value=(sections,{})), \
                patch('music_arrangement.continuous_windows',return_value=windows) as choose, \
                patch.object(score.MusicCatalog,'read_signature',side_effect=signature), \
                patch('music_match.match_excerpt',side_effect=match), \
                patch.object(score,'_try_stem',side_effect=select),patch('original_score.calibrate'):
            output=score.render_music(job,folder,[],[],edges[-1],report,retained_music=retained)
        self.assertIn('picture',choose.call_args.kwargs)
        self.assertIn('lines',choose.call_args.kwargs)
        checked_transitions([dict(r,start_frame=round(r['record_start_s']*25),
                                end_frame=round(r['record_start_s']*25)+r['record_length_frames']) for r in output],'配乐')
        return report['music_plan'],output

    def test_hard_changes_survive_six_cues_and_short_middle_with_tail(self):
        edges=[0,541,934,959,1350,1540,1770]
        kinds=['warmth','suspense','reveal','menace','light','action']
        plan,rows=self.render(edges,kinds,set(range(1,6)),{f'm{i}':{k:.1} for i,k in enumerate(kinds)})
        self.assertEqual((len(rows),plan['song_count'],plan['coverage']['uncovered_frames']),(6,6,0))
        self.assertEqual([c['frame'] for c in plan['song_changes']],edges[1:-1])
        self.assertEqual([c['change_reason'] for c in plan['song_changes']],[f'情节{i}' for i in range(1,6)])
        self.assertTrue(all(c['hard_boundary'] and c['from_source']!=c['to_source'] for c in plan['song_changes']))
        self.assertLess(rows[2]['transition_in']['end_frame'],rows[2]['transition_out']['start_frame'])
        self.assertEqual(rows[-1]['closing_fade'],dict(start_frame=1784,end_frame=1802))

    def test_nearby_recording_and_renamed_duplicate_are_not_replacements(self):
        plan,rows=self.render([0,240,610],['warmth','argument'],{1},
            dict(m0={'warmth':.1},copy={'argument':.1},alias={'argument':.2},m1={'menace':.2},bed={'neutral':.1}),
            aliases={'copy':'m0','alias':'adjacent'},adjacent=['adjacent'])
        self.assertEqual([Path(r['path']).stem for r in rows],['m0','m1'])
        self.assertEqual(plan['excluded_adjacent_files'],1)
        self.assertEqual(plan['song_changes'][0]['selected_kind'],'menace')
        self.assertEqual(plan['song_changes'][0]['requested_kind'],'argument')

    def test_all_failed_primary_choices_get_local_beds_not_one_whole_song(self):
        plan,rows=self.render([0,180,370],['argument','reveal'],{1},dict(m0={'neutral':.1},m1={'neutral':.2}))
        self.assertEqual(plan['song_count'],2)
        self.assertEqual([r['score_kind'] for r in rows],['neutral','neutral'])

    def test_fallback_cannot_disguise_playful_music_as_a_confrontation_bed(self):
        plan,rows=self.render([0,180,370],['reveal','argument'],{1},
                              {'m0':{'reveal':.1},'轻快日常':{'neutral':.01},'叙事铺底':{'neutral':.2}})
        self.assertEqual(Path(rows[1]['path']).stem,'叙事铺底')
        self.assertEqual(plan['song_changes'][0]['selected_kind'],'neutral')
        self.assertEqual(plan['song_changes'][0]['frame'],180)

    def test_missing_hard_scene_is_not_filled_from_either_direction(self):
        plan,rows=self.render([0,220,430,715],['warmth','reveal','action'],{1,2},
                              dict(m0={'warmth':.1},m1={'action':.1}))
        self.assertEqual(plan['coverage']['uncovered_frames'],210)
        self.assertEqual(plan['unscored_beats'][0]['start_frame'],220)
        self.assertEqual(rows[0]['record_length_frames'],220)
        self.assertEqual(rows[1]['record_start_s'],430/25)
        self.assertEqual((rows[0]['native_fades']['fade_out'],rows[1]['native_fades']['fade_in']),(4,4))
        self.assertFalse(plan['transitions'])
        self.assertEqual(plan['song_changes'][0]['kind'],'after_gap')

    def test_optional_window_cannot_spend_the_last_required_recording(self):
        plan,rows=self.render([0,180,320,620],['warmth','menace','reveal'],{2},
                              dict(m0={'warmth':.1},m1={'menace':.1,'reveal':.2}))
        self.assertEqual(plan['coverage']['uncovered_frames'],0)
        self.assertEqual([c['frame'] for c in plan['song_changes']],[320])
        self.assertEqual(rows[0]['transition_out']['anchor_frame'],320)

    def test_user_single_song_is_declared_and_keeps_the_ending(self):
        plan,rows=self.render([0,180,400],['warmth','argument'],{1},dict(m0={'warmth':.1}),explicit=True)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['closing_fade']['end_frame'],432)
        self.assertFalse(plan['song_changes'])
        self.assertTrue(any('指定' in n['reason'] for n in plan['selection_notes']))

    def test_source_music_covers_boundary_without_an_invented_overlap(self):
        plan,rows=self.render([0,190,440],['warmth','reveal'],{1},
                              dict(m0={'warmth':.1},m1={'reveal':.1}),
                              retained=[dict(start_frame=140,end_frame=230,evidence='现场播放')])
        self.assertEqual(plan['coverage']['retained_music_frames'],90)
        self.assertEqual(plan['coverage']['uncovered_frames'],0)
        self.assertEqual(rows[0]['record_length_frames'],140)
        self.assertEqual(rows[1]['record_start_s'],230/25)
        self.assertEqual((plan['song_changes'][0]['dramatic_frame'],plan['song_changes'][0]['frame']),(190,230))
        self.assertFalse(plan['transitions'])

    def test_outgoing_song_cannot_overlap_into_the_freeze_frame(self):
        plan,rows=self.render([0,200,203],['warmth','reveal'],{1},
                              dict(m0={'warmth':.1},m1={'reveal':.1}))
        self.assertEqual(plan['song_changes'][0]['frame'],200)
        self.assertLessEqual(rows[0]['transition_out']['end_frame'],203)
        self.assertEqual(rows[1]['closing_fade'],dict(start_frame=217,end_frame=235))
        self.assertEqual(rows[0]['transition_out'],rows[1]['transition_in'])

    def test_a_same_song_phrase_join_is_not_a_music_change(self):
        spans,windows=layout([0,300],['warmth'],set())
        current=stem(windows[0],'original')
        current['level'].update(source_passage_frames=155,
                     phrase_join=dict(start_frame=25,exit_frame=125,period_frames=100,overlap_frames=6))
        with patch('original_score.calibrate'):
            cues,rows,joins=score._timeline_music({},None,[current],spans,LABELS,{},[],332,originals=True)
        self.assertGreater(len(joins),0)
        self.assertEqual(score._song_changes(cues),[])
