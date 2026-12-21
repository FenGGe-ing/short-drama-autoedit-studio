"""Shared 25 fps score clock, before either Resolve writer maps the clips."""
from unittest import TestCase
from unittest.mock import patch

from tests.test_music_continuity import section, stem
from audio_track_contract import checked_transitions
from music_arrangement import continuous_windows
from music_history import _check_continuous_cues
from music_score import _song_changes, _timeline_music, render_music
from music_sections import LABELS


class ScoreFadeBudget(TestCase):
    def plan(self, lengths, *, original=True, blocked=(), phrase=False, notes=None, narrative=None):
        spans=[]
        end=0
        for i,n in enumerate(lengths):
            spans.append(dict(section(end,end+n,('warmth','argument')[i%2]),scene=str(i)))
            end+=n
        stems=[stem(w,str(i)) for i,w in enumerate(continuous_windows(spans,[],0))]
        if phrase:
            stems[0]['level'].update(source_passage_frames=131,
                phrase_join=dict(start_frame=25,exit_frame=125,period_frames=100,overlap_frames=6))
        with patch('original_score.calibrate'),patch('music_passage.overlap_meter',return_value={}):
            cues,rows,joins=_timeline_music({'ffmpeg':'meter'},None,stems,spans,LABELS,narrative or {},blocked,end,
                                            originals=original,notes=notes)
        observed=[]
        for i,row in enumerate(rows):
            a=round(row['record_start_s']*25)
            length=round((row['source_out_s']-row['source_in_s'])*25)
            self.assertEqual(row.get('record_length_frames',length),length)
            self.assertLess(sum(row['native_fades'].values()),length)
            self.assertGreaterEqual(min(row['native_fades'].values()),0)
            row['track']=3+i%2
            observed.append(dict(start_frame=a,end_frame=a+length,track_index=row['track'],
                                 **{k:v for k,v in row.items() if k!='music_reference'}))
        self.assertEqual(len(checked_transitions(observed,'配乐')),len(joins))
        _check_continuous_cues(dict(fps=25,audio=rows,music_plan=dict(cues=cues)),
                              dict(fps=25,segments=observed))
        for cue in cues:
            for field,frames in cue['native_fades'].items():
                self.assertEqual(cue[field+'_s'],frames/25)
            self.assertLess(sum(cue['native_fades'].values()),round((cue['end_s']-cue['start_s'])*25))
        self.assertEqual(observed[-1]['end_frame'],end)
        self.assertEqual(rows[-1]['closing_fade'],dict(start_frame=end-rows[-1]['native_fades']['fade_out'],
                                                       end_frame=end))
        self.assertGreater(rows[-1]['native_fades']['fade_out'],0)
        return cues,rows,joins

    def test_short_ending_keeps_dramatic_anchor_and_full_closing_fade(self):
        for original in (True,False):
            with self.subTest(original=original):
                cues,rows,joins=self.plan([200,32],original=original)
                left,right=rows
                self.assertEqual(right['native_fades'],dict(fade_in=28,fade_out=18))
                self.assertEqual(left['native_fades']['fade_out'],28)
                self.assertEqual(left['transition_out'],right['transition_in'])
                self.assertEqual((joins[0]['start_frame'],joins[0]['end_frame']),(185,213))
                self.assertEqual((_song_changes(cues)[0]['frame'],cues[0]['end_s']),(200,213/25))
                self.assertEqual(cues[0]['library_passages'][0]['source_out_s'],5+213/25)
                self.assertEqual(cues[1]['closing_fade'],dict(start_frame=214,end_frame=232))

    def test_short_fade_cannot_shift_the_change_away_from_the_dramatic_frame(self):
        cues,rows,joins=self.plan([200,16])
        self.assertEqual(joins[0]['anchor_frame'],200)
        self.assertEqual(cues[-1]['native_fades']['fade_out'],15)
        self.assertEqual(rows[-1]['closing_fade']['start_frame'],201)

    def test_measured_beat_stays_inside_the_search_window_before_fitting_the_fade(self):
        def accent(profile,source,offset,anchor,first,last):
            return dict(frame=201) if first<=201<=last else None
        with patch('music_features.analyze',return_value={}),patch('music_passage.measured_accent',side_effect=accent):
            cues,rows,joins=self.plan([200,19],narrative=dict(beat_cut_candidates=[dict(frame=200)]))
        self.assertEqual((joins[0]['kind'],joins[0]['anchor_frame']),('beat_cut',201))
        self.assertEqual(rows[-1]['native_fades'],dict(fade_in=0,fade_out=17))
        self.assertEqual(cues[-1]['closing_fade'],dict(start_frame=202,end_frame=219))

    def test_loop_last_seven_frames_shorten_both_sides_of_the_seam(self):
        cues,rows,joins=self.plan([332],phrase=True)
        self.assertEqual((joins[-1]['start_frame'],joins[-1]['end_frame']),(325,330))
        self.assertEqual(rows[-1]['native_fades'],dict(fade_in=5,fade_out=1))
        self.assertEqual(rows[-2]['source_out_s'],cues[0]['library_passages'][-2]['source_out_s'])
        self.assertEqual(cues[0]['closing_fade_reason']['available_frames'],1)

    def test_tiny_last_islands_and_consecutive_changes_keep_real_source_lengths(self):
        for lengths in ([1,1],[2,1],[3,1],[1,2,1,3],[60,3,1],[8,2,2],[120,1,100],[120,2,100],[50,19]):
            with self.subTest(lengths=lengths):
                self.plan(lengths)
        notes=[]
        cues,rows,joins=self.plan([100,2],blocked=[(0,99)],notes=notes)
        self.assertEqual((len(rows),len(joins),rows[0]['record_length_frames']),(1,0,3))
        self.assertEqual(notes[0]['dramatic_frame'],100)
        self.assertEqual(rows[0]['score_kind'],'argument')
        self.plan([100],blocked=[(0,98)])
        self.plan([332],blocked=[(0,223)],phrase=True)

    def test_only_one_frame_after_retained_music_is_a_reported_gap(self):
        spans=[section(0,100,'warmth')]
        report=dict(warnings=[])
        with patch('music_sections.plan_sections',return_value=(spans,{})),patch('original_score.calibrate'), \
                patch('music_score._choose_stem',side_effect=lambda job,work,w,*args: stem(w,'take')):
            rows=render_music(dict(music_candidates=[dict(path='take.mp3')]),'.',[],[],100,report,tail_frames=0,
                              retained_music=[dict(start_frame=0,end_frame=99,evidence='现场音乐')])
        plan=report['music_plan']
        self.assertFalse(rows)
        self.assertEqual(plan['coverage']['uncovered_frames'],1)
        self.assertEqual(plan['coverage']['new_music_frames'],0)
        self.assertIn('一帧',plan['unscored_beats'][0]['reason'])
        self.assertIn('一帧',report['warnings'][0])
