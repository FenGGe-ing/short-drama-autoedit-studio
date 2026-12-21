from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from music_history import checked_cues


class MusicHistoryContinuityTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.receipt = self.work / 'resolve' / '配乐分段核对.json'
        self.receipt.parent.mkdir()
        self.audio = []
        self.segments = []
        self.cues = []

    def add_cue(self, song, first, end, track, *, fade_in=0, fade_out=0, **transitions):
        path = f'cue{len(self.audio) + 1}.wav'
        fades = dict(fade_in=fade_in, fade_out=fade_out)
        self.audio.append(dict(role='music', path=path, library_source=song, track=track,
                               record_start_s=first / 25, source_in_s=.32,
                               source_out_s=(end - first + 8) / 25,
                               native_fades=fades, **transitions))
        self.cues.append(dict(library_source=song, start_s=first / 25, end_s=end / 25))
        self.segments.append(dict(path=path, library_source=song, track_index=track,
                                  start_frame=first, end_frame=end, native_fades=dict(fades), **transitions))

    def add_original(self, index, song, first, end, track, source_start, *, fade_in=0, fade_out=0, **transitions):
        length = end - first
        trims = dict(library_source_in_s=source_start / 25, library_source_out_s=(source_start + length) / 25)
        fades = dict(fade_in=fade_in, fade_out=fade_out)
        self.audio.append(dict(role='music', path=song, library_source=song, track=track,
                               music_reference='original', score_cue=index, record_start_s=first / 25,
                               record_length_frames=length, source_in_s=trims['library_source_in_s'],
                               source_out_s=trims['library_source_out_s'], native_fades=fades, **trims, **transitions))
        self.segments.append(dict(path=song, library_source=song, track_index=track, score_cue=index,
                                  start_frame=first, end_frame=end, native_fades=dict(fades), **trims, **transitions))

    def verify(self):
        self.receipt.write_text(json.dumps(dict(fps=25, segments=self.segments)), encoding='utf-8')
        return checked_cues(self.work, dict(fps=25, audio=self.audio,
                                           music_plan=dict(version=3, cues=self.cues)))

    def test_crossfade_and_same_song_resumption_count_distinct_sources(self):
        change = dict(id='join-1', kind='crossfade', start_frame=75, end_frame=105, anchor_frame=90)
        self.add_cue('first.wav', 0, 105, 3, fade_out=30, transition_out=change)
        self.add_cue('second.wav', 75, 170, 4, fade_in=30, transition_in=change)
        self.add_cue('second.wav', 245, 270, 3, fade_out=18)
        self.assertEqual([{'library_source': 'first.wav'}, {'library_source': 'second.wav'}], self.verify())
        self.segments[1]['native_fades']['fade_in'] = 0
        with self.assertRaisesRegex(ValueError, '原生淡化'):
            self.verify()

    def test_beat_cut_requires_a_match_and_zero_overlap(self):
        change = dict(id='join-1', kind='beat_cut', start_frame=75, end_frame=75, anchor_frame=75)
        self.add_cue('first.wav', 0, 75, 3, transition_out=change)
        self.add_cue('second.wav', 75, 120, 4, transition_in=change)
        self.assertEqual(2, len(self.verify()))
        change['end_frame'] = 76
        with self.assertRaisesRegex(ValueError, '硬切'):
            self.verify()

    def test_overlaps_need_corresponding_fades_and_transitions(self):
        self.add_cue('first.wav', 0, 100, 3)
        self.add_cue('second.wav', 80, 160, 4)
        with self.assertRaisesRegex(ValueError, '未标注的交叠'):
            self.verify()

    def test_original_history_groups_native_loop_rows_and_checks_source_trim_and_fades(self):
        self.cues = [dict(library_source='first.mp3', start_s=0, end_s=8)]
        change = dict(id='phrase-0-1', kind='crossfade', start_frame=95, end_frame=101, anchor_frame=95)
        self.add_original(0, 'first.mp3', 0, 101, 3, 125, fade_out=6, transition_out=change)
        self.add_original(0, 'first.mp3', 95, 200, 4, 150, fade_in=6, fade_out=18, transition_in=change,
                          closing_fade=dict(start_frame=182, end_frame=200))
        self.assertEqual([{'library_source': 'first.mp3'}], self.verify())
        self.segments.reverse()
        self.assertEqual(1, len(self.verify()))
        for segment in self.segments:
            segment.pop('score_cue')
        self.assertEqual(1, len(self.verify()))
        first = self.segments[0]
        with self.subTest('原曲入点'):
            first['library_source_in_s'] += .04
            with self.assertRaisesRegex(ValueError, '源入出点'):
                self.verify()
            first['library_source_in_s'] = 6.
        with self.subTest('配乐段编号'):
            first['score_cue'] = 1
            with self.assertRaisesRegex(ValueError, '配乐段编号'):
                self.verify()
            first['score_cue'] = 0
        with self.subTest('原生淡化'):
            first['native_fades']['fade_out'] = 1
            with self.assertRaisesRegex(ValueError, '原生淡化'):
                self.verify()

    def test_old_full_length_tail_only_accepts_exact_one_frame_fit_and_matching_closing_range(self):
        self.cues=[dict(library_source='a.mp3',start_s=0,end_s=69/25),
                   dict(library_source='b.mp3',start_s=40/25,end_s=87/25)]
        change=dict(id='join',kind='crossfade',start_frame=40,end_frame=69,anchor_frame=55)
        self.add_original(0,'a.mp3',0,69,3,0,fade_out=29,transition_out=change)
        self.add_original(1,'b.mp3',40,87,4,0,fade_in=29,fade_out=18,transition_in=change,
                          closing_fade=dict(start_frame=69,end_frame=87))
        self.assertEqual(len(self.verify()),2)
        last=self.segments[-1]
        last['native_fades']['fade_out']=17
        with self.assertRaisesRegex(ValueError,'原生淡化'):
            self.verify()
        last['closing_fade']=dict(start_frame=70,end_frame=87)
        self.assertEqual(len(self.verify()),2)
        last['native_fades']['fade_out']=16
        with self.assertRaisesRegex(ValueError,'原生淡化'):
            self.verify()

    def test_original_history_rejects_a_gap_inside_one_cue(self):
        self.cues = [dict(library_source='first.mp3', start_s=0, end_s=8)]
        self.add_original(0, 'first.mp3', 0, 95, 3, 125)
        self.add_original(0, 'first.mp3', 96, 200, 4, 150, fade_out=18)
        with self.assertRaisesRegex(ValueError, '空白'):
            self.verify()

    def test_original_history_checks_native_offsets_independently_of_planned_seconds(self):
        self.cues = [dict(library_source='first.mp3', start_s=0, end_s=4)]
        self.add_original(0, 'first.mp3', 0, 100, 3, 125, fade_out=18)
        actual = self.segments[0]
        actual.update(music_reference='original', source_fps=25, media_source_start_frame=1000,
                      source_start_frame=1125, source_end_frame=1225,
                      source_bounds=dict(start=1125, end_inclusive=1224))
        self.assertEqual(1, len(self.verify()))
        actual['source_bounds']['start'] += 2
        with self.assertRaisesRegex(ValueError, '实际源入出点'):
            self.verify()
        actual['source_bounds']['start'] = 1125
        actual['source_start_frame'] = 1126
        with self.assertRaisesRegex(ValueError, '计划的原生源帧'):
            self.verify()

    def test_original_history_proves_full_pcm_source_from_native_trim_handles(self):
        self.cues = [dict(library_source='first.wav', start_s=0, end_s=4)]
        self.add_original(0, 'first.wav', 0, 100, 3, 0, fade_out=18)
        actual = self.segments[0]
        actual.update(music_reference='original', source_fps=25, media_source_start_frame=0,
                      source_start_frame=0, source_end_frame=100, source_full_pcm=True,
                      source_bounds=dict(start=0, end_inclusive=97),
                      source_trim_handles=dict(left=0., right=0., duration=100.))
        self.assertEqual(1, len(self.verify()))
        actual['source_trim_handles']['right'] = .5
        with self.assertRaisesRegex(ValueError, '修剪余量'):
            self.verify()
