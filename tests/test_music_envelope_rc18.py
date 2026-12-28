"""Metadata only. No media, project access, model or Resolve installation needed."""
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from audio_track_contract import _window, checked_transitions, new_plan
from music_envelope import compact_music, gain_db_at


def part(a, b, db, track, cue=0, *, origin=100, offset=12.5):
    def source(frame):
        return float(Fraction(str(offset)) + Fraction(frame-origin, 25))
    return dict(role='music', music_reference='original', score_cue=cue, gain_db=db,
                path='song.flac', library_source='song.flac', library_sha256='a'*64,
                library_canonical_sha256='b'*64, music_identity=dict(version=1, head='id'),
                source_in_s=source(a), source_out_s=source(b), record_start_s=a/25,
                library_source_in_s=source(a), library_source_out_s=source(b),
                record_length_frames=b-a, native_fades=dict(fade_in=0, fade_out=0), track=track)


def join(left, right, name=None):
    a, b = _window(right)['start_frame'], _window(left)['end_frame']
    edge = dict(id=name or f"body-{left['score_cue']}-{a}", kind='crossfade',
                start_frame=a, end_frame=b, anchor_frame=b)
    left['transition_out'], right['transition_in'] = edge, dict(edge)
    left['native_fades']['fade_out'] = right['native_fades']['fade_in'] = b-a


def pair():
    rows = [part(100, 260, -5.2, 3), part(247, 417, -8.5, 4)]
    join(*rows)
    return rows


class AutomaticLevelCurves(unittest.TestCase):
    def test_half_frame_clock_closing_fade_receipts_and_independent_copies(self):
        a, b = pair()
        c = part(404, 660, -5.2, 3)
        join(b, c)
        a['native_fades']['fade_in'] = 5
        a['fade_in_s'] = .2
        c['native_fades']['fade_out'] = 18
        c.update(ending_music=True, closing_fade=dict(start_frame=642, end_frame=660),
                 closing_fade_reason=dict(available_frames=18), fade_out_s=.72)
        effect = dict(role='sfx', track=5, note=['keep'])
        rows = [a, effect, b, c]
        before = deepcopy(rows)
        result = compact_music(rows)
        self.assertEqual(rows, before)
        self.assertEqual(result, compact_music(result))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        item, untouched = result
        self.assertEqual(untouched, effect)
        self.assertEqual(item['record_start_s'], 4.)
        self.assertEqual(item['record_length_frames'], 560)
        self.assertEqual(item['source_in_s'], 12.5)
        self.assertEqual(item['source_out_s'], 34.9)
        self.assertEqual(item['native_fades'], dict(fade_in=5, fade_out=18))
        for key in ('fade_out_s', 'closing_fade', 'closing_fade_reason', 'ending_music', 'library_source_out_s'):
            self.assertEqual(item[key], c[key])
        for key in ('fade_in_s', 'gain_db', 'library_source_in_s', 'library_sha256', 'library_canonical_sha256'):
            self.assertEqual(item[key], a[key])
        self.assertNotIn('transition_in', item)
        self.assertNotIn('transition_out', item)
        curve = item['gain_envelope']
        self.assertEqual([(p['frame'], p['gain_db']) for p in curve['points']],
                         [(0, -5.2), (147, -5.2), (160, -8.5), (304, -8.5), (317, -5.2), (560, -5.2)])
        self.assertEqual([edge['id'] for edge in curve['joins']], ['body-0-247', 'body-0-404'])
        self.assertEqual([edge['outgoing_track_index'] for edge in curve['joins']], [3, 4])
        item['music_identity']['head'] = 'edit'
        item['closing_fade']['start_frame'] = 0
        untouched['note'].append('edit')
        self.assertEqual(rows, before)

    def test_amplitude_sum_matches_both_fade_directions_even_across_zero(self):
        a, b = pair()
        b['gain_db'] = 2.8
        c = part(404, 660, -5.7, 3)
        join(b, c)
        item, = compact_music([a, b, c])
        for start, g, h in ((147, -5.2, 2.8), (304, 2.8, -5.7)):
            for weight in (0., .03125, .25, .5, .875, 1.):
                expected = (1-weight) * 10**(g/20) + weight * 10**(h/20)
                actual = 10**(gain_db_at(item, start + 13*weight)/20)
                self.assertAlmostEqual(actual, expected, places=13)
            self.assertNotAlmostEqual(gain_db_at(item, start+6.5), (g+h)/2, places=2)
        self.assertEqual(gain_db_at(item, 0), -5.2)
        self.assertEqual(gain_db_at(item, 180.25), 2.8)
        self.assertEqual(gain_db_at(item, 560), -5.7)
        self.assertEqual(gain_db_at(a, 100), a['gain_db'])

    def test_reserve_dip_and_return_fit_native_integer_keys(self):
        from native.volume_keys import key_points

        a = part(100, 260, -5., 3)
        b = part(245, 285, -14., 4)
        c = part(270, 660, -5., 3)
        join(a, b, 'reserve-0-245')
        join(b, c, 'reserve-0-270')
        item, = compact_music([a, b, c])
        self.assertEqual(gain_db_at(item, 165), -14.)
        first = 313  # 12.5 seconds on the native half-up clock
        view = dict(item, role='配乐', duration=560, **{'in': first, 'out': first+560})
        keys = key_points(view)
        self.assertEqual(keys[0], (first+145, -5.))
        self.assertEqual(keys[-1], (first+185, -5.))
        self.assertTrue(all(abs(l[1]-r[1]) <= 1.25 for l, r in zip(keys, keys[1:])))

    def test_excessive_one_frame_step_is_not_hidden_by_a_safe_average(self):
        for prefix in ('body', 'reserve'):
            for g, h in ((-5., -17.), (-17., -5.)):
                a, b = part(100, 260, g, 3), part(245, 417, h, 4)
                join(a, b, f'{prefix}-0-245')
                # Average 0.8 dB per frame, but the quiet end exceeds 1.25.
                self.assertEqual(compact_music([a, b]), [a, b])

    def test_excessive_chain_keeps_verified_original_layout(self):
        rows = [part(100+40*i, 156+40*i, -3.-i%2, 3+i%2) for i in range(33)]
        for a, b in zip(rows, rows[1:]):
            join(a, b)
        self.assertEqual(compact_music(rows), rows)

    def test_unassigned_plans_defer_lanes_and_preserve_the_same_song_jump(self):
        a, b = pair()
        c = part(387, 625, -3.2, 3, 1, origin=387, offset=78)
        d = part(613, 944, -4.5, 4, 1, origin=387, offset=78)
        join(b, c, 'music-02')
        join(c, d)
        for row in (a, b, c, d):
            row.pop('track')
        packed = compact_music([a, b, c, d])
        self.assertEqual(len(packed), 2)
        self.assertFalse(any('track' in row for row in packed))
        self.assertEqual(packed[0]['source_out_s'], b['source_out_s'])
        self.assertEqual(packed[1]['source_in_s'], 78)
        self.assertEqual(packed[0]['transition_out'], b['transition_out'])
        self.assertEqual(packed[1]['transition_in'], c['transition_in'])
        self.assertEqual(packed[0]['native_fades']['fade_out'], 30)
        self.assertEqual(packed[1]['native_fades']['fade_in'], 30)
        self.assertEqual([r['track'] for r in new_plan(dict(audio=packed), False)['audio']], [3, 4])

    def test_assigned_lanes_avoid_conflicts_and_keep_a_fixed_neighbour(self):
        a, b = pair()
        fixed = part(387, 625, -6., 3, 1)
        fixed['manual'] = True
        join(b, fixed, 'music-01')
        packed = compact_music([a, b, fixed])
        self.assertEqual([r['track'] for r in packed], [4, 3])
        self.assertEqual(packed[1], fixed)
        self.assertEqual(len(checked_transitions([_window(r) for r in packed], '配乐')), 1)

    def test_incompatible_pinned_lanes_keep_the_whole_overlap_group(self):
        a, b = pair()
        first = part(0, 125, -2., 4, 1)
        last = part(387, 625, -3., 3, 2)
        join(first, a, 'music-01')
        join(b, last, 'music-02')
        rows = [first, a, b, last]
        self.assertEqual(compact_music(rows), rows)

    def test_never_infer_processing_from_matching_names_or_time_alone(self):
        for name in ('music-01', 'phrase-0-1', 'reserve-1-247', 'body-1-247', 'body-0-248'):
            with self.subTest(name=name):
                a, b = pair()
                join(a, b, name)
                self.assertEqual(compact_music([a, b]), [a, b])
        a, b = pair()
        for overrides in (
                dict(role='dialogue'), dict(role='sfx'), dict(music_reference='retained'),
                dict(manual=True), dict(fixed_gain=True), dict(locked=True), dict(track_index=4),
                dict(gain_envelope={}), dict(source_fps=30), dict(score_cue=1),
                dict(library_sha256='c'*64), dict(music_identity=dict(version=1, head='other')),
                dict(path='same.flac', library_source='same.flac'), dict(library_source='other.flac'),
                dict(library_source_in_s=1.), dict(record_start_s=9.88001), dict(track=3), dict(track=1),
                dict(gain_db=-84.), dict(gain_db=a['gain_db']), dict(source_in_s=b['source_in_s']-1e-10),
                dict(source_in_s=34., library_source_in_s=34., source_out_s=40.8, library_source_out_s=40.8)):
            with self.subTest(overrides=overrides):
                rows = [a, dict(b, **overrides)]
                self.assertEqual(compact_music(rows), rows)

    def test_unmarked_hard_cuts_peak_dips_and_non_music_are_untouched(self):
        rows = [dict(role='dialogue', track=1), part(100, 200, -3., 3),
                part(200, 210, -84., 4), part(210, 500, -3., 3), dict(role='sfx', track=5)]
        self.assertEqual(compact_music(rows), rows)
        protected = pair() + [dict(role='dialogue', track=3)]
        self.assertEqual(compact_music(protected), protected)

    def test_invalid_transitions_and_incomplete_placement_are_not_repaired(self):
        for field in ('track', 'transition_in', 'native_fades', 'library_source_out_s'):
            rows = pair()
            rows[1].pop(field)
            self.assertEqual(compact_music(rows), rows)
        rows = pair()
        rows[1]['native_fades']['fade_in'] -= 1
        self.assertEqual(compact_music(rows), rows)
        rows = pair()
        rows[1]['transition_in']['id'] += '-edited'
        self.assertEqual(compact_music(rows), rows)

    def test_invalid_curve_never_silently_falls_back_to_head_gain(self):
        row, = compact_music(pair())
        for frame in (-1, 318, math.nan, math.inf):
            with self.assertRaises(ValueError):
                gain_db_at(row, frame)
        for change in (dict(version=2), dict(interpolation='linear_db'), dict(points=[])):
            with self.assertRaises(ValueError):
                gain_db_at(dict(row, gain_envelope=dict(row['gain_envelope'], **change)), 0)
        row['gain_envelope']['points'][1]['frame'] = 0
        with self.assertRaises(ValueError):
            gain_db_at(row, 0)


if __name__ == '__main__':
    unittest.main()
