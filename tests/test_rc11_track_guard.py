"""A path in a one-sided catalogue cannot identify an existing clip's purpose."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_score_timeline import item, timeline, track
from native import clips
from score_timeline import classify, index_libraries, native_rows


def state(*tracks):
    picture = track('video', 1, 'V1', item('v', 'picture.mov', 'video', 1, media='video'))
    return dict(timeline(picture, *tracks), fps='25')


def lane(n, name=None, path='same.wav', **fields):
    row = item(f'clip-{n}', path, 'audio', n)
    row.update(fields)
    return track('audio', n, name or f'Audio {n}', row)


def select(current, music, sfx):
    # The worker supplies only enabled categories and reuses this index for the copy.
    libraries = (['SAME.wav'] if music else [], ['same.wav'] if sfx else [])
    return classify(current, *libraries, include_music=music, include_sfx=sfx,
                    library_index=index_libraries(*libraries))


def removed(selection):
    return [(r['track'], r['score_role']) for r in selection['remove']]


class TrackGuardTests(unittest.TestCase):
    def test_shared_file_on_multiple_tracks_requires_a_role_for_each_instance(self):
        current = state(lane(2), lane(3), lane(4, '配乐 2'), lane(5), lane(6, '音效 2'))
        before = deepcopy(current)
        for music, sfx, expected, other in (
                (True, False, [(4, 'music')], 5),
                (False, True, [(6, 'sfx')], 3)):
            with self.subTest(music=music):
                selection = select(current, music, sfx)
                self.assertEqual(removed(selection), expected)
                self.assertIn(other, [r['track'] for r in selection['retained_mix']])
                self.assertEqual(selection['retained_effects'], [])
                recording = next(r for r in selection['source'] if r['track'] == 2)
                self.assertTrue(recording['preserve_only'])
        both = select(current, True, True)
        self.assertEqual(removed(both), [(4, 'music'), (6, 'sfx')])
        self.assertEqual([r['track'] for r in both['retained_mix']], [2, 3, 5])
        self.assertEqual(current, before)

    def test_missing_effects_library_does_not_prove_a_clip_is_music(self):
        current = state(lane(1), lane(4, 'BGM'), lane(5))
        self.assertEqual(removed(classify(current, ['same.wav'], [])), [(4, 'music')])
        separate = state(lane(3, path='a.wav'), lane(5, path='b.wav'))
        self.assertEqual(removed(classify(separate, ['a.wav'], ['b.wav'])), [(3, 'music'), (5, 'sfx')])

    def test_known_generated_files_and_named_audio_are_independent_of_lane_number(self):
        current = state(lane(3, path='叙事音效_000200_1234567890abcdef.wav'),
                        lane(4, 'FX 1'), lane(5, path='配乐02_转折_旧歌.wav'), lane(6, 'music-1'))
        self.assertEqual(removed(select(current, True, False)), [(5, 'music'), (6, 'music')])
        self.assertEqual(removed(select(current, False, True)), [(3, 'sfx'), (4, 'sfx')])

    def test_contradictory_track_names_and_missing_media_information_are_protected(self):
        current = state(lane(3, '音乐', source=None), lane(4, '音乐', '事件音效_1_0123456789abcdef.wav'),
                        lane(5, '音效', source=None), lane(6, '音效', '配乐01_情绪_源.wav'))
        self.assertEqual(removed(select(current, True, False)), [])
        self.assertEqual(removed(select(current, False, True)), [])

    def test_unknown_lane_is_reserved_even_when_muted_and_full_lanes_stop_writes(self):
        facts = {clips.file_key('new.wav'): dict(media_kind='audio', fps=25, start=0, out=150)}
        effect = dict(path='new.wav', role='sfx', record_start_s=0, source_in_s=0, source_out_s=.8)
        score = dict(effect, role='music', music_reference='original', library_source='new.wav',
                     library_source_in_s=0, library_source_out_s=.8, native_fades=dict(fade_in=0, fade_out=2))
        for spec, first in ((score, 3), (effect, 5)):
            with self.subTest(role=spec['role']):
                current = state(dict(lane(first), enabled=False), lane(first + 1, '配乐' if first == 3 else '音效'))
                selection = select(current, first == 3, first == 5)
                [planned] = native_rows([spec], facts, current, selection)
                self.assertEqual(planned['track'], first + 1)
                current['tracks'][2] = lane(first + 1)
                selection = select(current, first == 3, first == 5)
                with self.assertRaisesRegex(RuntimeError, '没有可用'):
                    native_rows([spec], facts, current, selection)

    def test_originals_tails_and_locks_still_precede_replacement(self):
        video_link = [['video', 1, 0, 100, 'picture.mov', 'picture.mov']]
        current = state(lane(1, '同期原声'), lane(2, '音乐', links=video_link),
                        lane(6, '音效', text='片尾原声'))
        for flags in ((True, False), (False, True), (True, True)):
            selection = select(current, *flags)
            self.assertEqual(removed(selection), [])
            self.assertEqual([r['track'] for r in selection['source']], [1, 2])
            self.assertEqual([r['track'] for r in selection['tail']], [6])
        for protected in (dict(lane(3, '配乐'), locked=True),
                          lane(3, '配乐', links=[['audio', 4, 0, 100, 'stem', 'stem.wav']])):
            with self.assertRaisesRegex(RuntimeError, '已链接或锁定'):
                select(state(protected), True, False)


if __name__ == '__main__':
    unittest.main()
