"""Standalone music uses only retained, unambiguous speech to identify script scenes."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'engine/resolve_components/scripts'), str(ROOT)]
import episode_context as context
import music_sections as music


WORDS = ['请把钥匙放在柜子里', '能不能再等一会儿', '当初签字的人根本不是我',
         '他已经拿走了全部货款', '你把合同原件给我看', '那就请律师来见证']


def draft(words=WORDS):
    return '\n'.join([
        '第1集', r'1-1 餐厅 D:\内部\保密', '甲：' + words[0], '乙：' + words[1],
        '1－2 办公室', '【闪回：此处附保密说明】', '△有人推门闯入', '甲：' + words[2],
        '乙：' + words[3], '场景：私密地址', '【回到现实】', '画面：把钱包收起来',
        '甲：' + words[4], '乙：' + words[5],
        '第2集', '2-1 隔壁大厅', '丙：今天天气真好啊', '丁：等会就该下雨了'])


def evidence(words=WORDS):
    rows, cues = [], []
    for i, word in enumerate(words):
        at = 100 * i
        rows.append(dict(speaker='', scene='', text=word))
        cues.append(dict(line=i+1, text=word, start_s=at/25, end_s=(at+45)/25,
                         speech_start_frame=at, speech_end_frame=at+45,
                         timed_characters=[[c, at+j, 90000+at+j] for j, c in enumerate(word)],
                         evidence='asr' if i % 2 else 'caption_and_asr'))
    return dict(lines=rows, cues=cues)


class ScoreSceneContextTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / '分集.txt'

    def attach(self, data, script=draft(), selection=None):
        self.path.write_text(script, encoding='utf-8')
        job = dict(_score_script=str(self.path), _score_script_sha256=context.script_stamp(self.path))
        report = {}
        before = deepcopy(data['cues'])
        context.attach_score_context(job, selection if selection is not None else {'id': (1, [])},
                                     'id', data, report)
        self.assertEqual(before, data['cues'])
        self.assertEqual([c['text'] for c in before], [r['text'] for r in data['lines']])
        return report['score_script']

    def test_dialogue_and_real_picture_choose_time_without_replaying_stage_directions(self):
        data = evidence()
        info = self.attach(data)
        self.assertEqual((6, 3, 2), (info['scene_lines'], info['scene_count'], info['transition_count']))
        shots = [dict(start_frame=0, end_frame=171), dict(start_frame=171, end_frame=600)]
        anchors = music._anchors(data['lines'], data['cues'], [], 600, shots)
        self.assertEqual([0, 171, 400], [a.at for a in anchors if a.scene_entry])
        self.assertEqual([0, 100, 200, 300, 400, 500], [a.at for a in anchors if a.basis == 'speech'])
        self.assertTrue(all(not a.action and not a.after for a in anchors))
        records = json.dumps([music._record(a) for a in anchors], ensure_ascii=False)
        for hidden in ('内部', '保密', '餐厅', '办公室', '私密地址', '推门', '钱包', '隔壁大厅', '1-1'):
            self.assertNotIn(hidden, records)
        self.assertEqual(['闪回', '回到现实'], [r['transition_before'] for r in data['lines']
                                               if r.get('transition_before')])
        self.assertFalse(any({'start_frame', 'music_treatment', 'scene_change', 'action_before',
                              'action_after'} & r.keys() for r in data['lines']))

    def test_split_unique_utterance_gets_one_entry_and_shared_label(self):
        data = evidence(WORDS[:2] + [WORDS[2][:2], WORDS[2][2:]] + WORDS[3:])
        self.assertEqual(7, self.attach(data)['scene_lines'])
        rows = data['lines']
        self.assertEqual(rows[2]['scene'], rows[3]['scene'])
        self.assertEqual('闪回', rows[2]['transition_before'])
        self.assertFalse(rows[3].get('transition_before'))

    def test_silent_clips_are_not_bound_by_filename_alone(self):
        from sound_spotting import _scene_changes
        data = evidence()
        self.attach(data)
        picture = [dict(path='1-1-2.mov', start_frame=0, end_frame=40),
                   dict(path='1-2-3.mov', start_frame=40, end_frame=120)]
        self.assertEqual({}, _scene_changes(data['lines'], data['cues'], picture))

    def test_unbound_or_reordered_episode_stays_on_the_timeline(self):
        for selection, words in (({}, WORDS), ({'id': (2, [])}, WORDS),
                                 ({'id': (1, [])}, [WORDS[1], WORDS[0], *WORDS[2:]])):
            with self.subTest(selection=selection, words=words):
                data = evidence(words)
                self.assertEqual('timeline_only', self.attach(data, selection=selection)['mode'])
                self.assertEqual(evidence(words), data)
        data, report = evidence(), {}
        context.attach_score_context({}, {'id': (1, [])}, 'id', data, report)
        self.assertEqual(evidence(), data)

    def test_same_episode_copy_does_not_block_current_timeline(self):
        data = evidence()
        info = self.attach(data, selection={'id': (1, []), 'other': (1, [])})
        self.assertEqual('current_episode', info['mode'])
        self.assertEqual(6, info['verified_lines'])
        self.assertEqual((6, 3, 2), (info['scene_lines'], info['scene_count'], info['transition_count']))

    def test_cross_episode_duplicate_or_backward_scene_codes_are_not_used(self):
        for replacement in ('2-2', '1-1', '1-0'):
            data = evidence()
            info = self.attach(data, draft().replace('1－2', replacement))
            self.assertEqual((0, 0), (info['scene_lines'], info['transition_count']))
            self.assertFalse(any(r['scene'] or r.get('transition_before') for r in data['lines']))

    def test_repeated_phrase_at_two_entrances_is_not_an_anchor(self):
        words = list(WORDS)
        words[4] = words[2]
        data = evidence(words)
        info = self.attach(data, draft(words))
        self.assertEqual(0, info['transition_count'])
        for i in (2, 4):
            self.assertFalse(data['lines'][i]['scene'] or data['lines'][i]['speaker'])
        anchors = music._anchors(data['lines'], data['cues'], [], 600, [])
        self.assertEqual([0], [a.at for a in anchors if a.scene_entry])

    def test_missing_or_ambiguous_boundary_does_not_migrate_to_the_next_sentence(self):
        for words in (WORDS[:2] + WORDS[3:],
                      [WORDS[0], WORDS[1] + WORDS[2], *WORDS[3:]],
                      [*WORDS[:2], WORDS[2][:7], *WORDS[3:]]):
            with self.subTest(words=words):
                data = evidence(words)
                self.attach(data)
                self.assertFalse(any(r.get('transition_before') == '闪回' for r in data['lines']))
                self.assertFalse(next(r['scene'] for r in data['lines'] if r['text'] == WORDS[3]))

    def test_unverified_gap_in_one_scene_does_not_create_a_second_entrance(self):
        data = evidence()
        data['cues'][2].update(evidence='caption_only', timed_characters=[])
        self.attach(data, '第1集\n1-1 开头\n' + '\n'.join('甲：' + s for s in WORDS))
        self.assertFalse(data['lines'][2]['scene'])
        self.assertEqual([0], [a.at for a in music._anchors(data['lines'], data['cues'], [], 600, [])
                               if a.scene_entry])

    def test_missing_audio_conflicting_timing_or_ambiguous_line_cannot_locate_transition(self):
        for fields in (dict(evidence='caption_only'), dict(timed_characters=[]),
                       dict(timed_characters=[['错', 200, 90200]]), dict(speech_start_frame=50),
                       dict(speech_end_frame=200), dict(line=2), dict(evidence='unknown'),
                       dict(timed_characters=[[w, 200 if i == 3 else 200+i, i] for i,w in enumerate(WORDS[2])])):
            with self.subTest(fields=fields):
                data = evidence()
                data['cues'][2].update(fields)
                self.attach(data)
                self.assertFalse(data['lines'][2]['scene'] or data['lines'][2].get('transition_before'))

    def test_preserves_existing_timeline_metadata(self):
        data = evidence()
        data['lines'][2].update(scene='已确认的画面', transition_before='画面原有转场', speaker='实录人物')
        original = deepcopy(data['lines'][2])
        self.assertEqual(0, self.attach(data)['scene_lines'])
        self.assertEqual(original, data['lines'][2])


if __name__ == '__main__':
    unittest.main()
