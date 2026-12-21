"""Selected timeline IDs must prove their own episode using actual speech."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'engine'), str(ROOT/'engine/resolve_components/scripts')]
import episode_context as context


EPISODES = {
    1: ['请把钥匙放进抽屉', '明天早上我们一起出门', '先去楼下买一束鲜花',
        '你的外套挂在衣柜里', '刚才有人在门口等你', '我还要整理公司的文件',
        '那只旧手表需要修理', '车票已经放在书包里', '姐姐今晚回家吃饭',
        '你记得把灯全部关掉'],
    2: ['老板决定提前召开会议', '我们应该带上完整材料', '请先检查那份采购清单',
        '同事已经联系好了司机', '下午还需要去银行办事', '这本相册是爸爸留下的',
        '屋顶的花明天就会开放', '那条河流过村子的北边', '别忘记给客人倒一杯茶',
        '大家坐下来慢慢商量'],
}


def evidence(texts, proof='asr'):
    return dict(lines=[dict(text=text, speaker='', scene='') for text in texts],
                cues=[dict(line=i+1, text=text, evidence=proof,
                           speech_start_frame=50*i, speech_end_frame=50*i+40,
                           timed_characters=[[char, 50*i+j, 50*i+j] for j, char in enumerate(text)])
                      for i, text in enumerate(texts)])


class EpisodeContextVariantsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'episodes.txt'
        content = '\n'.join('第%d集\n' % n + '\n'.join('角色%d：%s' % (n, text) for text in rows)
                            for n, rows in EPISODES.items())
        self.path.write_text(content, encoding='utf-8')
        self.job = dict(_score_script=str(self.path), _score_script_sha256=context.script_stamp(self.path))
        self.sources = {'one': (1, []), 'one-a': (1, []), 'one-b': (1, []),
                        'two': (2, []), 'two-a': (2, [])}

    def attach(self, source, texts, selection=None, proof='asr'):
        data, report = evidence(texts, proof), {}
        before = deepcopy(data['cues'])
        job = context.attach_score_context(self.job, self.sources if selection is None else selection,
                                          source, data, report)
        self.assertEqual(before, data['cues'])
        self.assertEqual(texts, [line['text'] for line in data['lines']])
        return job, report['score_script'], data

    def test_five_timeline_ids_independently_verify_short_episode_excerpts(self):
        cases = [('one', 1, EPISODES[1][:3]), ('one-a', 1, EPISODES[1][3:6]),
                 ('one-b', 1, EPISODES[1][7:]), ('two', 2, EPISODES[2][:3]),
                 ('two-a', 2, EPISODES[2][5:8])]
        for source, episode, texts in cases:
            with self.subTest(source=source):
                job, info, data = self.attach(source, texts)
                self.assertEqual('current_episode', info['mode'])
                self.assertEqual(episode, info['episode'])
                self.assertEqual(len(texts), info['verified_lines'])
                self.assertEqual((str(episode),), job['_script_scope'])
                self.assertEqual({}, job['_score_neighbors'])
                self.assertEqual(['角色%d' % episode] * len(texts),
                                 [line['speaker'] for line in data['lines']])

    def test_selected_timeline_scan_preserves_five_ids_with_shared_episode_numbers(self):
        names = [('one', '1', 1), ('one-a', '1-1', 1), ('one-b', '1-2', 1),
                 ('two', '2', 2), ('two-a', '2-1', 2)]
        timelines = []
        for uid, name, episode in names:
            timeline = Mock()
            timeline.GetUniqueId.return_value = uid
            timeline.GetName.return_value = name
            timeline.GetTrackCount.return_value = 1
            timeline.GetIsTrackEnabled.return_value = True
            captions = []
            for i, text in enumerate(EPISODES[episode]):
                cue = Mock()
                cue.GetClipEnabled.return_value = True
                cue.GetStart.return_value = i * 25
                cue.GetName.return_value = text
                captions.append(cue)
            timeline.GetItemListInTrack.return_value = captions
            timelines.append(timeline)
        with patch('score_timeline.timelines', return_value=timelines):
            for uid, name, episode in names:
                with self.subTest(name=name):
                    selected = context.selected_timelines(Mock(), [row[0] for row in names], name)
                    self.assertEqual({key: number for key, _, number in names},
                                     {key: value[0] for key, value in selected.items()})
                    job, info, _ = self.attach(uid, EPISODES[episode][2:5], selection=selected)
                    self.assertEqual('current_episode', info['mode'])
                    self.assertEqual((str(episode),), job['_script_scope'])

    def test_wrong_episode_unselected_id_and_caption_only_cannot_supply_context(self):
        for source, texts, proof in (('one-a', EPISODES[2][3:6], 'asr'),
                                     ('missing', EPISODES[1][3:6], 'asr'),
                                     ('one-a', EPISODES[1][3:6], 'caption_only'),
                                     ('one-a', EPISODES[1][3:6], 'unknown')):
            with self.subTest(source=source, proof=proof):
                job, info, data = self.attach(source, texts, proof=proof)
                self.assertEqual('timeline_only', info['mode'])
                self.assertEqual((), job['_script_scope'])
                self.assertTrue(all(not line['speaker'] for line in data['lines']))

    def test_duplicate_neighbors_are_excluded_but_unique_verified_neighbor_is_allowed(self):
        selected = {'one': (1, []), 'one-a': (1, []),
                    'two': (2, EPISODES[2]), 'two-a': (2, EPISODES[2])}
        job, info, _ = self.attach('one-a', EPISODES[1][3:6], selection=selected)
        self.assertEqual('current_episode', info['mode'])
        self.assertEqual({}, job['_score_neighbors'])
        selected.pop('two-a')
        job, info, _ = self.attach('one-a', EPISODES[1][3:6], selection=selected)
        self.assertEqual('verified_neighbors', info['mode'])
        self.assertEqual(('1', '2'), job['_script_scope'])
        self.assertEqual({2}, set(job['_score_neighbors']))
        selected['two'] = (2, EPISODES[1])
        job, info, _ = self.attach('one-a', EPISODES[1][3:6], selection=selected)
        self.assertEqual('current_episode', info['mode'])
        self.assertEqual({}, job['_score_neighbors'])

    def test_partial_excerpt_requires_unique_ordered_anchors(self):
        rows = [dict(text=text, speaker='甲') for text in EPISODES[1]]
        self.assertIsNotNone(context._match(rows, EPISODES[1][1:7], allow_partial=True))
        for texts in ([EPISODES[1][4]], list(reversed(EPISODES[1][3:6])),
                      [EPISODES[1][3], '完全无关的陌生人物突然出现', EPISODES[1][9]]):
            with self.subTest(texts=texts):
                self.assertIsNone(context._match(rows, texts, allow_partial=True))
        repeated = rows.copy()
        repeated[8] = dict(rows[3])
        self.assertIsNone(context._match(repeated, [EPISODES[1][3], EPISODES[1][4]], allow_partial=True))

    def test_changed_spoken_line_is_not_copied_or_assigned_a_script_speaker(self):
        texts = [EPISODES[1][3], '刚才有人在楼下等你', EPISODES[1][5]]
        _, info, data = self.attach('one-a', texts)
        self.assertEqual('current_episode', info['mode'])
        self.assertEqual(2, info['verified_lines'])
        self.assertEqual('', data['lines'][1]['speaker'])
        self.assertEqual('刚才有人在楼下等你', data['lines'][1]['text'])


if __name__ == '__main__':
    unittest.main()
