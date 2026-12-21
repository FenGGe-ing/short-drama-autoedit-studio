"""Focused, offline checks of existing-track proofreading and episode pairing."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from subtitle_episode_match import EpisodeIndex
from subtitle_proofread import _distance, align_captions, proofread


def caption(text, i):
    return dict(text=text, start=i*25, end=(i+1)*25, enabled=True)


def align(texts, script, *, disabled=()):
    cues = [caption(text, i) for i, text in enumerate(texts)]
    for i in disabled:
        cues[i]['enabled'] = False
    lines = [dict(text=text, speaker='甲') for text in script]
    snapshot = deepcopy((cues, lines))
    result = align_captions(cues, lines)
    if (cues, lines) != snapshot:
        raise AssertionError('original captions or script changed')
    return result


class ProofreadGuardTests(unittest.TestCase):
    def test_approved_arrival_spelling_survives_second_pass(self):
        script = ['科远只留有能力的人。明天来技术部报道。']
        for text in ('明天来技术部报到', '明天来技术部报道'):
            with self.subTest(text=text):
                self.assertEqual(align([text], script), dict(changes=[], issues=[], unmapped_script_lines=[]))
        [change] = align(['铭天来技术部报到'], script)['changes']
        self.assertEqual(change['after'], '明天来技术部报到')
        self.assertEqual(change['script_text'], script[0])
        self.assertEqual(change['script_range'], [9, 17])
        [news] = align(['今天去新闻部报到'], ['今天去新闻部报道'])['changes']
        self.assertEqual(news['after'], '今天去新闻部报道')

    def test_reused_partial_and_reversed_spans_keep_both_sources(self):
        for cues, script in (
                (['我们要出法了', '我们要出发啦'], ['我们要出发了']),
                (['我们一起出法吧', '一起出发把'], ['我们一起出发吧']),
                (['明天最候一场', '我要参加比晒'], ['我要参加比赛', '明天最后一场'])):
            with self.subTest(cues=cues):
                result = align(cues, script)
                self.assertFalse(result['changes'])
                self.assertEqual([(r['code'], r['cue_index']) for r in result['issues']],
                                 [('conflicting_dialogue', 0), ('conflicting_dialogue', 1)])
                self.assertEqual(result['unmapped_script_lines'], list(range(1,len(script)+1)))

    def test_adjacent_edits_and_unrelated_later_edits_are_independent(self):
        overlap = align(['明天出发', '我们明天出法'], ['我们明天出发'])
        self.assertFalse(overlap['changes'])
        self.assertEqual([(i['code'], i['cue_index']) for i in overlap['issues']], [('conflicting_dialogue', 1)])
        result = align(['我们明天出法', '晚上准时到答'], ['我们明天出发，晚上准时到达'])
        self.assertEqual([c['after'] for c in result['changes']], ['我们明天出发', '晚上准时到达'])
        self.assertFalse(result['issues'])
        words = ['我们明天出法', '我们明天出法', '今天下五要开会']
        lines = ['我们明天出发', '今天下午要开会']
        self.assertEqual([c['cue_index'] for c in align(words, lines)['changes']], [2])
        self.assertEqual([c['cue_index'] for c in align(words, lines, disabled=(0,))['changes']], [1, 2])

    def test_amounts_punctuation_and_negation_are_reviewed_even_on_normalized_match(self):
        for before, target, code in (
                ('股价涨了60%', '股价涨了50%', 'numeric_mismatch'),
                ('这个计划完成了50%', '这个计划完成了5.0%', 'numeric_mismatch'),
                ('他们的利润增长了60', '他们的利润增长了60%', 'numeric_mismatch'),
                ('公司预算增加了30万', '公司预算增加了30亿', 'numeric_mismatch'),
                ('他一共欠我一百块钱', '他一共欠我一千块钱', 'numeric_mismatch'),
                ('欠款总共一百万元', '欠款总共一千万元', 'numeric_mismatch'),
                ('这笔钱变化了-6.5%', '这笔钱变化了6.5%', 'numeric_mismatch'),
                ('股票总共涨了百分之六十', '股票总共涨了百分之七十', 'numeric_mismatch'),
                ('我绝对不会这样做', '我绝对会这样做', 'negation_mismatch'),
                ('她肯定已经回来了', '她肯定已经没回来了', 'negation_mismatch')):
            with self.subTest(before=before, target=target):
                result = align([before], [target])
                self.assertFalse(result['changes'])
                [issue] = result['issues']
                self.assertEqual((issue['code'], issue['text'], issue['start']), (code, before, 0))
                self.assertEqual((issue['script_line'], issue['script_text'], issue['speaker'], issue['end']),
                                 (1, target, '甲', 25))
                self.assertEqual(issue['script_range'][0], 0)

    def test_typo_beside_unchanged_number_retains_fullwidth_punctuation(self):
        [change] = align(['公司利闰涨了60％！'], ['公司利润涨了60%！'])['changes']
        self.assertEqual(change['after'], '公司利润涨了60％！')
        self.assertEqual((change['start'],change['end']), (0,25))

    def test_one_edit_path_agrees_with_exhaustive_levenshtein(self):
        def distance(a, b):
            row = list(range(len(b)+1))
            for i, x in enumerate(a,1):
                nxt = [i]
                for j, y in enumerate(b,1):
                    nxt.append(min(nxt[-1]+1, row[j]+1, row[j-1]+(x!=y)))
                row = nxt
            return row[-1]
        words = [''.join(p) for n in range(5) for p in product('甲乙', repeat=n)]
        for a, b in product(words, repeat=2):
            self.assertEqual(_distance(a,b,1), min(2,distance(a,b)), (a,b))

    def test_review_only_srt_preserves_time_and_does_not_request_native_copy(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            script = path/'剧本.txt'
            script.write_text('第7集\n甲：我绝对会这样做\n乙：股价涨了50%\n', encoding='utf-8')
            manager, project, timeline = Mock(), Mock(), Mock()
            manager.GetCurrentProject.return_value = project
            project.GetUniqueId.return_value = 'project'
            project.IsRenderingInProgress.return_value = False
            timeline.GetUniqueId.return_value = 'uid'
            timeline.GetName.return_value = 'test'
            state = dict(start_frame=25, settings={'timelineFrameRate': 25}, tracks=[
                dict(kind='subtitle', index=1, enabled=True, items=[
                    caption('我绝对不会这样做',1), caption('股价涨了60%',2)])])
            with patch('subtitle_proofread.live_snapshot', return_value=state):
                report = proofread(manager,project,[('7',timeline)],
                                   dict(source='current',script=str(script)),path,Mock())
            timeline.Export.assert_not_called()
            project.GetMediaPool.return_value.ImportTimelineFromFile.assert_not_called()
            self.assertEqual(report['corrected_count'], 0)
            self.assertEqual([i['code'] for i in report['issues']], ['negation_mismatch', 'numeric_mismatch'])
            self.assertEqual(report['issues'][1]['script_text'], '股价涨了50%')
            self.assertEqual((report['issues'][1]['start'],report['issues'][1]['end']), (50,75))
            srt = Path(report['episodes'][0]['srt']).read_text('utf-8-sig')
            self.assertIn('00:00:00,000 --> 00:00:01,000\n我绝对不会这样做', srt)
            self.assertIn('00:00:01,000 --> 00:00:02,000\n股价涨了60%', srt)


class EpisodeOrderTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        script = Path(folder.name)/'剧本.txt'
        script.write_text('第17集\n甲：您接手了公司之后啊，集团的季度收益涨了60%\n乙：姐，晚上见面吗？\n',encoding='utf-8')
        self.index = EpisodeIndex(script)

    def test_backtracking_is_checked_before_collapsing_fragments_or_repetitions(self):
        for last in ('您接手了公司之后啊','集团的季度收益'):
            with self.subTest(last=last):
                result = self.index.match(['您接手了公司之后啊','晚上见面吗',last])
                self.assertEqual(result['script_episode'], '')

    def test_fragments_are_one_vote_and_keep_longest_evidence(self):
        first = ['您接手了公司之后啊', '季度收益']
        self.assertEqual(self.index.match(first)['script_episode'], '')
        result = self.index.match(first+['晚上见面吗'])
        self.assertEqual(result['script_episode'], '17')
        self.assertEqual(result['episode_evidence'], ['您接手了公司之后啊','晚上见面吗'])
