import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path.insert(0, str(ENGINE))

from local_evidence import clean
from subtitle_language import script_spelling
from subtitle_timeline import plan_cues


PINYIN = {
    '凛': 'lin', '林': 'lin', '坐': 'zuo', '做': 'zuo',
    '许': 'xu', '徐': 'xu', '旭': 'xu', '啊': 'a',
}


class SubtitleSpellingTests(unittest.TestCase):
    def setUp(self):
        pronunciations = patch.object(script_spelling, '_pinyin', side_effect=lambda ch: PINYIN.get(ch, ch.casefold()))
        pronunciations.start()
        self.addCleanup(pronunciations.stop)

    def plan(self, script, heard, selected=None, *, end_frame=None, mapping=None):
        lines = [{'text': text, 'speaker': ''} for text in script]
        selected = len(lines) if selected is None else selected
        spans = []
        offset = 0
        for line, row in enumerate(lines[:selected], 1):
            end = offset + len(clean(row['text']))
            spans.append(dict(line=line, script_start=offset, script_end=end))
            offset = end
        words = [(char, (i * 4 + 6) / 25, (i * 4 + 9) / 25) for i, char in enumerate(heard)]
        path = '1-1-1.mp4'
        row = dict(path=path, units=words, map={i: i for i in range(offset)} if mapping is None else mapping)
        frame_count = len(words) * 4 + 12 if end_frame is None else end_frame
        cut = dict(path=path, source_in_s=0, source_out_s=frame_count / 25,
                   record_start_s=0, record_length_frames=frame_count)
        report = {'warnings': []}
        cues = plan_cues({}, lines, [(dict(row=row, sub=spans), cut)], report)
        return cues, report['subtitle_evidence']

    def test_short_name_uses_same_take_after_a_comma_with_original_timing(self):
        suffix = '这畜生看着比大卡车还沉'
        cues, evidence = self.plan([f'凛哥，{suffix}。'], '林哥' + suffix)
        expected, _ = self.plan([f'凛哥，{suffix}。'], '凛哥' + suffix)
        self.assertEqual(cues, expected)
        self.assertEqual(''.join(cue['text'] for cue in cues), '凛哥' + suffix)
        self.assertEqual(len(evidence['spelling']), 1)

    def test_short_word_uses_consecutive_selected_lines(self):
        script = ['请坐。', '前台已经把资料送过来了。']
        heard = '请做前台已经把资料送过来了'
        cues, evidence = self.plan(script, heard)
        self.assertEqual(cues[0]['text'], '请坐')
        self.assertEqual(evidence['spelling'][0]['source_seconds'], [6 / 25, 13 / 25])

    def test_context_outside_the_cut_or_outside_selected_dialogue_is_ignored(self):
        script = ['请坐。', '前台已经把资料送过来了。']
        for options in ({'selected': 1}, {'end_frame': 14}):
            with self.subTest(options=options):
                cues, evidence = self.plan(script, '请做前台已经把资料送过来了', **options)
                self.assertEqual(cues[0]['text'], '请坐')
                self.assertFalse(evidence['spelling'])
                [review] = evidence['script_differences']
                self.assertEqual((review['asr_text'], review['script_text'], review['subtitle_text']),
                                 ('做', '坐', '坐'))
                self.assertEqual(review['source_seconds'], [10 / 25, 13 / 25])

    def test_unselected_script_line_can_make_a_homophone_ambiguous(self):
        heard = '旭工前台已经收好这份文件'
        script = ['许工，前台已经收好这份文件。', '徐工，前台已经收好这份文件。']
        cues, evidence = self.plan(script, heard, selected=1)
        self.assertEqual(''.join(cue['text'] for cue in cues), '许' + heard[1:])
        [review] = evidence['script_differences']
        self.assertEqual((review['asr_text'], review['script_text'], review['subtitle_text']),
                         ('旭', '许', '许'))
        script[1] = '徐工，实验已经开始记录数据。'
        cues, evidence = self.plan(script, heard, selected=1)
        self.assertEqual(''.join(cue['text'] for cue in cues), '许' + heard[1:])
        self.assertFalse(evidence['script_differences'])

    def test_reviewed_replacement_with_different_length_reuses_the_original_interval(self):
        heard = '请把这个证章给我'
        expected = '请把这个接收卡给我'
        mapping = {i: i for i in range(6)} | {7: 6, 8: 7}
        cues, evidence = self.plan([expected], heard, mapping=mapping)
        baseline, _ = self.plan([heard], heard)
        self.assertEqual(cues, [{**baseline[0], 'text': expected}])
        [review] = evidence['script_differences']
        self.assertEqual((review['asr_text'], review['script_text'], review['subtitle_text']),
                         ('证章', '接收卡', '接收卡'))
        self.assertEqual(review['source_seconds'], [22 / 25, 29 / 25])

    def test_reviewed_text_uses_the_script_spelling_verbatim(self):
        cues, evidence = self.plan(['今天去办公室报道。'], '今天去办公室报案')
        self.assertEqual(''.join(cue['text'] for cue in cues), '今天去办公室报道')
        [review] = evidence['script_differences']
        self.assertEqual((review['asr_text'], review['script_text'], review['subtitle_text']),
                         ('案', '道', '道'))

    def test_latin_letter_is_preserved_even_if_its_reading_matches(self):
        result = script_spelling.correct_episode_text(
            ['选项显示为啊，稍后会重新开启。'], '选项显示为A稍后会重新开启',
        )
        self.assertEqual(result['text'], '选项显示为A稍后会重新开启')
        self.assertTrue(result['differences'])
