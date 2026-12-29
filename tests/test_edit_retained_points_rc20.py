"""Retained zero-duration clauses are display evidence, never new speech clocks."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))

import subtitle_timeline as timeline
from subtitle_language import script_display as display
import test_new_edit_speech_evidence_v040 as speech_fixture


class RetainedPoints(unittest.TestCase):
    def edit(self, point, *, voices=((.4, 1.68), (2.12, 3.2)), actual=True):
        head, tail = '你背着我连手都牵', '两位怎么了'
        words = speech_fixture.words(head, .4, .16)
        middle = [[ch, round(2.24 + i * .04, 3), round(2.24 + i * .04, 3)] for i, ch in enumerate(point)]
        heard = head + '……' + (point + '，' if actual else '') + tail + '？'
        selected = words + (middle if actual else []) + speech_fixture.words(tail, 2.4, .16)
        helper = speech_fixture.NewEditSpeech()
        self.addCleanup(helper.doCleanups)
        return helper.edit([head + '……' + point + '，' + tail + '？'], heard,
                           units=selected, voices=voices, safe=11)

    def test_real_selected_words_keep_cue_and_origin_for_one_or_two_points(self):
        for aside in ('哎', '喂', '哎呀'):
            with self.subTest(aside=aside):
                result = self.edit(aside)
                left, right = result.final
                self.assertEqual((left['text'], left['source_seconds']), ('你背着我连手都牵', [.4, 1.68]))
                self.assertEqual((right['text'], right['source_seconds']), (aside + '两位怎么了', [2.4, 3.2]))
                self.assertEqual((right['start_s'], right['speech_start_frame']), (2.24, 60))
                self.assertEqual(result.evidence['display_points'][0]['display_start_s'], 2.24)
                self.assertFalse(result.evidence['unplaced'])
                self.assertEqual(result.state['lines'][0]['confidence'], 'review')
                self.assertEqual(result.speech[-1]['start_s'], 2.4)
                self.assertEqual(sum(len(g['speech_tokens']) for g in result.groups), 13)

    def test_missing_silent_semantic_or_repeated_words_cannot_use_an_adjacent_clock(self):
        for text, options in [('哎', {'actual': False}), ('哎', {'voices': ()}),
                              ('不', {}), ('等等', {}), ('原来是', {})]:
            with self.subTest(text=text, options=options):
                result = self.edit(text, **options)
                self.assertFalse(result.evidence.get('display_points'))
                self.assertTrue(any(row['text'] == text for row in result.evidence['unplaced']))

    @staticmethod
    def example():
        cut = dict(path='source.mp4', source_in_s=0., record_start_s=0., record_length_frames=100)
        glyphs = '好了哎你看'
        intervals = ((.1, .3), (.3, .6), (1.24, 1.24), (1.4, 1.6), (1.6, 1.85))
        chars = tuple(timeline.Character(ch, a, b, i, i)
                      for i, (ch, (a, b)) in enumerate(zip(glyphs, intervals, strict=True)))
        attached, ties, dropped = timeline._attach_untimed(chars)
        assert not dropped
        u = timeline.Utterance(1, tuple(attached), {2: 2, 3: 3}, ties, tuple(glyphs))
        raw = [[i, i, a, b] for i, (a, b) in enumerate(intervals)]
        span = dict(source=cut['path'], source_seconds=[.1, 1.85], raw=glyphs, words=raw)
        gap = dict(reason='recognized_without_duration', script_start=2, script_end=3, text='哎',
                   source_seconds=[1.24])
        record = dict(line=1, script_text='好了。哎，你看', gaps=[gap], spans=[span])
        report = dict(warnings=[], speech_evidence=dict(lines=[record]), subtitle_evidence=timeline._new_evidence())
        entries = [(u, (0, 100), cut, [(.1, .6), (1.2, 1.85)], [])]
        return entries, report, record

    def project(self, entries, report):
        lines = [dict(text='好了。哎，你看')]
        out = display.display_entries(entries, lines, timeline._script_lines(lines), report)
        return out[0][0].text

    def test_missing_duplicate_stale_or_out_of_order_history(self):
        for case in ('absent', 'none', 'missing', 'short', 'duplicate', 'foreign', 'stale', 'reordered'):
            with self.subTest(case=case):
                entries, report, row = self.example()
                state = report['speech_evidence']
                if case == 'absent':
                    del report['speech_evidence']
                elif case == 'none':
                    report['speech_evidence'] = None
                elif case == 'missing':
                    del state['lines']
                elif case == 'short':
                    state['lines'] = []
                elif case == 'duplicate':
                    state['lines'].append(deepcopy(row))
                elif case == 'foreign':
                    row['line'] = 2
                elif case == 'stale':
                    row['script_text'] = '其他内容'
                elif case == 'reordered':
                    state['lines'].insert(0, dict(line=2))
                self.assertEqual(self.project(entries, report), '好了哎你看' if case == 'reordered' else '好了你看')

    def test_a_word_must_belong_to_the_same_raw_span_and_selected_utterance(self):
        for case in ('spelling', 'time', 'source', 'missing', 'ambiguous', 'gap', 'outside', 'silent'):
            with self.subTest(case=case):
                entries, report, row = self.example()
                span = row['spans'][0]
                if case == 'spelling':
                    span['raw'] = '好了唉你看'
                elif case == 'time':
                    span['words'][2][3] += .04
                elif case == 'source':
                    span['source'] = 'other.mp4'
                elif case == 'missing':
                    row.pop('spans')
                elif case == 'ambiguous':
                    row['spans'].append(deepcopy(span))
                elif case == 'gap':
                    row['gaps'][0]['reason'] = 'no_timed_candidate'
                elif case == 'outside':
                    entries[0][2]['source_in_s'] = 1.28
                elif case == 'silent':
                    entries[0][3][:] = [(1.4, 1.85)]
                self.assertEqual(self.project(entries, report), '好了你看')
                self.assertFalse(report['subtitle_evidence'].get('display_points'))

    def test_a_point_attached_left_needs_an_isolated_voice_between_positive_words(self):
        for isolated in (False, True):
            entries, report, record = self.example()
            u, window, cut, islands, cues = entries[0]
            chars = list(u.characters)
            chars[1] = replace(chars[1], end=1.0)
            chars[2] = replace(chars[2], start=1.0, end=1.0)
            record['spans'][0]['words'][1][3] = 1.0
            record['spans'][0]['words'][2][2:] = [1.16, 1.16]
            record['gaps'][0]['source_seconds'] = [1.16]
            spoken = [(.1, 1.0), (1.12, 1.2), (1.4, 1.85)] if isolated else [(.1, 1.85)]
            entries[0] = replace(u, characters=tuple(chars), atomic_boundaries=(2,)), window, cut, spoken, cues
            self.assertEqual(self.project(entries, report), '好了哎你看' if isolated else '好了你看')

    def test_exact_neighbour_limit_is_independent_of_absolute_clock(self):
        for start, gap, retained in ((0., .24, True), (4., .24, True), (4., .241, False)):
            with self.subTest(start=start, gap=gap):
                point = timeline.Character('哎', start, start, 0, 0)
                word = timeline.Character('看', start + gap, start + gap + .16, 1, 1)
                chars, ties, dropped = timeline._attach_untimed((point, word), require_timed_end=True)
                self.assertEqual(dropped, [] if retained else [point])
                self.assertEqual(ties, (1,) if retained else ())
                self.assertEqual(chars[-1], word)
                if retained:
                    self.assertEqual((chars[0].start, chars[0].end), (word.start, word.start))

    def test_detached_interjection_snapped_right_still_needs_its_own_voice(self):
        for case in ('isolated', 'quiet', 'no_anchor_voice', 'stale_previous', 'unselected', 'outside_cut'):
            with self.subTest(case=case):
                entries, report, record = self.example()
                u, window, cut, _, cues = entries[0]
                islands = [(.1, .6), (1.20, 1.30), (1.4, 1.85)]
                if case == 'quiet':
                    islands.pop(1)
                elif case == 'no_anchor_voice':
                    islands.pop()
                elif case == 'stale_previous':
                    record['spans'][0]['words'][1][3] = 1.15
                elif case == 'unselected':
                    record['gaps'][0]['reason'] = 'unselected_continuation'
                elif case == 'outside_cut':
                    cut['source_in_s'] = 1.28
                entries[0] = u, window, cut, islands, cues
                before = deepcopy(record)
                self.assertEqual(self.project(entries, report), '好了哎你看' if case == 'isolated' else '好了你看')
                self.assertEqual(record, before)
                if case == 'isolated':
                    point, = report['subtitle_evidence']['display_points']
                    self.assertEqual((point['raw_points_s'], point['source_seconds']), ([1.24], [1.4, 1.6]))
                else:
                    self.assertFalse(report['subtitle_evidence'].get('display_points'))
                    self.assertEqual(report['subtitle_evidence']['unplaced'][0]['text'], '哎')

    def test_absent_from_selected_words_never_borrows_a_nearby_voice(self):
        result = self.edit('哎', actual=False, voices=((.4, 1.68), (2.2, 2.32), (2.4, 3.2)))
        self.assertNotIn('哎', ''.join(row['text'] for row in result.final))
        self.assertFalse(result.evidence.get('display_points'))
        self.assertEqual(result.state['lines'][0]['confidence'], 'review')

    def test_two_identical_words_with_one_clock_need_a_second_voice_region(self):
        for corroborated in (False, True):
            entries, report, record = self.example()
            u, window, cut, islands, cues = entries[0]
            chars = list(u.characters)
            chars[2] = replace(chars[2], text='你')
            display_text = tuple(c.text for c in chars)
            record['script_text'] = '好了。你，你看'
            record['spans'][0]['raw'] = ''.join(display_text)
            record['spans'][0]['words'][2][2:] = [1.4, 1.4]
            record['gaps'][0].update(text='你', source_seconds=[1.4])
            spoken = [(1.3, 1.6), (1.74, 1.85)] if corroborated else [(1.3, 1.85)]
            entries[0] = replace(u, characters=tuple(chars), display_text=display_text), window, cut, spoken, cues
            lines = [dict(text=record['script_text'])]
            out = display.display_entries(entries, lines, timeline._script_lines(lines), report)
            self.assertEqual(out[0][0].text, '好了你你看' if corroborated else '好了你看')

    def test_final_point_record_follows_margin_bridge_and_delayed_edit(self):
        entries, report, _ = self.example()
        self.project(entries, report)
        point = report['subtitle_evidence']['display_points'][0]
        point['raw_points_s'] = [1.36]
        cut = entries[0][2]
        cut['record_length_frames'] = 46
        row = dict(line=1, source='source.mp4', text='哎你看', start_s=1.4, end_s=1.84,
                   source_seconds=[1.4, 1.85], speech_start_frame=35, speech_end_frame=46)
        display.reading_margins(entries, [[row]], 25, 13, points=[point])
        self.assertEqual(row['start_s'], 1.32)
        self.assertNotIn('display_start_s', point)
        # The bridge moves both display and speech frame coordinates, never source seconds.
        shifted = dict(row, start_s=1.12, end_s=1.64, speech_start_frame=30, speech_end_frame=41)
        committed = dict(shifted, start_s=1.08)
        report['subtitle_evidence']['display_corrections'] = dict(
            status='pending', original_count=1, changes=[dict(index=0, before=[shifted], after=[committed])])
        out = timeline.finalize_display_cues([shifted], report)
        self.assertEqual(point['display_start_s'], out[0]['start_s'])
        self.assertEqual(point['display_start_s'], 1.08)
        timeline.finalize_display_cues([], report)
        self.assertNotIn('display_start_s', point)


if __name__ == '__main__':
    unittest.main()
