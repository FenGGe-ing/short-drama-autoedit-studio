"""Guard display-only subtitle repairs without consulting any models or an editor."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import cut_decisions
import subtitle_timeline as timeline
import subtitle_width


class DisplayCorrections(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.warn = '第1句“了”缺少可定位的源声证据，未生成这部分字幕'
        self.row = dict(path='current.mp4', cache=self.work, wav=self.work/'speech.wav',
                        units=[['快', .2, .4], ['下', .4, .6], ['雨', .6, .8], ['了', 3., 3.]],
                        map={i:i for i in range(4)})
        self.cut = dict(path=self.row['path'], source_in_s=0, source_out_s=6, record_start_s=10,
                        record_length_frames=150, source_fps=25, has_audio=True)
        self.raw = '快下雨了。'
        self.script = dict(speaker='甲', text='快下雨了')
        self.sub = [dict(line=1, script_start=0, script_end=3)]
        self.islands = [(.2, .88), (3., 3.1)]
        self.report = dict(
            warnings=[self.warn, '保留其他复核'],
            dialogue_selection=dict(lines=[dict(line=1, gaps=[
                dict(script_start=3, script_end=4, text='了', reason='no_timed_candidate')])]),
            dialogue_retained_unaligned=[dict(source=self.row['path'], text='了', source_seconds=[3., 3.],
                                               nearby_script_lines=[1],selected_source_frames=[0,150])])
        self.waveform()

    def waveform(self, click=False):
        audio = np.zeros(6 * 16000, dtype=np.float32)
        samples = np.sin(np.arange(len(audio)) * (2 * np.pi * 460 / 16000)) * .3
        stop = int(16000 * (.8 if click else .88))
        audio[3200:stop] = samples[3200:stop]
        if click:
            audio[13760] = .6  # A click 60 ms later can be bridged by the speech envelope.
        sf.write(self.row['wav'], audio, 16000)

    def plan(self, *, job=None, standalone=False):
        (self.work/'asr_v1.json').write_text(json.dumps([{'text':self.raw}]), encoding='utf-8')
        anchors = None if standalone else []
        with patch.object(timeline, '_source_islands', return_value=self.islands), \
             patch.object(timeline.SourceAligner, 'align', side_effect=AssertionError('unexpected model call')):
            result = timeline.plan_cues(job or {}, [self.script], [(dict(row=self.row, sub=self.sub), self.cut)],
                                        self.report, editorial_cues=anchors)
        if standalone:
            return result
        speech = cut_decisions._editorial_input(result, anchors, self.report)
        self.assertIs(speech, anchors)
        return result, speech

    def test_recovered_particle_does_not_claim_a_time_or_change_model_input(self):
        records = deepcopy(self.report)
        raw, speech = self.plan()
        frozen = deepcopy(raw), deepcopy(speech)
        result = timeline.finalize_display_cues(raw, self.report)
        self.assertEqual(frozen, (raw, speech))
        self.assertEqual([c['text'] for c in speech], ['快下雨'])
        self.assertEqual(result, [dict(raw[0], text='快下雨了')])
        self.assertEqual(timeline.finalize_display_cues(result, self.report), result)
        self.assertEqual(self.report['warnings'], ['保留其他复核'])
        for key in ('dialogue_selection', 'dialogue_retained_unaligned'):
            self.assertEqual(self.report[key], records[key])
        [review] = self.report['subtitle_evidence']['realignment']
        self.assertEqual((review['status'], review['raw_point_s'], review['text']), ('review', 3., '了'))
        self.assertEqual((review['anchor_text'], review['source_seconds']), ('雨', [.6, .8]))
        self.assertNotIn('after', review)

    def test_independent_display_finishes_immediately(self):
        self.assertEqual([c['text'] for c in self.plan(standalone=True)], ['快下雨了'])

    def noun_candidate(self, failure=None):
        # Neither the reference word nor any time in this fixture comes from a production episode.
        self.row['hash'] = 'first-hash'
        self.row['units'] = [['取', .2, .4], ['我', .4, .6], ['的', .6, .8], ['书', 3., 3.]]
        speaker = dict(text='取我的书', speaker='甲')
        other = dict(path='other.mp4', cache=self.work/'other', hash='second-hash',
                     units=[['带',.2,.4], ['我',.4,.6], ['的',.6,.8], ['书',.8,1.]],
                     map={i+4:i for i in range(4)})
        other['cache'].mkdir(exist_ok=True)
        second = dict(text='带我的书', speaker='乙')
        retained = self.report['dialogue_retained_unaligned'][0]
        retained['text'] = '书'
        self.report['dialogue_selection']['lines'][0]['gaps'][0]['text'] = '书'
        warning = self.warn.replace('了','书')
        self.report['warnings'] = [warning]
        if failure == 'identical_media':
            other['hash'] = self.row['hash']
        if failure == 'other_word':
            other['units'][-1][0] = '笔'
        if failure == 'actor_changed_word':
            self.row['units'][-1][0] = '笔'
        if failure == 'untimed_reference':
            other['units'][-1][2] = .8
        if failure == 'uncertain_context':
            self.row['units'][0][2] = .2
        for row in (self.row, other):
            raw = ''.join(token[0] for token in row['units']) + '。'
            (row['cache']/'asr_v1.json').write_text(json.dumps([{'text':raw}]),encoding='utf-8')
        n = 16000
        times = np.arange(6*n)/n
        audio = .04*np.sin(2*np.pi*360*times)
        if failure != 'music_only':
            until = .885 if failure == 'click' else .965
            audio += .2*np.sin(2*np.pi*1650*times)*((times>=.86) & (times<until))
        if failure == 'delayed_voice':
            audio += .2*np.sin(2*np.pi*1650*times)*((times>=2.95) & (times<3.10))
        sf.write(self.row['wav'],audio,n)
        groups = [(dict(row=self.row, sub=self.sub), self.cut)]
        if failure != 'unselected_reference':
            groups.append((dict(row=other, sub=[dict(line=2,script_start=4,script_end=8)]),
                           dict(self.cut,path=other['path'],record_start_s=16)))
        with patch.object(timeline, '_source_islands', return_value=[(.2,4.)]), \
             patch.object(timeline.SourceAligner, 'align', side_effect=AssertionError('No model')):
            speech = []
            raw = timeline.plan_cues({}, [speaker,second], groups, self.report, editorial_cues=speech)
        self.assertIs(cut_decisions._editorial_input(raw,speech,self.report),speech)
        snapshot = deepcopy(speech)
        result = timeline.finalize_display_cues(raw,self.report)
        self.assertEqual(snapshot,speech)
        if failure:
            self.assertEqual(result,raw)
            self.assertIn(warning,self.report['warnings'])
        else:
            self.assertEqual(result[0],dict(raw[0],text='取我的书'))
            [review] = self.report['subtitle_evidence']['realignment']
            self.assertEqual(review['status'],'review')
            self.assertEqual(review['source_seconds'],[.6,.8])
            self.assertEqual(review['raw_point_s'],3.)
            self.assertEqual(review['corroboration']['source'],other['path'])
            self.assertNotIn('after',review)

    def test_nominal_tail_uses_current_recording_and_independently_timed_reading(self):
        self.noun_candidate()

    def test_neither_script_nor_another_take_can_replace_current_audio_evidence(self):
        for reason in ('identical_media','other_word','actor_changed_word','untimed_reference',
                       'uncertain_context','unselected_reference','music_only','click','delayed_voice'):
            with self.subTest(reason=reason):
                self.noun_candidate(reason)

    def group_candidate(self, failure=None):
        self.row.update(units=[['来',.4,.7], ['来',1.6,1.6], ['来',1.6,1.72], ['来',1.72,1.84]],
                        map={0:0,1:2,2:3})
        self.script = dict(text='来！来！来！', speaker='同学们')
        self.raw = '来来来来！'
        self.islands = [(.44,1.90)]
        anchor = dict(line=1,path=self.row['path'],recognized='来来来',source_seconds=[.4,1.84],previous_onset=1.6)
        self.report = dict(warnings=[],dialogue_selection=dict(anchored_responses=[anchor]))
        if failure == 'single_actor':
            self.script['speaker'] = '主持人'
        elif failure == 'no_anchor':
            self.report['dialogue_selection']['anchored_responses'] = []
        elif failure == 'wrong_take':
            anchor['path'] = 'other.mp4'
        elif failure == 'separate_calls':
            self.islands = [(.44,.74), (1.6,1.90)]
        elif failure == 'positive_duration':
            self.row['units'][1][1] = 1.5
        elif failure == 'different_sound':
            self.row['units'][1][0] = '快'
            self.raw = '来快来来！'
        raw,speech = self.plan()
        old = deepcopy(speech)
        evidence = deepcopy(self.report['subtitle_evidence']['script_differences'])
        result = timeline.finalize_display_cues(raw,self.report)
        self.assertEqual(speech,old)
        self.assertEqual(evidence,self.report['subtitle_evidence']['script_differences'])
        if failure:
            self.assertEqual(raw,result)
            self.assertNotIn('display_corrections',self.report['subtitle_evidence'])
        else:
            self.assertEqual([c['text'] for c in raw],['来','来来来'])
            self.assertEqual([c['text'] for c in result],['来来来'])
            self.assertEqual(result[0]['start_s'],raw[0]['start_s'])
            self.assertEqual(result[0]['end_s'],raw[-1]['end_s'])
            self.assertEqual(result[0]['source_seconds'],[.4,1.84])
            self.assertEqual(self.report['subtitle_evidence']['display_corrections']['changes'][0]
                             ['duplicate_zero_indices'],[1])

    def test_group_response_merges_zero_time_echo_without_a_second_preroll(self):
        self.group_candidate()

    def test_group_merge_needs_same_take_positive_anchor_and_continuous_response(self):
        for reason in ('single_actor','no_anchor','wrong_take','separate_calls','positive_duration','different_sound'):
            with self.subTest(reason=reason):
                self.group_candidate(reason)

    def test_separate_timed_calls_need_two_islands_and_an_unused_interval(self):
        self.raw = '李总，李总，找到你了。'
        self.script = dict(text='李总，找到你了。',speaker='甲')
        self.row['units'] = list(zip('李总李总找到你了',[.4,.6,1.4,1.6,2.5,2.7,2.9,3.1],
                                     [.6,1.,1.6,1.9,2.7,2.9,3.1,3.3],strict=True))
        self.row['map'] = {i:i+2 for i in range(6)}
        self.sub[0]['script_end'] = 6
        self.islands = [(.4,1.),(1.4,1.9),(2.5,3.3)]
        prior = dict(source=self.row['path'],text='李总',source_seconds=[.4,1.],
                     selected_source_frames=[0,150],nearby_script_lines=[1])
        self.report = dict(warnings=[],dialogue_retained_unaligned=[prior])
        raw, speech = self.plan()
        snapshot = deepcopy(speech)
        result = timeline.finalize_display_cues(raw,self.report)
        self.assertEqual(speech,snapshot)
        self.assertEqual([c['text'] for c in result],['李总','李总','找到你了'])
        self.assertEqual(result[0]['source_seconds'],[.4,1.])
        self.assertEqual(result[1:],raw)
        for reason in ('different_cut','no_pause','already_assigned','wrong_reading','untimed'):
            with self.subTest(reason=reason):
                self.islands = [(.4,1.),(1.4,1.9),(2.5,3.3)]
                self.report['dialogue_retained_unaligned'] = [deepcopy(prior)]
                if reason == 'different_cut':
                    self.report['dialogue_retained_unaligned'][0]['selected_source_frames'] = [10,150]
                elif reason == 'no_pause':
                    self.islands = [(.4,1.9),(2.5,3.3)]
                elif reason == 'already_assigned':
                    self.report['dialogue_retained_unaligned'] = []
                elif reason == 'wrong_reading':
                    self.report['dialogue_retained_unaligned'][0]['text'] = '陈总'
                else:
                    self.row['units'][0] = ('李',.4,.4)
                original,_ = self.plan()
                self.assertEqual(timeline.finalize_display_cues(original,self.report),original)

    def test_compound_predicate_join_keeps_real_stops_and_distinct_times(self):
        text = '还好意思腆脸说人家'
        chars = tuple(timeline.Character(c,i*.2,(i+1)*.2,i,i) for i,c in enumerate(text))
        boundary = chars[4].end
        cues = [dict(text=text[:5],end_s=boundary,source_seconds=[0,boundary]),
                dict(text=text[5:],start_s=boundary,source_seconds=[boundary,chars[-1].end])]
        line = timeline.Utterance(1,chars,{},(),tuple(text))
        self.assertEqual(timeline.split_verb_object(line,cues),(0,5))
        stopped = timeline.Utterance(1,chars,{5:3},(),tuple(text))
        self.assertIsNone(timeline.split_verb_object(stopped,cues))
        cues[1]['start_s'] += .4
        self.assertIsNone(timeline.split_verb_object(line,cues))

    def test_a_changed_clip_or_user_edit_invalidates_pending_change(self):
        cues, _ = self.plan()
        revised = [dict(cues[0], source='another.mp4', text='要下雨')]
        self.assertEqual(revised, timeline.finalize_display_cues(revised, self.report))
        self.assertIn(self.warn, self.report['warnings'])
        self.assertFalse(self.report['subtitle_evidence']['realignment'])

    def assert_not_recovered(self):
        raw, _ = self.plan()
        original = deepcopy(raw)
        self.assertEqual(original, timeline.finalize_display_cues(raw, self.report))
        self.assertIn(self.warn, self.report['warnings'])
        self.assertFalse(self.report['subtitle_evidence']['realignment'])

    def test_script_only_or_other_spoken_particle_is_insufficient(self):
        self.raw = '快下雨吧。'
        self.row['units'][-1][0] = '吧'
        self.assert_not_recovered()
        self.row['units'][-1][0] = '了'  # Stale ASR cache cannot confirm the alignment.
        self.assert_not_recovered()
        self.raw = '快下雨，了'
        self.assert_not_recovered()

    def test_no_cross_cut_borrowing_or_duplicate_matches(self):
        self.cut['record_length_frames'] = 60  # Raw point lies outside the retained time.
        self.assert_not_recovered()
        self.cut['record_length_frames'] = 150
        retained = self.report['dialogue_retained_unaligned']
        retained[0]['source'] = 'another.mp4'
        self.assert_not_recovered()
        retained[0]['source'] = self.row['path']
        retained[0]['selected_source_frames'] = [50,150]
        self.assert_not_recovered()
        retained[0]['selected_source_frames'] = [0,150]
        retained.append(deepcopy(retained[0]))
        self.assert_not_recovered()
        retained.pop()
        self.row['local_dialogue_repairs'] = [dict(line=1, script_span=[3,4])]
        self.assert_not_recovered()

    def test_point_must_be_isolated_and_unassigned(self):
        self.row['units'].append(['好', 3.05, 3.3])
        self.raw = '快下雨了。好。'
        self.assert_not_recovered()
        self.row['units'].pop()
        self.raw = '快下雨了。'
        self.row['units'][-1][2] = 3.1
        self.assert_not_recovered()
        self.row['units'][-1][2] = 3.
        self.row['map'].pop(3)
        self.assert_not_recovered()
        self.row['map'][3] = 3
        self.report['dialogue_selection']['lines'][0]['gaps'] = []
        self.assert_not_recovered()

    def test_missing_or_disputed_span_on_same_line_disables_recovery(self):
        with patch.object(timeline, '_take_differences', return_value=[dict(asr_text='雨',alternate_text='雪')]):
            self.assert_not_recovered()

    def test_silence_ambience_following_voice_or_bridged_click_cannot_supply_a_tail(self):
        for islands in ([], [(.2,.8)], [(.2,2.)], [(.2,.88), (1.2,1.6)]):
            self.islands = islands
            self.assert_not_recovered()
        self.islands = [(.2,.88)]
        self.waveform(click=True)
        self.assert_not_recovered()
        self.row['wav'] = None
        self.assert_not_recovered()

    def test_template_must_fit_the_new_text_and_reuse_the_bound_font(self):
        job = {'_selected_templates': {'drt':'test'}}
        def metrics(texts, *_):
            return {s:dict(bound_pixels=len(s), minimum_pixels=len(s)) for s in texts}
        def binding(_, texts):
            return {}, 'bound-font', 4, 3, metrics(texts)
        with patch.object(subtitle_width, 'read_widths', side_effect=binding), \
             patch.object(timeline, '_widths_for', side_effect=metrics) as measured:
            original, _ = self.plan(job=job)
            self.assertEqual(timeline.finalize_display_cues(original, self.report)[0]['text'], '快下雨')
            self.assertIn(self.warn, self.report['warnings'])
            measured.assert_called_once_with({'快下雨了'}, {}, 'bound-font')
        with patch.object(subtitle_width, 'read_widths', side_effect=ValueError('unverified')):
            self.assertEqual(self.plan(job=job, standalone=True)[0]['text'], '快下雨')

    def percent_case(self, script='涨了60%！', heard='涨了百分之六十。', anchors=(0, 1, 5, 6)):
        self.script = dict(speaker='甲', text=script)
        self.raw = heard
        self.row['units'] = [[c, round(.2 + i * .12, 2), round(.32 + i * .12, 2)]
                             for i, c in enumerate(timeline.clean(heard))]
        self.row['map'] = dict(enumerate(anchors))
        self.sub = [dict(line=1, script_start=0, script_end=len(anchors))]
        self.islands = [(.1, 3.)]
        self.report = {'warnings': []}

    def test_percentage_only_changes_display_and_retains_the_original_difference(self):
        self.percent_case()
        raw, speech = self.plan()
        evidence = self.report['subtitle_evidence']
        differences = evidence['script_differences']
        saved = deepcopy((raw, speech, differences))
        self.assertEqual([c['text'] for c in raw], ['涨了60'])
        self.assertEqual([c['text'] for c in speech], ['涨了60'])
        self.assertEqual(differences[0]['asr_text'], '百分之六十')
        result = timeline.finalize_display_cues(raw, self.report)
        self.assertEqual(result, [dict(raw[0], text='涨了60%')])
        self.assertEqual(saved, (raw, speech, differences))
        self.assertEqual(evidence['display_corrections']['changes'][0]['kind'], 'percentage')
        self.assertEqual(timeline.finalize_display_cues(result, self.report), result)

    def test_percent_sign_follows_the_exact_occurrence_across_multiple_numbers(self):
        for script, heard, anchors, expected in (
                ('现有30名，增幅30％！', '现有三十名增幅百分之三十。', (0,1,2,3,4,5,6,10,11), '现有30名增幅30％'),
                ('现有30名，增幅30％！', '现有百分之三十名增幅三十。', (0,1,5,6,7,8,9,10,11), '现有30名增幅30'),
                ('先涨20%再涨60％！', '先涨百分之二十再涨百分之六十。', (0,1,5,6,7,8,12,13), '先涨20%再涨60％'),
                ('先涨20%再涨60％！', '先涨百分之六十再涨百分之二十。', (0,1,5,6,7,8,12,13), '先涨20再涨60'),
                ('先涨20%再涨60％！', '先涨百分之二十再涨百分之三十。', (0,1,5,6,7,8,12,13), '先涨20%再涨60')):
            with self.subTest(heard=heard):
                self.percent_case(script, heard, anchors)
                self.assertEqual(''.join(c['text'] for c in self.plan(standalone=True)), expected)

    def test_only_the_original_percent_glyph_is_restored(self):
        for script, heard, anchors, expected in (
                ('“涨幅5%！”', '涨幅百分之五！', (0,1,5), '涨幅5%'),
                ('增长120％。', '增长百分之一百二十！', (0,1,5,7,8), '增长120％'),
                ('今年增幅30％！', '今年增幅30%。', (0,1,2,3,4,5), '今年增幅30％'),
                ('涨了60%！', '涨了60％！', (0,1,2,3), '涨了60%'),
                ('涨了60%！', '涨了百分之60！', (0,1,5,6), '涨了百分之60')):
            with self.subTest(script=script, heard=heard):
                self.percent_case(script, heard, anchors)
                self.assertEqual(''.join(c['text'] for c in self.plan(standalone=True)), expected)

    def test_percentage_is_not_inferred_from_script_alone_or_a_partial_reading(self):
        for script, heard, anchors in (
                ('涨了60！', '涨了百分之六十！', (0,1,5,6)),
                ('涨了60%！', '涨了六十！', (0,1,2,3)),
                ('涨了60%！', '涨了60。', (0,1,2,3)),
                ('涨了60%！', '涨了百分之七十。', (0,1,5,6)),
                ('涨了60%！', '涨了百分之六十五。', (0,1,5,6)),
                ('涨了60%！', '涨了百分之六十点五。', (0,1,5,6)),
                ('涨了60%！', '涨了百分之六十.5。', (0,1,5,6)),
                ('涨了60%！', '涨了百分之，六十。', (0,1,5,6)),
                ('涨了60.5%！', '涨了百分之六十点五。', (0,1,5,6,8)),
                ('涨了60%%！', '涨了百分之六十！', (0,1,5,6)),
                ('涨了60%！', '涨了千分之六十！', (0,1,5,6))):
            with self.subTest(script=script, heard=heard):
                self.percent_case(script, heard, anchors)
                raw, _ = self.plan()
                self.assertEqual(timeline.finalize_display_cues(raw, self.report), raw)
                self.assertNotIn('display_corrections', self.report['subtitle_evidence'])

    def test_missing_or_disputed_percent_timing_does_not_borrow_evidence(self):
        for problem in ('stale_asr', 'silent', 'gap', 'untimed', 'muted', 'clipped'):
            with self.subTest(problem=problem):
                self.percent_case()
                if problem == 'stale_asr':
                    self.raw = '另一句。涨了百分之六十。'
                elif problem == 'silent':
                    self.islands = []
                elif problem == 'gap':
                    self.islands = [(.1,.6), (.8,1.1)]
                elif problem == 'untimed':
                    self.row['units'][3][2] = self.row['units'][3][1]
                elif problem == 'muted':
                    self.cut['has_audio'] = False
                else:
                    self.cut['has_audio'] = True
                    self.cut['source_in_s'] = .68
                raw, _ = self.plan()
                self.assertEqual(timeline.finalize_display_cues(raw, self.report), raw)

    def test_percent_width_is_measured_with_the_same_font_and_must_fit(self):
        job = {'_selected_templates': {'drt':'test'}}
        def metrics(texts, *_):
            return {s:dict(bound_pixels=len(s), minimum_pixels=len(s)) for s in texts}
        for safe in (4, 5):
            self.percent_case()
            with patch.object(subtitle_width, 'read_widths', side_effect=lambda _, t: ({}, 'font', 8, safe, metrics(t))), \
                 patch.object(timeline, '_widths_for', side_effect=metrics) as measured:
                result = self.plan(job=job, standalone=True)
                measured.assert_called_once_with({'涨了60%'}, {}, 'font')
            self.assertEqual(result[0]['text'], '涨了60%' if safe == 5 else '涨了60')
            self.assertEqual(self.report['subtitle_layout']['max_bound_pixels'], safe)
        self.percent_case()
        with patch.object(subtitle_width, 'read_widths', side_effect=ValueError('missing font')):
            self.assertEqual(self.plan(job=job, standalone=True)[0]['text'], '涨了60')

    def song(self):
        self.raw = '快乐的歌声，传遍祖国大地。'
        self.script = dict(speaker='合唱（轻快）', text=self.raw)
        self.row['units'] = list(zip('快乐的歌声传遍祖国大地',
            [.20,1,1.5,2.8,3,3.28,3.48,3.68,3.88,4.08,4.28],
            [.4,1.3,1.8,3,3.2,3.48,3.68,3.88,4.08,4.28,4.48], strict=True))
        self.row['map'] = {i:i for i in range(len(self.row['units']))}
        self.islands = [(.10,4.5)]
        self.sub = [dict(line=1,script_start=0,script_end=len(self.row['units']))]
        self.report = {'warnings':[]}

    def test_sustained_sung_words_keep_their_own_phrase_without_shifting_the_line(self):
        self.song()
        raw, speech = self.plan()
        frozen = deepcopy(speech)
        self.assertEqual([c['text'] for c in raw], ['快','乐的','歌声传遍祖国大地'])
        result = timeline.finalize_display_cues(raw, self.report)
        self.assertEqual([c['text'] for c in result], ['快乐的歌声','传遍祖国大地'])
        self.assertEqual(result[0]['start_s'], raw[0]['start_s'])
        self.assertEqual(result[0]['end_s'], result[1]['start_s'])
        self.assertEqual(result[-1]['end_s'], raw[-1]['end_s'])
        self.assertEqual(result[0]['source_seconds'], [.2,3.2])
        self.assertEqual(result[1]['source_seconds'], [3.28,4.48])
        self.assertEqual(frozen, speech)

    def test_ordinary_dialogue_real_pauses_and_incomplete_lines_stay_separate(self):
        for condition in ('speaker','silence','sentence','clause','single_gap','partial','long_gap'):
            with self.subTest(condition=condition):
                self.song()
                if condition == 'speaker':
                    self.script['speaker'] = '演员（听到歌声）'
                elif condition == 'silence':
                    self.islands = [(.1,1.8), (2.8,4.5)]
                elif condition == 'sentence':
                    self.script['text'] = '快乐的。歌声，传遍祖国大地。'
                elif condition == 'clause':
                    self.script['text'] = '快乐的，歌声，传遍祖国大地。'
                elif condition == 'single_gap':
                    self.row['units'][1] = ('乐', .8, 1.3)
                elif condition == 'partial':
                    self.sub[0]['script_end'] -= 1
                else:
                    self.row['units'][2] = ('的', 1.4, 1.5)
                raw, _ = self.plan()
                self.assertEqual(timeline.finalize_display_cues(raw, self.report), raw)
                self.assertNotIn('display_corrections', self.report['subtitle_evidence'])


if __name__ == '__main__':
    unittest.main()
