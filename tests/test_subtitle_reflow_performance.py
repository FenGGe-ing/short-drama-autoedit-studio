"""Regression coverage for subtitle-only replay, timing constraints and cache invalidation."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import os
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import subtitle_alignment as align
import subtitle_timeline as timeline
import subtitle_width as width
from subtitle_language import script_spelling as spelling
from subtitle_language.linebreak_engine import segment_timed_tokens


class SubtitleReflow(unittest.TestCase):
    def check_line(self, text, starts, ends, origin, frames, breaks, atomic, expected):
        tokens = [dict(text=t, start_sec=a-origin, end_sec=b-origin)
                  for t, a, b in zip(text, starts, ends, strict=True)]
        cues = segment_timed_tokens(tokens, 25, max_visual_chars=11, min_frames=13, timeline_frames=frames,
                                    sentence_breaks=breaks, preferred_breaks=breaks,
                                    atomic_boundaries=atomic, hotwords=['沈茂山'])
        self.assertEqual([c['text'] for c in cues], expected)
        self.assertEqual(''.join(expected), text)
        self.assertTrue(all(c['end_frame'] - c['start_frame'] >= 13 for c in cues))
        self.assertTrue(all(a['end_frame'] <= b['start_frame'] for a,b in zip(cues,cues[1:])))

    def test_clause_breath_survives_reflow_to_eleven_characters(self):
        starts = [13.28,13.52,13.68,14.56,14.64,14.8,14.96,15.12,15.28,15.44,16.08,16.24,
                  16.32,16.64,16.64,16.8,16.88,17.04,17.12,17.36,17.52,17.76]
        ends = starts[1:] + [17.92]
        ends[2], ends[9], ends[12] = 14, 15.68, 16.48
        self.check_line('沈茂山你做梦也想不到有一天我会以这种方式回来', starts, ends, 13.06666666667,
                        128, {3:3,10:3}, [14], ['沈茂山','你做梦也想不到','有一天','我会以这种方式回来'])

    def test_zero_duration_syllable_keeps_word_and_classifier_whole(self):
        starts = [4.88,5.44,5.6,6.24,6.4,6.4,6.48,6.56,6.8,6.96,7.04,7.2,7.28,7.6,7.76]
        ends = starts[1:] + [8.08]
        ends[2], ends[12] = 5.76, 7.44
        self.check_line('小沈总这儿有个落榜的应届生闹事', starts, ends, 4.68, 91, {3:3}, [5],
                        ['小沈总','这儿有个落榜的应届生','闹事'])

    def test_tied_words_wider_than_template_keep_timing_constraint(self):
        tokens = [dict(text=t, start_sec=i, end_sec=i+1) for i,t in enumerate('今天晚上')]
        cues = segment_timed_tokens(tokens, 25, max_visual_chars=2, atomic_boundaries=iter([2]))
        self.assertTrue(any('天晚' in c['text'] for c in cues))
        self.assertTrue(all(len(c['text']) <= 2 for c in cues))

    def test_stable_editorial_grouping_and_display_share_current_alignment_on_narrow_template(self):
        text = '小沈总这儿有个落榜的应届生闹事'
        starts = [4.88,5.44,5.6,6.24,6.4,6.4,6.48,6.56,6.8,6.96,7.04,7.2,7.28,7.6,7.76]
        ends = starts[1:] + [8.08]
        ends[2], ends[12] = 5.76, 7.44
        row = dict(path='fresh.mp4', units=list(zip(text, starts, ends)), map={i:i for i in range(len(text))})
        cut = dict(path=row['path'], source_in_s=0, source_out_s=9, record_length_frames=225, record_start_s=2)
        run = dict(row=row, sub=[dict(line=1,script_start=0,script_end=len(text))])
        lines = [dict(text='小沈总，这儿有个落榜的应届生闹事。')]
        def metrics(texts, *_):
            return {s:dict(minimum_pixels=len(s), bound_pixels=len(s)) for s in texts}
        def initial(_, texts):
            return {}, 'same-font', 12, 11, metrics(texts)
        report, editorial = {'warnings':[]}, []
        with patch.object(width, 'read_widths', side_effect=initial) as binding, \
             patch.object(timeline, '_widths_for', side_effect=metrics), \
             patch.object(timeline, 'correct_episode_text', wraps=timeline.correct_episode_text) as proofread, \
             patch.object(timeline, '_source_islands', return_value=[]) as islands:
            display = timeline.plan_cues({'_selected_templates':{'drt':'file'}}, lines, [(run,cut)], report,
                                         editorial_cues=editorial)
        self.assertEqual([c['text'] for c in editorial], ['小沈总这儿有','个落榜的应届生闹事'])
        self.assertEqual([c['text'] for c in display], ['小沈总','这儿有个落榜的应届生','闹事'])
        self.assertEqual(report['subtitle_layout']['checked'], len(display))
        self.assertEqual(1, binding.call_count)
        self.assertEqual(1, proofread.call_count)
        self.assertEqual(1, islands.call_count)
        for group in (display,editorial):
            self.assertEqual(group[0]['source_seconds'][0], starts[0])
            self.assertEqual(group[-1]['source_seconds'][1], ends[-1])
            self.assertEqual(group[0]['speech_start_frame'], 172)
            self.assertEqual(''.join(c['text'] for c in group), text)

    def test_unverified_template_does_not_supply_stale_editorial_text(self):
        row = dict(path='fresh.mp4', units=[('好', .1, .6)], map={0:0})
        cut = dict(path=row['path'], source_in_s=0, source_out_s=1, record_length_frames=25, record_start_s=0)
        run = dict(row=row, sub=[dict(line=1,script_start=0,script_end=1)])
        report, editorial = {'warnings':[]}, [{'text':'旧任务'}]
        with patch.object(width, 'read_widths', side_effect=ValueError('missing font')):
            display = timeline.plan_cues({'_selected_templates':{'drt':'file'}}, [{'text':'好'}],
                                         [(run,cut)], report, editorial_cues=editorial)
        self.assertEqual(editorial, display)
        self.assertEqual(editorial[0]['text'], '好')
        self.assertIsNot(editorial[0], display[0])
        self.assertTrue(any('重新判断' in w for w in report['warnings']))

    def test_glyph_reflow_batches_different_utterances_at_each_width(self):
        def metric(size):
            return dict(bound_pixels=size, minimum_pixels=size)
        def segment(word, *args, **kwargs):
            size = args[-1]
            return [dict(text=word+str(size))]
        def measure(texts, *_):
            return {t:metric(12 if t == '乙11' else 10) for t in texts}
        entries = [(word, None, None, [], [dict(text=word)]) for word in '甲乙丙']
        initial = ({}, 'hash', 12, 11, {'甲':metric(12), '乙':metric(12), '丙':metric(9)})
        with patch.object(width, 'read_widths', return_value=initial), \
             patch.object(timeline, '_segment', side_effect=segment), \
             patch.object(timeline, '_widths_for', side_effect=measure) as bound:
            report = {'warnings':[]}
            groups = timeline._layout({'_selected_templates':{'drt':'file'}}, report, entries, 25, ())
        self.assertEqual([g[0]['text'] for g in groups], ['甲11','乙10','丙'])
        self.assertEqual([c.args[0] for c in bound.call_args_list], [{'甲11','乙11'},{'乙10'}])
        self.assertEqual(report['subtitle_layout']['reflowed'], 2)


class SubtitleCaches(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = {'evidence_cache':str(self.root/'source-v1')}

    def test_script_content_invalidates_even_with_same_path_size_and_time(self):
        document = self.root/'script.txt'
        self.job['script'] = str(document)
        document.write_text('【杨明】', encoding='utf-8')
        stamp = document.stat().st_mtime_ns
        def get_terms():
            return width.screenplay_terms(self.job, [{'speaker':'黄雨','text':'走吧'}], ['走吧'], lambda _:set())
        self.assertIn('杨明', get_terms())
        document.write_text('【李文】', encoding='utf-8')
        os.utime(document, ns=(stamp,stamp))
        terms = get_terms()
        self.assertIn('李文', terms)
        self.assertIn('黄雨', terms)
        self.assertNotIn('杨明', terms)

    def test_equal_spelling_fast_path_preserves_case_and_disputed_text(self):
        with patch.object(spelling, '_hotword_ranges', side_effect=AssertionError):
            self.assertEqual(spelling.correct_episode_text(['Hr主管。'], 'HR主管')['text'], 'HR主管')
            self.assertEqual(spelling.script_diff([{'text':'HR'},{'text':'主管'}], ['Hr主管。'], []), [])
        diff = spelling.correct_episode_text(['收到'], '收到啦')['differences']
        self.assertEqual(diff[0]['asr_text'], '啦')

    def test_waveform_content_rate_and_damaged_record_are_not_cache_hits(self):
        import numpy as np
        import soundfile as sf
        wav = self.root/'source.wav'
        row = dict(wav=wav, hash='stable-source-id')
        tone = .6 * np.sin(np.arange(8000) * np.pi/10)
        sf.write(wav, np.r_[np.zeros(8000),tone], 16000)
        stamp = wav.stat().st_mtime_ns
        expected = timeline._source_islands(row, 25, self.job)
        self.assertTrue(expected)
        [record] = list((self.root/'subtitle-speech-islands-v1').glob('*.json'))
        with patch.object(sf, 'read', wraps=sf.read) as reader:
            self.assertEqual(timeline._source_islands(row, 25, self.job), expected)
            reader.assert_not_called()
            timeline._source_islands(row, 50, self.job)
            self.assertEqual(reader.call_count, 1)
            data = json.loads(record.read_bytes())
            data['regions'] = [[0, 99]]
            record.write_text(json.dumps(data), encoding='utf-8')
            self.assertEqual(timeline._source_islands(row, 25, self.job), expected)
            self.assertEqual(reader.call_count, 2)
            sf.write(wav, np.r_[tone,np.zeros(8000)], 16000)
            os.utime(wav, ns=(stamp, stamp))
            with patch.object(timeline, 'save', side_effect=PermissionError):
                self.assertNotEqual(timeline._source_islands(row, 25, self.job), expected)
            self.assertEqual(reader.call_count, 3)
        self.assertEqual(timeline._source_islands({'wav':None}, 25, self.job), [])

    def test_cpu_precision_respects_memory_and_capability(self):
        torch = Mock()
        memory = Mock()
        with patch.dict(sys.modules, {'psutil':memory}):
            torch.backends.cpu.get_cpu_capability.return_value = 'AVX2'
            memory.virtual_memory.return_value.available = 7 * 1024**3
            self.assertTrue(align._prefer_fp32(torch))
            memory.virtual_memory.return_value.available = 4 * 1024**3
            self.assertFalse(align._prefer_fp32(torch))
            torch.backends.cpu.get_cpu_capability.return_value = 'AVX512'
            memory.virtual_memory.return_value.available = 12 * 1024**3
            self.assertFalse(align._prefer_fp32(torch))

    def test_fp32_failure_retries_bf16_and_reuses_original_cache(self):
        import numpy as np
        import soundfile as sf
        wav = self.root/'clip.wav'
        sf.write(wav, np.zeros(16000), 16000)
        torch = SimpleNamespace(float32='fp32', bfloat16='bf16', inference_mode=nullcontext, set_num_threads=Mock())
        fallback = Mock()
        fallback.align.return_value = [SimpleNamespace(items=[SimpleNamespace(text='好', start_time=.1, end_time=.3)])]
        loader = Mock()
        loader.from_pretrained.side_effect = [MemoryError('busy'), fallback]
        model = SimpleNamespace(Qwen3ForcedAligner=loader)
        aligner = align.SourceAligner(dict(self.job, model_root=str(self.root)))
        row = {'wav':wav,'hash':'fixed'}
        with patch.dict(sys.modules, {'torch':torch,'qwen_asr':model}), \
             patch.object(align, 'file_state', return_value=(1,2,3)), \
             patch.object(align, '_prefer_fp32', return_value=True):
            first = aligner.align(row, '好', .1, .8)
            self.assertEqual(first, [['好',.2,.4]])
            self.assertEqual(aligner.align(row, '好', .1, .8), first)
        self.assertEqual([c.kwargs['dtype'] for c in loader.from_pretrained.call_args_list], ['fp32','bf16'])
        fallback.align.assert_called_once()
        self.assertEqual(len(list((self.root/'subtitle-realignment-v1').glob('*.json'))), 1)
        self.assertFalse(list((self.root/'subtitle-realignment-fp32-v1').glob('*.json')))


if __name__ == '__main__':
    unittest.main()
