"""An ASR span glued to the next line must not time out a genuine held voice."""
from copy import deepcopy
import json
import math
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
from subtitle_language import display_corrections


class FinalWordTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name)

    def fixture(self, text='明天可以一起去玩吗', speaker='小林', audio='release'):
        answer = '等一等'
        self.text = text
        self.lines = [dict(speaker=speaker, text=text + '？'), dict(speaker='小张', text=answer + '。')]
        self.raw = text + '？' + answer + '。'
        n = len(text)
        self.onset = round(.32 + (n - 1) * .12, 2)
        self.release = round(self.onset + .2, 2)
        units = [[c, round(.32 + i * .12, 2), round(.44 + i * .12, 2)] for i,c in enumerate(text)]
        units[-1][-1] = 4.2
        units.extend([[c, round(4.2 + i * .2, 2), round(4.4 + i * .2, 2)] for i,c in enumerate(answer)])
        self.row = dict(path='voice.mp4', wav=self.cache/'speech.wav', cache=self.cache,
                        units=units, map={i:i for i in range(n + len(answer))})
        self.run = dict(row=self.row, sub=[dict(line=1, script_start=0, script_end=n),
                                          dict(line=2, script_start=n, script_end=n + len(answer))])
        self.cut = dict(path=self.row['path'], has_audio=True, source_in_s=0., source_out_s=5.6,
                        record_start_s=10., record_length_frames=140, source_fps=25.)
        self.islands = [(.32, self.release), (4.2, 4.8)]
        rate = 16000
        t = np.arange(round(5.6 * rate)) / rate
        syllables = ((t >= .32) & (t < self.release)) | ((t >= 4.2) & (t < 4.8))
        amplitude = .12 * syllables
        if audio == 'held':
            amplitude[(t >= self.onset) & (t < 4.2)] = .10
        elif audio == 'quiet_vowel':
            amplitude[(t >= self.release) & (t < 3.9)] = .023
        elif audio == 'late_voice':
            amplitude[(t >= 3.35) & (t < 3.53)] = .055
        elif audio in ('no_onset', 'click'):
            amplitude[(t >= self.onset) & (t < 4.2)] = 0.
            if audio == 'click':
                amplitude[(t >= self.onset + .04) & (t < self.onset + .045)] = .6
        samples = amplitude * (np.sin(2*np.pi*360*t) + .65*np.sin(2*np.pi*930*t))
        if audio == 'held_low':
            samples += .14 * np.sin(2*np.pi*135*t) * ((t >= self.release) & (t < 4.2))
        sf.write(self.row['wav'], samples + .015*np.sin(2*np.pi*110*t), rate)

    def plan(self):
        (self.cache/'asr_v1.json').write_text(json.dumps([dict(text=self.raw)]), encoding='utf-8')
        report = {'warnings': []}
        anchors = []
        with patch.object(timeline, '_source_islands', return_value=self.islands), \
             patch.object(timeline.SourceAligner, 'align', side_effect=AssertionError('no model')):
            raw = timeline.plan_cues({}, self.lines, [(self.run,self.cut)], report, editorial_cues=anchors)
        speech = cut_decisions._editorial_input(raw, anchors, report)
        before = deepcopy((raw,speech,self.row))
        after = timeline.finalize_display_cues(raw, report)
        self.assertEqual(before, (raw,speech,self.row))
        self.assertIs(speech, anchors)
        return raw, after, report

    def assert_kept(self):
        raw, after, report = self.plan()
        self.assertEqual(raw, after)
        self.assertNotIn('display_corrections', report['subtitle_evidence'])

    def test_release_changes_only_display_end_and_preserves_reading_time(self):
        for text in ('我们走吧', '明天可以一起去玩吗', '过几天我们去公园放风筝'):
            with self.subTest(text=text):
                self.fixture(text)
                raw, after, report = self.plan()
                self.assertEqual(len(raw), 2)
                self.assertEqual(after[1:], raw[1:])
                self.assertEqual(after[0], dict(raw[0], end_s=after[0]['end_s']))
                self.assertLess(after[0]['end_s'], raw[0]['end_s'] - 1.)
                self.assertGreaterEqual(after[0]['end_s'] - 10., self.release + .32 - 1e-6)
                self.assertGreaterEqual(round(25 * (after[0]['end_s']-after[0]['start_s'])), math.ceil(len(text)*25/5.5))
                edit = report['subtitle_evidence']['display_corrections']['changes'][0]
                self.assertEqual(edit['kind'], 'stretched_final_word')
                self.assertEqual(edit['evidence']['source_release_s'], self.release)
                self.assertEqual(after[0]['source_seconds'][1], 4.2)
                self.assertEqual(after[0]['speech_end_frame'], 355)

    def test_source_in_point_and_record_offset_move_the_display_together(self):
        self.fixture()
        _, original, _ = self.plan()
        self.cut.update(source_in_s=.2, record_start_s=27.6, record_length_frames=135)
        _, shifted, _ = self.plan()
        for field in ('start_s','end_s'):
            self.assertAlmostEqual(shifted[0][field] - original[0][field], 17.4)
        self.assertEqual(shifted[0]['source_seconds'], original[0]['source_seconds'])

    def test_continuous_or_resumed_speech_and_bridged_click_veto_bad_islands(self):
        for kind in ('held','held_low','quiet_vowel','late_voice','no_onset','click'):
            with self.subTest(kind=kind):
                self.fixture(audio=kind)
                self.assert_kept()

    def test_no_shortening_for_vocal_performance_or_delayed_syllable(self):
        for speaker in ('合唱','演员（拖长尾音）','甲（嘶吼）'):
            with self.subTest(speaker=speaker):
                self.fixture(speaker=speaker)
                self.assert_kept()
        self.fixture()
        self.lines[0]['text'] = self.text + '……？'
        self.assert_kept()
        self.fixture('哈哈哈哈')
        self.assert_kept()
        for islands in ([(.32,4.8)], [(.32,3.9),(4.2,4.8)], [(.32,1.48),(2.4,2.7),(4.2,4.8)],
                        [(.32,1.48)], [(.32,1.48),(4.6,4.8)]):
            with self.subTest(islands=islands):
                self.fixture()
                self.islands = islands
                self.assert_kept()

    def test_unconfirmed_audio_or_uncertain_sentence_end_is_never_retimed(self):
        for fault in ('mute','wrong_raw','comma','unmapped_next','not_touching','missing_wav','short_wav','revised'):
            with self.subTest(fault=fault):
                self.fixture()
                if fault == 'mute':
                    self.cut['has_audio'] = False
                elif fault == 'wrong_raw':
                    self.raw = '别句。' + self.raw
                elif fault == 'comma':
                    self.raw = self.raw.replace('？','，')
                elif fault == 'unmapped_next':
                    self.row['map'].pop(len(self.text))
                elif fault == 'not_touching':
                    self.row['units'][len(self.text)-1][2] = 3.65
                elif fault == 'missing_wav':
                    self.row['wav'] = self.cache/'missing.wav'
                elif fault == 'short_wav':
                    sf.write(self.row['wav'], np.zeros(32000), 16000)
                else:
                    self.lines[0]['text'] = self.text[:-1] + '呀？'
                self.assert_kept()

    def test_short_words_do_not_trigger_extra_audio_analysis(self):
        self.fixture()
        self.row['units'][len(self.text)-1][2] = self.release
        with patch.object(display_corrections, '_tail_decay', side_effect=AssertionError('unnecessary read')):
            self.assert_kept()
