from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from embedded_music import SAMPLE_RATE, annotate, retained_coverage


def chord(notes, phase, volume=.025):
    result = np.zeros_like(phase)
    for note in notes:
        hz = 440 * 2 ** ((note - 69) / 12)
        angle = 2 * np.pi * hz * phase
        result += volume * (np.sin(angle) + .32 * np.sin(2 * angle) + .12 * np.sin(3 * angle))
    return result


def changing_music(t):
    split = 1.63
    return np.where(t < split, chord((48, 55, 64), t), chord((50, 57, 65), t))


def voiced_phrase(t, start, stop):
    attack = (t - start) / .08
    decay = (stop - t) / .09
    envelope = np.clip(np.minimum(attack, decay), 0, 1) * (.7 + .3 * np.sin(2 * np.pi * 5.9 * t))
    cycles = 142 * t + 1.5 * np.sin(2 * np.pi * .91 * t) + 2.9 * t ** 2
    return sum(.14 / order * np.sin(2 * np.pi * order * cycles) for order in (1, 2, 3, 4, 5)) * envelope


class EmbeddedMusicTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.path = str(self.work / 'source.mp4')
        self.t = np.arange(7 * SAMPLE_RATE) / SAMPLE_RATE

    def pcm(self, values, *, rate=SAMPLE_RATE):
        path = self.work / 'source.wav'
        audio = (np.clip(values, -1, 1) * 32767).astype('<i2')
        with wave.open(str(path), 'wb') as output:
            output.setparams((1, 2, rate, len(values), 'NONE', 'not compressed'))
            output.writeframes(audio.tobytes())
        return path

    def clip(self, start=0., stop=3.6, record_start=.24):
        return dict(path=self.path, source_in_s=start, source_out_s=stop, record_start_s=record_start,
                    record_length_frames=round((stop - start) * 25), gain_db=-3.7, has_audio=True)

    def decide(self, clip, samples, units):
        report = {}
        row = dict(path=self.path, wav=self.pcm(samples), units=units)
        [result] = annotate({}, self.work, [clip], [row], report)
        [receipt] = report['embedded_music']['segments']
        return result, receipt

    def test_music_present_in_only_one_range_of_same_source(self):
        t = self.t
        samples = changing_music(t) * (t < 3.6) + voiced_phrase(t, 1.05, 2.22) + voiced_phrase(t, 4.4, 5.45)
        clips = [self.clip(), self.clip(3.7, 7., 4.)]
        rows = [dict(path=self.path, wav=self.pcm(samples), units=[['声', 1.05, 2.22], ['音', 4.4, 5.45]])]
        report = {}
        marked, clean = annotate({}, self.work, clips, rows, report)
        self.assertEqual({'enabled': True, 'amount': 100}, marked['voice_isolation'])
        self.assertEqual(clips[1], clean)
        self.assertNotIn('voice_isolation', clips[0])
        self.assertEqual(clips[0]['gain_db'], marked['gain_db'])
        summary = report['embedded_music']
        self.assertEqual((1, 1), (summary['isolation_requested'], summary['no_evidence']))
        first, second = summary['segments']
        self.assertEqual(('detected', 'no_evidence'), (first['status'], second['status']))
        self.assertEqual([], retained_coverage([marked, clean], summary['segments']))
        self.assertEqual((.24, 90), (first['record_start_s'], first['record_length_frames']))
        self.assertEqual([3.7, 7.], second['source_seconds'])
        self.assertEqual(2, len(first['support']))
        self.assertTrue(all(row['outside_timed_speech'] for row in first['support']))
        self.assertLess(first['support'][0]['source_seconds'][1], first['support'][1]['source_seconds'][0])

    def test_dialogue_room_tone_hum_and_long_impact_are_preserved(self):
        t = self.t
        rng = np.random.default_rng(12)
        noise = rng.normal(0., .003, len(t))
        hum = .01 * np.sin(2 * np.pi * 60 * t) + .005 * np.sin(2 * np.pi * 180 * t)
        impact = chord((42, 61, 71), t, volume=.12) * np.exp(-np.maximum(t - 2.25, 0) * 5) * (t >= 2.25)
        voice = voiced_phrase(t, 1.1, 2.19)
        for samples in (voice, voice + noise + hum, voice + noise + hum + impact):
            result, receipt = self.decide(self.clip(), samples, [['声', 1.1, 2.19]])
            self.assertNotIn('voice_isolation', result)
            self.assertIn(receipt['status'], ('no_evidence', 'uncertain'))

    def test_separate_ringing_effects_do_not_count_as_a_music_bed(self):
        t = self.t
        first = chord((48, 55, 64), t) * ((t >= .02) & (t < .90))
        second = chord((50, 57, 65), t) * ((t >= 2.69) & (t < 3.58))
        speech = voiced_phrase(t, 1.21, 1.55)
        result, receipt = self.decide(self.clip(), first + second + speech, [['声', 1.21, 1.55]])
        self.assertNotIn('voice_isolation', result)
        self.assertGreaterEqual(receipt['pitched_windows'], 2)
        self.assertEqual('uncertain', receipt['status'])

    def test_static_pad_and_music_under_continuous_speech_need_review(self):
        t = self.t
        static, static_receipt = self.decide(self.clip(), chord((48, 55, 64), t) + voiced_phrase(t, 1, 2.2),
                                             [['声', 1., 2.2]])
        overlap, overlap_receipt = self.decide(self.clip(), changing_music(t) + voiced_phrase(t, 0, 3.6),
                                               [['声', 0., 3.6]])
        self.assertEqual(('uncertain', 'uncertain'), (static_receipt['status'], overlap_receipt['status']))
        self.assertNotIn('voice_isolation', static)
        self.assertNotIn('voice_isolation', overlap)

    def test_effects_only_cut_can_report_music_without_isolating(self):
        clip = self.clip()
        result, receipt = self.decide(clip, changing_music(self.t), [])
        self.assertEqual(clip, result)
        self.assertEqual('detected_no_speech', receipt['status'])
        self.assertFalse(receipt['contains_timed_speech'])
        self.assertEqual([], retained_coverage([result], [receipt]))
        no_dialogue = dict(clip, dialogue_normalization={'contains_timed_speech': False})
        wav_with_transcribed_lyric = changing_music(self.t) + voiced_phrase(self.t, 1.1, 2.19)
        result, receipt = self.decide(no_dialogue, wav_with_transcribed_lyric, [['声', 1.1, 2.19]])
        self.assertEqual(no_dialogue, result)
        self.assertEqual('detected_no_speech', receipt['status'])

    def test_listening_evidence_must_match_the_source_and_entire_clip(self):
        clip = self.clip(1., 2.18)
        present = dict(status='present', method='local_listening', reason='背景配乐贯穿这一句',
                       source_sha256='source-hash', source_seconds=[.8, 2.4])
        row = dict(path=self.path, wav=None, hash='source-hash', units=[['声', 1.1, 2.19]],
                   embedded_music=present)
        report = {}
        [result] = annotate({}, self.work, [clip], [row], report)
        [receipt] = report['embedded_music']['segments']
        self.assertEqual({'enabled': True, 'amount': 100}, result['voice_isolation'])
        self.assertEqual('local_listening', receipt['method'])
        self.assertEqual([.8, 2.4], receipt['observed_source_seconds'])
        for mutation in ({'source_sha256': 'different'}, {'source_seconds': [.8, 2.]}, {'reason': ''}):
            stale = dict(row, embedded_music=dict(present, **mutation))
            [unchanged] = annotate({}, self.work, [clip], [stale], report)
            self.assertEqual(clip, unchanged)
            self.assertEqual(1, report['embedded_music']['unavailable'])
        [no_speech] = annotate({}, self.work, [clip], [dict(row, units=[])], report)
        self.assertEqual(clip, no_speech)
        self.assertEqual(1, report['embedded_music']['detected_no_speech'])
        [coverage] = retained_coverage([no_speech], report['embedded_music']['segments'])
        self.assertEqual((6, 36), (coverage['start_frame'], coverage['end_frame']))
        self.assertEqual('source-hash', coverage['evidence']['source_sha256'])

    def test_audio_cache_errors_and_silent_media_do_not_set_isolation(self):
        report = {}
        clip = self.clip()
        silent = dict(clip, has_audio=False)
        wav = self.pcm(changing_music(self.t), rate=8000)
        self.assertEqual([clip, silent], annotate({}, self.work, [clip, silent], [dict(path=self.path, wav=wav)], report))
        self.assertEqual(1, report['embedded_music']['selected_audio_count'])
        self.assertEqual(1, report['embedded_music']['unavailable'])
        self.assertEqual(0, report['embedded_music']['isolation_requested'])


if __name__ == '__main__':
    unittest.main()
