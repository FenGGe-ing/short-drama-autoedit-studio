from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from sound_events import render_events


PORTABLE_FFMPEG = ROOT.parent / '发布' / '小吱自动剪辑优化版_0.1.1_免安装' / 'runtime' / 'ffmpeg.exe'
FFMPEG = shutil.which('ffmpeg') or (str(PORTABLE_FFMPEG) if PORTABLE_FFMPEG.is_file() else None)


def line(text, *, before='', after='', scene='室内'):
    return dict(text=text, speaker='甲', scene=scene, action_before=before, action_after=after)


def cue(number, text, start, end, source):
    return dict(line=number, text=text, source=source, start_s=(start - 1) / 25, end_s=(end + 3) / 25,
                speech_start_frame=start, speech_end_frame=end)


def clip(source, *, start=0, length=130, source_in=0.0):
    return dict(path=source, record_start_s=start / 25, record_length_frames=length,
                source_in_s=source_in, source_out_s=source_in + length / 25)


def source_event(kind, frame, *, position='before', original=None, number=2):
    return dict(line=number, position=position, type=kind, source_frame=frame,
                observation='已逐帧核实画面动作', original_sound=original)


class SoundEventsTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.source = str(self.work / '已选画面.mp4')
        self.story = [line('在里面。'), line('你来了。', before='他敲门，接着关上门。')]
        self.cues = [cue(1, '在里面。', 20, 48, self.source), cue(2, '你来了。', 100, 115, self.source)]

    def wave(self, name, seconds, *, tones=()):
        rate = 16000
        samples = np.zeros(round(seconds * rate), dtype='<i2')
        for start, duration in tones:
            length = round(duration * rate)
            first = round(start * rate)
            samples[first:first + length] = np.sin(np.arange(length) * 1200 * np.pi / rate) * 14000
        path = self.work / name
        with wave.open(str(path), 'wb') as output:
            output.setparams((1, 2, rate, len(samples), 'NONE', 'not compressed'))
            output.writeframes(samples.tobytes())
        return path

    def row(self, **fields):
        return dict(path=self.source, fps=30, **fields)

    def test_punctuation_and_generic_drum_do_not_generate_effect(self):
        report = {}
        tracks = render_events({'sfx_file': str(self.wave('低频鼓.wav', .5, tones=((.05, .12),)))}, self.work,
                               [line('我不会放过你！')], self.cues[:1], [], 130, report)
        self.assertEqual([], tracks)
        self.assertEqual([], report['sound_events']['events'])

    def test_anchors_must_be_in_the_selected_picture_and_in_script_order(self):
        report = {}
        alternate = clip(str(self.work / '未选画面.mp4'))
        rows = [self.row(sound_events=[source_event('door_knock', 61)])]
        self.assertEqual([], render_events({}, self.work, self.story, self.cues, [], 130, report,
                                          picture=[alternate], rows=rows))
        self.assertIn('未能唯一核实', report['sound_events']['events'][0]['reason'])
        rows[0]['sound_events'][0]['source_frame'] = 10
        self.assertEqual([], render_events({}, self.work, self.story, self.cues, [], 130, report,
                                          picture=[clip(self.source)], rows=rows))
        self.assertIn('未能唯一核实', report['sound_events']['events'][0]['reason'])

    def test_conflicting_observed_order_leaves_a_sound_gap(self):
        report = {}
        knock = self.wave('敲门.wav', .5, tones=((.05, .30),))
        close = self.wave('关门.wav', .5, tones=((.05, .30),))
        rows = [self.row(sound_events=[source_event('door_knock', 96), source_event('door_close', 84)])]
        tracks = render_events(dict(sfx_candidates=[dict(path=str(knock)), dict(path=str(close))]), self.work,
                               self.story, self.cues, [], 130, report, picture=[clip(self.source)], rows=rows)
        self.assertEqual([], tracks)
        self.assertTrue(all('顺序不符' in event['reason'] for event in report['sound_events']['events']))

    def test_retain_verified_original_sound_even_without_configured_assets(self):
        report = {}
        take = clip(self.source, start=30, source_in=1.)
        rows = [self.row(sound_events=[source_event('door_knock', 61, original='present')])]
        tracks = render_events({}, self.work, self.story[:1] + [line('进来。', before='他敲门。')],
                               self.cues, [], 130, report, picture=[take], dialogue=[take], rows=rows)
        self.assertEqual([], tracks)
        [event] = report['sound_events']['events']
        self.assertEqual('source_retained', event['status'])
        self.assertEqual(55, event['record_frame'])
        self.assertEqual('confirmed_present', event['evidence']['original_sound'][0]['state'])

    def test_matching_action_shot_with_measured_transient_keeps_sync(self):
        report = {}
        take = clip(self.source)
        rows = [self.row(wav=self.wave('同期.wav', 6, tones=((2.6, .06),)),
                         action_placement=dict(line=2, source_frames=[66, 108], observation='他抬手敲门。'))]
        tracks = render_events({}, self.work, self.story, self.cues, [], 130, report,
                               picture=[take], dialogue=[take], rows=rows)
        [event, other] = report['sound_events']['events']
        self.assertEqual([], tracks)
        self.assertEqual('source_retained', event['status'])
        self.assertIn(event['record_frame'], (64, 65))
        self.assertEqual('selected_action_shot_transient', event['evidence']['basis'])
        self.assertEqual('skipped', other['status'])

    def test_other_retained_audio_requires_its_own_check(self):
        report = {}
        picture = clip(self.source)
        other_audio = clip(str(self.work / '实际同期.mp4'))
        rows = [self.row(sound_events=[source_event('door_knock', 90, original='absent')]),
                dict(path=other_audio['path'], fps=30, wav=self.wave('不同声源.wav', 6, tones=((0, 6),)))]
        asset = self.wave('敲门.wav', .5, tones=((.05, .2),))
        tracks = render_events({'sfx_file': str(asset)}, self.work,
                               self.story[:1] + [line('进来。', before='他敲门。')], self.cues, [], 130, report,
                               picture=[picture], dialogue=[other_audio], rows=rows)
        self.assertEqual([], tracks)
        [event] = report['sound_events']['events']
        self.assertEqual('ambiguous', event['evidence']['original_sound'][0]['state'])
        self.assertIn('尚未排除重叠', event['reason'])

    def test_parenthetical_prop_action_and_its_consequence_share_one_retained_sound(self):
        source = str(self.work / '转身撞倒行李箱.mp4')
        story = [line('慢点。'), dict(line('借过。'), speaker='乙（说着，转身撞倒了行李箱）'),
                 line('小心。', before='行李箱倒地，发出碰撞声。')]
        cues = [cue(1, '慢点。', 20, 36, source), cue(2, '借过。', 45, 51, source), cue(3, '小心。', 92, 111, source)]
        take = clip(source)
        shot = dict(clip=take, source_shot_frames=[46, 95])
        wav = self.wave('物件倒地的实际同期.wav', 6, tones=((2.28, .28), (2.69, .32)))
        rows = [dict(path=source, fps=25, wav=wav)]
        report = {}
        tracks = render_events({}, self.work, story, cues, [], 130, report,
                               picture=[shot], dialogue=[take], rows=rows)
        self.assertEqual([], tracks)
        [event] = report['sound_events']['events']
        self.assertEqual(('object_impact', 'during', 'source_retained'),
                         (event['type'], event['position'], event['status']))
        self.assertIn('行李箱倒地', event['script_evidence'])
        self.assertEqual([46, 95], event['evidence']['shot_record_frames'])
        self.assertIn(event['record_frame'], (56, 57))
        missing_shot_report = {}
        self.assertEqual([], render_events({}, self.work, story, cues, [], 130, missing_shot_report,
                                          picture=[take], dialogue=[take], rows=rows))
        self.assertEqual(0, missing_shot_report['sound_events']['source_retained'])

    def test_same_story_music_turn_can_carry_an_emotional_accent(self):
        report = dict(music_plan=dict(cues=[dict(start_s=48 / 25, trigger_line=1)]))
        story = [line('原来你是幕后人。'), line('我不信。', before='她瞳孔骤缩。')]
        cues = [cue(1, '原来你是幕后人。', 20, 48, self.source), self.cues[1]]
        rows = [self.row(wav=self.wave('同期静段.wav', 6))]
        tracks = render_events({}, self.work, story, cues, [], 130, report, dialogue=[clip(self.source)], rows=rows)
        [event] = report['sound_events']['events']
        self.assertEqual([], tracks)
        self.assertEqual('accent', event['kind'])
        self.assertEqual('selected_spoken_reaction', event['evidence']['basis'])
        self.assertEqual(48, event['record_frame'])
        self.assertIn('配乐起音', event['reason'])

    @unittest.skipIf(FFMPEG is None, 'requires the existing FFmpeg runtime')
    def test_internal_reaction_uses_its_own_asset_after_the_actual_speech(self):
        report = {}
        story = [line('我签好的。'), line('好。', before='她心头一沉。')]
        cues = [cue(1, '我签好的。', 20, 48, self.source), self.cues[1]]
        rows = [self.row(wav=self.wave('静区间.wav', 6))]
        asset = self.wave('水滴.wav', .52, tones=((.12, .16),))
        [track] = render_events(dict(ffmpeg=FFMPEG, sfx_file=str(asset)), self.work,
                                story, cues, [], 130, report, dialogue=[clip(self.source)], rows=rows)
        self.assertEqual(48, round(track['record_start_s'] * 25))
        self.assertLess(track['record_start_s'], cues[0]['end_s'])
        [receipt] = report['sound_events']['events']
        self.assertEqual('internal_reaction', receipt['type'])
        self.assertEqual(str(asset), receipt['library_source'])

    @unittest.skipIf(FFMPEG is None, 'requires the existing FFmpeg runtime')
    def test_source_shot_transient_can_anchor_a_gap_left_by_an_audio_edit(self):
        report = {}
        selected_image = clip(self.source)
        selected_audio = clip(str(self.work / '换入的静声.wav'))
        rows = [self.row(wav=self.wave('画面的原声.wav', 6, tones=((2.6, .06),)),
                         action_placement=dict(line=2, source_frames=[66, 108], observation='他抬手敲门。')),
                dict(path=selected_audio['path'], fps=30, wav=self.wave('换入的静声.wav', 6))]
        knock = self.wave('敲门.wav', .5, tones=((.06, .25),))
        tracks = render_events(dict(ffmpeg=FFMPEG, sfx_file=str(knock)), self.work,
                               self.story, self.cues, [], 130, report, picture=[selected_image],
                               dialogue=[selected_audio], rows=rows)
        self.assertEqual([], tracks)
        self.assertEqual(0, report['sound_events']['added'])
        self.assertEqual(0, report['sound_events']['source_retained'])
        event = report['sound_events']['events'][0]
        self.assertIn(event['record_frame'], (64, 65))
        self.assertEqual('door_knock', event['type'])
        self.assertEqual(('skipped','design_only'), (event['status'],event['reason_code']))
        self.assertEqual('quiet', event['evidence']['original_sound'][0]['state'])
        self.assertEqual('transient', event['evidence']['source_transient']['state'])
        self.assertNotIn('library_source', event)
        # Keeping the picture's own audio retains its measured transient.
        original = {}
        self.assertEqual([], render_events(dict(ffmpeg=FFMPEG, sfx_file=str(knock)), self.work,
                         self.story, self.cues, [], 130, original, picture=[selected_image],
                         dialogue=[selected_image], rows=rows))
        kept = original['sound_events']['events'][0]
        self.assertEqual(('source_retained', event['record_frame']), (kept['status'], kept['record_frame']))
        self.assertEqual('transient', kept['evidence']['original_sound'][0]['state'])
        self.assertEqual(0, original['sound_events']['added'])

    @unittest.skipIf(FFMPEG is None, 'requires the existing FFmpeg runtime')
    def test_two_matched_effects_use_source_frames_and_native_audio_contract(self):
        report = {}
        take = clip(self.source, start=30, length=100, source_in=1.)
        wave_path = self.wave('无对应声音.wav', 6)
        knock = self.wave('敲门.wav', .8, tones=((.05, .65),))
        close = self.wave('关门.wav', .7, tones=((.05, .45),))
        rows = [self.row(wav=wave_path, sound_events=[source_event('door_knock', 61), source_event('door_close', 77)])]
        job = dict(ffmpeg=FFMPEG, sfx_candidates=[dict(path=str(path)) for path in (knock, close)])
        tracks = render_events(job, self.work, self.story, self.cues, [], 130, report,
                               picture=[take], dialogue=[take], rows=rows)
        self.assertEqual([], tracks)
        events = report['sound_events']['events']
        self.assertEqual(['door_knock','door_close'], [row['type'] for row in events])
        self.assertEqual([55, 69], [row['record_frame'] for row in events])
        self.assertEqual([61, 77], [row['evidence']['source_frame'] for row in events])
        self.assertTrue(all(row['status']=='skipped' and row['reason_code']=='design_only' for row in events))
        self.assertTrue(all(row['evidence']['original_sound'][0]['state']=='quiet' for row in events))
        self.assertTrue(all('library_source' not in row for row in events))
        self.assertEqual(0, report['sound_events']['added'])
        self.assertEqual(0, report['sound_events']['source_retained'])
        for action in rows[0]['sound_events']:
            action['original_sound']='present'
        kept = {}
        self.assertEqual([], render_events(job, self.work, self.story, self.cues, [], 130, kept,
                                          picture=[take], dialogue=[take], rows=rows))
        self.assertEqual(2, kept['sound_events']['source_retained'])
        self.assertEqual(0, kept['sound_events']['added'])
        self.assertEqual([55,69], [e['record_frame'] for e in kept['sound_events']['events']])
        self.assertTrue(all(e['evidence']['original_sound'][0]['state']=='confirmed_present'
                            for e in kept['sound_events']['events']))
        self.assertFalse(list(self.work.glob('事件音效_*.wav')))

    @unittest.skipIf(FFMPEG is None, 'requires the existing FFmpeg runtime')
    def test_two_design_accents_keep_the_native_audio_contract(self):
        """Continue to check the entire native source and gain contract on permitted effects."""
        import soundfile as sf

        report = {}
        take = clip(self.source, start=30, length=180, source_in=1.)
        wave_path = self.wave('同期静音.wav', 9)
        reveal = self.wave('揭晓重音.wav', .8, tones=((.05, .65),))
        response = self.wave('水滴.wav', .7, tones=((.05, .45),))
        rows = [self.row(wav=wave_path, sound_events=[source_event('reveal', 61),
                                                     source_event('internal_reaction', 145)])]
        job = dict(ffmpeg=FFMPEG, sfx_candidates=[dict(path=str(path)) for path in (reveal, response)])
        story = [self.story[0], line('等等。', before='她面色骤变。她心里一沉。')]
        cues = [self.cues[0], cue(2, '等等。', 164, 187, self.source)]
        tracks = render_events(job, self.work, story, cues, [], 210, report,
                               picture=[take], dialogue=[take], rows=rows)
        self.assertEqual([55,125], [round(row['record_start_s'] * 25) for row in tracks])
        self.assertEqual([str(reveal), str(response)], [row['library_source'] for row in tracks])
        first_end = round(tracks[0]['record_start_s'] * 25) + tracks[0]['record_length_frames']
        self.assertLessEqual(first_end, round(tracks[1]['record_start_s'] * 25))
        self.assertEqual(2, report['sound_events']['added'])
        for track in tracks:
            self.assertEqual(track['role'], 'sfx')
            self.assertEqual(track['sfx_reference'], 'original')
            self.assertEqual(track['path'],track['library_source'])
            self.assertGreater(track['source_in_s'],0.)
            info = sf.info(track['path'])
            self.assertEqual((16000, 1, 'PCM_16'), (info.samplerate, info.channels, info.subtype))
            self.assertLessEqual(track['source_out_s'], info.duration)
            from audio_mix_preview import effect_pcm
            samples = effect_pcm(track, job)
            self.assertEqual(samples.shape, (1920*track['record_length_frames'], 2))
            self.assertEqual(track['sfx_peak_profile'], 'perceptual_sfx_v2')
            self.assertLess(track['sfx_target_dbfs'], -5.)
            self.assertEqual(track['sfx_target_dbfs'], track['sfx_perception']['wav_peak_dbfs'])
            self.assertAlmostEqual(20 * np.log10(float(np.abs(samples).max())) + track['gain_db'],
                                   track['sfx_target_dbfs'], delta=.101)
        self.assertFalse(list(self.work.glob('事件音效_*.wav')))


if __name__ == '__main__':
    unittest.main()
