import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from native import clips
from native.state import snapshot


ISOLATION = {'enabled': True, 'amount': 100}
SDK_ISOLATION = {'isEnabled': True, 'amount': 100}


class NativeVoiceIsolationTests(unittest.TestCase):
    def setUp(self):
        self.path = str(Path('dialogue.mov').resolve())
        self.source = {'start': 0, 'out': 50, 'fps': 25}
        self.row = dict(kind='audio', track=1, at=0, duration=25, path=self.path,
                        source_fps=25, gain_db=None, voice_isolation=ISOLATION,
                        **{'in': 0, 'out': 25})
        self.timeline = Mock()
        self.timeline.GetStartFrame.return_value = 90000
        self.timeline.GetEndFrame.return_value = 90025
        self.timeline.GetItemListInTrack.return_value = []
        self.timeline.GetTrackCount.side_effect = lambda kind: int(kind == 'audio')
        self.timeline.GetTrackName.return_value = '同期原声 1'
        self.timeline.GetIsTrackEnabled.return_value = True
        self.timeline.GetSetting.return_value = {}
        self.item = Mock()
        self.item.GetStart.return_value = 90000
        self.item.GetEnd.return_value = 90025
        self.item.GetClipEnabled.return_value = True
        self.item.GetSpeed.return_value = {'Percentage': 100}
        self.item.GetProperties.return_value = {}
        self.item.GetMediaPoolItem.return_value.GetClipProperty.return_value = self.path
        self.item.GetVoiceIsolationState.return_value = {'isEnabled': False, 'amount': 100}
        self.pool = Mock()
        self.pool.AppendToTimeline.return_value = [self.item]
        bounds = patch.object(clips.redit, 'checked_physical_source_bounds',
                              return_value={'start': 0, 'end_inclusive': 24})
        bounds.start()
        self.addCleanup(bounds.stop)

    def test_row_conversion_keeps_isolation_on_dialogue_only(self):
        sound = dict(path=self.path, source_in_s=0, source_out_s=1, record_start_s=0,
                     voice_isolation=ISOLATION)
        plan = dict(segments=[sound], dialogue_segments=[sound], audio=[dict(sound, role='音效')])

        rows, pairs, _, _ = clips.add_rows(plan, {clips.file_key(self.path): self.source})

        self.assertNotIn('voice_isolation', rows[0])
        self.assertEqual(rows[1]['voice_isolation'], ISOLATION)
        self.assertNotIn('voice_isolation', rows[2])
        self.assertIs(pairs[0][1], rows[1])

    def test_append_sets_clip_effect_and_checks_native_response(self):
        def set_isolation(setting):
            self.item.GetVoiceIsolationState.return_value = setting.copy()
            return False

        self.item.SetVoiceIsolationState.side_effect = set_isolation

        self.assertIs(clips.append(self.timeline, self.pool, Mock(), self.row, self.source), self.item)

        self.item.SetVoiceIsolationState.assert_called_once_with(SDK_ISOLATION)
        self.item.GetVoiceIsolationState.assert_called_once_with()

    def test_missing_or_wrong_effect_cannot_pass_readback(self):
        for state in ({'isEnabled': False, 'amount': 100}, {'isEnabled': True, 'amount': 80}, None):
            with self.subTest(state=state):
                self.item.GetVoiceIsolationState.return_value = state
                with self.assertRaisesRegex(RuntimeError, '人声分离读回与计划不同'):
                    clips.validate(self.item, self.timeline, self.row, self.source)

    def test_existing_clip_is_checked_without_reapplying_effect(self):
        self.timeline.GetItemListInTrack.return_value = [self.item]
        self.item.GetVoiceIsolationState.return_value = SDK_ISOLATION

        self.assertIs(clips.append(self.timeline, self.pool, Mock(), self.row, self.source), self.item)

        self.pool.AppendToTimeline.assert_not_called()
        self.item.SetVoiceIsolationState.assert_not_called()

    def test_non_dialogue_clip_isolation_is_rejected_before_append(self):
        with self.assertRaisesRegex(RuntimeError, '仅用于视频素材音频轨'):
            clips.append(self.timeline, self.pool, Mock(), dict(self.row, track=3), self.source)

        self.pool.AppendToTimeline.assert_not_called()

    def test_expected_effect_preserves_routing_check_and_legacy_stays_strict(self):
        self.item.GetVoiceIsolationState.return_value = SDK_ISOLATION
        self.item.GetSourceAudioChannelMapping.return_value = json.dumps({
            'embedded_audio_channels': 1,
            'track_mapping': {'1': {'channel_idx': [1], 'mute': False, 'type': 'mono'}},
        })
        self.item.GetProperty.return_value = {'AudioVolumeEnabled': True, 'AudioVoiceIsolationEnabled': True}
        row = dict(self.row, dialogue_normalization={'source_measurement': {'channels': 1}})

        clips.validate(self.item, self.timeline, row, self.source)
        row.pop('voice_isolation')
        with self.assertRaisesRegex(RuntimeError, '存在未计入测量的原生效果'):
            clips.validate(self.item, self.timeline, row, self.source)

    def test_snapshot_includes_enabled_a1_effect_for_export_comparison(self):
        self.timeline.GetItemListInTrack.return_value = [self.item]
        self.item.GetVoiceIsolationState.return_value = SDK_ISOLATION
        self.item.GetProperties.return_value = {'AudioVolume': -3, 'AudioVoiceIsolationEnabled': True,
                                                'AudioVoiceIsolationAmount': 100}

        track = snapshot(Mock(), self.timeline)['tracks'][0]

        self.assertEqual(track['items'][0]['voice_isolation'], ISOLATION)
        self.assertTrue(track['enabled'])
        self.assertEqual(track['items'][0]['audio_gain_db'], -3)

        self.item.GetVoiceIsolationState.return_value = {'isEnabled': False, 'amount': 100}
        legacy = snapshot(Mock(), self.timeline)['tracks'][0]
        self.assertNotIn('voice_isolation', legacy['items'][0])
        self.assertNotIn('enabled', legacy)

    def test_snapshot_reads_isolation_on_second_source_track(self):
        self.timeline.GetTrackCount.side_effect = lambda kind: 2 if kind == 'audio' else 0
        self.timeline.GetItemListInTrack.side_effect = lambda kind, track: [self.item] if track == 2 else []
        self.item.GetVoiceIsolationState.return_value = SDK_ISOLATION

        self.assertEqual(snapshot(Mock(), self.timeline)['tracks'][1]['items'][0]['voice_isolation'], ISOLATION)
        self.assertEqual(clips.dialogue_isolation(dict(self.row, track=2)), ISOLATION)

    def test_missing_dedicated_getter_reads_native_property_map(self):
        self.item.GetVoiceIsolationState.side_effect = AttributeError
        self.item.GetProperties.return_value = {'AudioVoiceIsolationEnabled': True, 'AudioVoiceIsolationAmount': 100}

        self.assertEqual(clips.read_voice_isolation(self.item), ISOLATION)


if __name__ == '__main__':
    unittest.main()
