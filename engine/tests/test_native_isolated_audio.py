from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call
import wave

from native.isolated_audio import IsolatedAudioRecoveryError, IsolatedAudioUnavailable, render_isolated_a1, voice_gain
from native.state import CancelledError


class NativeIsolatedAudioTests(unittest.TestCase):
    def setUp(self):
        self.timeline = Mock()
        self.timeline.GetUniqueId.return_value = 'timeline'
        self.timeline.GetName.return_value = '1'
        self.timeline.GetStartFrame.return_value = 90000
        self.timeline.GetEndFrame.return_value = 90001
        self.timeline.GetSetting.return_value = '25'
        self.timeline.GetTrackCount.return_value = 2
        self.timeline.GetIsTrackEnabled.return_value = True
        item = Mock()
        item.GetVoiceIsolationState.return_value = {'isEnabled': True, 'amount': 100}
        self.timeline.GetItemListInTrack.side_effect = lambda kind, track: [item] if track == 1 else []
        self.project = Mock()
        self.project.GetCurrentTimeline.return_value = self.timeline
        self.project.IsRenderingInProgress.return_value = False
        self.project.GetRenderJobList.return_value = []
        self.project.GetAudioRenderFormats.return_value = {'Wave': 'wav'}
        self.project.GetAudioRenderCodecs.return_value = {'Linear PCM': 'lpcm'}
        self.project.GetCurrentRenderFormatAndCodec.return_value = {'format': 'mp4', 'codec': 'H264'}
        self.project.GetCurrentRenderMode.return_value = 0
        self.project.SetCurrentRenderMode.side_effect = self.render_mode
        self.project.SetCurrentRenderFormatAndCodec.side_effect = self.render_format
        self.project.SetRenderSettings.side_effect = self.settings
        self.project.AddRenderJob.side_effect = self.add_job
        self.project.DeleteRenderJob.side_effect = self.delete_job
        self.project.StartRendering.side_effect = self.start_render
        self.project.StopRendering.side_effect = self.stop_render
        self.guard = Mock()
        self.samples = 1920

    def test_missing_current_handle_during_score_setup_is_rechecked(self):
        replies = [None, None]
        self.project.GetCurrentTimeline.side_effect = lambda: replies.pop() if replies else self.timeline
        with TemporaryDirectory() as work:
            output = render_isolated_a1(self.project, self.timeline, work, self.guard, render_queue={})
            self.assertTrue(output.is_file())
        self.project.AddRenderJob.assert_called_once()

    def test_positive_identity_mismatch_between_audio_setters_is_latched(self):
        other = Mock()
        other.GetUniqueId.return_value = 'different'
        def select_other(mode):
            self.project.GetCurrentTimeline.side_effect = [other, self.timeline]
            return True
        self.project.SetCurrentRenderMode.side_effect = select_other
        with TemporaryDirectory() as work, self.assertRaises(IsolatedAudioRecoveryError):
            render_isolated_a1(self.project, self.timeline, work, self.guard, render_queue={})
        self.project.SetRenderSettings.assert_not_called()
        self.project.AddRenderJob.assert_not_called()

    def render_mode(self, mode):
        self.project.GetCurrentRenderMode.return_value = mode
        return True

    def render_format(self, fmt, codec):
        self.project.GetCurrentRenderFormatAndCodec.return_value = {'format': fmt, 'codec': codec}
        return True

    def settings(self, settings):
        self.assertIs(settings['ExportVideo'], False)
        self.assertIs(settings['ExportAudio'], True)
        self.assertIs(settings['SelectAllFrames'], False)
        self.assertEqual((settings['MarkIn'], settings['MarkOut']), (90000, 90000))
        self.assertEqual((settings['AudioFormat'], settings['AudioCodec']), ('wav', 'lpcm'))
        self.folder = Path(settings['TargetDir'])
        self.output = self.folder / (settings['CustomName'] + '.wav')
        return self.render_format('wav', 'lpcm')

    def add_job(self):
        self.project.GetRenderJobList.return_value = [dict(JobId='own', TargetDir=str(self.folder),
            TimelineName='1', IsExportAudio=True, IsExportVideo=False, MarkIn=90000, MarkOut=90000,
            OutputFilename=self.output.name)]
        return 'own'

    def start_render(self, jobs):
        self.assertEqual(jobs, ['own'])
        with wave.open(str(self.output), 'wb') as audio:
            audio.setparams((2, 3, 48000, 0, 'NONE', 'not compressed'))
            audio.writeframes(bytes(self.samples * 6))
        self.project.GetRenderJobStatus.return_value = {'JobStatus': 'Complete'}
        return True

    def stop_render(self):
        self.project.IsRenderingInProgress.return_value = False

    def delete_job(self, uid):
        self.assertEqual(uid, 'own')
        self.project.GetRenderJobList.return_value = []
        return True

    def test_pcm_renders_and_restores_only_its_queue_entry(self):
        with TemporaryDirectory() as work:
            wav = render_isolated_a1(self.project, self.timeline, work, self.guard)
            self.assertEqual(wav, self.output)

        self.project.DeleteRenderJob.assert_called_once_with('own')
        self.project.SetCurrentRenderFormatAndCodec.assert_called_once_with('mp4', 'H264')
        self.assertEqual(self.project.GetCurrentRenderMode(), 0)

    def test_new_project_initializes_a_blank_codec_and_restores_the_preset(self):
        self.render_format('mov', '')

        def master(_):
            self.render_mode(1)
            return self.render_format('mp4', 'H264')

        self.project.LoadRenderPreset.side_effect = master
        with TemporaryDirectory() as work:
            self.assertEqual(render_isolated_a1(self.project,self.timeline,work,self.guard,
                                                initialize_default=True), self.output)

        self.assertEqual([call.args for call in self.project.LoadRenderPreset.call_args_list],
                         [('H.264 Master',),('H.264 Master',)])
        self.assertEqual(self.project.GetCurrentRenderFormatAndCodec(), {'format': 'mp4', 'codec': 'H264'})
        self.assertEqual(self.project.GetCurrentRenderMode(), 0)
        self.project.SetCurrentRenderFormatAndCodec.assert_not_called()

    def test_blank_codec_without_new_project_authorization_is_left_alone(self):
        self.render_format('mov','')
        with TemporaryDirectory() as work, self.assertRaises(IsolatedAudioUnavailable):
            render_isolated_a1(self.project,self.timeline,work,self.guard)

        self.project.LoadRenderPreset.assert_not_called()
        self.project.SetRenderSettings.assert_not_called()
        self.project.AddRenderJob.assert_not_called()

    def test_preset_without_codec_uses_a_verified_explicit_default(self):
        self.render_format('mov','')
        self.project.LoadRenderPreset.side_effect = lambda _: self.render_format('mov','')
        with TemporaryDirectory() as work:
            self.assertEqual(render_isolated_a1(self.project,self.timeline,work,self.guard,
                                                initialize_default=True), self.output)

        self.assertEqual([call.args for call in self.project.SetCurrentRenderFormatAndCodec.call_args_list],
                         [('mp4','H264'),('mp4','H264')])

    def test_preset_initialization_requires_native_readback(self):
        self.render_format('mov','')
        self.project.LoadRenderPreset.return_value = True
        self.project.SetCurrentRenderFormatAndCodec.side_effect = lambda *args: True
        with TemporaryDirectory() as work, self.assertRaisesRegex(IsolatedAudioUnavailable,'初始化后读回不符'):
            render_isolated_a1(self.project,self.timeline,work,self.guard,initialize_default=True)

        self.project.SetRenderSettings.assert_not_called()
        self.project.AddRenderJob.assert_not_called()

    def test_failure_to_restore_the_new_project_preset_preserves_the_scene(self):
        self.render_format('mov','')

        def master(_):
            return self.project.LoadRenderPreset.call_count == 1 and self.render_format('mp4','H264')

        self.project.LoadRenderPreset.side_effect = master
        with TemporaryDirectory() as work, self.assertRaisesRegex(IsolatedAudioRecoveryError,'无法恢复新工程渲染预设'):
            render_isolated_a1(self.project,self.timeline,work,self.guard,initialize_default=True)

        self.project.DeleteRenderJob.assert_called_once_with('own')

    def test_existing_queue_is_untouched(self):
        self.project.GetRenderJobList.return_value = [{'JobId': 'another-job'}]

        with TemporaryDirectory() as work, self.assertRaises(IsolatedAudioUnavailable):
            render_isolated_a1(self.project, self.timeline, work, self.guard)

        self.project.SetRenderSettings.assert_not_called()
        self.project.DeleteRenderJob.assert_not_called()
        self.project.StopRendering.assert_not_called()

    def audio_tracks(self, *rows, isolated=1):
        """Use real native inspection and setters, including their readbacks."""
        self.enabled = {n: True for n in range(1,len(rows)+1)}
        self.timeline.GetSettings.return_value = dict(timelineFrameRate='25',
            timelineResolutionWidth='1920', timelineResolutionHeight='1080')
        self.timeline.GetTrackCount.side_effect = lambda kind: len(rows) if kind == 'audio' else 0
        self.timeline.GetTrackName.side_effect = lambda kind, n: f'A{n}'
        self.timeline.GetIsTrackEnabled.side_effect = lambda kind, n: self.enabled[n]
        items = {}
        for n, row in enumerate(rows, 1):
            for uid in row:
                item = items[uid] = Mock()
                item.GetUniqueId.return_value = uid
                item.GetName.return_value = uid
                item.GetClipEnabled.return_value = True
                item.GetVoiceIsolationState.return_value = dict(isEnabled=n == isolated, amount=100)
                item.GetStart.return_value, item.GetEnd.return_value = 90000, 90001
                item.GetSourceStartFrame.return_value, item.GetSourceEndFrame.return_value = 0, 1
                item.GetMediaPoolItem.return_value = None

                def enable(value, clip=item):
                    clip.GetClipEnabled.return_value = value
                    return True
                item.SetClipEnabled.side_effect = enable
        self.timeline.GetItemListInTrack.side_effect = lambda kind, n: [items[i] for i in rows[n-1]]
        return items

    def test_mutes_only_enabled_non_dialogue_tracks_during_render(self):
        items = self.audio_tracks(['voice'], ['music','previously_disabled'], ['other'])
        self.enabled[3] = False
        items['previously_disabled'].GetClipEnabled.return_value = False
        with TemporaryDirectory() as work:
            render_isolated_a1(self.project, self.timeline, work, self.guard)
        self.assertEqual(items['music'].SetClipEnabled.call_args_list, [call(False),call(True)])
        for uid in ('voice','previously_disabled','other'):
            items[uid].SetClipEnabled.assert_not_called()
        self.timeline.SetTrackEnable.assert_not_called()

    def test_six_track_probe_keeps_both_original_tracks_when_only_a2_is_isolated(self):
        items = self.audio_tracks(*[[f'clip-{n}'] for n in range(1,7)], isolated=2)
        with TemporaryDirectory() as work:
            render_isolated_a1(self.project,self.timeline,work,self.guard,source_tracks=(1,2))
        for n in range(1,7):
            expected = [] if n <= 2 else [call(False),call(True)]
            self.assertEqual(items[f'clip-{n}'].SetClipEnabled.call_args_list, expected)
        self.timeline.SetTrackEnable.assert_not_called()

    def test_no_global_undo_when_user_changes_track_clip_or_structure(self):
        for kind in ('track','clip','trim','unmute'):
            with self.subTest(kind=kind):
                items = self.audio_tracks(['voice','other'], ['music'])
                items['other'].GetClipEnabled.return_value = False
                def change(jobs):
                    self.assertFalse(items['music'].GetClipEnabled())
                    if kind == 'track':
                        self.enabled[1] = False
                    elif kind == 'clip':
                        items['other'].GetClipEnabled.return_value = True
                    elif kind == 'trim':
                        items['music'].GetSourceStartFrame.return_value = 1
                    else:
                        items['music'].GetClipEnabled.return_value = True
                    return self.start_render(jobs)
                self.project.StartRendering.side_effect = change
                with TemporaryDirectory() as work, self.assertRaisesRegex(IsolatedAudioRecoveryError,'额外变化'):
                    render_isolated_a1(self.project,self.timeline,work,self.guard,
                                       source_item_uids={'voice'}, render_queue={})
                items['music'].SetClipEnabled.assert_called_once_with(False)
                items['other'].SetClipEnabled.assert_not_called()
                self.timeline.SetTrackEnable.assert_not_called()

    def test_partial_cancellation_restores_only_confirmed_mutes(self):
        items = self.audio_tracks(['voice'], ['first','second'])
        def cancel():
            if not items['first'].GetClipEnabled():
                raise CancelledError('cancelled')
        with TemporaryDirectory() as work, self.assertRaises(CancelledError):
            render_isolated_a1(self.project,self.timeline,work,self.guard,cancel=cancel)
        self.assertEqual(items['first'].SetClipEnabled.call_args_list,[call(False),call(True)])
        items['second'].SetClipEnabled.assert_not_called()
        self.project.AddRenderJob.assert_not_called()

    def test_no_undo_of_concurrent_mute_before_our_setter(self):
        items = self.audio_tracks(['voice'],['first','second'])
        def intervene():
            if not items['first'].GetClipEnabled():
                items['second'].GetClipEnabled.return_value = False
        with TemporaryDirectory() as work, self.assertRaises(IsolatedAudioRecoveryError):
            render_isolated_a1(self.project,self.timeline,work,self.guard,cancel=intervene)
        items['second'].SetClipEnabled.assert_not_called()
        self.project.AddRenderJob.assert_not_called()

    def test_source_filter_can_mute_a_non_source_clip_on_the_same_track(self):
        items = self.audio_tracks(['voice','other'])
        with TemporaryDirectory() as work:
            render_isolated_a1(self.project,self.timeline,work,self.guard,
                               source_item_uids={'voice'}, render_queue={})
        items['voice'].SetClipEnabled.assert_not_called()
        self.assertEqual(items['other'].SetClipEnabled.call_args_list,[call(False),call(True)])
        self.project.SetCurrentRenderFormatAndCodec.assert_not_called()
        self.timeline.SetTrackEnable.assert_not_called()

    def test_wrong_pcm_duration_is_unavailable_even_with_native_complete_status(self):
        self.samples -= 1

        with TemporaryDirectory() as work, self.assertRaises(IsolatedAudioUnavailable):
            render_isolated_a1(self.project, self.timeline, work, self.guard)

        self.project.DeleteRenderJob.assert_called_once_with('own')

    def test_start_retries_the_owned_ready_job(self):
        self.project.GetRenderJobStatus.return_value = {'JobStatus': 'Ready'}

        def start(jobs):
            if self.project.StartRendering.call_count == 1:
                return False
            return self.start_render(jobs)

        self.project.StartRendering.side_effect = start
        with TemporaryDirectory() as work:
            self.assertEqual(render_isolated_a1(self.project, self.timeline, work, self.guard), self.output)

        self.assertEqual(self.project.StartRendering.call_count, 2)
        self.project.DeleteRenderJob.assert_called_once_with('own')

    def test_cancel_stops_only_the_owned_active_render(self):
        def begin(jobs):
            self.project.IsRenderingInProgress.return_value = True
            self.project.GetRenderJobStatus.return_value = {'JobStatus': 'Rendering'}
            return True

        def cancel():
            if self.project.IsRenderingInProgress.return_value:
                raise CancelledError('cancelled')

        self.project.StartRendering.side_effect = begin
        with TemporaryDirectory() as work, self.assertRaises(CancelledError):
            render_isolated_a1(self.project, self.timeline, work, self.guard, cancel=cancel)

        self.project.StopRendering.assert_called_once_with()
        self.project.DeleteRenderJob.assert_called_once_with('own')

    def test_failed_queue_cleanup_does_not_return_verified_audio(self):
        self.project.DeleteRenderJob.side_effect = None
        self.project.DeleteRenderJob.return_value = False

        with TemporaryDirectory() as work, self.assertRaises(IsolatedAudioRecoveryError):
            render_isolated_a1(self.project, self.timeline, work, self.guard)

    def test_post_isolation_gain_uses_measured_peak_and_speech_scope(self):
        level = dict(valid=True, true_peak_dbtp=-13.0, integrated_lkfs=-27.0)
        gain = voice_gain(level, 2.0, True)

        self.assertLessEqual(-13.0 + gain - 2.0, -2.5)
        self.assertGreaterEqual(-13.0 + gain - 2.0, -3)
        self.assertEqual(voice_gain(level, 2.0, False), 2.0)
        self.assertEqual(voice_gain(dict(valid=False), 2.0, True), 2.0)

    def test_post_isolation_takes_short_peak_and_saved_target_into_account(self):
        spike = dict(valid=True,true_peak_dbtp=0.1,integrated_lkfs=-29.0)
        self.assertLessEqual(.1+voice_gain(spike,0.,True),-2.5)
        old = dict(valid=True,true_peak_dbtp=-13.,integrated_lkfs=-27.)
        peak = -13.+voice_gain(old,0.,True,target=(-16.,-5.,-4.))
        self.assertTrue(-5.<=peak<=-4.)


if __name__ == '__main__':
    unittest.main()
