"""Exercise caption selection with fake timelines and a temporary script."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from subtitle_episode_match import EpisodeIndex
from subtitle_proofread import proofread


class ProofreadTrackTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.script = self.work / '剧本.txt'
        self.script.write_text('第7集\n甲：我们马上出发\n乙：记得带上雨伞\n', encoding='utf-8')
        self.manager, self.project, self.timeline = Mock(), Mock(), Mock()
        self.manager.GetCurrentProject.return_value = self.project
        self.project.GetUniqueId.return_value = 'project'
        self.project.GetCurrentTimeline.return_value = self.timeline
        self.project.IsRenderingInProgress.return_value = False
        self.timeline.GetName.return_value = 'timeline'
        self.timeline.GetUniqueId.return_value = 'uid'
        self.timeline.GetIsTrackEnabled.return_value = True
        self.timeline.GetTrackCount.return_value = 2
        self.tracks = [
            dict(kind='subtitle', index=1, enabled=True, items=[
                dict(text='历史版本', enabled=False, start=0, end=15)]),
            dict(kind='subtitle', index=2, enabled=True, items=[
                dict(text='我们马上出发', enabled=True, start=0, end=25),
                dict(text='停用的字幕', enabled=False, start=25, end=35),
                dict(text='记得带上雨伞', enabled=True, start=35, end=60)])]

    def test_episode_match_ignores_tracks_with_no_enabled_captions(self):
        def items(kind, track):
            return [Mock(**{'GetName.return_value': row['text'], 'GetClipEnabled.return_value': row['enabled']})
                    for row in self.tracks[track - 1]['items']]
        self.timeline.GetItemListInTrack.side_effect = items
        index = EpisodeIndex(self.script)
        self.assertEqual(index.timeline(self.project, self.timeline)['script_episode'], '7')
        self.assertEqual(index.timeline(self.project, self.timeline, 1)['script_episode'], '')
        self.tracks[0]['items'][0]['enabled'] = True
        self.assertEqual(index.timeline(self.project, self.timeline)['script_episode'], '')

    def run_proofread(self, selections):
        state = dict(start_frame=0, settings=dict(timelineFrameRate=25), tracks=self.tracks)
        request = dict(source='current', script=str(self.script), subtitle_tracks=selections)
        with patch('subtitle_proofread.live_snapshot', return_value=state):
            report = proofread(self.manager, self.project, [('7', self.timeline)], request, self.work, Mock())
        self.timeline.Export.assert_not_called()
        return report['episodes'][0]

    def test_automatic_selection_exports_only_enabled_cues(self):
        row = self.run_proofread({})
        self.assertEqual(row['status'], 'complete', row['issues'])
        self.assertEqual(row['track'], 2)
        text = Path(row['srt']).read_text(encoding='utf-8-sig')
        self.assertIn('我们马上出发', text)
        self.assertIn('记得带上雨伞', text)
        self.assertNotIn('停用的字幕', text)

    def test_explicit_selection_with_no_enabled_captions_does_not_write_empty_srt(self):
        row = self.run_proofread({'uid': 1})
        self.assertEqual(row['status'], 'partial')
        self.assertNotIn('srt', row)


if __name__ == '__main__':
    unittest.main()
