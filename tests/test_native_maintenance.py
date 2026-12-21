"""Offline regressions for Resolve appends. All SDK objects are in-memory doubles."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from . import test_append_source_edges as fixture
else:
    import test_append_source_edges as fixture
from native import state


class ClipWriteTests(unittest.TestCase):
    def setUp(self):
        self.row = fixture.make_row()
        self.media = fixture.SourceMedia(self.row)
        self.first = fixture.SourceItem(self.row, self.media, 72, 648)
        self.first.length -= 1
        self.good = fixture.SourceItem(self.row, self.media, 72, 649)
        self.timeline = fixture.SourceTimeline()
        self.pool = fixture.SourcePool(self.timeline, self.first, self.good)

    def append(self):
        return fixture.clips.append(self.timeline, self.pool, self.media, self.row, self.media.facts())

    def test_short_append_requires_actual_removal_before_retry(self):
        self.timeline.DeleteClips = Mock(return_value=True)  # succeeded but the item is still live
        with self.assertRaisesRegex(RuntimeError, '未撤回'):
            self.append()
        self.assertEqual(len(self.pool.requests), 1)
        self.assertEqual(self.timeline.items, [self.first])

    def test_wrong_clip_cannot_be_deleted_as_a_rounding_probe(self):
        self.first.offset += 30
        with self.assertRaises(RuntimeError):
            self.append()
        self.assertEqual(self.timeline.deleted, [])
        self.assertEqual(len(self.pool.requests), 1)

    def test_replaced_handle_at_the_same_cut_is_left_untouched(self):
        self.first.GetUniqueId = lambda: 'appended'
        self.good.GetUniqueId = lambda: 'replacement'
        self.timeline.GetItemListInTrack = Mock(side_effect=[[], [self.good]])
        with self.assertRaisesRegex(RuntimeError, '身份发生变化'):
            self.append()
        self.assertEqual(self.timeline.deleted, [])
        self.assertEqual(len(self.pool.requests), 1)

    def test_multiple_results_cannot_be_deleted_as_one_probe(self):
        self.pool.AppendToTimeline = Mock(return_value=[self.first, self.good])
        self.timeline.DeleteClips = Mock(return_value=True)
        with self.assertRaises(RuntimeError):
            self.append()
        self.timeline.DeleteClips.assert_not_called()
        self.pool.AppendToTimeline.assert_called_once()

    def test_ordinary_source_rejects_reverse_or_frozen_playback(self):
        # No special mixed-rate EOF rule applies to an interior same-rate cut.
        row = fixture.make_row(first=20, stop=45, duration=25, fps=25)
        media = fixture.SourceMedia(row, high=100)
        item = fixture.SourceItem(row, media, 20, 44)
        fixture.clips.validate(item, self.timeline, row, media.facts())
        for setting in ('Reverse', 'FreezeFrame'):
            item.speed = {'Percentage': 100, setting: True}
            with self.subTest(setting=setting), self.assertRaises(RuntimeError):
                fixture.clips.validate(item, self.timeline, row, media.facts())

    def test_subtitle_import_rechecks_destination_after_media_import(self):
        project = fixture.Project()
        destination = project.active
        other = fixture.Edit(destination.GetName())
        other.GetUniqueId = lambda: 'different-id'
        pool = Mock()
        def switched(_):
            project.SetCurrentTimeline(other)
            return [Mock()]
        pool.ImportMedia.side_effect = switched
        def guard():
            fixture.timeline._guard_destination(project, destination.GetUniqueId(), lambda: None)
        subtitles = [dict(start=0, end=25, text='对白')]
        with TemporaryDirectory() as work, self.assertRaisesRegex(RuntimeError, '时间线已切换'):
            fixture.clips.subtitle_import(pool, destination, subtitles, Path(work), guard=guard)
        pool.AppendToTimeline.assert_not_called()


class ProjectWriteTests(unittest.TestCase):
    def setUp(self):
        self.offline = fixture.AppendSourceEdges()
        self.addCleanup(self.offline.doCleanups)
        self.offline.setUp()
        self.project = self.offline.project

    def test_failed_initial_inventory_restores_the_original_timeline(self):
        other = fixture.Edit('另一条时间线')
        self.project.timelines.append(other)
        other.GetSettings = Mock(side_effect=RuntimeError('读取失败'))
        with self.assertRaisesRegex(RuntimeError, '读取失败'):
            self.offline.run_append()
        self.assertIs(self.project.active, self.project.original)
        self.assertEqual(self.offline.saves, [])
        self.assertEqual(self.offline.exports, [])

    def test_matching_name_alone_does_not_authorize_new_project_rollback(self):
        before = [self.project.original.GetUniqueId()]
        extra = fixture.Edit('15')
        self.project.timelines.append(extra)
        self.project.DeleteTimelines = Mock(return_value=True)
        with self.assertRaises(RuntimeError):
            fixture.native_export._recover_episode(
                self.offline, self.project.GetUniqueId(), self.project.GetName(), '15', before)
        self.project.DeleteTimelines.assert_not_called()
        self.assertEqual(self.offline.saves, [])

    def retry_new_project(self, build):
        native = fixture.native_export
        job = dict(self.offline.job, project_mode='new', title='离线')
        job['_selected_templates'] = dict(style_sha256='offline')
        work = self.offline.work
        journal = work/'resolve/新工程制作记录.json'
        if not journal.exists():
            journal.parent.mkdir(parents=True)
            fixture.write(journal, dict(
                task_id=job['id'], project_name=self.project.GetName(), project_uid=self.project.GetUniqueId(),
                drp=str(self.offline.root/'artifacts/test.drp'), episodes={}))
        self.offline.LoadProject = lambda _: self.project
        def roundtrip(app, manager, project, path, *args, **kwargs):
            path.write_bytes(b'fake DRP')
            return project
        with patch.object(native, 'original_project', return_value=dict(name=None)), \
                patch.object(native, 'restore'), patch.object(fixture.timeline, 'build', build), \
                patch.object(native, '_roundtrip', roundtrip):
            return native.export_batch(job, work, [dict(job=dict(episode='15'), plan={}, work=work/'15')])

    def test_retry_rolls_back_only_the_failed_import_and_reuses_the_verified_cut(self):
        self.project.timelines.clear()
        self.project.active = None
        attempts = []
        def build(app, manager, project, job, work, *args):
            item = fixture.Edit(job['episode'])
            attempts.append(item)
            item.GetUniqueId = Mock(return_value=f'timeline-{len(attempts)}')
            project.timelines.append(item)
            project.SetCurrentTimeline(item)
            job['_native_register']('timeline', item)
            if len(attempts) == 1:
                raise RuntimeError('无法导入媒体 offline')
            fixture.write(work/'模板核对.json', {})
            fixture.write(work/'复核标记.json', {})
            return project, item, state.snapshot(project, item)
        def remove(items):
            self.assertEqual(items, [attempts[0]])
            self.project.timelines.remove(items[0])
            self.project.active = None
            return True
        self.project.DeleteTimelines = Mock(side_effect=remove)
        self.assertTrue(self.retry_new_project(build)['episodes'][0]['retryable'])
        self.assertEqual(self.project.timelines, [])
        saved = self.retry_new_project(build)['episodes'][0]['binding']
        self.assertEqual(saved['timeline_uid'], 'timeline-2')
        self.assertEqual(self.retry_new_project(build)['episodes'][0]['binding'], saved)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(self.project.timelines, [attempts[1]])
        self.project.DeleteTimelines.assert_called_once()

    def test_new_project_retry_stops_before_appending_to_an_unregistered_timeline(self):
        self.project.original.name = '15'
        build = Mock()
        with self.assertRaisesRegex(RuntimeError, '未登记'):
            self.retry_new_project(build)
        build.assert_not_called()
        self.assertEqual(self.offline.saves, [])

    def test_combined_preflight_uses_one_inventory(self):
        other = fixture.Edit('第12-16集')
        self.project.timelines.append(other)
        with patch.object(self.project, 'GetTimelineByIndex', wraps=self.project.GetTimelineByIndex) as get_item, \
                patch.object(other, 'GetName', wraps=other.GetName) as get_name:
            report = fixture.append_project.preflight(self.offline.app, self.offline.job, ['12', '14'])
        self.assertEqual(set(report['requested_existing']), {'12', '14'})
        self.assertEqual(get_item.call_count, len(self.project.timelines))
        get_name.assert_called_once()

    def test_snapshot_reads_one_time_base_without_loading_media_for_subtitles(self):
        timeline = fixture.Edit('15')
        captions = [SimpleNamespace(GetName=lambda: '对白', GetStart=lambda: 90005, GetEnd=lambda: 90010,
                                    GetClipEnabled=lambda: True, GetMediaPoolItem=Mock()) for _ in range(80)]
        timeline.GetStartFrame = Mock(return_value=90000)
        timeline.GetItemListInTrack = lambda kind, index: captions if kind == 'subtitle' else []
        result = state.snapshot(self.project, timeline)
        self.assertEqual(result['tracks'][-1]['items'][0], dict(name='对白', start=5, end=10, enabled=True))
        self.assertEqual(result['duration'], 600)
        self.assertLessEqual(timeline.GetStartFrame.call_count, 3)  # Edit.GetEndFrame also reads the start
        for item in captions:
            item.GetMediaPoolItem.assert_not_called()

    def test_used_picture_and_caption_tracks_must_remain_visible(self):
        timeline = fixture.Edit('15')
        item = Mock()
        item.GetStart.return_value, item.GetEnd.return_value = 90000, 90025
        for kind in ('video', 'subtitle'):
            timeline.GetItemListInTrack = lambda k, i: [item] if k == kind else []
            timeline.GetIsTrackEnabled = lambda k, i: k != kind
            with self.subTest(kind=kind), self.assertRaisesRegex(RuntimeError, '轨道未启用'):
                state.snapshot(self.project, timeline)

    def test_changing_start_during_readback_invalidates_the_whole_snapshot(self):
        timeline = fixture.Edit('15')
        timeline.GetStartFrame = Mock(side_effect=[90000, 90001])
        timeline.GetEndFrame = Mock(return_value=90100)
        with self.assertRaisesRegex(RuntimeError, '时间线起点发生变化'):
            state.snapshot(self.project, timeline)


if __name__ == '__main__':
    unittest.main()
