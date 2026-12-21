"""In-memory Resolve media-pool doubles; no SDK session and no media decode."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE/'resolve_components'/'scripts')]
from score_bins import ScoreBins
from score_timeline import UnsafeScoreEdit


def media(uid, path=''):
    clip = Mock()
    clip.GetUniqueId.return_value = uid
    props = {'File Path': path, 'Type': 'Audio', 'FPS': '25', 'Duration': '00:00:02:00'}
    clip.GetClipProperty.side_effect = lambda key=None: props[key] if key else props
    return clip


def timeline(uid):
    item = Mock()
    item.GetUniqueId.return_value = uid
    item.GetMediaPoolItem.return_value = media('pool-' + uid)
    return item


class Pool:
    def __init__(self):
        self.root = media('root')
        self.root.GetSubFolderList.return_value = []
        self.root.GetClipList.return_value = []
        self.current = self.AddSubFolder(self.root, '原始素材')
        self.moved = []

    def GetRootFolder(self):
        return self.root

    def GetCurrentFolder(self):
        return self.current

    def SetCurrentFolder(self, folder):
        self.current = folder
        return True

    def AddSubFolder(self, parent, name):
        folder = media(parent.GetUniqueId() + '/' + name + str(len(parent.GetSubFolderList())))
        folder.GetName.return_value = name
        folder.GetSubFolderList.return_value = []
        folder.GetClipList.return_value = []
        parent.GetSubFolderList().append(folder)
        return folder

    def ImportMedia(self, paths):
        items = [media(self.current.GetUniqueId() + '/pool-' + p, p) for p in paths]
        self.current.GetClipList().extend(items)
        return items

    def MoveClips(self, items, destination):
        self.moved.extend(items)
        for item in items:
            self.root.GetClipList().remove(item)
            destination.GetClipList().append(item)
        return True


class ScoreBinTests(unittest.TestCase):
    def setUp(self):
        self.pool = Pool()
        self.original = self.pool.current
        self.source = timeline('source')
        self.source.GetName.return_value = '尾帧_字幕_1'
        self.original.GetClipList().append(self.source.GetMediaPoolItem())
        self.draft = timeline('draft')
        self.pool.root.GetClipList().append(self.draft.GetMediaPoolItem())
        self.guard = Mock()
        duration = patch('music_score.source_duration', return_value=2)
        duration.start()
        self.addCleanup(duration.stop)
        self.job = {'ffprobe': 'fixture'}

    def bins(self):
        return ScoreBins(self.pool, self.source, self.draft, self.guard)

    def test_audio_is_grouped_by_episode_and_existing_user_media_stays_put(self):
        old = str(Path('音效/复用.wav').resolve())
        new = str(Path('歌曲/新曲.mp3').resolve())
        kept = media('prior', old)
        self.original.GetClipList().append(kept)
        bins = self.bins()
        sources, _ = bins.import_sources([old, new], self.job)
        self.assertIs(self.pool.current, self.original)
        self.assertNotIn(kept, sources.values())
        self.assertEqual(self.original.GetClipList(), [self.source.GetMediaPoolItem(), kept])
        audio = self.pool.root.GetSubFolderList()[1]
        self.assertEqual(audio.GetName(), '1')
        self.assertCountEqual([i.GetClipProperty('File Path') for i in audio.GetClipList()], [old, new])
        bins.archive(self.draft)
        destination = self.pool.root.GetSubFolderList()[2]
        self.assertEqual(destination.GetName(), '配乐音效')
        self.assertEqual(destination.GetSubFolderList(), [])
        self.assertEqual(self.pool.moved, [self.draft.GetMediaPoolItem()])
        self.assertEqual(destination.GetClipList(), self.pool.moved)
        self.assertIs(self.pool.current, self.original)

    def test_reuse_only_from_the_target_episode_not_siblings_or_descendants(self):
        path = str(Path('复用.wav').resolve())
        first = self.pool.AddSubFolder(self.pool.root, '1')
        nested = self.pool.AddSubFolder(first, '其他')
        nested.GetClipList().append(media('user', path))
        same = self.bins()
        same.import_sources([path], self.job)
        self.assertIs(same.audio, first)
        self.assertEqual(len(first.GetClipList()), 1)
        with patch.object(self.pool, 'ImportMedia', side_effect=AssertionError('duplicate')):
            again = self.bins()
            again.import_sources([path, path], self.job)
            self.assertEqual(again.audio_ids, same.audio_ids)
        self.source.GetName.return_value = '音效_2-1_配乐音效_02'
        second = self.bins()
        second.import_sources([path], self.job)
        self.assertEqual(second.audio.GetName(), '2')
        self.assertNotEqual(second.audio_ids, same.audio_ids)
        self.assertEqual(len(first.GetClipList()), 1)
        self.assertEqual(len(nested.GetClipList()), 1)
        self.assertEqual(len(second.audio.GetClipList()), 1)
        self.assertFalse(self.pool.moved)

    def test_segment_and_version_names_keep_the_base_episode_bin(self):
        for name, episode in (('1', '1'), ('1-1', '1'), ('1-2', '1'),
                              ('2', '2'), ('2-1', '2')):
            with self.subTest(name=name):
                self.source.GetName.return_value = name
                bins = self.bins()
                bins.import_sources([name + '.wav'], self.job)
                self.assertEqual(bins.audio.GetName(), episode)

    def test_reused_source_is_verified_again_after_save(self):
        path = str(Path('音效.wav').resolve())
        folder = self.pool.AddSubFolder(self.pool.root, '1')
        kept = media('first', path)
        folder.GetClipList().append(kept)
        bins = self.bins()
        sources, _ = bins.import_sources([path], self.job)
        self.assertIn(kept, sources.values())
        bins.archive(self.draft)
        folder.GetClipList().clear()
        with self.assertRaisesRegex(RuntimeError, '分集媒体夹'):
            bins.verify(self.draft)

    def test_unrecognized_source_cannot_improvise_or_select_a_bin(self):
        self.source.GetName.return_value = '第1集和第2集'
        with self.assertRaisesRegex(RuntimeError, '集数'):
            self.bins().import_sources(['音效.wav'], self.job)
        self.assertEqual(self.pool.root.GetSubFolderList(), [self.original])
        self.assertFalse(self.pool.moved)

    def test_three_results_reuse_one_root_folder_without_empty_audio_children(self):
        nested = self.pool.AddSubFolder(self.original, '配乐音效')
        for label in ('music', 'sfx', 'both'):
            self.draft = timeline(label)
            self.pool.root.GetClipList().append(self.draft.GetMediaPoolItem())
            bins = self.bins()
            self.assertEqual(bins.import_sources([], self.job), ({}, {}))
            bins.archive(self.draft)
            bins.archive(self.draft)
        self.assertEqual(len(self.pool.root.GetSubFolderList()), 2)
        self.assertEqual(nested.GetClipList(), [])
        self.assertEqual(bins.destination.GetSubFolderList(), [])
        self.assertEqual([i.GetUniqueId() for i in bins.destination.GetClipList()],
                         ['pool-music', 'pool-sfx', 'pool-both'])

    def test_archive_preserves_selection_on_success_failure_and_manual_switch(self):
        other = self.pool.AddSubFolder(self.pool.root, '手动选中')
        move = self.pool.MoveClips
        bins = self.bins()
        def failed(items, target):
            self.pool.SetCurrentFolder(target)
            return False
        with patch.object(self.pool, 'MoveClips', failed), self.assertRaisesRegex(RuntimeError, '无法将副本'):
            bins.archive(self.draft)
        self.assertIs(self.pool.current, self.original)
        for manual in (False, True):
            if manual:
                self.draft = timeline('manual')
                self.pool.root.GetClipList().append(self.draft.GetMediaPoolItem())
                bins = self.bins()
            def moved(items, target):
                self.pool.SetCurrentFolder(other if manual else target)
                return move(items, target)
            with patch.object(self.pool, 'MoveClips', moved):
                bins.archive(self.draft)
            self.assertIs(self.pool.current, other if manual else self.original)

    def test_ambiguous_results_and_episode_bins_stop_without_moving(self):
        self.pool.AddSubFolder(self.pool.root, '配乐音效')
        self.pool.AddSubFolder(self.pool.root, '1')
        self.pool.AddSubFolder(self.pool.root, '1')
        with self.assertRaisesRegex(RuntimeError, '多个同名'):
            self.bins().import_sources(['song.wav'], self.job)
        self.pool.AddSubFolder(self.pool.root, '配乐音效')
        with self.assertRaisesRegex(RuntimeError, '多个同名'):
            self.bins()
        self.assertIs(self.pool.current, self.original)
        self.assertFalse(self.pool.moved)

    def test_original_media_item_or_folder_replacement_cannot_be_moved(self):
        destination = self.pool.AddSubFolder(self.pool.root, '配乐音效')
        bins = self.bins()
        self.pool.root.GetSubFolderList().remove(destination)
        other = self.pool.AddSubFolder(self.pool.root, '配乐音效')
        other.GetUniqueId.return_value = 'other'
        with self.assertRaisesRegex(UnsafeScoreEdit, '位置发生变化'):
            bins.archive(self.draft)
        self.draft.GetMediaPoolItem.return_value = self.source.GetMediaPoolItem()
        with self.assertRaisesRegex(RuntimeError, '身份相同'):
            self.bins()
        self.assertFalse(self.pool.moved)

    def test_import_error_restores_folder_but_manual_selection_is_never_overridden(self):
        for user_change in (False, True):
            with self.subTest(user_change=user_change):
                self.pool.current = self.original
                def fail(paths):
                    if user_change:
                        self.pool.current = self.pool.root
                    raise ValueError('offline')
                self.pool.ImportMedia = fail
                with self.assertRaisesRegex(ValueError, 'offline'):
                    self.bins().import_sources(['bad.wav'], self.job)
                self.assertIs(self.pool.current, self.pool.root if user_change else self.original)

    def test_unverified_audio_is_never_moved_from_another_folder(self):
        existing = media('foreign', 'song.wav')
        self.original.GetClipList().append(existing)
        self.pool.ImportMedia = lambda *_: [existing]
        with self.assertRaisesRegex(RuntimeError, '媒体夹'):
            self.bins().import_sources(['song.wav'], self.job)
        self.assertFalse(self.pool.moved)
        self.assertIs(self.pool.current, self.original)
        self.assertIn(existing, self.original.GetClipList())

    def test_saved_audio_membership_checked_by_id(self):
        bins = self.bins()
        bins.import_sources(['song.wav'], self.job)
        bins.archive(self.draft)
        bins.audio.GetClipList.return_value = [media('different', 'song.wav')]
        with self.assertRaisesRegex(RuntimeError, '分集媒体夹'):
            bins.verify(self.draft)
