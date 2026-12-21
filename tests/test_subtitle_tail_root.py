"""Offline media pool tests for the shared end-frame movie and its audio."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from subtitle_workspace_worker import WorkspaceActions


def entry(uid, name, path=None):
    item = Mock()
    item.GetUniqueId.return_value = uid
    item.GetName.return_value = name
    item.GetClipProperty.return_value = str(path) if path else ""
    item.GetClipList.return_value = []
    item.GetSubFolderList.return_value = []
    return item


def alias(uid, path, **overrides):
    clip = entry(uid, "尾帧.mov", path)
    props = {"File Path": str(path), "FPS": "25", "Frames": "55", "Start": "0", **overrides}
    clip.GetClipProperty.side_effect = lambda key=None: props if key is None else props.get(key)
    return clip


class SharedTailTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.bundled = directory / "tail_template.mov"
        self.custom = directory / "尾帧.mov"
        self.other = directory / "other" / "尾帧.mov"
        self.other.parent.mkdir()
        for path in self.bundled, self.custom, self.other:
            path.write_bytes(b"synthetic file for metadata tests")
        self.actions = WorkspaceActions(None, None, self.bundled)
        self.root = entry("root", "Master")
        self.episode = entry("e1", "1")
        self.legacy = entry("legacy", "尾帧")
        self.root.GetSubFolderList.return_value.extend([self.episode, self.legacy])
        self.pool = Mock()
        self.pool.GetRootFolder.return_value = self.root
        self.pool.GetCurrentFolder.return_value = self.episode
        self.pool.SetCurrentFolder.side_effect = self.select
        self.pool.ImportMedia.side_effect = self.import_media

    def select(self, folder):
        self.pool.GetCurrentFolder.return_value = folder
        return True

    def import_media(self, paths):
        self.assertIs(self.pool.GetCurrentFolder(), self.root)
        clip = entry("new", Path(paths[0]).name, paths[0])
        self.root.GetClipList().append(clip)
        return [clip]

    def tail(self, source=None):
        return self.actions._tail_media(self.pool, source)

    def tearDown(self):
        self.pool.AddSubFolder.assert_not_called()
        self.pool.MoveClips.assert_not_called()
        self.pool.DeleteClips.assert_not_called()

    def test_reuses_root_movie_across_episodes_and_ignores_unrelated_names(self):
        self.episode.GetClipList().append(entry("trap", "尾帧.mov", self.other))
        self.assertEqual(self.tail(), "new")
        self.assertIs(self.pool.GetCurrentFolder(), self.episode)
        self.select(entry("e2", "2"))
        self.assertEqual(self.tail(), "new")
        self.assertEqual(self.pool.GetCurrentFolder().GetName(), "2")
        self.pool.ImportMedia.assert_called_once_with([str(self.bundled)])

    def test_root_precedes_legacy_and_explicit_path_overrides_both(self):
        self.root.GetClipList().append(entry("rootMovie", "尾帧.mov", self.other))
        self.legacy.GetClipList().append(entry("old", "尾帧.mov", self.custom))
        self.assertEqual(self.tail(), "rootMovie")
        self.pool.SetCurrentFolder.assert_not_called()
        self.assertEqual(self.tail(self.custom), "new")
        self.assertEqual(self.tail(self.custom), "new")
        self.pool.ImportMedia.assert_called_once_with([str(self.custom)])
        self.assertEqual(self.legacy.GetClipList()[0].GetUniqueId(), "old")
        with self.assertRaisesRegex(RuntimeError, "明确指定"):
            self.tail()

    def test_legacy_movie_uses_same_file_in_root(self):
        self.legacy.GetClipList().append(entry("old", "尾帧.mov", self.custom))
        self.assertEqual(self.tail(), "new")
        self.assertEqual(self.tail(), "new")
        self.pool.ImportMedia.assert_called_once_with([str(self.custom)])

    def test_existing_root_item_with_renamed_display_uses_exact_path(self):
        self.root.GetClipList().append(entry("prior", "改名", self.custom))
        self.assertEqual(self.tail(self.custom), "prior")
        self.pool.ImportMedia.assert_not_called()
        self.root.GetClipList().append(entry("duplicate", "另一个", self.custom))
        with self.assertRaisesRegex(RuntimeError, "重复素材"):
            self.tail(self.custom)

    def test_drt_aliases_reuse_stable_id_for_automatic_and_manual_sources(self):
        items = self.root.GetClipList()
        items.extend([alias("z", self.custom), alias("a", self.custom, FPS="25.000")])
        self.assertEqual(self.tail(), "a")
        items.reverse()
        self.assertEqual(self.tail(), "a")
        self.assertEqual(self.tail(self.custom), "a")
        self.pool.ImportMedia.assert_not_called()

    def test_project_movie_with_matching_metadata_but_different_path_is_ambiguous(self):
        self.root.GetClipList().extend([alias("a", self.custom), alias("b", self.other)])
        with self.assertRaisesRegex(RuntimeError, "明确指定"):
            self.tail()
        self.pool.ImportMedia.assert_not_called()

    def test_drt_aliases_reject_unknown_invalid_or_conflicting_frame_properties(self):
        for changes in (dict(FPS="24"), dict(Frames="54"), dict(Start="1"), dict(Start=None),
                        dict(Start="-1"), dict(Frames=0), dict(FPS="NaN")):
            with self.subTest(changes=changes):
                self.root.GetClipList()[:] = [alias("a", self.custom), alias("b", self.custom, **changes)]
                for source in (None, self.custom):
                    with self.assertRaisesRegex(RuntimeError, "重复素材"):
                        self.tail(source)
        self.pool.ImportMedia.assert_not_called()

    def test_rejects_import_returning_only_a_nested_entry(self):
        old = entry("old", "尾帧.mov", self.custom)
        self.legacy.GetClipList().append(old)
        self.pool.ImportMedia.side_effect = lambda _: [old]
        with self.assertRaisesRegex(RuntimeError, "根目录"):
            self.tail()
        self.assertIs(self.pool.GetCurrentFolder(), self.episode)

    def test_rejects_wrong_source_with_the_same_basename(self):
        self.pool.ImportMedia.side_effect = lambda _: self.import_media([str(self.other)])
        with self.assertRaisesRegex(RuntimeError, "根目录"):
            self.tail(self.custom)
        self.assertIs(self.pool.GetCurrentFolder(), self.episode)

    def test_does_not_override_user_selection_during_import(self):
        def switch(paths):
            imported = self.import_media(paths)
            self.select(self.legacy)
            return imported
        self.pool.ImportMedia.side_effect = switch
        self.assertEqual(self.tail(), "new")
        self.assertIs(self.pool.GetCurrentFolder(), self.legacy)

    def test_refuses_to_import_without_confirmation_of_selection(self):
        self.pool.SetCurrentFolder.side_effect = lambda _: True
        with self.assertRaisesRegex(RuntimeError, "切换"):
            self.tail()
        self.pool.ImportMedia.assert_not_called()


if __name__ == "__main__":
    unittest.main()
