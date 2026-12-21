"""Small isolated fixtures for local virtual-library IO, without media decoders."""

from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from engine import virtual_library_scan as scan


class VirtualLibraryScanTests(unittest.TestCase):
    def setUp(self):
        area = APP / ".validation/virtual-library/scan"
        area.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=area)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "混合目录"
        self.root.mkdir()

    def add(self, relative, content=b"test audio bytes"):
        path = self.root / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
        return path

    def test_recursive_mixed_files_and_excluded_subtree(self):
        expected = {self.add("一层/二层/%d%s" % (index, ext.upper()))
                    for index, ext in enumerate(sorted(scan.SUPPORTED_EXTENSIONS))}
        expected.add(self.add("短剧.wav"))
        self.add("只有文本.mp3.txt")
        excluded = self.add("数据/虚拟素材库/缓存.wav").parent
        self.assertIsInstance(scan.SUPPORTED_EXTENSIONS, frozenset)
        self.assertTrue({".wav", ".wave", ".mp3", ".m4a", ".aac", ".aif", ".aiff", ".flac",
                         ".ogg", ".wma", ".mp4"} <= scan.SUPPORTED_EXTENSIONS)
        self.assertEqual(set(scan.iter_audio_files(self.root, exclude=(excluded,))), expected)
        self.assertEqual(list(scan.iter_audio_files(excluded, exclude=(self.root,))), [])

    def test_invalid_roots_and_paths_are_refused_before_read(self):
        ordinary = self.add("one.wav")
        outside = self.root.parent / "outside.wav"
        outside.write_bytes(b"outside")
        self.assertEqual(scan.normalize_root(self.root), self.root)
        for invalid in (self.root / ".." / self.root.name, Path(self.root.anchor), Path("relative"),
                        ordinary, self.root / "missing", self.root / "nul\0"):
            with self.subTest(path=str(invalid)), self.assertRaises(OSError):
                scan.normalize_root(invalid)
        for invalid in (outside, self.root / ".." / outside.name, self.root, Path("one.wav"),
                        self.root / "absent.wav"):
            with self.subTest(path=str(invalid)), self.assertRaises(OSError):
                scan.file_stamp(invalid, self.root)
        with self.assertRaises(OSError):
            scan.hash_file(self.root)

    @unittest.skipUnless(os.name == "nt", "Windows path restrictions")
    def test_device_unc_streams_and_dot_aliases_are_never_opened(self):
        mixed = self.root / "MyMusic"
        mixed.mkdir()
        self.assertEqual(str(scan.normalize_root(Path(str(mixed).lower()))), str(mixed))
        paths = (Path(r"\\remote\share\music"), Path(r"\\.\C:\music"), Path(r"\\?\C:\music"),
                 self.root / "NUL.wav", self.root / "AUX", self.root / "CONIN$",
                 self.root / "COM1 .wav", self.root / "LPT²", self.root / ".. " / "track.wav",
                 self.root / "real.wav:other.mp3", self.root / "audio.")
        with patch.object(scan, "_check_directories", side_effect=AssertionError("IO on unsafe path")):
            for invalid in paths:
                with self.subTest(path=str(invalid)), self.assertRaises(OSError):
                    scan.normalize_root(invalid)
                with self.subTest(path=str(invalid)), self.assertRaises(OSError):
                    scan.hash_file(invalid)

    def test_junction_escape_and_cycle_are_skipped(self):
        target = self.root.parent / "outside"
        target.mkdir()
        (target / "song.wav").write_bytes(b"secret")
        link, cycle = self.root / "alias", self.root / "loop"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
            _winapi.CreateJunction(str(self.root), str(cycle))
        else:
            link.symlink_to(target, target_is_directory=True)
            cycle.symlink_to(self.root, target_is_directory=True)
            (self.root / "file-link.wav").symlink_to(target / "song.wav")
        safe = self.add("inside.mp3")
        self.assertEqual(list(scan.iter_audio_files(self.root)), [safe])
        with self.assertRaises(OSError):
            scan.normalize_root(link)
        with self.assertRaises(OSError):
            scan.file_stamp(link / "song.wav", self.root)
        with self.assertRaises(OSError):
            scan.hash_file(link / "song.wav")

    def test_incomplete_tree_is_reported(self):
        self.add("first.wav")
        locked = self.add("nested/locked.wav").parent
        scandir = os.scandir

        def fail(directory):
            if directory == locked:
                raise PermissionError("locked")
            return scandir(directory)

        with patch.object(scan.os, "scandir", side_effect=fail):
            with self.assertRaisesRegex(PermissionError, "locked"):
                list(scan.iter_audio_files(self.root))

    def test_full_hash_stable_stamp_and_changed_content(self):
        content = b"x" * (2 * 1024 * 1024) + b"a"
        path = self.add("音频.wav", content)
        info = path.stat()
        old = scan.file_stamp(path, self.root)
        self.assertEqual(scan.hash_file(path), sha256(content).hexdigest())
        self.assertEqual(scan.file_stamp(path, self.root), old)
        self.assertEqual(path.read_bytes(), content)
        changed = content[:-1] + b"b"
        path.write_bytes(changed)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assertEqual(path.stat().st_size, info.st_size)
        self.assertEqual(path.stat().st_mtime_ns, info.st_mtime_ns)
        self.assertNotEqual(scan.file_stamp(path, self.root), old)
        self.assertEqual(scan.hash_file(path), sha256(changed).hexdigest())

    def test_cancel_before_or_during_work_and_change_during_hash(self):
        path = self.add("two.wav", b"1" * 2_000_000)
        with self.assertRaises(InterruptedError):
            list(scan.iter_audio_files(self.root, cancel=lambda: True))
        decisions = iter([False, False, True])
        with self.assertRaises(InterruptedError):
            list(scan.iter_audio_files(self.root, cancel=lambda: next(decisions)))
        decisions = iter([False, False, True])
        with self.assertRaises(InterruptedError):
            scan.hash_file(path, cancel=lambda: next(decisions))
        ticks = iter(range(10))

        def change():
            if next(ticks) == 2:
                with path.open("ab") as stream:
                    stream.write(b"changed")
            return False

        with self.assertRaisesRegex(OSError, "发生变化"):
            scan.hash_file(path, cancel=change)

    def test_only_explicit_role_hints_and_fixed_categories(self):
        for rel, expected in (
            ("01_音乐/孤独/夜色.mp3", ("music", "")),
            ("02_音效/梦幻叮.wav", ("sfx", "提示音")),
            ("MUSIC/钢琴/练习.flac", ("music", "钢琴")),
            ("misc/SFX_Impact_002.ogg", ("sfx", "重音")),
            ("音乐音效/未分类.wav", ("unknown", "")),
            ("孤独/伤心.mp3", ("unknown", "")),
            ("music/音效/脚步.wav", ("sfx", "脚步")),
        ):
            with self.subTest(rel=rel):
                self.assertEqual(scan.text_hint(self.root / rel, self.root), expected)
        # An ancestor outside the selected subtree is not evidence.
        child = self.root / "音乐" / "专辑"
        self.assertEqual(scan.text_hint(child / "未标注.wav", child), ("unknown", ""))


if __name__ == "__main__":
    unittest.main()
