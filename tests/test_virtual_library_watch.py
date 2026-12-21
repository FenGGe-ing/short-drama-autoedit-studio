"""A real Windows notification smoke test plus portable callback boundary checks."""
from importlib.util import find_spec
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import virtual_library_watch as watch


class WatcherTests(unittest.TestCase):
    def test_file_vs_directory_filter_and_rename(self):
        paths = watch._paths
        root = Path("root")
        for name in ("log.txt", "index.sqlite-journal", "new.tmp"):
            event = SimpleNamespace(Name=name)
            self.assertEqual(paths(root, event, False), ())
            self.assertEqual(paths(root, event, True), (root / name,))
        event = SimpleNamespace(OldName="temp.tmp", Name="ok.WAV")
        self.assertEqual(paths(root, event, False), (root / "temp.tmp", root / "ok.WAV"))
        event = SimpleNamespace(OldName="old.mp3", Name="temp.tmp")
        self.assertEqual(paths(root, event, False), (root / "old.mp3", root / "temp.tmp"))

    def test_overflow_or_malformed_rename_reconciles_root(self):
        for name in ("", None, "../bad.wav", "/outside", "\x00"):
            self.assertEqual(watch._paths(Path("root"), SimpleNamespace(Name=name), True), (None,))
        self.assertEqual(watch._paths(Path("root"), SimpleNamespace(OldName=None, Name="new.wav"), False),
                         (None,))

    def test_close_twice_and_ignore_late_callback(self):
        sink = Mock(side_effect=RuntimeError("consumer closing"))
        subscription = watch._Subscription(sink)
        subscription._emit(None)
        subscription.close()
        subscription.close()
        subscription._emit(Path("late"))
        sink.assert_called_once_with(None)

    def test_inaccessible_root_or_missing_clr(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp).resolve()
            self.assertIsNone(watch.follow(folder / "missing", self.fail))
            with patch.dict(sys.modules, {"clr": None}):
                self.assertIsNone(watch.follow(folder, self.fail))

    @unittest.skipUnless(os.name == "nt" and find_spec("clr"), "requires Windows desktop runtime")
    def test_real_recursive_notifications(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        sub = folder / "中文目录"
        sub.mkdir()
        received = []
        cv = threading.Condition()

        def accept(path):
            with cv:
                received.append(path)
                cv.notify_all()

        def heard(*wanted):
            with cv:
                self.assertTrue(cv.wait_for(lambda: all(p in received for p in wanted), 3),
                                (wanted, list(received)))
                self.assertNotIn(None, received)
                self.assertNotIn(text, received)
                received.clear()

        with patch.object(os, "scandir", side_effect=AssertionError("must not enumerate")):
            listener = watch.follow(folder, accept)
            self.assertIsNotNone(listener)
            self.addCleanup(listener.close)
        audio = sub / "音效.WAV"
        text = sub / "ignore.txt"
        text.write_text("first")
        text.write_text("second")
        audio.write_bytes(b"before")
        heard(audio)
        # Use a second audio event as a per-handle barrier after Created / Changed.
        other = sub / "x.mp3"
        other.write_bytes(b"marker")
        heard(other)
        audio.write_bytes(b"edited")
        heard(audio)
        name = sub / "renamed.wav"
        audio.rename(name)
        heard(audio, name)
        temp = sub / "moved.tmp"
        name.rename(temp)
        heard(name, temp)
        temp.rename(name)
        heard(temp, name)
        name.unlink()
        heard(name)
        directory = sub / "音乐.v2"
        directory.mkdir()
        heard(directory)
        renamed = sub / "无后缀"
        directory.rename(renamed)
        heard(directory, renamed)
        renamed.rmdir()
        heard(renamed)
        listener.close()
        listener.close()
        with cv:
            received.clear()
            audio.write_bytes(b"after")
            self.assertFalse(cv.wait_for(lambda: bool(received), .15))


if __name__ == "__main__":
    unittest.main()
