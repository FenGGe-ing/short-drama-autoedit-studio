"""Atomic status publication and Windows sharing conflicts. Only disposable local files."""
import errno
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from engine import score_workspace as sw
from engine.native.state import read, write


class StatusSharingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.client = sw.ScoreWorkspace(self.root, work_root=self.root)
        self.job = uuid4().hex
        self.work = self.root / self.job
        self.work.mkdir()
        self.path = self.work / "status.json"
        self.payload = {"job_id": self.job}
        self.running = dict(job_id=self.job, state="running", items=[
            dict(source_timeline_id="B", state="completed", result={"timeline_id": "copy-B"}),
            dict(source_timeline_id="A", state="running"),
        ])
        self.cancelled = dict(self.running, state="cancelled", items=[
            self.running["items"][0], dict(self.running["items"][1], state="cancelled")])
        write(self.work / "request.json", dict(self.payload, timeline_ids=["B", "A"]))
        write(self.path, self.running)

    def register(self):
        write(self.root / sw.ACTIVE_FILE, dict(self.payload, pid=os.getpid(),
                                               process_token=sw._live_process_token(os.getpid())))

    @unittest.skipUnless(os.name == "nt", "requires Windows sharing modes")
    def test_actual_crt_conflict_reopens_file_and_delivers_the_published_batch(self):
        import _winapi
        self.register()
        (self.work / sw.CANCEL_FILE).touch()
        (self.work / sw.LOG_FILE).write_bytes("首条已保存\n".encode("utf-8"))
        attempts = []

        def opening(path):
            if path == self.path:
                attempts.append(path)
                if len(attempts) == 1:
                    # Ask for DELETE access while allowing all sharing. A normal
                    # CRT read lacks FILE_SHARE_DELETE and cannot coexist with it.
                    handle = _winapi.CreateFile(str(path), 0x10000, 7, 0, _winapi.OPEN_EXISTING, 0x80, 0)
                    try:
                        return read(path)
                    finally:
                        _winapi.CloseHandle(handle)
                        write(path, self.cancelled)
            return read(path)

        with patch.object(sw, "read", side_effect=opening), patch.object(sw, "write") as repair:
            response = self.client.request("status", self.payload, None, None)
        repair.assert_not_called()
        self.assertTrue(response["ok"], response)
        self.assertTrue(response["busy"])
        self.assertEqual(response["active_job_id"], self.job)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(response["data"]["state"], "cancelled")
        self.assertEqual(response["data"]["items"], self.cancelled["items"])
        self.assertTrue(response["data"]["cancel_requested"])
        self.assertEqual(response["data"]["log_lines"], ["首条已保存"])

    @unittest.skipUnless(os.name == "nt", "Windows CRT and Win32 sharing errors")
    def test_poll_discovery_and_cancel_use_the_same_fresh_snapshot(self):
        self.register()
        for action, payload in (("poll", {}), ("cancel", self.payload)):
            with self.subTest(action=action):
                failures = [PermissionError(errno.EACCES, "CRT denied"),
                            *(OSError(0, "sharing", None, n) for n in (5, 32, 33))]

                def opening(path):
                    if path == self.path and failures:
                        raise failures.pop(0)
                    return read(path)

                with patch.object(sw, "read", side_effect=opening), patch("time.sleep") as sleep:
                    response = self.client.request(action, payload, None, None)
                self.assertTrue(response["ok"], response)
                self.assertEqual(sleep.call_count, 4)
                self.assertFalse(failures)
                self.assertEqual(response["data"]["items"], self.running["items"])
                self.assertEqual((self.work / sw.CANCEL_FILE).exists(), action == "cancel")
                self.assertEqual(read(self.path), self.running)

    @unittest.skipUnless(os.name == "nt", "Windows transient open")
    def test_cancel_does_not_touch_a_job_that_completed_during_collision(self):
        self.register()
        done = dict(self.running, state="completed", items=[
            self.running["items"][0], dict(self.running["items"][1], state="completed", result={"timeline_id": "copy-A"})])
        def opening(path):
            if path == self.path and read(path)["state"] == "running":
                write(path, done)
                raise PermissionError(errno.EACCES, "publication in progress")
            return read(path)
        with patch.object(sw, "read", side_effect=opening):
            response = self.client.request("cancel", self.payload, None, None)
        self.assertTrue(response["ok"], response)
        self.assertEqual(response["data"]["items"], done["items"])
        self.assertFalse(response["data"]["cancel_requested"])
        self.assertFalse((self.work / sw.CANCEL_FILE).exists())

    @unittest.skipUnless(os.name == "nt", "Windows transient open")
    def test_persistent_denial_is_bounded_and_never_reconciles_or_writes(self):
        failure = PermissionError(errno.EACCES, "permanent denial")
        original = self.path.read_bytes()
        with patch.object(sw, "read", side_effect=failure) as opening, patch("time.sleep") as sleep, \
                patch.object(sw, "write") as save:
            with self.assertRaises(PermissionError) as caught:
                self.client._stopped_status(self.work, "worker stopped")
        self.assertIs(caught.exception, failure)
        self.assertGreater(opening.call_count, 1)
        self.assertLessEqual(opening.call_count, 6)
        self.assertEqual(sleep.call_count, opening.call_count - 1)
        self.assertLessEqual(sum(c.args[0] for c in sleep.call_args_list), .16)
        save.assert_not_called()
        self.assertEqual(self.path.read_bytes(), original)

    def test_other_errors_and_non_windows_permission_failures_are_immediate(self):
        errors = [("posix", PermissionError(errno.EACCES, "access denied")),
                  ("nt", FileNotFoundError(errno.ENOENT, "missing")),
                  ("nt", PermissionError(errno.EPERM, "other permission error")),
                  ("nt", OSError(errno.EIO, "I/O failure"))]
        other = PermissionError(errno.EACCES, "different cause")
        other.winerror = 1314
        errors.append(("nt", other))
        for platform, error in errors:
            with self.subTest(platform=platform, error=error), \
                    patch.object(sw, "os", SimpleNamespace(name=platform)), \
                    patch.object(sw, "read", side_effect=error) as opening, patch("time.sleep") as sleep:
                with self.assertRaises(type(error)) as caught:
                    self.client._status(self.work)
                self.assertIs(caught.exception, error)
                opening.assert_called_once_with(self.path)
                sleep.assert_not_called()

    def test_damaged_json_foreign_identity_and_invalid_items_still_fail_immediately(self):
        for text, error in (("{", json.JSONDecodeError),
                            (json.dumps(dict(self.running, job_id="other")), RuntimeError),
                            (json.dumps(dict(self.running, items=[None])), RuntimeError)):
            self.path.write_text(text, encoding="utf-8")
            with self.subTest(text=text), patch.object(sw, "read", wraps=read) as opening, patch("time.sleep") as sleep:
                with self.assertRaises(error):
                    self.client._status(self.work)
                opening.assert_called_once_with(self.path)
                sleep.assert_not_called()
            self.assertEqual(self.path.read_text(encoding="utf-8"), text)

    @unittest.skipUnless(os.name == "nt", "Windows reader blocks replace")
    def test_atomic_writer_retains_old_document_until_reader_releases_handle(self):
        with self.path.open("rb") as handle:
            def release(_):
                try:
                    self.assertEqual(read(self.path), self.running)
                    pending, = self.work.glob("status.json.*.tmp")
                    self.assertEqual(read(pending), self.cancelled)
                finally:
                    handle.close()
            with patch("time.sleep", side_effect=release) as wait:
                write(self.path, self.cancelled)
        self.assertEqual(wait.call_count, 1)
        self.assertEqual(read(self.path), self.cancelled)
        self.assertEqual(list(self.work.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
