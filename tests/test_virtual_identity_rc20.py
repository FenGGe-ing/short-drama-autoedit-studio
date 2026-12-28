"""Local synthetic NTFS files exercise both admission and the independent write proof."""
from hashlib import sha256
import hashlib
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import library_selection as selection
import virtual_library as library
import virtual_library_scan as scan


@unittest.skipUnless(os.name == 'nt', 'Windows ChangeTime and file sharing')
class CandidateIdentityTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.home / '素材'
        self.root.mkdir()
        self.path = self.root / '原件.mp3'
        self.data = b'a' * (1024 * 1024) + b'last'
        self.path.write_bytes(self.data)
        self.stamp = scan.file_stamp(self.path, self.root)
        self.digest = sha256(self.data).hexdigest()
        self.canonical = sha256(b'equivalent recording').hexdigest()
        with library.store.writer(self.home) as db, db:
            db.execute('UPDATE settings SET enabled=1')
            db.execute("INSERT INTO roots(path,role,online) VALUES (?,'music',1)", (str(self.root),))
            db.execute('INSERT INTO published VALUES (?,?,?,?,?,?,?,?)',
                       (str(self.path), str(self.root), self.stamp, self.digest,
                        self.canonical, 'music', 'manual', '日常'))

    def candidates(self):
        return selection.local_candidates(self.home, 'music')

    def touch_attributes(self):
        import ctypes
        attrs = self.path.stat().st_file_attributes
        before = scan.file_stamp(self.path, self.root)
        for _ in range(10):
            self.assertTrue(ctypes.windll.kernel32.SetFileAttributesW(
                str(self.path), attrs ^ stat.FILE_ATTRIBUTE_HIDDEN))
            self.assertTrue(ctypes.windll.kernel32.SetFileAttributesW(str(self.path), attrs))
            live = scan.file_stamp(self.path, self.root)
            if live != before:
                break
        self.assertEqual(before.split(':')[:-1], live.split(':')[:-1])
        self.assertGreater(int(live.split(':')[-1]), int(before.split(':')[-1]))
        return live

    def replace_last_byte(self):
        info = self.path.stat()
        self.path.write_bytes(self.data[:-1] + b'X')
        os.utime(self.path, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assertEqual(self.path.stat().st_size, info.st_size)
        self.assertEqual(self.path.stat().st_mtime_ns, info.st_mtime_ns)

    def test_metadata_change_requires_full_file_without_republishing(self):
        with patch.object(os, 'read', side_effect=AssertionError('unchanged file read')):
            initial = self.candidates()
        self.assertEqual(initial, [dict(path=str(self.path), category='日常', sha256=self.digest,
                                        canonical_sha256=self.canonical)])
        live = self.touch_attributes()
        with patch.object(hashlib, 'sha256', wraps=sha256) as digest:
            self.assertEqual(self.candidates(), initial)
            self.assertEqual(self.candidates(), initial)
            self.assertEqual(digest.call_count, 2)
        with library.store.reader(self.home) as db:
            self.assertEqual(db.execute('SELECT stamp FROM published').fetchone()[0], self.stamp)
        self.assertEqual(scan.file_stamp(self.path, self.root), live)
        self.replace_last_byte()
        # An equivalent recording ID never authorizes a different original.
        with library.store.writer(self.home) as db, db:
            db.execute('UPDATE published SET canonical=?', (sha256(self.path.read_bytes()).hexdigest(),))
        self.assertEqual(self.candidates(), [])

    def test_only_a_forward_change_to_the_last_v1_field_can_trigger_hashing(self):
        live = self.touch_attributes()
        invalid = [live, live + '0', self.stamp + ':1', self.stamp + ' ', self.stamp[2:], 'bad']
        for i in range(5):
            parts = self.stamp.split(':')
            parts[i] = str(int(parts[i]) + 1)
            invalid.append(':'.join(parts))
        with patch.object(os, 'read', side_effect=AssertionError('unexpected read')):
            for stamp in invalid:
                with self.subTest(stamp=stamp):
                    self.assertFalse(scan.ChangeTimeRechecks().verify(
                        self.path, self.root, stamp, live, self.digest))
            clone = self.root / 'copy'
            info = self.path.stat()
            clone.write_bytes(self.data)
            os.utime(clone, ns=(info.st_atime_ns, info.st_mtime_ns))
            os.replace(clone, self.path)
            self.assertEqual(self.candidates(), [])

    def test_busy_media_short_reads_and_unstable_identity_stay_excluded(self):
        live = self.touch_attributes()
        with self.path.open('r+b'):
            self.assertEqual(self.candidates(), [])
        with patch.object(os, 'read', return_value=b'') as reads:
            self.assertEqual(self.candidates(), [])
        with self.assertRaises(OSError):
            os.fstat(reads.call_args.args[0])
        # First metadata probe, opened descriptor, same descriptor after EOF,
        # and the current registered path while the protected descriptor is held.
        for position in (1, 2, 3):
            states = [live] * 4
            states[position] = self.stamp
            with self.subTest(position=position), patch.object(scan, '_stamp', side_effect=states):
                self.assertEqual(self.candidates(), [])
        self.assertEqual(len(self.candidates()), 1)

    def test_over_budget_and_unregistered_roots_never_authorize_a_read(self):
        live = self.touch_attributes()
        verify = scan.ChangeTimeRechecks()
        verify.files_left = 1
        verify.bytes_left = len(self.data)
        self.assertFalse(verify.verify(self.path, self.root, self.stamp, live, self.canonical))
        self.assertEqual((verify.files_left, verify.bytes_left), (0, 0))
        with patch.object(os, 'read', side_effect=AssertionError('unauthorized read')):
            verify.bytes_left = len(self.data)
            self.assertFalse(verify.verify(self.path, self.root, self.stamp, live, self.digest))
            verify.files_left = 1
            verify.bytes_left -= 1
            self.assertFalse(verify.verify(self.path, self.root, self.stamp, live, self.digest))
            with self.assertRaises(OSError):
                scan.ChangeTimeRechecks().verify(self.path, self.home / 'else', self.stamp, live, self.digest)
            with patch.object(scan, '_drive_type', return_value=4):
                self.assertEqual(self.candidates(), [])

    def test_cumulative_time_budget_rejects_an_incomplete_digest_and_future_attempts(self):
        live = self.touch_attributes()
        budget = scan.ChangeTimeRechecks()
        budget.seconds_left = 1.0
        with patch.object(scan.time, 'monotonic', side_effect=[10., 10.2, 11.1, 11.2]), \
                patch.object(os, 'read', wraps=os.read) as reads:
            self.assertFalse(budget.verify(self.path, self.root, self.stamp, live, self.digest))
            self.assertEqual(reads.call_count, 1)
        self.assertLessEqual(budget.seconds_left, 0.)
        with patch.object(scan, '_win_open', side_effect=AssertionError('expired budget')):
            self.assertFalse(budget.verify(self.path, self.root, self.stamp, live, self.digest))
        self.assertEqual(len(self.candidates()), 1)

    def test_admission_does_not_seed_the_per_write_cache(self):
        self.touch_attributes()
        [row] = self.candidates()
        checked = {}
        with patch.object(hashlib, 'file_digest', wraps=hashlib.file_digest) as hashed:
            for _ in range(2):
                selection.verify_sha256(row['path'], row['sha256'], checked=checked)
            self.assertEqual(hashed.call_count, 1)
            self.touch_attributes()
            selection.verify_sha256(row['path'], row['sha256'], checked=checked)
            self.assertEqual(hashed.call_count, 2)
            previous = checked.copy()
            self.replace_last_byte()
            with self.assertRaises(ValueError):
                selection.verify_sha256(row['path'], row['sha256'], checked=checked)
            self.assertEqual(checked, previous)


if __name__ == '__main__':
    unittest.main()
