"""Original-file proofs across native import and readback, without a Resolve session."""
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE / 'resolve_components' / 'scripts')]

import library_selection as selection
from native import clips


class OriginalChangeTimeTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())).resolve() / '原件.wav'
        self.path.write_bytes(b'original')
        self.info = self.path.stat()
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.checked = {}
        self.hashing = self.enterContext(patch.object(hashlib, 'file_digest', wraps=hashlib.file_digest))

    def verify(self):
        return selection.verify_sha256(self.path, self.sha, checked=self.checked)

    def prime(self):
        # Simulate only the native stamp so races are deterministic on every OS.
        self.prefix = '1:{}:{}:{}:{}:'.format(*selection._state(self.info)[:4])
        stamp = self.enterContext(patch.object(selection, '_change_stamp', return_value=self.prefix + '10'))
        self.verify()
        self.initial = self.checked.copy()
        stamp.return_value = self.prefix + '20'
        return stamp

    @unittest.skipUnless(os.name == 'nt', 'Requires Windows native ChangeTime')
    def test_native_import_then_real_change_time_and_repeated_drp_readback(self):
        self.addCleanup(clips._library_checks.cache_clear)
        path = str(self.path)
        spec = dict(role='sfx', sfx_reference='original', path=path, library_source=path,
                    library_sha256=self.sha, sfx_source_version={'sha256': self.sha})
        proof = clips.library_identities([spec], 'source', 'timeline')[clips.file_key(path)]
        proof.update(media_uid='original-id', fps=25, out=100)
        props = {'File Path': path, 'Type': 'Audio', 'FPS': '25', 'Start': '0', 'Frames': '100'}
        media = Mock()
        media.GetUniqueId.return_value = 'reimported-id'
        media.GetClipProperty.side_effect = lambda key=None: props if key is None else props[key]

        initial = selection._change_stamp(self.path)
        time.sleep(.02)
        os.utime(self.path, ns=(self.info.st_atime_ns, self.info.st_mtime_ns))
        self.assertEqual(selection._state(self.info), selection._state(self.path.stat()))
        self.assertNotEqual(initial, selection._change_stamp(self.path))
        for _ in range(5):
            clips.verify_library_media(media, path, proof, project_uid='imported', remap={}, readback=True)
        self.assertEqual(self.hashing.call_count, 2)

    def test_one_full_read_per_stable_stamp(self):
        stamp = self.prime()
        for tick in ('20', '20', '30', '30'):
            stamp.return_value = self.prefix + tick
            self.assertEqual(self.verify(), self.sha)
        self.assertEqual(self.hashing.call_count, 3)

    def test_same_size_rewrite_with_restored_mtime_keeps_old_proof(self):
        self.prime()
        self.path.write_bytes(b'replaced')
        os.utime(self.path, ns=(self.info.st_atime_ns, self.info.st_mtime_ns))
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, '变化'):
                self.verify()
        self.assertEqual(self.checked, self.initial)
        if os.name == 'nt':
            self.assertEqual(self.hashing.call_count, 3)

    def test_missing_invalid_or_changed_digest_cannot_renew_proof(self):
        self.prime()
        for expected in (None, '', 'invalid', 'f' * 64):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                selection.verify_sha256(self.path, expected, checked=self.checked)
        self.assertEqual(self.checked, self.initial)
        self.assertEqual(self.hashing.call_count, 1)

    def test_missing_or_inconsistent_native_identity_is_not_change_time(self):
        stamp = self.prime()
        for value in (None, 'invalid', self.prefix + 'bad', '1:0:0:0:0:20'):
            stamp.return_value = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.verify()
        self.assertEqual(self.checked, self.initial)
        self.assertEqual(self.hashing.call_count, 1)

    def test_same_bytes_other_file_or_missing_original_blocked(self):
        self.verify()
        other = self.path.with_name('副本.wav')
        other.write_bytes(self.path.read_bytes())
        os.utime(other, ns=(self.info.st_atime_ns, self.info.st_mtime_ns))
        other.replace(self.path)
        with self.assertRaises(ValueError):
            self.verify()
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, '无法读取'):
            self.verify()
        self.assertEqual(self.hashing.call_count, 1)

    def test_changed_mtime_alone_remains_blocked(self):
        self.verify()
        os.utime(self.path, ns=(self.info.st_atime_ns, self.info.st_mtime_ns + 2_000_000_000))
        with self.assertRaises(ValueError):
            self.verify()
        self.assertEqual(self.hashing.call_count, 1)

    def test_change_during_rehash_even_with_correct_digest_must_not_publish(self):
        stamp = self.prime()
        stamp.side_effect = [self.prefix + '20', self.prefix + '30']
        with self.assertRaisesRegex(ValueError, '变化'):
            self.verify()
        self.assertEqual(self.hashing.call_count, 2)
        self.assertEqual(self.checked, self.initial)

    def test_replacement_between_path_check_and_open_or_during_read(self):
        self.prime()
        other = self.path.with_name('副本.wav')
        other.write_bytes(self.path.read_bytes())
        os.utime(other, ns=(self.info.st_atime_ns, self.info.st_mtime_ns))
        # The path and digest still point to the original while the handle
        # reports a different file ID before or after the read.
        for observed in ([other.stat()], [self.info, other.stat()]):
            with self.subTest(observed=observed), patch.object(os, 'fstat', side_effect=observed):
                with self.assertRaisesRegex(ValueError, '核验时发生变化'):
                    self.verify()
            self.assertEqual(self.checked, self.initial)
        self.assertEqual(self.hashing.call_count, 2)
