"""Read-only library preflight. Fixtures never require an installed app or Resolve."""
from hashlib import sha256
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE / 'resolve_components' / 'scripts')]
import library_selection as selection
from score_timeline import index_libraries
import virtual_library as library
import virtual_library_scan as scan


class LiveLibraryTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.home / '本机素材'
        self.folder = self.root / '日常'
        self.folder.mkdir(parents=True)
        self.file = self.folder / '一.wav'
        self.file.write_bytes(b'original')
        self.digest = sha256(self.file.read_bytes()).hexdigest()
        with library.store.writer(self.home) as db, db:
            db.execute('UPDATE settings SET enabled=1')
            db.execute("INSERT INTO roots(path,role,online) VALUES (?,'auto',1)", (str(self.root),))
            db.execute('INSERT INTO published VALUES (?,?,?,?,?,?,?,?)',
                       (str(self.file), str(self.root), scan.file_stamp(self.file, self.root),
                        self.digest, self.digest, 'music', 'manual', '日常'))

    def candidates(self, role='music'):
        return selection.local_candidates(self.home, role)

    def test_role_online_enabled_and_content_change_are_live(self):
        self.assertEqual([r['sha256'] for r in self.candidates()], [self.digest])
        with library.store.writer(self.home) as db, db:
            db.execute("UPDATE published SET kind='sfx',category='转场'")
        self.assertEqual(self.candidates(), [])
        self.assertEqual(self.candidates('sfx')[0]['category'], '转场')
        with library.store.writer(self.home) as db, db:
            db.execute('UPDATE roots SET online=0')
        self.assertEqual(self.candidates('sfx'), [])
        with library.store.writer(self.home) as db, db:
            db.execute('UPDATE roots SET online=1')
            db.execute('UPDATE settings SET enabled=0')
        self.assertIsNone(self.candidates('sfx'))
        with library.store.writer(self.home) as db, db:
            db.execute('UPDATE settings SET enabled=1')
        self.assertEqual(self.candidates('sfx')[0]['path'], str(self.file))
        before = self.file.stat()
        self.file.write_bytes(b'replaced')
        os.utime(self.file, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(self.file.stat().st_size, before.st_size)
        self.assertEqual(self.candidates('sfx'), [])
        self.file.unlink()
        self.assertEqual(self.candidates('sfx'), [])

    def test_checked_folder_does_not_authorize_another_root_or_name(self):
        other = self.home / '未登记'
        other.mkdir()
        scan.file_stamp(self.file, self.root)
        with patch.object(scan, '_open_file', side_effect=AssertionError('unsafe read')):
            for path, root in ((self.file, other), (self.file, self.file),
                               (self.folder / '..' / '日常' / '一.wav', self.root),
                               (self.folder / 'bad\0.wav', self.root)):
                with self.subTest(path=path, root=root), self.assertRaises(OSError):
                    scan.file_stamp(path, root)
            if os.name == 'nt':
                for name in ('LPT1.wav', 'NUL.wav', 'A.wav:hidden', 'hidden.'):
                    with self.subTest(name=name), self.assertRaises(OSError):
                        scan.file_stamp(self.folder / name, self.root)

    @unittest.skipUnless(os.name == 'nt', 'Windows drive and attribute policies')
    def test_mapped_drive_and_reparse_changes_fail_before_open(self):
        self.assertEqual(len(self.candidates()), 1)
        with patch.object(scan, '_open_handle', side_effect=AssertionError('unsafe read')):
            with patch.object(scan, '_drive_type', return_value=4):
                self.assertEqual(self.candidates(), [])
            original = scan._attributes
            def redirect(name):
                if name == str(self.folder):
                    return stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
                return original(name)
            with patch.object(scan, '_attributes', side_effect=redirect):
                self.assertEqual(self.candidates(), [])
        self.assertEqual(len(self.candidates()), 1)

    def test_failed_stamp_closes_the_actual_descriptor(self):
        with patch.object(scan, '_stamp', side_effect=OSError('changed')) as probe:
            self.assertEqual(self.candidates(), [])
            fd = probe.call_args.args[0]
        with self.assertRaises(OSError):
            os.fstat(fd)

    def test_index_roles_preserve_live_alias_set(self):
        second = self.folder / '同名.ogg'
        second.write_bytes(b'two')
        paths = ([str(self.file), self.file, self.folder / 'missing.wav'], [second])
        registered = {'music': {os.path.normcase(str(self.file)): (self.digest, self.digest)}}
        self.assertEqual(index_libraries(*paths, registered=registered), index_libraries(*paths))
        self.assertEqual(index_libraries(*paths, registered={}), index_libraries(*paths))

    @unittest.skipUnless(os.name == 'nt', 'Win32 final path')
    def test_index_shortcut_requires_live_exact_name_and_registration(self):
        import nt
        if not hasattr(nt, '_getfinalpathname'):
            self.skipTest('No fast native path lookup on this runtime')
        name = str(self.file)
        expected = os.path.normcase(name)
        registered = {expected: (self.digest, self.digest)}
        fallback = Mock(return_value='via-normal-resolver')
        def keys(paths, identities=registered):
            return list(selection.verified_path_keys(paths, identities, fallback))
        self.assertEqual(keys([name, self.file]), [expected, expected])
        fallback.assert_not_called()
        with patch.object(nt, '_getfinalpathname', return_value='\\\\?\\' + name) as final:
            self.assertEqual(keys([name], {}), ['via-normal-resolver'])
            self.assertEqual(keys([r'\\remote\share\test.wav']), ['via-normal-resolver'])
            final.assert_not_called()
        for new_name in ('\\\\?\\' + name.swapcase(), '\\\\?\\' + str(self.folder / '另一个.wav')):
            with patch.object(nt, '_getfinalpathname', return_value=new_name):
                self.assertEqual(keys([name]), ['via-normal-resolver'])
        with patch.object(nt, '_getfinalpathname', side_effect=OSError('detached')):
            self.assertEqual(keys([self.file]), ['via-normal-resolver'])
        with patch.object(nt, '_getfinalpathname', None):
            self.assertEqual(keys([self.file]), ['via-normal-resolver'])


if __name__ == '__main__':
    unittest.main()
