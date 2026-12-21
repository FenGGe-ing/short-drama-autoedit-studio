"""Idle starts, offline changes and live Windows edits use the same checkpointed library."""
from importlib.util import find_spec
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import virtual_library as lib
import virtual_library_index as idx
import virtual_library_scan as scan
import virtual_library_store as store
from virtual_library_observer import Observer


def decode(path, **kwargs):
    return dict(duration_s=1., channels=1, sample_rate=16000, channel_layout="mono",
                pcm_sha256_algorithm=idx.PCM_ALGORITHM, pcm_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                kind_hint="unknown", fingerprint="0" * 16)


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.app = self.base / 'host'
        self.app.mkdir()
        self.root = self.base / 'library'
        for folder in ('a', 'b', 'empty'):
            (self.root / folder).mkdir(parents=True)
        self.one = self.root / 'a/1.wav'
        self.two = self.root / 'b/2.wav'
        self.one.write_bytes(b'one')
        self.two.write_bytes(b'two')
        self.enterContext(patch.object(idx, '_reference', return_value={}))
        self.analysis = self.enterContext(patch.object(idx, 'analyze_audio', side_effect=decode))
        self.library = self.open()
        self.add(self.root)
        self.analysis.reset_mock()

    def open(self):
        library = lib.VirtualLibrary(self.app)
        self.addCleanup(library.close)
        return library

    def wait(self, goal=lambda state: True):
        expiry = time.monotonic() + 5
        while time.monotonic() < expiry:
            state = self.library.request('status')['state']
            if not state['busy'] and goal(state):
                self.assertNotEqual(state['phase'], 'error', state)
                return state
            time.sleep(.015)
        self.fail(str(state))

    def add(self, folder):
        self.assertTrue(self.library.request('add', {'role':'music'}, selected_path=folder)['ok'])
        return self.wait()

    def reopen(self):
        self.library.close()
        self.library = self.open()
        self.library.start_maintenance()
        return self.wait()

    def test_clean_restart_without_listing_or_opening_media_including_v1(self):
        for legacy in [False, True]:
            if legacy:
                with store.writer(self.app) as db, db:
                    db.execute('DROP TABLE directory_state')
            with (patch.object(scan,'file_stamp',side_effect=AssertionError('opened audio')),
                  patch.object(scan,'read_directory',side_effect=AssertionError('listed folder')),
                  patch.object(idx,'maintain',side_effect=AssertionError('started reconciliation'))):
                self.assertEqual(self.reopen()['counts']['music'], 2)
        self.analysis.assert_not_called()

    def test_nested_change_does_not_touch_siblings_and_persists(self):
        created = self.root/'empty/new/file.wav'
        created.parent.mkdir()
        created.write_bytes(b'new')
        with patch.object(scan, 'file_stamp', wraps=scan.file_stamp) as read:
            self.assertEqual(self.reopen()['counts']['music'], 3)
            self.assertEqual({call.args[0] for call in read.call_args_list}, {created})
            self.assertEqual(self.analysis.call_count, 1)
            read.reset_mock()
            self.assertEqual(self.reopen()['counts']['music'], 3)
            read.assert_not_called()
            created.parent.rename(created.parent.with_name('renamed'))
            self.assertEqual(self.reopen()['counts']['music'], 3)
            self.assertNotIn(self.two, [c.args[0] for c in read.call_args_list])
            moved = created.parent.with_name('renamed')/'file.wav'
            self.assertIn(str(moved), [r['path'] for r in lib.get_candidates(self.app, 'music')])
            moved.unlink()
            self.assertEqual(self.reopen()['counts']['music'], 2)

    def test_v1_missing_markers_still_notice_later_nested_addition(self):
        with store.writer(self.app) as db, db:
            db.execute('DROP TABLE directory_state')
            db.execute("UPDATE settings SET last_scan='2024-01-01T00:00:00'")
        (self.root/'a/new.wav').write_bytes(b'new')
        self.assertEqual(self.reopen()['counts']['music'], 3)
        self.assertEqual(self.analysis.call_count, 1)
        self.assertEqual(self.reopen()['phase'], 'idle')

    def test_offline_return_and_new_root_do_not_rescan_a_healthy_root(self):
        third = self.base/'other'
        third.mkdir()
        audio = third/'3.wav'
        audio.write_bytes(b'third')
        with patch.object(scan, 'file_stamp', wraps=scan.file_stamp) as read:
            self.assertEqual(self.add(third)['counts']['music'], 3)
            offline = third.rename(self.base/'offline')
            self.assertEqual(self.reopen()['counts']['music'], 2)
            offline.rename(third)
            self.assertEqual(self.reopen()['counts']['music'], 3)
            self.assertEqual({call.args[0] for call in read.call_args_list}, {audio})

    def test_invalid_events_cannot_expand_the_authorized_roots(self):
        outside = self.base/'elsewhere'
        outside.mkdir()
        (outside/'bad.wav').write_bytes(b'bad')
        self.assertTrue(self.library._changed({outside:None, self.root:{outside}}))
        self.assertEqual(self.wait()['counts']['music'], 2)
        self.analysis.assert_not_called()

    def test_reconnect_and_watcher_error_renew_subscription(self):
        self.enterContext(patch.object(Observer, 'DELAY', .05))
        listen = self.enterContext(patch('virtual_library_observer.follow'))
        self.library.enable_observation()
        offline = self.root.rename(self.base/'disconnected')
        self.library.start_maintenance()
        self.assertFalse(self.wait()['roots'][0]['online'])
        self.assertFalse(self.library._observer._subscriptions)
        # The initial attempt used the last published online status. Count
        # only subscriptions made after the volume reappears.
        listen.reset_mock()
        offline.rename(self.root)
        self.assertTrue(self.library.request('scan', {'full':False})['ok'])
        self.assertTrue(self.wait()['roots'][0]['online'])
        self.assertEqual(listen.call_count, 1)
        listen.call_args.args[1](None)
        self.wait(lambda s:listen.call_count == 2)
        listen.return_value.close.assert_called_once()
        self.analysis.assert_not_called()

    def test_replaced_file_not_selected_on_unmodified_folder_stamp(self):
        folder_time = self.one.parent.stat().st_mtime_ns
        self.one.write_bytes(b'xxx')
        os.utime(self.one.parent, ns=(folder_time, folder_time))
        self.reopen()
        self.assertEqual([r['path'] for r in lib.get_candidates(self.app, 'music')],[str(self.two)])
        self.assertTrue(self.library.request('scan',{'full':False})['ok'])
        self.wait()
        self.assertEqual(self.analysis.call_count, 1)
        self.assertEqual(len(lib.get_candidates(self.app, 'music')), 2)

    @unittest.skipUnless(os.name=='nt' and find_spec('clr'), 'Requires the bundled desktop CLR')
    def test_real_windows_notifications_update_the_index_and_stop_on_disable(self):
        self.enterContext(patch.object(Observer, 'DELAY', .12))
        self.library.enable_observation()
        self.library.start_maintenance()
        self.assertIn(self.root, self.library._observer._subscriptions)
        with patch.object(scan, 'file_stamp', wraps=scan.file_stamp) as read:
            created = self.root/'a/新曲.wav'
            created.write_bytes(b'new')
            self.wait(lambda s:s['counts']['music']==3)
            self.assertNotIn(self.two, [c.args[0] for c in read.call_args_list])
            created.write_bytes(b'v2!')
            self.wait(lambda s:self.analysis.call_count>=2)
            renamed = created.rename(self.root/'empty/改名.wav')
            self.wait(lambda s:s['counts']['missing']>0)
            self.assertIn(str(renamed),[r['path'] for r in lib.get_candidates(self.app,'music')])
            renamed.unlink()
            self.wait(lambda s:s['counts']['music']==2)
            self.assertTrue(self.library.request('enable',{'enabled':False})['ok'])
            self.assertFalse(self.library._observer._subscriptions)
            read.reset_mock()
            created.write_bytes(b'restored')
            time.sleep(.3)
            read.assert_not_called()
            self.assertTrue(self.library.request('enable',{'enabled':True})['ok'])
            self.wait(lambda s:s['counts']['music']==3)


if __name__ == '__main__':
    unittest.main()
