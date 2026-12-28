"""No real installer, GUI, browser or system configuration is touched here."""
from contextlib import nullcontext
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import webview2_runtime as runtime


class WebView2SetupTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder).resolve() / '含 空格的便携工作台'
        self.script = self.root / 'edit_ui.py'
        self.installer = self.root / runtime.INSTALLER_PATH
        self.installer.parent.mkdir(parents=True)
        self.installer.write_bytes(b'non-executable fixture')
        self.enterContext(patch.object(runtime, 'INSTALLER_SHA256',
                                       hashlib.sha256(self.installer.read_bytes()).hexdigest()))
        self.launch = self.enterContext(patch.object(subprocess, 'Popen'))
        self.enterContext(patch.object(subprocess, 'CREATE_NO_WINDOW', 0x08000000, create=True))
        self.enterContext(patch.object(runtime, 'find_spec', return_value=Mock(origin=str(self.root / 'webview/__init__.py'))))
        self.detect = self.enterContext(patch.object(runtime, '_browser_version', return_value=''))
        self.lock = self.enterContext(patch.object(runtime, '_single_setup', return_value=nullcontext(True)))
        self.update = Mock()
        self.progress = self.enterContext(patch.object(runtime, '_progress', return_value=nullcontext(self.update)))
        self.enterContext(patch.object(runtime.time, 'sleep'))
        self.version = '159.0.4402.55'

    def test_existing_runtime_skips_installer_hash_progress_and_relaunch(self):
        self.detect.return_value = self.version
        with patch.object(runtime, '_start_installer', side_effect=AssertionError):
            self.assertTrue(runtime.ready_to_open(self.script))
            self.assertTrue(runtime.ready_to_open(self.script, restarted=True))
        self.assertTrue(self.detect.call_args.args[0].as_posix().endswith('win-x64/native/WebView2Loader.dll'))
        self.lock.assert_not_called()
        self.progress.assert_not_called()
        self.launch.assert_not_called()

    def test_all_checks_look_at_this_machine_without_persistent_markers(self):
        self.detect.side_effect = [self.version, '', self.version]
        self.assertTrue(runtime.ready_to_open(self.script))
        self.assertTrue(runtime.ready_to_open(self.script))
        self.assertEqual(self.lock.call_count, 1)
        self.progress.assert_not_called()
        self.launch.assert_not_called()
        self.assertEqual([p for p in self.root.rglob('*') if p.is_file()], [self.installer])

    def test_missing_installs_once_waits_for_registration_then_restarts_only_the_ui(self):
        self.detect.side_effect = ['', '', '', self.version, self.version]
        self.launch.return_value.poll.side_effect = [None, 0]
        self.assertFalse(runtime.ready_to_open(self.script))
        first, restart = self.launch.call_args_list
        self.assertEqual(first.args[0], [str(self.installer), '/silent', '/install'])
        self.assertEqual(first.kwargs['cwd'], str(self.installer.parent))
        self.assertEqual(restart.args[0], [sys.executable, '-I', '-B', '-X', 'utf8', str(self.script), runtime.RESTART_FLAG])
        self.assertEqual(restart.kwargs['cwd'], str(self.root))
        for c in (first, restart):
            self.assertFalse(c.kwargs['shell'])
            self.assertEqual(c.kwargs['creationflags'], subprocess.CREATE_NO_WINDOW)
        self.assertTrue(runtime.ready_to_open(self.script, restarted=True))
        self.assertEqual(self.launch.call_count, 2)
        self.assertGreaterEqual(self.update.call_count, 4)

    def test_relaunch_cannot_loop_when_new_process_still_lacks_runtime(self):
        with self.assertRaisesRegex(runtime.SetupError, '停止自动安装'):
            runtime.ready_to_open(self.script, restarted=True)
        self.launch.assert_not_called()
        self.progress.assert_not_called()

    def test_wrong_or_missing_file_is_never_executed(self):
        self.installer.write_bytes(b'wrong bytes')
        with self.assertRaisesRegex(runtime.SetupError, '校验失败'):
            runtime.ready_to_open(self.script)
        self.installer.rename(self.installer.with_suffix('.missing'))
        with self.assertRaisesRegex(runtime.SetupError, 'runtime'):
            runtime.ready_to_open(self.script)
        self.launch.assert_not_called()

    def test_unknown_detection_errors_do_not_trigger_install(self):
        self.detect.side_effect = runtime.SetupError('读取被拒绝')
        with self.assertRaisesRegex(runtime.SetupError, '读取被拒绝'):
            runtime.ready_to_open(self.script)
        self.launch.assert_not_called()

    def test_zero_result_without_runtime_and_failure_codes_do_not_restart(self):
        with patch.object(runtime, '_REGISTRATION_TIMEOUT', 0):
            for code in (0, 1603, 3010, 0x80070005):
                self.launch.reset_mock()
                self.launch.return_value.poll.return_value = code
                self.launch.return_value.returncode = code
                with self.subTest(code=code), self.assertRaisesRegex(runtime.SetupError, f'0x{code:08X}'):
                    runtime.ready_to_open(self.script)
                self.launch.assert_called_once()

    def test_slow_install_is_not_killed_or_repeated(self):
        self.launch.return_value.poll.return_value = None
        with patch.object(runtime, '_INSTALL_TIMEOUT', 0), self.assertRaisesRegex(runtime.SetupError, '仍在进行'):
            runtime.ready_to_open(self.script)
        self.launch.assert_called_once()
        self.launch.return_value.kill.assert_not_called()
        self.launch.return_value.terminate.assert_not_called()

    def test_relaunch_missing_executable_gives_manual_recovery(self):
        self.detect.side_effect = ['', '', self.version]
        self.launch.side_effect = [Mock(poll=lambda:0), FileNotFoundError()]
        with self.assertRaisesRegex(runtime.SetupError, '重新双击'):
            runtime.ready_to_open(self.script)
        self.assertEqual(len(self.launch.call_args_list), 2)

    def test_second_launch_during_setup_leaves_it_to_the_first(self):
        self.lock.return_value = nullcontext(False)
        self.assertFalse(runtime.ready_to_open(self.script))
        self.launch.assert_not_called()
        self.progress.assert_not_called()

    def test_unsupported_versions_and_preview_browser_do_not_pass_for_evergreen(self):
        for value in ('', '0.0.0.0', '85.0.500.1', 'bad', '160.0.122.0 beta'):
            self.detect.return_value = value
            self.assertEqual(runtime.runtime_version(), '')
        self.detect.return_value = '86.0.622.0'
        self.assertEqual(runtime.runtime_version(), self.detect.return_value)

    def test_host_stops_before_loading_preferences_and_skip_install_in_check_mode(self):
        spec = importlib.util.spec_from_file_location('ui_startup_task', ROOT / '界面.py')
        ui = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ui)
        with (patch.object(ui, 'run_startup_check', return_value=0),
              patch.object(ui, '_set_per_monitor_dpi_awareness'),
              patch.object(ui, 'DesktopApi', side_effect=AssertionError('too early')),
              patch.object(runtime, 'ready_to_open', return_value=False) as gate,
              patch.object(runtime, 'startup_error', return_value=1) as alert,
              patch.object(sys, 'platform', 'win32'),
              patch.object(sys, 'argv', [str(self.script), runtime.RESTART_FLAG])):
            self.assertEqual(ui.main(check_startup=True), 0)
            gate.assert_not_called()
            self.assertEqual(ui.main(), 0)
            self.assertEqual(gate.call_args, call(ui.__file__, restarted=True))
            gate.side_effect = runtime.SetupError('模拟安装失败')
            self.assertEqual(ui.main(), 1)
            alert.assert_called_once()
        self.launch.assert_not_called()
