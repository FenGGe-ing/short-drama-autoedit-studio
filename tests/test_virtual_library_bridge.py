"""Exercise the desktop boundary with fake dialogs, no native windows or project access."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("library_test_host", ROOT / "界面.py")
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)
from engine import virtual_library_dialogs as dialogs


class DesktopLibraryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ui, "APP_DIR", self.root))
        self.enterContext(patch.object(ui, "SETTINGS_PATH", self.root / "settings.json"))
        self.enterContext(patch.object(ui, "default_installation", return_value=""))
        self.enterContext(patch.object(ui, "default_resolve_home", return_value=""))
        self.backend = Mock()
        self.factory = Mock(return_value=self.backend)
        self.state = dialogs._empty_state()
        self.backend.request.side_effect = lambda *args, **kwargs: {"ok": True, "state": self.state}
        self.save = Mock()
        self.enterContext(patch.dict(sys.modules, {
            "engine.virtual_library": SimpleNamespace(VirtualLibrary=self.factory),
            "webview": SimpleNamespace(FileDialog=SimpleNamespace(FOLDER=1, OPEN=2)),
            "System.Windows.Forms": SimpleNamespace(DialogResult=SimpleNamespace(OK=1),
                                                   SaveFileDialog=lambda: self.save),
        }))
        self.window = Mock()
        self.window.native = SimpleNamespace(InvokeRequired=False)
        self.api = ui.DesktopApi()
        self.api.attach_window(self.window)
        self.call = self.api.virtual_library_request
        self.bridge = self.api._library_bridge
        self.addCleanup(self.bridge.close)

    def test_no_init_on_import_or_unconfigured_startup(self):
        self.bridge._maintain()
        self.factory.assert_not_called()
        self.assertFalse((self.root / "数据").exists())
        self.assertEqual(self.call("status"), {"ok": True, "state": self.state})
        self.factory.assert_called_once_with(self.root, runtime_dir=self.root / "runtime")

    def test_existing_data_starts_once_and_only_after_load(self):
        (self.root / "数据" / "虚拟素材库").mkdir(parents=True)
        self.factory.assert_not_called()
        started = threading.Event()
        self.backend.start_maintenance.side_effect = started.set
        self.bridge.start_once()
        self.bridge.start_once()
        self.assertTrue(started.wait(2))
        self.backend.start_maintenance.assert_called_once_with()
        self.bridge.close()
        self.bridge.close()
        self.backend.close.assert_called_once_with()

    def test_initial_poll_does_not_block_or_cancel_startup(self):
        (self.root / "数据" / "虚拟素材库").mkdir(parents=True)
        opening, release = threading.Event(), threading.Event()
        def delayed_open(*args, **kwargs):
            opening.set()
            release.wait(2)
            return self.backend
        self.factory.side_effect = delayed_open
        worker = threading.Thread(target=self.bridge._maintain)
        worker.start()
        try:
            self.assertTrue(opening.wait(2))
            status = self.call("status")
            self.assertTrue(status["ok"] and status["state"]["busy"])
            self.assertEqual(status["state"]["phase"], "starting")
            self.bridge.close()
        finally:
            release.set()
            worker.join(2)
        self.backend.start_maintenance.assert_not_called()
        self.backend.close.assert_called_once_with()

    def test_unavailable_dependency_is_reported_without_picker(self):
        with patch.dict(sys.modules, {"engine.virtual_library": None}):
            result = self.call("import")
            self.assertFalse(result["ok"])
            self.assertIn("组件缺失", result["error"])
            self.assertEqual(result["state"], dialogs._empty_state())
            self.window.create_file_dialog.assert_not_called()
        self.assertTrue(self.call("status")["ok"])

    def test_reject_web_granted_capabilities_before_any_access(self):
        fields = {"path": str(self.root), "overwrite": True, "selected_path": str(self.root),
                  "installation": str(self.root), "runtime_dir": str(self.root)}
        for action in ("add", "import", "export", "scan", "status"):
            for key, value in fields.items():
                with self.subTest(action=action, key=key):
                    payload = {"role": "auto"} if action == "add" else {}
                    self.assertFalse(self.call(action, {**payload, key: value})["ok"])
        for action, payload in (("add", {"role": "video"}), ("add", []), (["add"], {}), ("read", {})):
            self.assertFalse(self.call(action, payload)["ok"])
        self.factory.assert_not_called()
        self.window.create_file_dialog.assert_not_called()
        self.save.ShowDialog.assert_not_called()

    def test_only_native_selection_grants_data_paths(self):
        for action, payload, selected, kind in (
            ("add", {"role": "music"}, self.root, 1),
            ("import", {}, self.root / "索引.JSON", 2),
        ):
            with self.subTest(action=action):
                self.window.create_file_dialog.return_value = (str(selected),)
                self.assertTrue(self.call(action, payload)["ok"])
                self.assertEqual(self.window.create_file_dialog.call_args.args, (kind,))
                self.backend.request.assert_called_with(action, payload, selected_path=selected, overwrite=False)

    def test_cancel_and_busy_do_not_mutate(self):
        self.window.create_file_dialog.return_value = None
        self.save.ShowDialog.return_value = 0
        for action in ("add", "import", "export"):
            payload = {"role": "auto"} if action == "add" else {}
            self.assertTrue(self.call(action, payload)["cancelled"])
        self.state["busy"] = True
        self.window.create_file_dialog.reset_mock()
        self.assertFalse(self.call("import")["ok"])
        self.window.create_file_dialog.assert_not_called()
        self.assertTrue(all(call.args == ("status",) for call in self.backend.request.call_args_list))

    def _select_export(self, path):
        def show(owner):
            self.assertIs(owner, self.window.native)
            self.assertEqual(self.save.DefaultExt, "json")
            self.assertFalse(self.save.OverwritePrompt)
            self.save.FileName = str(path)
            return 1
        self.save.ShowDialog.side_effect = show

    def test_export_checks_final_extension_and_explicit_confirmation(self):
        for invalid in ("audio.wav", "audio.wav:stream.json", "other.txt"):
            self._select_export(self.root / invalid)
            self.assertFalse(self.call("export")["ok"])
        self.window.create_confirmation_dialog.assert_not_called()
        self.assertTrue(all(c.args[0] == "status" for c in self.backend.request.call_args_list))
        target = self.root / "library.json"
        self._select_export(target)
        self.assertTrue(self.call("export")["ok"])
        self.backend.request.assert_called_with("export", {}, selected_path=target, overwrite=False)
        self.window.create_confirmation_dialog.assert_not_called()
        target.write_text("existing", encoding="utf-8")
        self.window.create_confirmation_dialog.return_value = False
        self.assertTrue(self.call("export")["cancelled"])
        self.backend.request.assert_called_with("status")
        self.assertEqual(target.read_text("utf-8"), "existing")
        self.window.create_confirmation_dialog.return_value = True
        self.assertTrue(self.call("export")["ok"])
        self.backend.request.assert_called_with("export", {}, selected_path=target, overwrite=True)
        self.assertIn(str(target), self.window.create_confirmation_dialog.call_args.args[1])
        self.assertEqual(self.save.ShowDialog.call_count, self.save.Dispose.call_count)

    def test_no_mutations_during_dialog_but_keep_polling_and_cancel(self):
        opened, release = threading.Event(), threading.Event()
        def select(*args, **kwargs):
            opened.set()
            release.wait(2)
            return (str(self.root),)
        self.window.create_file_dialog.side_effect = select
        done = []
        worker = threading.Thread(target=lambda: done.append(self.call("add", {"role": "auto"})))
        worker.start()
        try:
            self.assertTrue(opened.wait(2))
            self.assertTrue(self.call("status")["ok"])
            self.assertTrue(self.call("cancel")["ok"])
            self.assertFalse(self.call("scan", {"full": False})["ok"])
            self.assertFalse(self.call("import")["ok"])
            self.assertEqual(self.window.create_file_dialog.call_count, 1)
            self.bridge.close()
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(done[0]["ok"])
        self.assertTrue(all(c.args[0] in ("status", "cancel") for c in self.backend.request.call_args_list))

    def test_close_paths_do_not_wait_for_scan(self):
        for native in (True, False):
            with self.subTest(native=native):
                self.backend.reset_mock()
                api = ui.DesktopApi()
                self.state["busy"] = True
                self.assertTrue(api.virtual_library_request("status")["ok"])
                with patch.object(api, "_request_score", return_value={"busy": False}), \
                        patch.object(api, "_persist_preferences"):
                    if native:
                        self.assertTrue(api.handle_native_closing())
                    else:
                        self.assertFalse(api.window_request_close()["needsConfirm"])
                self.backend.close.assert_called_once_with()
                self.assertFalse(api.virtual_library_request("scan", {"full": True})["ok"])

    def test_backend_actions_never_grant_browser_paths_as_host_selections(self):
        for action, payload in (
            ("classify", {"path": "untrusted.wav", "kind": "ignore"}),
            ("remove", {"path": "untrusted"}), ("enable", {"enabled": True}),
            ("scan", {"full": False}), ("review", {"offset": 0, "limit": 20}),
        ):
            with self.subTest(action=action):
                self.assertTrue(self.call(action, payload)["ok"])
                self.backend.request.assert_called_with(action, payload)
        self.window.create_file_dialog.assert_not_called()

    def test_runtime_selection_prefers_portable_over_development_installation(self):
        dev, runtime = self.root / "configured", self.root / "runtime"
        (self.root / "界面.py").touch()
        (dev / "runtime").mkdir(parents=True)
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            (dev / "runtime" / name).touch()
        bridge = dialogs.VirtualLibraryBridge(self.root, str(dev))
        self.assertEqual(bridge._runtime_dir(), dev / "runtime")
        (self.root / "edit_ui.py").touch()
        self.assertEqual(bridge._runtime_dir(), runtime)
        (self.root / "edit_ui.py").unlink()
        runtime.mkdir()
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            (runtime / name).touch()
        self.assertEqual(bridge._runtime_dir(), runtime)


if __name__ == "__main__":
    unittest.main()
