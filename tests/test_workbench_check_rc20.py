"""Startup checks use real local files. No window is created by this suite."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import workbench_check


def load_host():
    file = ROOT / "界面.py"
    spec = importlib.util.spec_from_file_location("startup_check_host", file)
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    return ui


class StartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ui = load_host()

    def setUp(self):
        self.app = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "工作台 #中文 & 100%"
        self.assets = self.app / "ui_dist" / "assets"
        self.assets.mkdir(parents=True)
        self.index = self.app / "ui_dist/index.html"
        self.index.write_text('<script type="module" src="./assets/main.js"></script>'
                              '<link rel="modulepreload" href="./assets/a.js">'
                              '<link rel="stylesheet" href="./assets/theme.css">', encoding="utf-8")
        for name in ("main.js", "a.js", "theme.css"):
            (self.assets / name).write_bytes(b"ok")
        self.script = self.app / "edit_job.py"
        self.script.write_bytes(b"#worker")
        self.manifest = self.app / "主要文件校验.json"
        records = {}
        for file in (self.app / "ui_dist").rglob("*"):
            if file.is_file():
                records[file.relative_to(self.app).as_posix()] = {
                    "bytes": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()
                }
        self.manifest.write_text(json.dumps(records), encoding="utf-8-sig")
        self.enterContext(patch.multiple(self.ui, APP_DIR=self.app, UI_DIST=self.app / "ui_dist",
                                        JOB_SCRIPT=self.script))

    def test_asset_path_is_relative_to_script_even_if_directory_contains_a_fragment(self):
        with patch.dict(os.environ, {"RESOURCEPATH": str(self.assets)}), patch.object(sys, "platform", "win32"):
            self.ui._prepare_webview_environment()
            entry = self.ui._ui_entry_path(self.ui._check_ui_files())
            self.assertEqual(entry, "ui_dist/index.html")
            self.assertNotIn("RESOURCEPATH", os.environ)
            self.assertEqual(self.app / entry, self.index)

    def test_stale_external_resource_path_removed_before_check_imports_webview(self):
        def initial_import():
            self.assertNotIn("RESOURCEPATH", os.environ)
            return 0
        with patch.dict(os.environ, {"RESOURCEPATH": "unrelated"}), patch.object(sys, "platform", "win32"), \
                patch.object(self.ui, "run_startup_check", side_effect=initial_import):
            self.assertEqual(self.ui.main(check_startup=True), 0)

    def test_same_length_damage_in_any_loaded_asset_is_detected(self):
        for relative in ("main.js", "a.js", "theme.css", "../index.html"):
            file = self.assets / relative
            original = file.read_bytes()
            with self.subTest(relative=relative):
                file.write_bytes(original[:-1] + b"!")
                with self.assertRaisesRegex(ValueError, "校验清单"):
                    self.ui._check_ui_files()
                file.write_bytes(original)
        (self.assets / "obsolete.js").write_bytes(b"stale")
        self.assertEqual(self.ui._check_ui_files(), self.index)

    def test_broken_manifest_is_not_a_source_checkout(self):
        self.manifest.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "校验清单"):
            self.ui._check_ui_files()
        self.manifest.unlink()
        self.assertEqual(self.ui._check_ui_files(), self.index)
        (self.assets / "main.js").unlink()
        with self.assertRaises(FileNotFoundError):
            self.ui._check_ui_files()

    def test_probe_requires_settings_before_accepting_the_theme(self):
        api = Mock()
        api.get_initial_state.return_value = {"preferences": {"ui_theme": "light"}}
        bridge = workbench_check.ReadOnlyBridge(api)
        self.assertFalse(bridge.window_set_theme("light")["ok"])
        self.assertFalse(bridge._confirmed.is_set())
        self.assertEqual(bridge.get_initial_state(), api.get_initial_state.return_value)
        self.assertFalse(bridge.window_set_theme("dark")["ok"])
        self.assertFalse(bridge._confirmed.is_set())
        self.assertTrue(bridge.window_set_theme("light")["ok"])
        self.assertTrue(bridge._confirmed.is_set())
        api.save_preferences.assert_not_called()
        self.assertFalse(hasattr(bridge, "start_job"))

    def test_diagnostic_does_not_install_components_or_show_setup_dialogs(self):
        from engine import webview2_runtime as runtime
        with patch.object(sys, "platform", "win32"), patch.object(runtime, "runtime_version", return_value=None), \
                patch.object(runtime, "ready_to_open", side_effect=AssertionError), \
                patch.object(runtime, "startup_error", side_effect=AssertionError), \
                patch.object(workbench_check, "check", side_effect=AssertionError):
            self.assertEqual(self.ui.run_webview_check(), 1)

    def test_diagnostic_reports_page_failure_and_closes_background_resources(self):
        from engine import webview2_runtime as runtime
        with patch.object(sys, "platform", "win32"), \
                patch.object(runtime, "runtime_version", return_value="159"), \
                patch.object(self.ui, "_set_per_monitor_dpi_awareness"), \
                patch.object(self.ui, "_install_noredir_browser_form"), \
                patch.object(self.ui, "DesktopApi") as api, \
                patch.object(workbench_check, "check", return_value=False) as check:
            self.assertEqual(self.ui.run_webview_check(), 1)
            check.assert_called_once_with("ui_dist/index.html", api.return_value)
            api.return_value._library_bridge.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
