"""Offline checks for the two independent script inputs in the Windows desktop host."""

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine import workspace_scripts as scripts


def load_ui():
    spec = importlib.util.spec_from_file_location("workspace_script_ui", Path(__file__).resolve().parents[1] / "界面.py")
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    return ui


class WorkspaceScriptsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.host = self.root / "工作 台"
        self.path = self.root / "第 1 集 剧本.DOCX"
        self.path.write_bytes(b"unrelated document data")
        self.key = dict(scope="score", project_id="project-01")

    def request(self, action="get", **fields):
        return scripts.request(self.host, action, {**self.key, **fields})

    def test_same_project_restores_each_input_after_host_reload(self):
        other = self.root / "另一集.txt"
        other.write_text("Do not persist this text", encoding="utf-8")
        ui = load_ui()
        with patch.object(ui, "APP_DIR", self.host):
            api = ui.DesktopApi.__new__(ui.DesktopApi)
            for scope, value in [("score", self.path), ("subtitle", other)]:
                result = api.workspace_script_request("set", dict(self.key, scope=scope, path=f'"{value}"'))
                self.assertEqual(result, dict(ok=True, path=str(value), exists=True))
        ui2 = load_ui()
        with patch.object(ui2, "APP_DIR", self.host):
            another = ui2.DesktopApi.__new__(ui2.DesktopApi)
            for scope, expected in [("subtitle", other), ("score", self.path)]:
                self.assertEqual(another.workspace_script_request("get", dict(self.key, scope=scope)),
                                 dict(ok=True, path=str(expected), exists=True))
                self.assertEqual(self.request(scope=scope, project_id="new-project"),
                                 dict(ok=True, path="", exists=False))
        self.assertFalse((self.host / "界面设置.json").exists())
        saved = list(self.host.rglob("*.json"))
        self.assertEqual(len(saved), 2)
        self.assertCountEqual([json.loads(p.read_bytes()) for p in saved],
                              [{"path": str(self.path)}, {"path": str(other)}])

    def test_missing_file_and_clear_do_not_affect_other_records(self):
        self.request("set", path=str(self.path))
        self.request("set", path=str(self.path), scope="subtitle")
        moved = self.path.rename(self.path.with_suffix(".txt"))
        self.assertEqual(self.request(), dict(ok=True, path=str(self.path), exists=False))
        self.assertTrue(self.request("set", path=str(moved))["exists"])
        self.assertEqual(self.request()["path"], str(moved))
        for _ in range(2):
            self.assertEqual(self.request("set", path=""), dict(ok=True, path="", exists=False))
        self.assertEqual(self.request()["path"], "")
        self.assertEqual(self.request(scope="subtitle")["path"], str(self.path))
        self.assertEqual(moved.read_bytes(), b"unrelated document data")

    def test_rejected_input_cannot_replace_a_valid_choice(self):
        self.request("set", path=str(self.path))
        folder = self.root / "文件夹.docx"
        folder.mkdir()
        wrong = self.root / "旧版.doc"
        wrong.write_bytes(b"x")
        for invalid in (str(folder), str(wrong), "partial.txt", str(self.root / "缺少.txt"), None, 2):
            with self.subTest(invalid=invalid):
                self.assertFalse(self.request("set", path=invalid)["ok"])
        for fields in (dict(scope="../unsafe"), dict(scope="script"), dict(project_id=" ")):
            self.assertFalse(self.request("set", path=str(self.path), **fields)["ok"])
        self.assertFalse(self.request("set")["ok"])
        self.assertFalse(self.request("remove")["ok"])
        self.assertFalse(scripts.request(self.host, "get", [])["ok"])
        self.assertEqual(self.request()["path"], str(self.path))

    def test_corrupt_record_can_be_replaced_and_write_failures_are_reported(self):
        self.request("set", path=str(self.path))
        record, = self.host.rglob("*.json")
        record.write_bytes(b"invalid")
        self.assertFalse(self.request()["ok"])
        self.assertTrue(self.request("set", path=str(self.path))["ok"])
        with patch.object(scripts, "write", side_effect=PermissionError):
            self.assertFalse(self.request("set", path=str(self.path))["ok"])
        self.assertTrue(self.request()["exists"])

    def test_real_drop_bridge_passes_absolute_path_and_hit_coordinates(self):
        ui = load_ui()
        callbacks = []
        api = ui.DesktopApi.__new__(ui.DesktopApi)
        api._window = SimpleNamespace(run_js=callbacks.append)
        api.handle_file_drop(dict(dataTransfer=dict(files=[{"pywebviewFullPath": str(self.path)}]),
                                  clientX=172, clientY=238))
        call, = callbacks
        payload = call.split("window.__autoeditOnFileDrop(", 1)[1].removesuffix(");")
        files, x, y = json.loads("[" + payload + "]")
        self.assertEqual((files[0]["path"], files[0]["isFile"], x, y), (str(self.path), True, 172, 238))
        self.assertEqual(self.request()["path"], "")


if __name__ == "__main__":
    unittest.main()
