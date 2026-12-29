"""Offline Windows composition bridge packaging and fallback. Never construct a form."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import build_portable
import build_public
import build_release
import portable_delta
import wuc_build


HOST = ROOT / "界面.py"
KEY = wuc_build.OUTPUT.as_posix()
WINDOWS = Path(os.environ.get("SystemRoot", r"C:\Windows"))
CAN_BUILD = (os.name == "nt" and (WINDOWS / "Microsoft.NET/Framework64/v4.0.30319/csc.exe").is_file()
             and (WINDOWS / "System32/WinMetadata/Windows.UI.winmd").is_file())


class BridgeSourceTests(unittest.TestCase):
    def test_extracts_literal_without_executing_host_and_normalizes_newlines(self):
        code = b'raise AssertionError()\r\n_WUC_CS_SOURCE = r"""x\r\ny"""\r\n'
        self.assertEqual(wuc_build._source(code), b"x\ny")
        for invalid in (b"pass", b"_WUC_CS_SOURCE = build()", code + code):
            with self.assertRaises(ValueError):
                wuc_build._source(invalid)

    def test_bad_compiler_output_does_not_replace_a_file_plan(self):
        files = {wuc_build.HOST: HOST, wuc_build.OUTPUT: b"old"}
        with patch.object(wuc_build, "_compile", return_value=b"MZ broken"), self.assertRaises(ValueError):
            wuc_build.add_bridge(files)
        self.assertEqual(files, {wuc_build.HOST: HOST, wuc_build.OUTPUT: b"old"})


@unittest.skipUnless(CAN_BUILD, "Needs Windows WinMetadata and .NET Framework x64 compiler")
class BridgePackagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {wuc_build.HOST: HOST, wuc_build.OUTPUT: b"stale overlay"}
        wuc_build.add_bridge(cls.files)
        cls.dll = cls.files[wuc_build.OUTPUT]
        cls.host = cls.files[wuc_build.HOST]

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_rejects_older_host_even_with_a_verified_dll(self):
        wuc_build.verify_bridge(self.dll, self.host)
        other = self.host.replace(b"namespace AutoEditWinComp", b"namespace OtherWinComp")
        self.assertNotEqual(other, self.host)
        with self.assertRaises(ValueError):
            wuc_build.verify_bridge(self.dll, other)

    def assert_manifests(self, folder):
        primary = json.loads((folder / build_release.MANIFEST).read_bytes())
        full = json.loads((folder / portable_delta.FULL_MANIFEST).read_bytes())
        self.assertEqual((folder / KEY).read_bytes(), self.dll)
        self.assertEqual(primary[KEY], build_release.info(self.dll))
        self.assertEqual(full["files"][KEY], primary[KEY])

    def test_cumulative_update_refreshes_both_rc14_manifests(self):
        reference = dict(product='自动剪辑工作台', files={})
        changes = {k.as_posix(): build_release.info(v) for k, v in self.files.items()}
        inventories = portable_delta.updated_inventories(reference, '0.4.1-rc.20', changes, {})
        primary = json.loads(inventories[build_release.MANIFEST])
        full = json.loads(inventories[portable_delta.FULL_MANIFEST])
        self.assertEqual(primary[KEY], build_release.info(self.dll))
        self.assertEqual(full['files'][KEY], primary[KEY])

    @staticmethod
    def fake_launcher(folder, icon):
        launcher = folder / build_release.LAUNCHER
        launcher.write_bytes(b"launcher")
        return launcher

    def test_public_build_replaces_same_size_runtime_cache(self):
        old = self.folder / KEY
        old.parent.mkdir(parents=True)
        old.write_bytes(b"0" * len(self.dll))
        plan = {wuc_build.HOST: self.host}, {}, {}
        with (patch.object(build_public, "public_plan", return_value=plan),
              patch.object(build_portable, "compile_launcher", self.fake_launcher),
              patch.object(wuc_build, "_compile", return_value=self.dll)):
            build_public.stage_public(self.folder, None, None, None,
                                      runtime_cache={KEY: build_release.info(old)})
        self.assert_manifests(self.folder)

    def test_portable_build_includes_dll_in_both_manifests(self):
        plan = {wuc_build.HOST: self.host}, {}, {}
        with (patch.object(build_portable, "RELEASES", self.folder),
              patch.object(build_portable, "portable_files", return_value=plan),
              patch.object(build_portable, "compile_launcher", self.fake_launcher),
              patch.object(wuc_build, "_compile", return_value=self.dll),
              patch.object(build_portable.subprocess, "run")):
            output = build_portable.assemble()
        self.assert_manifests(output)

    @unittest.skipUnless(importlib.util.find_spec("clr") is not None, "Needs pythonnet")
    def test_real_bridge_loads_or_falls_back_in_separate_processes(self):
        probe = """
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("host", sys.argv[1])
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)
ui.APP_DIR = Path(sys.argv[2])
module = ui._ensure_wuc_types()
assert module is not None, ui._WUC_STATE
assert module is ui._ensure_wuc_types()
assert module.NoRedirForm.RestoreRedirectionBitmap and module.AppBackdropTarget.Sync
print(ui._WUC_STATE["origin"])
"""
        marker = wuc_build._marker(wuc_build._source(self.host)).encode("ascii")
        stale = self.dll.replace(marker, b"_" * len(marker))
        for label, dll, manifest, expect in [
                ("prebuilt", self.dll, self.dll, "packaged"),
                ("old_package", None, None, "compiled"),
                ("bad_checksum", self.dll, stale, "compiled"),
                ("stale_source", stale, stale, "compiled"),
                ("corrupt_image", marker, marker, "compiled")]:
            with self.subTest(label=label):
                folder = self.folder / label
                (folder / "runtime").mkdir(parents=True)
                if dll is not None:
                    (folder / KEY).write_bytes(dll)
                    (folder / build_release.MANIFEST).write_bytes(
                        build_release.json_bytes({KEY: build_release.info(manifest)}))
                result = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", probe,
                                         str(HOST), str(folder)], cwd=self.folder, capture_output=True,
                                        timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
                self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace")[-1200:])
                self.assertEqual(result.stdout.strip().splitlines()[-1].decode(), expect)


if __name__ == "__main__":
    unittest.main()
