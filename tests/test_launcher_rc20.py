"""Compile the desktop launcher against a no-window child and a file-only error sink."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CSC = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
CHILD = """
using System;
using System.IO;
using System.Threading;

internal static class HeadlessChild
{
    private static int Main(string[] args)
    {
        File.WriteAllLines("args.txt", args);
        File.WriteAllText("cwd.txt", Directory.GetCurrentDirectory());
        Thread.Sleep(140);
        return Int32.Parse(Environment.GetEnvironmentVariable("TEST_CHILD_EXIT"));
    }
}
"""


@unittest.skipUnless(os.name == "nt" and CSC.is_file(), "Needs .NET Framework x64 compiler")
class WindowsLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        source = (ROOT / "launcher/WindowsLauncher.cs").read_text("utf-8-sig")
        # No GUI, including on failed assertions or negative startup probes.
        dialog = "MessageBox.Show(message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);"
        if source.count(dialog) != 1:
            raise AssertionError("Review the launcher's error sink before running these probes")
        quiet = source.replace(dialog, 'File.WriteAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, '
                                       '"error.txt"), Title + "\\n" + message);')
        for name, code in (("launcher", quiet), ("child", CHILD)):
            (cls.work / f"{name}.cs").write_text(code, encoding="utf-8-sig")
            subprocess.run([str(CSC), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                            "/reference:System.Windows.Forms.dll", f"/out:{name}.exe", f"{name}.cs"],
                           cwd=cls.work, check=True, creationflags=subprocess.CREATE_NO_WINDOW)

    def setUp(self):
        self.app = Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.work))) / "便携 #01 & A (离线)"
        self.python = self.app / "runtime/python/pythonw.exe"
        self.python.parent.mkdir(parents=True)
        self.python.write_bytes((self.work / "child.exe").read_bytes())
        self.script = self.app / "edit_ui.py"
        self.script.write_text("# fixture", "utf-8")
        self.launcher = self.app / "自动剪辑.exe"
        self.launcher.write_bytes((self.work / "launcher.exe").read_bytes())
        self.error = self.app / "error.txt"

    def launch(self, *args, code=0):
        return subprocess.run([str(self.launcher), *args], cwd=self.work,
                              env={**os.environ, "TEST_CHILD_EXIT": str(code)},
                              creationflags=subprocess.CREATE_NO_WINDOW, timeout=10).returncode

    def test_normal_launch_uses_private_interpreter_and_quoted_absolute_script(self):
        self.assertEqual(self.launch(), 0)
        self.assertEqual((self.app / "args.txt").read_text("utf-8-sig").splitlines(),
                         ["-I", "-B", "-X", "utf8", str(self.script)])
        self.assertEqual(Path((self.app / "cwd.txt").read_text("utf-8-sig")), self.app)
        self.assertFalse(self.error.exists())

    def test_check_propagates_status_without_a_dialog(self):
        self.assertEqual(self.launch("--check", code=23), 23)
        self.assertEqual((self.app / "args.txt").read_text("utf-8-sig").splitlines(),
                         ["-I", "-B", "-X", "utf8", str(self.script), "--check-startup"])
        self.assertFalse(self.error.exists())

    def test_webview_check_waits_and_propagates_failure_silently(self):
        self.assertEqual(self.launch("--check-ui", code=27), 27)
        self.assertEqual((self.app / "args.txt").read_text("utf-8-sig").splitlines(),
                         ["-I", "-B", "-X", "utf8", str(self.script), "--check-ui"])
        self.assertFalse(self.error.exists())

    def test_child_failure_before_window_is_actionable(self):
        self.assertNotEqual(self.launch(code=23), 0)
        detail = self.error.read_text("utf-8-sig")
        self.assertIn("0x00000017", detail)
        self.assertIn("校验公测包.cmd", detail)

    def test_missing_runtime_is_named_only_on_interactive_launch(self):
        self.python.unlink()
        self.assertNotEqual(self.launch("--check"), 0)
        self.assertFalse(self.error.exists())
        self.assertNotEqual(self.launch(), 0)
        self.assertIn(str(self.python), self.error.read_text("utf-8-sig"))

    def test_missing_ui_script_never_runs_an_unrelated_file_from_cwd(self):
        self.script.unlink()
        (self.work / "edit_ui.py").write_text("# unrelated", "utf-8")
        self.assertNotEqual(self.launch(), 0)
        self.assertIn(str(self.script), self.error.read_text("utf-8-sig"))
        self.assertFalse((self.app / "args.txt").exists())

    def test_empty_script_is_not_a_successful_python_exit(self):
        self.script.write_bytes(b"")
        self.assertNotEqual(self.launch("--check"), 0)
        self.assertFalse(self.error.exists())
        self.assertNotEqual(self.launch(), 0)
        self.assertIn("文件为空", self.error.read_text("utf-8-sig"))
        self.assertFalse((self.app / "args.txt").exists())


if __name__ == "__main__":
    unittest.main()
