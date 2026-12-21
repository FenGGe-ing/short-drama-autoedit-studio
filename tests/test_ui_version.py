"""Version checks for desktop, launcher, and the offline Vite entry point."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

BUILDER = Path(__file__).resolve().parents[1] / "benchmarks" / "build_ui_update.py"
spec = importlib.util.spec_from_file_location("autoedit_build_ui_update", BUILDER)
release = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(release)


class UiVersionTests(unittest.TestCase):
    def test_release_names_and_manual_heading(self):
        version = release.VERSION
        title = release.RELEASE_TITLE
        self.assertEqual(release.OUTPUT_NAME, f"自动剪辑_{version}_{title}更新包")
        self.assertEqual(release.MANIFEST_NAME, f"{version}_更新校验.json")
        self.assertEqual(release.LAUNCHER_NAME, "自动剪辑_v0.2.3.exe")
        guide = f"# 说明\n\n## 历史记录\n\n旧内容\n\n## {version} {title}\n\n本次更新\n"
        self.assertTrue(release.ui_release_guide(guide).startswith(f"# 说明\n\n## {version} {title}\n"))

    def test_rejects_either_stale_lock_version(self):
        with tempfile.TemporaryDirectory() as folder:
            frontend = Path(folder)
            version = release.VERSION.removeprefix("v")
            for top, package in (("0.0.0", version), (version, "0.0.0")):
                lock = {"version": top, "packages": {"": {"version": package}}}
                (frontend / "package-lock.json").write_text(json.dumps(lock), encoding="utf-8")
                with self.subTest(top=top), mock.patch.object(release, "FRONTEND_DIR", frontend):
                    with self.assertRaisesRegex(ValueError, "package-lock"):
                        release.verify_source_hygiene()

    def test_rejects_stale_launcher_window_title(self):
        with tempfile.TemporaryDirectory() as folder:
            source = release.LAUNCHER_CS.read_text(encoding="utf-8")
            title = f'private const string Title = "自动剪辑工作台 {release.VERSION}";'
            launcher = Path(folder) / "WindowsLauncher.cs"
            launcher.write_text(source.replace(title, title.replace(release.VERSION, "v0.0.0")), encoding="utf-8")
            with mock.patch.object(release, "LAUNCHER_CS", launcher):
                with self.assertRaisesRegex(ValueError, "启动器"):
                    release.verify_source_hygiene()

    def test_only_referenced_offline_script_can_satisfy_version_check(self):
        with tempfile.TemporaryDirectory() as folder:
            dist = Path(folder)
            assets = dist / "assets"
            assets.mkdir()
            (dist / "index.html").write_text('<script type="module" src="./assets/index-entry.js"></script>', encoding="utf-8")
            version = json.dumps(release.VERSION.removeprefix("v"))
            (assets / "index-unused.js").write_text(version, encoding="utf-8")
            entry = assets / "index-entry.js"
            entry.write_text('const version = "0.0.0";', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "离线界面"):
                release.verify_ui_version(dist)
            entry.write_text(f"const version = {version};", encoding="utf-8")
            release.verify_ui_version(dist)
