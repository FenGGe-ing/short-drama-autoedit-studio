"""Pure stdlib: synthetic Vite outputs, no desktop, browser, Node or media."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "benchmarks/verify_ui_assets.py"
spec = importlib.util.spec_from_file_location("verify_ui_assets", MODULE)
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    path.write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def chunk(imports=(), dynamic=(), assets=()):
    return {"imports": imports, "dynamicImports": dynamic, "assets": assets}


class UiAssetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "构建 # &"
        self.front = self.root / "frontend"
        self.dist = self.root / "ui_dist"
        self.record = self.front / ".cache/ui-build.json"
        write(self.root / "界面.py", 'APP_VERSION = "v1.2.3"\n')
        write(self.root / "launcher/WindowsLauncher.cs", '[assembly: AssemblyInformationalVersion("v1.2.3")]')
        inputs = {
            "package.json": '{"version":"1.2.3"}',
            "package-lock.json": '{"version":"1.2.3","packages":{"":{"version":"1.2.3"}}}',
            "index.html": "source", "tsconfig.json": "{}", "vite.config.ts": "config",
            "vite.ui-receipt.ts": "plugin", "public/icon.ico": "icon",
            "src/main.tsx": "source", "src/lib/virtualLibraryMock.ts": "preview",
        }
        self.html = ('<script type="module" src="./js/start.js"></script>'
                     '<link rel="stylesheet" href="./theme.css"><link href="./icon.ico" rel="icon">'
                     '<link rel="modulepreload" href="./js/shared.js">')
        files = {
            "index.html": self.html, "icon.ico": "icon", "theme.css": "body {}",
            "js/start.js": 'const version="1.2.3";import "./shared.js";',
            "js/shared.js": 'import("./sample.js")', "js/sample.js": 'import "./shared.js";',
            "license.txt": "license",
        }
        self.receipt = {
            "schema": 1, "version": "1.2.3", "entry": "js/start.js", "preview": "js/sample.js",
            "inputs": {k: write(self.front / k, v) for k, v in inputs.items()},
            "files": {k: write(self.dist / k, v) for k, v in files.items()},
            "chunks": {"js/start.js": chunk(["js/shared.js"], assets=["theme.css"]),
                       "js/shared.js": chunk(dynamic=["js/sample.js"]),
                       "js/sample.js": chunk(["js/shared.js"], assets=["license.txt"])},
        }
        self.save()

    def save(self):
        write(self.record, json.dumps(self.receipt))

    def test_relative_graph_with_cycle_and_merged_inventory(self):
        result = ui.verify_ui_assets(self.root)
        self.assertEqual(result["entry"], "ui_dist/js/start.js")
        self.assertEqual(result["preview"], "ui_dist/js/sample.js")
        merged = {**result["files"], "other.py": {}, "ui_dist/js/old.js": {}}
        self.assertEqual(ui.verify_ui_assets(self.root, inventory={"files": merged}), result)
        # A matching old filename elsewhere, or even matching bytes at the wrong path, cannot fill the gap.
        merged["ui_dist/js/old.js"] = merged.pop(result["preview"])
        with self.assertRaisesRegex(ValueError, "合成清单.*sample.js"):
            ui.verify_ui_assets(self.root, inventory=merged)
        merged[result["preview"]] = merged["ui_dist/js/shared.js"]
        with self.assertRaisesRegex(ValueError, "指纹.*sample.js"):
            ui.verify_ui_assets(self.root, inventory=merged)

    def test_no_receipt_or_same_version_stale_source(self):
        self.record.unlink()
        with self.assertRaisesRegex(ValueError, "npm run build"):
            ui.verify_ui_assets(self.root)
        self.save()
        write(self.front / "src/main.tsx", "edited")
        with self.assertRaisesRegex(ValueError, "界面源码.*main.tsx"):
            ui.verify_ui_assets(self.root)

    def test_new_input_and_stale_config_are_not_ignored(self):
        extra = self.front / "src/added.ts"
        write(extra, "added")
        with self.assertRaisesRegex(ValueError, "added.ts"):
            ui.verify_ui_assets(self.root)
        extra.unlink()
        write(self.front / "vite.config.ts", "changed")
        with self.assertRaisesRegex(ValueError, "vite.config.ts"):
            ui.verify_ui_assets(self.root)

    def test_old_page_same_version_same_length_and_extra_chunk(self):
        extra = self.dist / "js/old.js"
        write(extra, 'const version="1.2.3";')
        with self.assertRaisesRegex(ValueError, "old.js"):
            ui.verify_ui_assets(self.root)
        extra.unlink()
        entry = self.dist / "js/start.js"
        write(entry, entry.read_text().replace("const", "var  "))
        with self.assertRaisesRegex(ValueError, "指纹.*start.js"):
            ui.verify_ui_assets(self.root)

    def test_missing_output_including_lazy_chunk(self):
        for name in self.receipt["files"]:
            with self.subTest(name=name):
                path = self.dist / name
                data = path.read_bytes()
                path.unlink()
                with self.assertRaisesRegex(ValueError, name):
                    ui.verify_ui_assets(self.root)
                path.write_bytes(data)

    def test_incomplete_graph_cannot_be_hidden_by_a_matching_file_list(self):
        del self.receipt["files"]["js/sample.js"]
        (self.dist / "js/sample.js").unlink()
        self.save()
        with self.assertRaisesRegex(ValueError, "依赖图.*sample.js"):
            ui.verify_ui_assets(self.root)
        self.receipt["chunks"]["js/shared.js"] = chunk()
        self.save()
        with self.assertRaisesRegex(ValueError, "预览模块"):
            ui.verify_ui_assets(self.root)

    def test_unsafe_paths_and_wrong_html_entry_even_with_updated_hash(self):
        for ref in ("./../x.js", "./%2e%2e/x.js", "//host/x.js", "C:/x.js", "./js/shared.js"):
            with self.subTest(ref=ref):
                html = self.html.replace("./js/start.js", ref)
                self.receipt["files"]["index.html"] = write(self.dist / "index.html", html)
                self.save()
                with self.assertRaisesRegex(ValueError, "路径|模块入口"):
                    ui.verify_ui_assets(self.root)

    def test_dynamic_path_and_nested_asset_must_be_local_and_present(self):
        for item, message in ((chunk(dynamic=["../bad.js"]), "路径"),
                              (chunk(assets=["missing.woff"]), "missing.woff")):
            with self.subTest(message=message):
                self.receipt["chunks"]["js/sample.js"] = item
                self.save()
                with self.assertRaisesRegex(ValueError, message):
                    ui.verify_ui_assets(self.root)

    def test_version_bound_to_real_entry_host_launcher_and_lock(self):
        for name, message in (("界面.py", "桌面宿主"), ("launcher/WindowsLauncher.cs", "启动器"),
                              ("frontend/package-lock.json", "package-lock")):
            with self.subTest(name=name):
                path = self.root / name
                data = path.read_bytes()
                path.write_bytes(data.replace(b"1.2.3", b"1.2.4"))
                with self.assertRaisesRegex(ValueError, message):
                    ui.verify_ui_assets(self.root)
                path.write_bytes(data)
        name = self.receipt["entry"]
        self.receipt["files"][name] = write(self.dist / name, 'const version="1.2.4";')
        self.save()
        with self.assertRaisesRegex(ValueError, "入口脚本版本"):
            ui.verify_ui_assets(self.root)


if __name__ == "__main__":
    unittest.main()
