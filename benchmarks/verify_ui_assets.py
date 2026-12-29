"""Read-only UI preflight. Run after `npm run build` in frontend, before staging.

python -I -B benchmarks/verify_ui_assets.py [--dist ui_dist] [--inventory merged.json]
On success stdout is JSON: {version, entry, preview, files}. Paths include ui_dist/.
The optional inventory is the *merged* path -> {bytes, sha256} map (or a full
snapshot with `files`), not the delta alone. Never ship frontend/.cache.
"""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _local(name):
    # Vite emits plain relative paths. Never normalize a URL, drive, ADS or
    # encoded traversal into a different on-disk name during the comparison.
    if (not isinstance(name, str) or any(c in name for c in "\\:%?#\0")
            or any(not part or part.endswith((".", " ")) for part in name.split("/"))):
        raise ValueError(f"无效的界面资源路径：{name!r}")
    return name


def _scan(directory, names):
    result = {}
    seen = set()

    def visit(path):
        name = _local(path.relative_to(directory).as_posix())
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            raise ValueError(f"界面文件不能通过链接读取：{name}")
        if path.is_dir():
            for child in path.iterdir():
                visit(child)
            return
        if not path.is_file() or name.casefold() in seen:
            raise ValueError(f"界面文件缺失或路径重复：{name}")
        seen.add(name.casefold())
        data = path.read_bytes()
        result[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    if directory.is_symlink() or getattr(directory, 'is_junction', lambda: False)():
        raise ValueError(f"界面目录不能使用链接：{directory.name}")
    for filename in names:
        visit(directory / filename)
    return result


def _compare(expected, actual, label, *, exact=True):
    for name, info in expected.items():
        _local(name)
        if name not in actual:
            raise ValueError(f"{label}缺少 {name}，请重新构建或补齐增量。")
        if actual[name] != info:
            raise ValueError(f"{label}与构建指纹不符：{name}，请重新构建。")
    if exact and (extra := actual.keys() - expected.keys()):
        raise ValueError(f"{label}含未记录的文件：{min(extra)}，请重新构建。")


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "base":
            raise ValueError("离线入口禁止使用 base 重定向。")
        if tag == "script":
            if fields.get("type") != "module":
                raise ValueError("离线入口不是模块脚本。")
            self.scripts.append(self.reference(fields.get("src")))
        elif tag == "link":
            self.links.append((fields.get("rel"), self.reference(fields.get("href"))))

    @staticmethod
    def reference(url):
        if not url or not url.startswith("./"):
            raise ValueError(f"离线入口应引用本地相对路径：{url!r}")
        return _local(url[2:])


def _check_graph(dist, receipt, files):
    entry, preview, chunks = receipt["entry"], receipt["preview"], receipt["chunks"]
    page = _Page()
    page.feed((dist / "index.html").read_text(encoding="utf-8-sig"))
    page.close()
    if page.scripts != [entry] or not _local(entry).endswith(".js"):
        raise ValueError(f"index.html 的模块入口与构建记录不一致：{entry}")
    if not {"icon", "stylesheet"}.issubset(rel for rel, _ in page.links):
        raise ValueError("index.html 缺少图标或样式入口。")
    for rel, name in page.links:
        if name not in files or (rel == "modulepreload" and name not in chunks):
            raise ValueError(f"index.html 引用了缺失的 {rel} 资源：{name}")

    # Rollup reports resolved output paths, including nested imports and cycles.
    pending, visited, dynamic = [entry], set(), set()
    while pending:
        name = _local(pending.pop())
        if name in visited:
            continue
        if name not in chunks or name not in files:
            raise ValueError(f"界面依赖图缺少模块：{name}")
        visited.add(name)
        chunk = chunks[name]
        for asset in chunk["assets"]:
            if _local(asset) not in files:
                raise ValueError(f"{name} 缺少引用资源：{asset}")
        pending.extend(chunk["imports"])
        pending.extend(chunk["dynamicImports"])
        dynamic.update(chunk["dynamicImports"])
    if preview not in dynamic or preview == entry:
        raise ValueError(f"入口无法动态加载虚拟素材库预览模块：{preview}")
    if visited != chunks.keys():
        raise ValueError(f"存在入口不可达的界面模块：{min(chunks.keys() - visited)}")
    if json.dumps(receipt["version"]) not in (dist / entry).read_text(encoding="utf-8"):
        raise ValueError(f"当前入口脚本版本不符：{entry}")


def verify_ui_assets(root=ROOT, *, distribution=None, inventory=None):
    """Return the complete UI input for delta comparison; raise on stale/missing assets."""
    root = Path(root)
    frontend = root / "frontend"
    dist = Path(distribution) if distribution is not None else root / "ui_dist"
    record = frontend / ".cache/ui-build.json"
    if not record.is_file():
        raise ValueError("缺少 frontend/.cache/ui-build.json，不能复用旧界面，请执行 npm run build。")
    receipt = json.loads(record.read_bytes())
    version = json.loads((frontend / "package.json").read_bytes())["version"]
    lock = json.loads((frontend / "package-lock.json").read_bytes())
    if receipt["schema"] != 1 or receipt["version"] != version:
        raise ValueError("工作台构建记录过期或版本不符，请重新构建。")
    if lock["version"] != version or lock["packages"][""]["version"] != version:
        raise ValueError("package-lock.json 与工作台版本不符。")
    if f'APP_VERSION = "v{version}"' not in (root / "界面.py").read_text(encoding="utf-8").splitlines():
        raise ValueError("桌面宿主版本与工作台不符。")
    launcher = (root / "launcher/WindowsLauncher.cs").read_text(encoding="utf-8")
    if f'AssemblyInformationalVersion("v{version}")' not in launcher:
        raise ValueError("启动器版本与工作台不符。")
    names = ["index.html", "package.json", "package-lock.json", "tsconfig.json", "src", "public",
             *(p.name for p in frontend.glob("vite.*.ts"))]
    _compare(receipt["inputs"], _scan(frontend, names), "界面源码")
    files = _scan(dist, (p.name for p in dist.iterdir()))
    _compare(receipt["files"], files, "ui_dist")
    for name, info in files.items():
        if not info["bytes"]:
            raise ValueError(f"界面文件为空：{name}")
    _check_graph(dist, receipt, files)
    required = {"ui_dist/" + name: info for name, info in sorted(files.items())}
    if inventory is not None:
        rows = inventory.get("files", inventory)
        if not isinstance(rows, dict):
            raise ValueError("合成清单应为文件路径到指纹的映射。")
        _compare(required, rows, "合成清单", exact=False)
    return {"version": "v" + version, "entry": "ui_dist/" + receipt["entry"],
            "preview": "ui_dist/" + receipt["preview"], "files": required}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, help="完整的前端构建目录，默认仓库 ui_dist")
    parser.add_argument("--inventory", type=Path, help="叠加更新后的完整或主要文件清单")
    args = parser.parse_args()
    try:
        inventory = json.loads(args.inventory.read_bytes()) if args.inventory else None
        if args.inventory and not isinstance(inventory, dict):
            raise ValueError("合成清单不是 JSON 对象。")
        result = verify_ui_assets(distribution=args.dist, inventory=inventory)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"界面校验失败：{error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
