"""Build the desktop UI overlay for a v0.2.2 portable installation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4


SOURCE = Path(__file__).resolve().parents[1]
RELEASES = SOURCE.parent / "发布"
BASE_PORTABLE = RELEASES / "小吱自动剪辑优化版_v0.2.2_免安装"
SCORE_OVERLAY = RELEASES / "小吱自动剪辑优化版_v0.2.8_后端增量包"
SCORE_WORK = SOURCE / "验收/正式音效标定/剪辑后端_基于v0.2.8_测试增量"
VERSION = "v" + json.loads((SOURCE / "frontend/package.json").read_bytes())["version"]
RELEASE_TITLE = "工作台"
RELEASE_HEADING = f"{VERSION} {RELEASE_TITLE}"
OUTPUT_NAME = f"自动剪辑_{VERSION}_{RELEASE_TITLE}更新包"
LAUNCHER_NAME = "自动剪辑_v0.2.3.exe"  # Keep existing shortcuts working after the UI update.
MANIFEST_NAME = f"{VERSION}_更新校验.json"
ICON_PATH = SOURCE / "launcher" / "app_icon.ico"
LAUNCHER_CS = SOURCE / "launcher" / "WindowsLauncher.cs"
FRONTEND_DIR = SOURCE / "frontend"
UI_DIST_DIR = SOURCE / "ui_dist"
SITE_PACKAGES_REL = Path("runtime/python/Lib/site-packages")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_info(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def ui_release_guide(guide: str) -> str:
    # The shared manual also records independent engine releases. Lead this
    # overlay with its own installation instructions and retain the other notes.
    introduction, *sections = guide.rstrip().split("\n## ")
    current, = (section for section in sections if section.splitlines()[0] == RELEASE_HEADING)
    ordered = [current, *(section for section in sections if section != current)]
    return introduction.rstrip() + "\n\n" + "\n\n".join("## " + section.rstrip() for section in ordered) + "\n"


def verify_glass_source(distribution: Path) -> dict:
    kit = FRONTEND_DIR / "src/components/liquid-glass"
    record = kit / "UPSTREAM.json"
    source = json.loads(record.read_bytes())
    for name, digest in source["sha256"].items():
        if sha256_file(kit / name) != digest:
            raise ValueError(f"Liquid Glass 源码与固定版本不符：{name}")
    for patch in source["localPatches"]:
        adapter = (FRONTEND_DIR / patch["path"]).resolve(strict=True)
        target = (FRONTEND_DIR / patch["target"]).resolve(strict=True).relative_to(kit)
        if target.as_posix() not in source["sha256"] or not adapter.is_relative_to(FRONTEND_DIR):
            raise ValueError(f"Liquid Glass 适配清单路径不符：{patch['path']}")
        if sha256_file(adapter) != patch["sha256"]:
            raise ValueError(f"Liquid Glass 适配代码与来源清单不符：{patch['path']}")
    dependencies = json.loads((FRONTEND_DIR / "package.json").read_bytes())["dependencies"]
    if any(dependencies.get(k) != v for k, v in source["dependencies"].items()):
        raise ValueError("Liquid Glass SDK 版本与来源清单不符。")
    manifest, = (distribution / "assets").glob("UPSTREAM-*.json")
    runtime, = (distribution / "assets").glob("liquid-glass-*.js")
    if manifest.read_bytes() != record.read_bytes():
        raise ValueError("界面资源中的 Liquid Glass 来源清单与源码不符。")
    return {
        "repository": source["repository"],
        "revision": source["revision"],
        "local_patches": source["localPatches"],
        "source_manifest": "ui_dist/" + manifest.relative_to(distribution).as_posix(),
        "runtime_bundle": "ui_dist/" + runtime.relative_to(distribution).as_posix(),
    }


def build_frontend() -> None:
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm_cmd:
        raise FileNotFoundError("找不到 npm.cmd，无法构建前端界面。")
    print("正在执行前端类型检查与生产构建…", flush=True)
    subprocess.run([npm_cmd, "run", "typecheck"], cwd=FRONTEND_DIR, check=True)
    subprocess.run([npm_cmd, "run", "build"], cwd=FRONTEND_DIR, check=True)
    index_html = UI_DIST_DIR / "index.html"
    if not index_html.is_file():
        raise FileNotFoundError(f"前端构建未生成 {index_html}")


def compile_launcher(output_file: Path, icon: Path) -> None:
    framework = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319"
    csc = framework / "csc.exe"
    if not csc.is_file():
        raise FileNotFoundError(f"找不到 C# 编译器：{csc}")
    print(f"正在编译启动器 {output_file.name}…", flush=True)
    subprocess.run(
        [
            str(csc),
            "/nologo",
            "/utf8output",
            "/codepage:65001",
            "/target:winexe",
            "/platform:x64",
            "/optimize+",
            "/reference:System.Windows.Forms.dll",
            f"/out:{output_file}",
            f"/win32icon:{icon}",
            str(LAUNCHER_CS),
        ],
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def should_skip_package_file(relative: Path) -> bool:
    parts_lower = [part.casefold() for part in relative.parts]
    if "__pycache__" in parts_lower or "tests" in parts_lower or "test" in parts_lower:
        return True
    if relative.suffix.casefold() in {".pyc", ".pyo"}:
        return True
    return False


def collect_pywebview_delta(base_portable: Path, destination_site_packages: Path) -> list[str]:
    base_site = (base_portable / SITE_PACKAGES_REL).resolve()
    base_python = (base_portable / "runtime/python/python.exe").resolve()
    if not base_python.is_file():
        raise FileNotFoundError(f"找不到基准便携包 Python：{base_python}")
    if not base_site.is_dir():
        raise FileNotFoundError(f"找不到基准便携包 site-packages：{base_site}")

    existing_top = {entry.name.casefold() for entry in base_site.iterdir()}
    # Also explicitly block overwriting core runtime packages even if named differently
    protected_prefixes = ("torch", "typing_extensions", "setuptools", "pip", "sympy", "networkx", "jinja2", "markupsafe", "fsspec", "filelock", "mpmath", "zstandard")

    print("正在隔离目录提取 pywebview 离线最小依赖…", flush=True)
    with tempfile.TemporaryDirectory(prefix="autoedit_pywebview_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        subprocess.run(
            [
                str(base_python),
                "-m",
                "pip",
                "install",
                "--target",
                str(tmp_path),
                "--no-compile",
                "--no-warn-script-location",
                "pywebview==6.2.1",
            ],
            check=True,
        )

        copied_top = []
        destination_site_packages.mkdir(parents=True, exist_ok=True)
        for item in sorted(tmp_path.iterdir()):
            name_lower = item.name.casefold()
            if name_lower == "bin":
                continue
            if name_lower in existing_top or name_lower.startswith(protected_prefixes):
                print(f"  跳过既有依赖：{item.name}", flush=True)
                continue

            target = destination_site_packages / item.name
            if item.is_file():
                if not should_skip_package_file(Path(item.name)):
                    shutil.copy2(item, target)
                    copied_top.append(item.name)
            elif item.is_dir():
                for file in item.rglob("*"):
                    if not file.is_file():
                        continue
                    rel = file.relative_to(item)
                    if should_skip_package_file(rel):
                        continue
                    out = target / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(file, out)
                copied_top.append(item.name)

    if not any(name.casefold() == "webview" for name in copied_top):
        raise RuntimeError("未能提取 pywebview 依赖包。")
    return copied_top


def ui_overlay_manifest(overlay: Path) -> dict:
    manifests = list(overlay.glob("v*_更新校验.json"))
    if len(manifests) != 1:
        raise ValueError(f"复用目录须有一份 UI 更新校验清单：{overlay}")
    return json.loads(manifests[0].read_bytes())


def reuse_pywebview_delta(overlay: Path, base_portable: Path, destination_site: Path) -> list[str]:
    """Reuse only the dependency files recorded in a previously verified UI overlay."""
    manifest = ui_overlay_manifest(overlay)
    source_site = (overlay / SITE_PACKAGES_REL).resolve(strict=True)
    base_site = (base_portable / SITE_PACKAGES_REL).resolve(strict=True)
    packages = set(manifest["delta_packages"])
    if manifest["base_version"] != "v0.2.2" or "pywebview-6.2.1.dist-info" not in packages:
        raise ValueError("依赖来源与 v0.2.3 界面的便携运行环境不匹配。")

    copied = set()
    for name, expected in manifest["files"].items():
        relative = Path(name)
        if not relative.is_relative_to(SITE_PACKAGES_REL):
            continue
        member = relative.relative_to(SITE_PACKAGES_REL)
        source = (source_site / member).resolve(strict=True)
        if not member.parts or ".." in member.parts or not source.is_relative_to(source_site):
            raise ValueError(f"依赖路径越界：{name}")
        package = member.parts[0]
        if package not in packages or (base_site / package).exists():
            raise ValueError(f"依赖与更新清单或底包冲突：{name}")
        target = destination_site / member
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_info(target) != expected:
            raise ValueError(f"依赖校验不符：{name}")
        copied.add(package)

    if copied != packages or "webview" not in copied:
        raise ValueError("现有 UI 更新包的依赖清单不完整。")
    return sorted(copied)


def verify_source_hygiene() -> None:
    version = VERSION.removeprefix("v")
    lock = json.loads((FRONTEND_DIR / "package-lock.json").read_bytes())
    if lock.get("version") != version or lock.get("packages", {}).get("", {}).get("version") != version:
        raise ValueError("前端 package.json 与 package-lock.json 的版本号不同。")

    ui_source = (SOURCE / "界面.py").read_text(encoding="utf-8")
    if f'APP_VERSION = "{VERSION}"' not in ui_source.splitlines():
        raise ValueError("桌面宿主和前端的版本号不同。")
    if "import tkinter" in ui_source or "from tkinter" in ui_source:
        raise ValueError("界面.py 仍包含 tkinter 导入，未完成彻底迁移。")

    launcher_source = LAUNCHER_CS.read_text(encoding="utf-8")
    if "小吱" in launcher_source:
        raise ValueError(f"{LAUNCHER_CS.name} 仍包含旧品牌字样“小吱”。")
    # RC suffixes belong to the product version. Numeric assembly versions stay at x.y.z.0.
    numeric = version.partition("-")[0] + ".0"
    launcher_fields = (
        f'AssemblyDescription("自动剪辑工作台 {VERSION} 便携启动器")',
        f'AssemblyVersion("{numeric}")',
        f'AssemblyFileVersion("{numeric}")',
        f'AssemblyInformationalVersion("{VERSION}")',
        f'private const string Title = "自动剪辑工作台 {VERSION}";',
    )
    if not all(field in launcher_source for field in launcher_fields):
        raise ValueError("便携启动器和桌面宿主的版本号不同。")

    frontend_src = FRONTEND_DIR / "src"
    files_to_check = list(sorted(frontend_src.rglob("*")))
    index_html = FRONTEND_DIR / "index.html"
    if index_html.is_file():
        files_to_check.append(index_html)

    for file in files_to_check:
        if not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if "小吱" in text:
            rel = file.relative_to(SOURCE).as_posix()
            raise ValueError(f"前端源码 {rel} 仍包含旧品牌字样“小吱”。")


def verify_ui_version(distribution: Path) -> None:
    # Check the script actually loaded by the offline entry page, including reused builds.
    index = (distribution / "index.html").read_text(encoding="utf-8")
    entries = [p for p in (distribution / "assets").glob("index-*.js")
               if f'src="./assets/{p.name}"' in index]
    version = json.dumps(VERSION.removeprefix("v"))
    if len(entries) != 1 or version not in entries[0].read_text(encoding="utf-8"):
        raise ValueError(f"离线界面入口与 {VERSION} 不符，请重新构建 ui_dist。")


def copy_subtitle_workspace(staging: Path, subtitle_kit: Path) -> None:
    kit = subtitle_kit.resolve(strict=True) / "app"
    version = (kit / "resolve_kit" / "__init__.py").read_text(encoding="utf-8")
    if '__version__ = "0.1.13"' not in version:
        raise ValueError("字幕尾帧工作区需要已验收的字幕尾帧工具 v0.1.13 源码。")
    destination = staging / "subtitle_kit" / "app"
    for name in ("resolve_kit", "presets"):
        shutil.copytree(kit / name, destination / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for relative in (
        "engine/subtitle_workspace.py", "engine/subtitle_workspace_worker.py",
        "engine/subtitle_timeline.py", "engine/subtitle_language/script_spelling.py",
    ):
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / relative, target)


def copy_checked_file(root: Path, relative: Path, expected: dict, staging: Path) -> None:
    root = root.resolve(strict=True)
    source = (root / relative).resolve(strict=True)
    if relative.is_absolute() or ".." in relative.parts or not source.is_relative_to(root):
        raise ValueError(f"更新文件路径越界：{relative}")
    target = staging / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if file_info(target) != expected:
        raise ValueError(f"更新文件校验不符：{relative}")


def copy_reviewed_ui(work: Path, staging: Path) -> str:
    record = work / "工作件校验.json"
    receipt = json.loads(record.read_bytes())
    if receipt["验收版本"] != VERSION:
        raise ValueError("界面工作件与宿主的版本不符。")
    for name, expected in receipt["源码"].items():
        source = (SOURCE / name).resolve(strict=True)
        if not source.is_relative_to(FRONTEND_DIR) or file_info(source) != expected:
            raise ValueError(f"界面源码与验收记录不符：{name}")
    files = receipt["构建文件"]
    actual = {p.relative_to(work).as_posix() for p in (work / "ui_dist").rglob("*") if p.is_file()}
    if "ui_dist/index.html" not in files or actual != set(files):
        raise ValueError("界面工作件缺少入口或与构建清单不一致。")
    for name, expected in files.items():
        copy_checked_file(work, Path(name), expected, staging)
    return sha256_file(record)


def reuse_subtitle_workspace(overlay: Path, staging: Path, *, manifest: dict | None = None) -> None:
    if manifest is None:
        manifest = ui_overlay_manifest(overlay)
    if manifest.get("subtitle_kit_version") != "0.1.13":
        raise ValueError("请使用已发布的字幕尾帧界面包，或指定字幕尾帧工具 v0.1.13 源码目录。")
    workspace = {"engine/subtitle_workspace.py", "engine/subtitle_workspace_worker.py"}
    if not workspace.issubset(manifest["files"]):
        raise ValueError("复用目录缺少字幕尾帧工作区。")
    for name, expected in manifest["files"].items():
        if name.startswith("subtitle_kit/app/") or name in workspace:
            copy_checked_file(overlay, Path(name), expected, staging)
    version = (staging / "subtitle_kit/app/resolve_kit/__init__.py").read_text(encoding="utf-8")
    if '__version__ = "0.1.13"' not in version or not (staging / "subtitle_kit/app/presets").is_dir():
        raise ValueError("复用的字幕尾帧工具版本或预设目录不符。")


def copy_score_workspace(overlay: Path, base_portable: Path, staging: Path, work: Path = SCORE_WORK) -> dict:
    manifest_path = overlay / "增量清单.json"
    manifest = json.loads(manifest_path.read_bytes())
    previous = manifest["previous_files"]
    prior_entrypoints = {"engine/score_workspace.py", "engine/score_workspace_worker.py"}
    if (manifest["version"] != "v0.2.8" or set(previous) != set(manifest["files"]) or
            not prior_entrypoints.issubset(previous)):
        raise ValueError("配乐音效后端增量清单与 v0.2.8 接口不匹配。")
    for name, expected in manifest["files"].items():
        relative = Path(name)
        if not relative.is_relative_to("engine") or ".." in relative.parts or relative.suffix != ".py":
            raise ValueError(f"配乐音效增量文件路径无效：{name}")
        installed = (base_portable / relative).resolve()
        if not installed.is_relative_to(base_portable):
            raise ValueError(f"底包文件路径越界：{name}")
        actual = file_info(installed) if installed.is_file() else None
        if actual != previous[name]:
            raise ValueError(f"便携底包与已发布配乐音效增量的替换前校验不符：{name}")
        copy_checked_file(overlay / "更新文件", relative, expected, staging)
    # The tested base includes the integrated v0.2.8 UI entrypoints.
    record = work / "增量清单.json"
    handoff = json.loads(record.read_bytes())
    changes = handoff["files"]
    prior_ui = RELEASES / "自动剪辑_v0.2.8_配乐音效更新包"
    prior_record = prior_ui / "v0.2.8_更新校验.json"
    if (handoff["work_baseline"] != manifest["version"] or set(changes) != set(handoff["previous_files"])
            or sha256_file(prior_record) != handoff["install_overlay"]["manifest_sha256"]
            or sha256_file(base_portable / "主要文件校验.json") != handoff["install_base"]["manifest_sha256"]):
        raise ValueError("剪辑交接记录与实际整合基线不一致。")
    prior_files = json.loads(prior_record.read_bytes())["files"]
    for name in prior_entrypoints:
        copy_checked_file(prior_ui, Path(name), prior_files[name], staging)
    for name, expected in changes.items():
        relative = Path(name)
        if not (relative.is_relative_to("engine") or relative == Path("edit_job.py")) or ".." in relative.parts or relative.suffix != ".py":
            raise ValueError(f"剪辑交接文件路径无效：{name}")
        installed = (prior_ui if name in prior_files else base_portable) / relative
        before = file_info(installed) if installed.is_file() else None
        if before != handoff["previous_files"][name] or file_info(SOURCE / relative) != expected:
            raise ValueError(f"剪辑交接的基线或源码与验收记录不符：{name}")
        copy_checked_file(work / "更新文件", relative, expected, staging)
    return {"version": VERSION, "base_overlay_version": manifest["version"],
            "base_overlay_manifest_sha256": sha256_file(manifest_path),
            "work_manifest_sha256": sha256_file(record), "integration_files": sorted(changes)}


def checked_predecessor(overlay: Path, digest: str) -> tuple[dict, dict]:
    """Verify an entire cumulative release before reusing any of its components.

    portable_v022_unchanged.json records only the 80 engine files left untouched
    by rc.5, verified against the archived v0.2.2 regression image. Never infer
    a baseline from a user's active installation or a newer overlay.
    """
    overlay = overlay.resolve(strict=True)
    record, = overlay.glob("v*_更新校验.json")
    if sha256_file(record) != digest.lower():
        raise ValueError("上一累计更新包清单摘要不符。")
    prior = json.loads(record.read_bytes())
    reference = Path(__file__).with_name("portable_v022_unchanged.json")
    base = json.loads(reference.read_bytes())
    canonical = json.dumps(base, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != "430ee3c1ce4e0b988261e19cc5df0df0b00b879f1c4fa324ff19de7427a0a7fb":
        raise ValueError("v0.2.2 基线记录已变动。")
    if any(prior.get(k) != base[k] for k in ("base_version", "comparison_base", "comparison_base_manifest_sha256")):
        raise ValueError("累计更新的便携版基线不一致。")
    files = prior["files"]
    required = {"edit_job.py", "edit_ui.py", "engine/run_job.py", "engine/score_workspace_worker.py",
                "engine/subtitle_workspace_worker.py", "subtitle_kit/app/resolve_kit/service.py",
                "ui_dist/index.html", LAUNCHER_NAME}
    if not required.issubset(files) or prior.get("subtitle_kit_version") != "0.1.13":
        raise ValueError("上一更新包缺少必要的程序入口或字幕组件。")
    if len(files) != prior["file_count"] or sum(v["bytes"] for v in files.values()) != prior["total_bytes"]:
        raise ValueError("累计更新文件数量或大小不符。")
    for name, info in files.items():
        rel = Path(name)
        path = (overlay / rel).resolve(strict=True)
        if rel.anchor or ".." in rel.parts or not path.is_relative_to(overlay) or file_info(path) != info:
            raise ValueError(f"累计更新文件校验不符：{name}")
    return prior, base


def copy_cumulative(overlay: Path, prior: dict, base: dict, staging: Path, digest: str) -> tuple[dict, list[str]]:
    """Refresh all production modules from source. Carry only pinned offline dependencies."""
    if __package__:
        from .build_release import production_engine_path
    else:
        from build_release import production_engine_path
    reuse_subtitle_workspace(overlay, staging, manifest=prior)
    packages = set()
    for name, expected in prior["files"].items():
        relative = Path(name)
        if relative.is_relative_to(SITE_PACKAGES_REL):
            package = relative.relative_to(SITE_PACKAGES_REL).parts[0]
            if package not in prior["delta_packages"]:
                raise ValueError(f"离线依赖没有登记：{name}")
            copy_checked_file(overlay, relative, expected, staging)
            packages.add(package)
    if packages != set(prior["delta_packages"]) or "pywebview-6.2.1.dist-info" not in packages:
        raise ValueError("累计更新包的界面依赖不完整。")

    unchanged = base["files"]
    previous = {n for n in prior["files"] if n.startswith("engine/") or n == "edit_job.py"}
    candidates = set(unchanged) | previous
    for path in (SOURCE / "engine").rglob("*.py"):
        relative = path.relative_to(SOURCE)
        if production_engine_path(relative):
            candidates.add(relative.as_posix())
    integrated = {}
    for name in sorted(candidates):
        path = (SOURCE / name).resolve(strict=True)
        if not path.is_relative_to(SOURCE):
            raise ValueError(f"引擎路径越界：{name}")
        current = file_info(path)
        # Retain an earlier override even if reverted: otherwise an update
        # installed over an intermediate release would leave its old code.
        if name not in previous and current == unchanged.get(name):
            continue
        copy_checked_file(SOURCE, Path(name), current, staging)
        integrated[name] = current
    canonical = json.dumps(integrated, sort_keys=True, separators=(",", ":")).encode()
    return ({"version": VERSION, "base_overlay_version": prior["version"],
             "base_overlay_manifest_sha256": digest.lower(),
             "integration_manifest_sha256": hashlib.sha256(canonical).hexdigest(),
             "integration_files": sorted(integrated)}, sorted(packages))


def build(base_portable: Path = BASE_PORTABLE, *, skip_frontend_build: bool = False,
          dependency_overlay: Path | None = None, comparison_base: Path | None = None,
          subtitle_kit: Path | None = None, score_overlay: Path = SCORE_OVERLAY,
          ui_work: Path | None = None, score_work: Path = SCORE_WORK,
          previous_sha256: str | None = None) -> Path:
    if not VERSION.startswith("v0.2."):
        raise ValueError("此入口只用于 v0.2.x 历史更新。新版本请使用 benchmarks/build_release.py。")
    if __package__:
        from .build_release import LEGACY_BASELINE as BASELINE, MANIFEST, legacy_base_manifest as base_manifest, changed_files
    else:
        from build_release import LEGACY_BASELINE as BASELINE, MANIFEST, legacy_base_manifest as base_manifest, changed_files
    cumulative = previous_sha256 is not None
    if cumulative:
        if dependency_overlay is None or comparison_base is not None:
            raise ValueError("累计发布需要提供上一更新包和独立核实的清单摘要。")
        prior, base = checked_predecessor(dependency_overlay, previous_sha256)
        print(f"已验证 {prior['version']} 累计更新和 {base['base_version']} 比对记录。", flush=True)
    else:
        base_portable = base_portable.resolve(strict=True)
    if not cumulative and comparison_base is None:
        try:
            comparison_base = BASELINE.resolve(strict=True)
            base_manifest(comparison_base)
        except (OSError, ValueError) as error:
            print(f"原始 0.1.0 底包无法校验，使用 v0.2.2 EXE 便携底包比对。{error}", flush=True)
            comparison_base = base_portable
    elif not cumulative:
        comparison_base = comparison_base.resolve(strict=True)
        if comparison_base != base_portable:
            base_manifest(comparison_base)
    verify_source_hygiene()
    if ui_work is None and not skip_frontend_build:
        build_frontend()
    if ui_work is None and not (UI_DIST_DIR / "index.html").is_file():
        raise FileNotFoundError(f"缺少前端构建产物：{UI_DIST_DIR / 'index.html'}")
    if not ICON_PATH.is_file():
        raise FileNotFoundError(f"缺少应用图标：{ICON_PATH}")

    releases = RELEASES.resolve()
    releases.mkdir(parents=True, exist_ok=True)
    destination = releases / OUTPUT_NAME
    if destination.exists():
        raise FileExistsError(destination)
    staging = releases / f".{OUTPUT_NAME}.{uuid4().hex}"
    staging.mkdir(parents=True)

    try:
        # 1. Compile new EXE launcher
        compile_launcher(staging / LAUNCHER_NAME, ICON_PATH.resolve())

        # 2. Copy edit_ui.py & 使用说明.md
        shutil.copy2(SOURCE / "界面.py", staging / "edit_ui.py")
        guide = (SOURCE / "使用说明.md").read_text(encoding="utf-8-sig")
        (staging / "使用说明.md").write_text(ui_release_guide(guide), encoding="utf-8")

        # 3. Copy ui_dist/
        ui_work_hash = None
        if ui_work is None:
            shutil.copytree(UI_DIST_DIR, staging / "ui_dist")
        else:
            ui_work_hash = copy_reviewed_ui(ui_work.resolve(strict=True), staging)
        verify_ui_version(staging / "ui_dist")
        if cumulative:
            score_source, copied_packages = copy_cumulative(dependency_overlay, prior, base, staging, previous_sha256)
        else:
            has_released_kit = dependency_overlay is not None and bool(ui_overlay_manifest(dependency_overlay).get("subtitle_kit_version"))
            if subtitle_kit is None and dependency_overlay is not None and has_released_kit:
                reuse_subtitle_workspace(dependency_overlay, staging)
            else:
                copy_subtitle_workspace(staging, subtitle_kit or SOURCE.parents[1] / "resolve-shortdrama-kit")
            score_source = copy_score_workspace(score_overlay, base_portable, staging, score_work)

            destination_site = staging / SITE_PACKAGES_REL
            if dependency_overlay is None:
                copied_packages = collect_pywebview_delta(base_portable, destination_site)
            else:
                copied_packages = reuse_pywebview_delta(dependency_overlay, base_portable, destination_site)

        # 5. Build SHA-256 verification manifest
        candidates = {p.relative_to(staging): p for p in sorted(staging.rglob("*")) if p.is_file()}
        changes = candidates if cumulative else changed_files(comparison_base, candidates)
        for relative in candidates.keys() - changes.keys():
            candidates[relative].unlink()
        files_manifest = {relative.as_posix(): file_info(path) for relative, path in changes.items()}
        total_bytes = sum(f["bytes"] for f in files_manifest.values())

        manifest_payload = {
            "product": "自动剪辑工作台",
            "version": VERSION,
            "base_version": "v0.2.2",
            "comparison_base": base["comparison_base"] if cumulative else comparison_base.name,
            "comparison_base_manifest_sha256": (base["comparison_base_manifest_sha256"] if cumulative
                                                  else sha256_file(comparison_base / MANIFEST)),
            "launcher": LAUNCHER_NAME,
            "subtitle_kit_version": "0.1.13",
            "score_backend": score_source,
            "liquid_glass": verify_glass_source(staging / "ui_dist"),
            "delta_packages": copied_packages,
            "file_count": len(files_manifest),
            "total_bytes": total_bytes,
            "files": files_manifest,
        }
        manifest_path = staging / MANIFEST_NAME
        if ui_work_hash:
            manifest_payload["ui_work_manifest_sha256"] = ui_work_hash
        manifest_path.write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # Verify manifest read-back
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel, expected in loaded["files"].items():
            actual = file_info(staging / rel)
            if actual != expected:
                raise ValueError(f"校验不符：{rel}")

        staging.rename(destination)
    finally:
        if staging.exists() and staging.resolve().parent == releases:
            shutil.rmtree(staging)

    print(
        f"已生成覆盖升级包：{destination}\n"
        f"共 {len(files_manifest)} 个更新文件，总大小 {total_bytes / (1024 * 1024):.2f} MB\n"
        f"增量依赖：{', '.join(copied_packages)}",
        flush=True,
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE_PORTABLE, help="v0.2.2 便携目录路径")
    parser.add_argument("--skip-frontend-build", action="store_true", help="跳过 npm run build 直接复用现有 ui_dist")
    parser.add_argument("--dependency-overlay", type=Path, help="从已有 v0.2.3 UI 包按 SHA-256 校验并离线复用依赖")
    parser.add_argument("--subtitle-kit", type=Path, help="字幕尾帧工具 v0.1.13 源码目录")
    parser.add_argument("--score-overlay", type=Path, default=SCORE_OVERLAY, help="已发布的 v0.2.8 配乐音效后端目录")
    args = parser.parse_args()
    build(args.base, skip_frontend_build=args.skip_frontend_build, dependency_overlay=args.dependency_overlay,
          subtitle_kit=args.subtitle_kit, score_overlay=args.score_overlay)
