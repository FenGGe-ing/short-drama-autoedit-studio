"""Standalone transfer verification using only this copy of Python, without launching Resolve."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pristine", action="store_true")
    args = parser.parse_args()
    home = Path(__file__).resolve().parents[1]
    manifest = json.loads((home / "完整文件校验.json").read_bytes())
    entries = manifest["files"]
    if manifest["file_count"] != len(entries) or sum(m["bytes"] for m in entries.values()) != manifest["total_bytes"]:
        raise ValueError("清单数量或大小不符。")
    print(f'自动剪辑工作台 {manifest["version"]}  ·  本地文件校验')
    print("会读取全部模型，耗时随磁盘速度而变。无需启动达芬奇。", flush=True)
    total = 0
    checked = 0
    effects = 0
    bad = []
    for name, meta in entries.items():
        if name.startswith("数据/") and not args.pristine:
            continue
        path = home / name
        try:
            if (not path.resolve().is_relative_to(home) or not path.is_file()
                    or path.stat().st_size != meta["bytes"]):
                bad.append(name)
                continue
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
                    bad.append(name)
                    continue
        except OSError:
            bad.append(name)
            continue
        total += meta["bytes"]
        checked += 1
        effects += name.startswith("sounds/精选音效/")
        if checked % 2500 == 0 or meta["bytes"] > 3 * 1024**3:
            print(f"已核对 {checked:,} 个文件，{total/1024**3:.2f} GiB", flush=True)
    if bad:
        print(f"有 {len(bad)} 个文件缺失或变化，请核对公测完整包和对应版本的累计更新。")
        print("\n".join(bad[:20]))
        return 1
    launcher = home / manifest["launcher"]
    if launcher.name != "自动剪辑.exe" or launcher.parent != home:
        raise ValueError("启动入口不符。")
    proc = subprocess.run([str(launcher), "--check"], cwd=home, timeout=60,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if proc.returncode:
        print("启动组件自检失败，请确认完整复制到本机的可写短路径。")
        return 1
    print(f"校验通过。{checked:,} 个文件，含 {effects} 条精选音效。启动组件正常。")
    if not args.pristine:
        print("可编辑的素材库数据不参与常规校验。")
    print("本次未调用显卡推理或达芬奇。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        print("无法完成校验。", exc)
        sys.exit(1)
