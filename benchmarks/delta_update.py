"""Offline preflight and non-destructive incremental merge. Shipped standalone, no Git."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import stat
import tempfile


RECEIPT_SHA256 = '__RECEIPT_SHA256__'
LEGACY = '自动剪辑_v0.3.0.exe'
ENTRY = '自动剪辑.exe'


def relative_name(name):
    parts = name.split('/')
    if (not name or any(ch in name for ch in '\\:<>"|?*') or any(ord(ch) < 32 for ch in name)
            or any(not p or p.endswith((' ', '.')) or PureWindowsPath(p).is_reserved() for p in parts)):
        raise ValueError(f'非法更新路径：{name}')
    return parts


def writable_name(name):
    parts = relative_name(name)
    if (parts[0] not in {'engine', 'ui_dist', 'runtime', 'autoedit', 'LICENSES', 'subtitle_kit', 'sounds'}
            and name not in {ENTRY, 'edit_ui.py', 'edit_job.py', '使用说明.md', '公测先读.txt',
                             '校验公测包.cmd', '主要文件校验.json', '完整文件校验.json'}):
        raise ValueError(f'非程序更新路径：{name}')
    if (parts[0] == 'sounds' and (len(parts) != 3 or parts[1] != '精选音效')
            or any(p.startswith(('.', '界面设置', '模型API')) or p in {'数据', '工作记录', '虚拟素材库', '字幕尾帧任务'}
                   for p in parts)
            or parts[-1].casefold() in {'library_reference_v1.json.gz', 'credentials.json', 'settings.json'}
            or name.casefold().endswith(('.log', '.sqlite', '.db', '.jsonl', '.bak', '.key', '.pem'))):
        raise ValueError(f'禁止更新本机数据或配置：{name}')


def safe_path(root, name):
    """Reject links and reparse points even when they point back inside the tree."""
    path = root
    for part in relative_name(name):
        path /= part
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f'更新路径含链接或重解析点：{name}')
    return path


def fingerprint(path):
    try:
        with path.open('rb') as stream:
            return {'bytes': os.fstat(stream.fileno()).st_size, 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    except FileNotFoundError:
        return None


def verify_installation(root, pins, *, pending=None, previous=None):
    """Require the exact inherited group, not merely a valid group from another release."""
    for name, expected in (pins.get('inherited', {}) | pins['templates'] | pins['policy'] | pins['effects']).items():
        actual = fingerprint(safe_path(root, name))
        if actual == expected:
            continue
        if pending is not None and pending.get(name) == expected:
            if name in pins['effects'] and actual is None:
                continue
            if name in pins['upgrade_from'] and actual == previous.get(name) == pins['upgrade_from'][name]:
                continue
        raise ValueError(f'本机资源与核准清单不同：{name}；预期 {expected}，实际 {actual}')


def check_retirements(home, receipt):
    # The standalone script carries the same sealed retire-only catalog as the builder.
    approved = receipt['resource_pins']['retire_only']

    def can_retire_cache(name, declared, actual):
        return name in approved and declared == actual == approved[name]

    for name in approved:
        actual = fingerprint(safe_path(home, name))
        if actual is None:
            continue
        if can_retire_cache(name, receipt['retired_files'].get(name), actual):
            print(f'已核对旧分类缓存，逻辑停用但不删除：{name}')
        else:
            print(f'旧分类缓存有本地改动，保留原文件：{name}；实际 {actual}')


def pending(home, package, receipt):
    if home == package or home in package.parents or package in home.parents:
        raise ValueError('请将增量包和工作副本放在互不包含的目录。')
    if fingerprint(safe_path(home, LEGACY)) != receipt['legacy_launcher']:
        raise ValueError('不是指定的 rc.14 累计增量工作副本，或原入口已被修改。')
    # Unlike a new application file, the self-excluding full manifest must
    # already be present. A missing preimage pin must never authorize creation.
    if '完整文件校验.json' in receipt['files']:
        archive = receipt['previous_files'].get('完整文件校验.json')
        if (not archive or not receipt.get('base_archive_sha256')
                or archive.get('sha256') != receipt['base_archive_sha256']):
            raise ValueError('缺少或不匹配的完整文件校验.json 原始归档指纹。')
    todo = []
    for name, target in receipt['files'].items():
        writable_name(name)
        if fingerprint(safe_path(package, '更新文件/' + name)) != target:
            raise ValueError(f'更新文件缺失或摘要不符：{name}')
        current = fingerprint(safe_path(home, name))
        if current == target:
            continue
        if current != receipt['previous_files'].get(name) or (name.startswith('sounds/') and current is not None):
            raise ValueError(f'本机文件与基准不同，已停止：{name}；预期 {receipt["previous_files"].get(name)}，实际 {current}')
        todo.append(name)
    check_retirements(home, receipt)
    verify_installation(home, receipt['resource_pins'], pending=receipt['files'], previous=receipt['previous_files'])
    # Install the new launcher last. A retry after interruption skips identical files.
    return sorted(todo, key=lambda n: n == ENTRY)


def update(home, package, receipt, *, apply=False):
    todo = pending(home, package, receipt)
    if not apply:
        return todo
    for name in todo:
        dest = safe_path(home, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            temp = Path(out.name)
        try:
            shutil.copyfile(safe_path(package, '更新文件/' + name), temp)
            if fingerprint(temp) != receipt['files'][name]:
                raise ValueError(f'复制时文件发生变化：{name}')
            old = receipt['previous_files'].get(name)
            if fingerprint(safe_path(home, name)) != old:
                raise ValueError(f'本机文件发生变化，已停止：{name}')
            if old is None:
                # Windows rename fails if a new file appeared after preflight.
                temp.rename(dest)
            else:
                temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    verify_installation(home, receipt['resource_pins'])
    return todo


def main():
    parser = argparse.ArgumentParser(description='在已备份的 rc.14 累计增量工作副本根目录运行，默认仅核对。')
    parser.add_argument('--apply', action='store_true', help='通过预检后逐文件更新，不删除停用文件。')
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    raw = safe_path(package, '增量清单.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != RECEIPT_SHA256:
        raise ValueError('请核对增量清单及配套更新脚本。')
    todo = update(Path.cwd().resolve(), package, json.loads(raw), apply=args.apply)
    print('已更新' if args.apply else '仅预检，待更新', len(todo), '项。')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'更新未完成：{exc}') from exc
