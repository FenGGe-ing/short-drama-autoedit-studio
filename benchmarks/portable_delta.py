"""Create a cumulative portable folder from the pinned v0.4.0 file inventory."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

if __package__:
    from . import build_release as release, build_ui_update as ui
else:
    import build_release as release
    import build_ui_update as ui


INDEX = Path(__file__).with_name('baselines') / f'v{release.BASE_VERSION}.json'
INDEX_SHA256 = '0be105aac8a9bba83d69ab606e6b96a8a14c4776e5083ca5db930ab30513ff32'
FIRST_BASE_RC = 7  # rc.1 through rc.6 belong to the previous distribution line.
WEBVIEW2_MODULE = Path('engine/webview2_runtime.py')
COMPONENTS = {'autoedit', 'runtime', 'LICENSES', 'subtitle_kit', 'sounds'}


def baseline(base=None):
    # Read the independently sealed record, never a live installation's file tree.
    raw = INDEX.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise ValueError('v0.4.0 归档清单校验不符，请恢复首次发布时保留的清单。')
    if base is not None and release.sha256(Path(base)/'完整文件校验.json') != INDEX_SHA256:
        raise ValueError('指定目录的清单与原始 v0.4.0 不符。')
    saved = json.loads(raw)
    if (saved['version'] != 'v'+release.BASE_VERSION or saved['launcher'] != '自动剪辑_v0.3.0.exe'
            or saved['launcher'] not in saved['files'] or WEBVIEW2_MODULE.as_posix() not in saved['files']):
        raise ValueError('完整包版本或启动入口与基准不符。')
    return saved


def validate_target(version):
    if not re.fullmatch(r'(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}(?:-rc\.[1-9]\d*)?', version, re.ASCII):
        raise ValueError('目标版本应形如 0.4.0-rc.7 或 0.4.1。')
    number, _, rc = version.partition('-rc.')
    target = tuple(map(int, number.split('.')))
    base = tuple(map(int, release.BASE_VERSION.split('.')))
    if target < base or target == base and (not rc or int(rc) < FIRST_BASE_RC):
        raise ValueError('v0.4.0 是固定完整包。同号累计更新从 v0.4.0-rc.7 开始，也可使用更高版本号。')


def inputs(launcher, components=None):
    # Application files come from today's integrated sources. The persistent
    # overlay contains runtime changes since v0.4.0, if any.
    files = release.application_files(release.SOURCE, runtime=())
    files.pop(Path('启动自动剪辑.cmd'), None)
    files[Path(launcher.name)] = launcher
    root = Path(components) if components is not None else release.SOURCE/'便携组件更新'
    if components is not None or root.exists():
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError('便携组件更新需要一个目录。')
        for name, source in release.files_at(root, Path()):
            if name.parts[0] not in COMPONENTS or not source.resolve().is_relative_to(root):
                raise ValueError(f'便携依赖目录含非运行组件或目录外文件：{name}')
            files[name] = source
    return files


def compare(original, files):
    """Compare paths and bytes, not timestamps, names of past releases or source mtime."""
    changes = {}
    current = set()
    for path, content in sorted(files.items()):
        if path.anchor or '..' in path.parts or ':' in str(path):
            raise ValueError(f'更新文件路径越界：{path}')
        name = path.as_posix()
        current.add(name)
        metadata = release.info(content)
        if metadata != original.get(name):
            changes[name] = metadata
    retired = {n: original[n] for n in sorted(original.keys()-current)
               if n.startswith(('engine/', 'ui_dist/'))}
    return changes, retired


def webview2_note(files, changed, original):
    """Use the shipped startup module's pins without executing any of its setup code."""
    module = files.get(WEBVIEW2_MODULE)
    if module is None:
        if WEBVIEW2_MODULE.as_posix() in original:
            raise ValueError('缺少 WebView2 启动模块，无法核验离线安装包。')
        return ''
    tree = ast.parse(module.read_bytes(), filename=str(module))
    pins = {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    path = pins.get('INSTALLER_PATH')
    digest = pins.get('INSTALLER_SHA256')
    if not (isinstance(path, ast.Call) and isinstance(path.func, ast.Name) and path.func.id == 'Path'
            and path.args and not path.keywords
            and all(isinstance(arg, ast.Constant) and isinstance(arg.value, str) for arg in path.args)
            and isinstance(digest, ast.Constant) and isinstance(digest.value, str)
            and re.fullmatch('[0-9a-fA-F]{64}', digest.value)):
        raise ValueError('WebView2 启动模块没有声明有效的安装包路径或 SHA-256。')
    target = Path(*(arg.value for arg in path.args))
    if target.parent != Path('runtime/webview2') or target.suffix.lower() != '.exe':
        raise ValueError('WebView2 安装包必须位于 runtime/webview2 目录。')
    installer = target.as_posix()
    if any(name.casefold().startswith('runtime/webview2/') and name.lower().endswith('.exe')
           and name != installer for name in changed):
        raise ValueError('WebView2 目录含启动模块未指定的安装程序。')
    if installer not in changed:
        # An omitted file and a byte-identical overlay both inherit the original.
        if original.get(installer, {}).get('sha256') == digest.value.lower():
            return ''
        raise ValueError(f'累计增量包缺少 WebView2 离线安装包，请检查便携组件更新目录中的 {installer}')
    if changed[installer]['sha256'] != digest.value.lower():
        raise ValueError(f'WebView2 离线安装包与启动模块的 SHA-256 不一致，请检查 {installer}')
    if WEBVIEW2_MODULE.as_posix() not in changed:
        raise ValueError('更新 WebView2 离线安装包时必须同时更新启动模块中的 SHA-256。')
    return ('请务必一并合并 runtime 文件夹并覆盖同名文件。首次启动时，已有可用的 WebView2 会跳过安装。'
            '缺少时，工作台会使用随包提供的安装程序自动离线安装，成功后只重启工作台，电脑不会重启。\n')


def stage(directory, version, reference, files):
    validate_target(version)
    if reference['version'] != 'v'+release.BASE_VERSION:
        raise ValueError('累计更新只能使用原始 v0.4.0 完整包作为基准。')
    changed, retired = compare(reference['files'], files)
    for required in (reference['launcher'], 'edit_ui.py', 'ui_dist/index.html'):
        if required not in changed:
            raise ValueError(f'目标版本缺少已更新的程序入口：{required}')
    webview2 = webview2_note(files, changed, reference['files'])
    content = directory/'更新文件'
    for name, metadata in changed.items():
        dest = content/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files[Path(name)], dest)
        if release.info(dest) != metadata:
            raise ValueError(f'复制后的文件校验不符：{name}')
    receipt = dict(product=reference['product'], version='v'+version, base_version=reference['version'],
                   base_manifest_sha256=INDEX_SHA256, launcher=reference['launcher'],
                   file_count=len(changed), total_bytes=sum(m['bytes'] for m in changed.values()),
                   files=changed, retired_files=retired)
    manifest = directory/release.DELTA_MANIFEST
    manifest.write_bytes(release.json_bytes(receipt))
    if (json.loads(manifest.read_bytes()) != receipt or
            set(changed) != {p.relative_to(content).as_posix() for p in content.rglob('*') if p.is_file()}):
        raise ValueError('累计增量包清单与实际内容不符。')
    (directory/release.INSTRUCTIONS).write_text(
        f'自动剪辑工作台 v{version} 累计更新\n\n'
        f'关闭工作台。复制一份原始 {reference["version"]} 免安装包作为工作副本，保留原包。\n'
        '把「更新文件」内的全部内容合并到工作副本根目录，覆盖同名文件。无需安装中间版本。\n'
        f'{webview2}'
        f'双击「{reference["launcher"]}」，确认工作台顶栏显示 v{version}。\n'
        '增量清单记录本次文件的字节数和 SHA-256。retired_files 列出已停用的旧程序文件，'
        '本包不会自动删除文件。请保留原任务和个人数据。\n', encoding='utf-8-sig')
    return receipt


def verify_score_startup(base, candidate, receipt, probe):
    """Start the packaged worker without the test runner's extra search paths."""
    python = base/'autoedit/asr/python/python.exe'
    if not python.is_file():
        # Inventory-only builds do not require the large portable runtime.
        return
    content = candidate/'更新文件'
    for tree in (base, content):
        for source in (tree/'engine').rglob('*.py'):
            relative = source.relative_to(tree)
            if tree == base and relative.as_posix() in receipt['retired_files']:
                continue
            dest = probe/relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    worker = probe/'engine/score_workspace_worker.py'
    result = subprocess.run([python, '-X', 'utf8', '-B', '-u', worker, '--help'], cwd=probe,
                            capture_output=True, encoding='utf-8', errors='replace', timeout=20, env=env,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode or not all(flag in result.stdout for flag in ('--context', '--work')):
        raise RuntimeError('配乐进程无法从累计增量启动，已停止发布。' + result.stderr[-1600:])
    print('随包解释器独立启动配乐进程通过。', flush=True)


def publish(version, *, base=None, components=None):
    validate_target(version)
    reference = baseline(base)
    if ui.VERSION != 'v'+version:
        raise ValueError(f'请先统一桌面宿主、启动器与前端版本，当前前端为 {ui.VERSION}。')
    guide = (release.SOURCE/'使用说明.md').read_text(encoding='utf-8-sig')
    if not any(line == f'## v{version}' or line.startswith(f'## v{version} ') for line in guide.splitlines()):
        raise ValueError('使用说明.md 缺少本版的更新记录。')
    output = release.RELEASES/f'自动剪辑工作台_v{version}_累计增量包'
    if output.exists():
        raise FileExistsError(output)
    ui.verify_source_hygiene()
    ui.build_frontend()
    ui.verify_ui_version(ui.UI_DIST_DIR)
    ui.verify_glass_source(ui.UI_DIST_DIR)
    release.RELEASES.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=release.RELEASES, prefix='.累计构建_') as temp:
        launcher = Path(temp)/reference['launcher']
        ui.compile_launcher(launcher, ui.ICON_PATH.resolve())
        target = Path(temp)/'candidate'
        receipt = stage(target, version, reference, inputs(launcher, components))
        verify_score_startup(Path(base or release.BASELINE).resolve(), target, receipt, Path(temp)/'probe')
        target.rename(output)
    print(f'{output} · 相对 {reference["version"]} 共 {receipt["file_count"]} 个文件', flush=True)
    return output
