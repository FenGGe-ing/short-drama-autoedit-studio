"""Build cumulative updates against the pinned public portable file inventory."""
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
    from . import build_release as release, build_ui_update as ui, wuc_build
else:
    import build_release as release
    import build_ui_update as ui
    import wuc_build


INDEX = Path(__file__).with_name('baselines') / f'v{release.BASE_VERSION}.json'
INDEX_SHA256 = '6ef0ea4c4ae9db729097819bd34d8b84a5a8ca3a0ef85401e9b56c493451f1ca'
BASE_TAG = 'v' + release.BASE_VERSION
BASE_NUMBER, _, BASE_RC = release.BASE_VERSION.partition('-rc.')
ORIGINAL_LAUNCHER = '自动剪辑_v0.3.0.exe'
FULL_MANIFEST = Path('完整文件校验.json')
EFFECTS = Path('sounds/精选音效')
WEBVIEW2_MODULE = Path('engine/webview2_runtime.py')
COMPONENTS = {'autoedit', 'runtime', 'LICENSES', 'subtitle_kit', 'sounds'}


def baseline(base=None):
    # Read the independently sealed record, never a live installation's file tree.
    raw = INDEX.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise ValueError(f'{BASE_TAG} 归档清单校验不符，请恢复公测完整包原始清单。')
    if base is not None and release.sha256(Path(base)/FULL_MANIFEST) != INDEX_SHA256:
        raise ValueError(f'指定目录的清单与原始 {BASE_TAG} 公测完整包不符。')
    saved = json.loads(raw)
    files = saved['files']
    if (saved['version'] != BASE_TAG or saved['launcher'] != ORIGINAL_LAUNCHER
            or ORIGINAL_LAUNCHER not in files or WEBVIEW2_MODULE.as_posix() not in files
            or release.LAUNCHER in files or len(files) != saved['file_count']
            or sum(m['bytes'] for m in files.values()) != saved['total_bytes']):
        raise ValueError('完整包版本或启动入口与基准不符。')
    # The distributed rc.14 folder and ZIP renamed the exact same launcher after
    # sealing. Preserve the original on-disk digest and compare by the shipped name.
    saved['launcher'] = release.LAUNCHER
    files[release.LAUNCHER] = files.pop(ORIGINAL_LAUNCHER)
    return saved


def validate_target(version):
    if not re.fullmatch(r'(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}(?:-rc\.[1-9]\d*)?', version, re.ASCII):
        raise ValueError('目标版本应形如 0.4.1-rc.15 或 0.4.2。')
    number, _, rc = version.partition('-rc.')
    target = tuple(map(int, number.split('.')))
    base = tuple(map(int, BASE_NUMBER.split('.')))
    if target < base or target == base and (not rc or int(rc) <= int(BASE_RC or 0)):
        raise ValueError(f'基准为 {BASE_TAG} 公测完整包。同号更新须使用更大的 RC 序号，也可使用更高版本号。')


def inputs(launcher, components=None):
    # Application files come from today's integrated sources. The persistent
    # overlay contains cumulative runtime changes since the public baseline.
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


def public_inputs(launcher, reference, version, notes, components=None):
    """Reuse the full build's sanitization without a runtime, media or library donor."""
    if __package__:
        from . import build_public as public
    else:
        import build_public as public
    files = inputs(launcher, components)
    files.pop(public.REFERENCE, None)
    approved = json.loads(files[Path('engine/sfx_favorites_v1.json')].read_bytes())['favorites']
    bundled = [m for n, m in reference['files'].items() if n.startswith(EFFECTS.as_posix()+'/')]
    def identities(rows):
        return sorted((m['sha256'], m['bytes']) for m in rows)
    if not bundled or identities(approved) != identities(bundled):
        raise ValueError('精选清单与公测基准中的音效文件不匹配。')
    public.public_application(files, 'v'+version, len(bundled), notes=notes)
    return files


def compare(original, files):
    """Compare paths and bytes, not timestamps, names of past releases or source mtime."""
    changes = {}
    current = set()
    for path, content in sorted(files.items()):
        if path.anchor or '..' in path.parts or ':' in str(path):
            raise ValueError(f'更新文件路径越界：{path}')
        if (path.is_relative_to('数据') or path == Path('engine/library_reference_v1.json.gz')
                or path in (release.MANIFEST, FULL_MANIFEST, Path(ORIGINAL_LAUNCHER))):
            raise ValueError(f'增量禁止包含本机数据、内置分类缓存或旧入口和清单：{path}')
        name = path.as_posix()
        current.add(name)
        metadata = release.info(content)
        if metadata != original.get(name):
            if path.is_relative_to(EFFECTS):
                raise ValueError(f'禁止覆盖公测包精选音效：{name}')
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


def updated_inventories(reference, version, changed, retired):
    """Update the installed offline verifier from sealed metadata, never from a user's copy."""
    original = reference['files']
    raw = INDEX.with_suffix('.main.json').read_bytes().replace(b'\r\n', b'\n')
    if release.info(raw) != original[release.MANIFEST.name]:
        raise ValueError('公测基准主要文件清单校验不符。')
    primary = json.loads(raw)
    primary[release.LAUNCHER] = primary.pop(ORIGINAL_LAUNCHER)
    if any(original.get(name) != row for name, row in primary.items()):
        raise ValueError('公测基准两份清单的文件指纹不一致。')
    installed = {name: row for name, row in original.items() if name not in retired}
    installed.update(changed)
    keys = (primary.keys() | changed.keys()) - retired.keys()
    main = release.json_bytes({name: installed[name] for name in sorted(keys)})
    installed[release.MANIFEST.name] = release.info(main)
    snapshot = dict(reference, version='v'+version, files=installed, file_count=len(installed),
                    total_bytes=sum(row['bytes'] for row in installed.values()))
    return {release.MANIFEST: main, FULL_MANIFEST: release.json_bytes(snapshot)}


def stage(directory, version, reference, files):
    validate_target(version)
    if reference['version'] != BASE_TAG or reference['launcher'] != release.LAUNCHER:
        raise ValueError(f'累计更新只能使用原始 {BASE_TAG} 公测完整包作为基准。')
    changed, retired = compare(reference['files'], files)
    for required in (reference['launcher'], 'edit_ui.py', 'ui_dist/index.html'):
        if required not in changed:
            raise ValueError(f'目标版本缺少已更新的程序入口：{required}')
    webview2 = webview2_note(files, changed, reference['files'])
    if release.MANIFEST.name in reference['files']:
        inventories = updated_inventories(reference, version, changed, retired)
        files = {**files, **inventories}
        changed.update({name.as_posix(): release.info(data) for name, data in inventories.items()})
    content = directory/'更新文件'
    for name, metadata in changed.items():
        dest = content/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = files[Path(name)]
        if isinstance(source, bytes):
            dest.write_bytes(source)
        else:
            shutil.copyfile(source, dest)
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
        f'请使用原始 {reference["version"]} 公测完整免安装包的工作副本。旧版加同号增量的副本缺少公测资源。\n'
        '等当前任务结束，关闭工作台，备份工作副本。请保留「数据」和「sounds」目录，不要删除或整体替换文件夹。\n'
        '把「更新文件」内的全部内容合并到工作副本根目录，覆盖同名文件。无需安装中间版本。\n'
        f'{webview2}'
        f'双击「{reference["launcher"]}」，确认工作台顶栏显示 v{version}。\n'
        f'如果原来的快捷方式指向「{ORIGINAL_LAUNCHER}」，请将它改为指向「{reference["launcher"]}」。\n'
        '可运行「校验公测包.cmd」核对更新后的文件。常规校验跳过可编辑的个人数据。\n'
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
    result = subprocess.run([python, '-E', '-s', '-X', 'utf8', '-B', '-u', worker, '--help'], cwd=probe,
                            capture_output=True, encoding='utf-8', errors='replace', timeout=20, env=env,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode or not all(flag in result.stdout for flag in ('--context', '--work')):
        raise RuntimeError('配乐进程无法从累计增量启动，已停止发布。' + result.stderr[-1600:])
    print('随包解释器独立启动配乐进程通过。', flush=True)


def release_notes(guide, version):
    """Only this version's notes belong in the public guide."""
    sections = re.split(r'(?m)(?=^## )', guide)
    heading = '## v'+version
    current = [s.strip() for s in sections if s.split('\n', 1)[0] == heading or s.startswith(heading+' ')]
    if not current:
        raise ValueError('使用说明.md 缺少本版的更新记录。')
    return '\n\n'.join(current)


def publish(version, *, base=None, components=None):
    validate_target(version)
    reference = baseline(base)
    if ui.VERSION != 'v'+version:
        raise ValueError(f'请先统一桌面宿主、启动器与前端版本，当前前端为 {ui.VERSION}。')
    guide = (release.SOURCE/'使用说明.md').read_text(encoding='utf-8-sig')
    notes = release_notes(guide, version)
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
        files = public_inputs(launcher, reference, version, notes, components)
        wuc_build.add_bridge(files)
        receipt = stage(target, version, reference, files)
        verify_score_startup(Path(base or release.BASELINE).resolve(), target, receipt, Path(temp)/'probe')
        target.rename(output)
    print(f'{output} · 相对 {reference["version"]} 共 {receipt["file_count"]} 个文件', flush=True)
    return output
