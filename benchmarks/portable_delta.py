"""Compare current sources with v0.4.0 overlaid by the sealed rc.14 delta."""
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
    from . import build_release as release, build_ui_update as ui, delta_update, resource_groups, wuc_build
    from .verify_ui_assets import verify_ui_assets
else:
    import resource_groups
    from verify_ui_assets import verify_ui_assets
    import build_release as release
    import build_ui_update as ui
    import delta_update
    import wuc_build


INDEX = Path(__file__).with_name('baselines') / 'v0.4.0.json'
INDEX_SHA256 = '0be105aac8a9bba83d69ab606e6b96a8a14c4776e5083ca5db930ab30513ff32'
PATCH_SHA256 = '14785dd0f25eceb4ae8f81334dae8a07e9738103d5d73a22241bf47992810d1a'
BASE_TAG = 'v' + release.BASE_VERSION
BASE_NUMBER, _, BASE_RC = release.BASE_VERSION.partition('-rc.')
ORIGINAL_LAUNCHER = '自动剪辑_v0.3.0.exe'
FULL_MANIFEST = Path('完整文件校验.json')
EFFECTS = Path('sounds/精选音效')
WEBVIEW2_MODULE = Path('engine/webview2_runtime.py')
SUBTITLES = Path('subtitle_kit/app')
VC_RECEIPT = Path('LICENSES/vc-runtime-sha256.json')
VC_DIRS = ('runtime/python', 'autoedit/asr/python', 'autoedit/qwen4/runtime')
CACHE = Path('engine/library_reference_v1.json.gz')


def _sealed(path, digest):
    if not path.is_file():
        raise ValueError(f'缺少 {BASE_TAG} 累计增量基准清单：{path}')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'{BASE_TAG} 累计增量基准清单指纹不符：{path.name}')
    record = json.loads(raw)
    files = record['files']
    if (record['launcher'] != ORIGINAL_LAUNCHER or record['file_count'] != len(files)
            or record['total_bytes'] != sum(row['bytes'] for row in files.values())):
        raise ValueError('基准入口或清单数量、大小不符。')
    return record, len(raw)


def _inventory(product, version, launcher, files):
    return dict(product=product, version=version, launcher=launcher, files=files,
                file_count=len(files), total_bytes=sum(m['bytes'] for m in files.values()))


def baseline(base=None):
    """Only the two sealed records define inherited bytes; never scan an installation."""
    archive, archive_bytes = _sealed(INDEX, INDEX_SHA256)
    root = Path(base) if base is not None else release.BASELINE
    patch, _ = _sealed(delta_update.safe_path(root, release.DELTA_MANIFEST), PATCH_SHA256)
    if (archive['version'] != 'v0.4.0' or patch['base_version'] != archive['version']
            or patch['base_manifest_sha256'] != INDEX_SHA256 or patch['version'] != BASE_TAG
            or patch['product'] != archive['product']):
        raise ValueError('累计增量基准版本链不符。')
    # The archive cannot contain its own fingerprint. rc.14 leaves the exact
    # v0.4.0 manifest on disk, outside the inventory of application members.
    if any(FULL_MANIFEST.name in rows for rows in (archive['files'], patch['files'], patch['retired_files'])):
        raise ValueError('指定基准不应列入、替换或停用完整清单自身。')
    files = archive['files'].copy()
    for name, expected in patch['retired_files'].items():
        if name in patch['files'] or files.pop(name, None) != expected:
            raise ValueError(f'基准停用项冲突：{name}')
    files.update(patch['files'])
    if ORIGINAL_LAUNCHER not in files or release.LAUNCHER in files or release.MANIFEST.name not in files:
        raise ValueError('累计增量基准入口或主要清单不符。')
    return dict(_inventory(archive['product'], BASE_TAG, ORIGINAL_LAUNCHER, files),
                archive_sha256=INDEX_SHA256, archive_bytes=archive_bytes, patch_sha256=PATCH_SHA256,
                retired_files=patch['retired_files'])


def previous_files(reference, changed):
    """Authorize overwrites from the sealed disk state, never from the user's copy."""
    original = reference['files']
    previous = {name: original[name] for name in changed if name in original}
    if FULL_MANIFEST.name in changed:
        previous[FULL_MANIFEST.name] = dict(bytes=reference['archive_bytes'], sha256=reference['archive_sha256'])
    return previous


def validate_target(version):
    if not re.fullmatch(r'(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}(?:-rc\.[1-9]\d*)?', version, re.ASCII):
        raise ValueError('目标版本应形如 0.4.1-rc.15 或 0.4.2。')
    number, _, rc = version.partition('-rc.')
    target = tuple(map(int, number.split('.')))
    base = tuple(map(int, BASE_NUMBER.split('.')))
    if target < base or target == base and (not rc or int(rc) <= int(BASE_RC or 0)):
        raise ValueError(f'基准为 v0.4.0 叠加 {BASE_TAG} 累计增量。同号更新须使用更大的 RC 序号，也可使用更高版本号。')


def _insert(files, name, source):
    delta_update.writable_name(name.as_posix())
    if name in files and release.info(files[name]) != release.info(source):
        raise ValueError(f'同名组件存在不同内容：{name}')
    files.setdefault(name, source)


def inputs(launcher, components=None):
    """Select production sources and only approved overlay namespaces."""
    files = release.application_files(release.SOURCE, runtime=())
    files.pop(Path('启动自动剪辑.cmd'), None)
    files.pop(CACHE, None)
    for name, source in files.items():
        delta_update.writable_name(name.as_posix())
        delta_update.safe_path(release.SOURCE, source.relative_to(release.SOURCE).as_posix())
    if launcher.name != release.LAUNCHER:
        raise ValueError('必须生成新入口自动剪辑.exe。')
    files[Path(launcher.name)] = launcher
    for name, source in release.files_at(release.SOURCE/SUBTITLES, SUBTITLES):
        if not ui.should_skip_package_file(name):
            _insert(files, name, delta_update.safe_path(release.SOURCE, name.as_posix()))
    root = Path(components) if components is not None else release.SOURCE/'便携组件更新'
    if components is not None or root.exists():
        if not root.is_dir() or root.is_symlink() or root.is_junction():
            raise ValueError('便携组件更新需要一个独立目录。')
        for name, source in release.files_at(root, Path()):
            delta_update.safe_path(root, name.as_posix())
            # Never let an old overlay introduce or replace subtitle source files.
            if name.is_relative_to(SUBTITLES) and name not in files:
                raise ValueError(f'字幕文件必须来自仓内合并源：{name}')
            if name.is_relative_to(EFFECTS):
                # prepare_resources hashes the explicit flat donor and maps to sealed names.
                continue
            if not (name.is_relative_to(SUBTITLES) or name == VC_RECEIPT
                    or name == Path('LICENSES/WebView2-provenance.json')
                    or name.parent == Path('runtime/webview2') and name.suffix == '.exe'
                    or name.parent.as_posix() in VC_DIRS and name.suffix == '.dll'):
                raise ValueError(f'未经许可的便携组件：{name}')
            _insert(files, name, source)
    return files


def _dependencies(files, original, public):
    """Authenticate the approved VC set at every application-local runtime path."""
    receipt = release.SOURCE/'docs/components'/VC_RECEIPT
    if release.sha256(receipt) != public.VCPIN:
        raise ValueError('VC 运行库来源清单指纹不符。')
    _insert(files, VC_RECEIPT, receipt)
    vc = json.loads(receipt.read_bytes())
    for name, digest in vc.items():
        source = files.get(Path('runtime/python')/name)
        for folder in VC_DIRS:
            path = Path(folder)/name
            dll = files.get(path, source)
            if dll is None:
                if original.get(path.as_posix(), {}).get('sha256') == digest:
                    continue
                raise ValueError(f'缺少 VC 运行库：{path}')
            if release.sha256(dll) != digest:
                raise ValueError(f'VC 运行库指纹不符：{path}')
            _insert(files, path, dll)
    for path in files:
        if path.parent.as_posix() in VC_DIRS and path.name not in vc:
            raise ValueError(f'未授权的 VC 运行库：{path}')
    provenance = Path('LICENSES/WebView2-provenance.json')
    if provenance in files:
        trusted = release.SOURCE/'docs/components'/provenance
        if release.info(files[provenance]) != release.info(trusted):
            raise ValueError('WebView2 来源记录未经核准。')


def public_inputs(launcher, reference, version, notes, components=None):
    if __package__:
        from . import build_public as public
    else:
        import build_public as public
    files = inputs(launcher, components)
    original = reference['files']
    _dependencies(files, original, public)
    # The shared validator authenticates all 45 recordings and canonicalizes
    # approved source names in plan(), independently of the source filenames.
    approved = public.collection()['favorites']
    if len(approved) != 45:
        raise ValueError('精选清单应恰好包含 45 条获准录音。')
    public.public_documents(files, 'v'+version, len(approved), notes=notes)
    return files


def compare(original, files, *, inherited=()):
    """Compare by installed path and bytes. Omitted runtime files stay inherited."""
    changes = {}
    current = set(inherited)
    by_case = {name.casefold(): name for name in original}
    for path, content in sorted(files.items()):
        name = path.as_posix()
        delta_update.writable_name(name)
        if by_case.setdefault(name.casefold(), name) != name or path in (release.MANIFEST, FULL_MANIFEST):
            raise ValueError(f'路径别名或保留清单冲突：{name}')
        current.add(name)
        metadata = release.info(content)
        if metadata != original.get(name):
            if path.is_relative_to(EFFECTS) and name in original:
                raise ValueError(f'禁止覆盖已有精选音效：{name}')
            changes[name] = metadata
    retired = {n: original[n] for n in sorted(original.keys()-current)
               if n == ORIGINAL_LAUNCHER or n.startswith(('engine/', 'ui_dist/', 'subtitle_kit/app/'))}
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
    """Rebuild the primary index from target bytes; the legacy primary predates rc.14."""
    installed = {name: row for name, row in reference['files'].items() if name not in retired}
    installed.update(changed)
    installed.pop(release.MANIFEST.name, None)
    scopes = ('engine/', 'ui_dist/', 'subtitle_kit/app/', 'sounds/精选音效/',
              'autoedit/qwen4/', 'autoedit/asr/models/', 'autoedit/models/', 'runtime/webview2/',
              'runtime/python/Lib/site-packages/webview/', 'runtime/python/Lib/site-packages/clr_loader/')
    keys = set(changed) | set(release.APPLICATION_ESSENTIAL) | set(release.VOICE_ESSENTIAL)
    keys.update(('runtime/ffprobe.exe', 'runtime/python/python.exe', 'autoedit/model-sources.json'))
    main = release.json_bytes({name: row for name, row in sorted(installed.items())
                               if name in keys or name.startswith(scopes)})
    installed[release.MANIFEST.name] = release.info(main)
    snapshot = _inventory(reference['product'], 'v'+version, release.LAUNCHER, installed)
    return {release.MANIFEST: main, FULL_MANIFEST: release.json_bytes(snapshot)}


def _check_target(files, original):
    """All three source trees are complete selections, not partial overlays."""
    essentials = ('edit_job.py', 'edit_ui.py', 'ui_dist/index.html', 'ui_dist/app_icon.ico',
                  'engine/run_job.py', 'engine/score_workspace_worker.py', 'engine/subtitle_workspace_worker.py',
                  'subtitle_kit/app/resolve_kit/service.py', 'subtitle_kit/app/presets/subtitle_draft_template.drt',
                  'runtime/portable_check.py', '校验公测包.cmd', '公测先读.txt', '使用说明.md', 'runtime/AutoEditWinComp.dll')
    for name in essentials:
        if Path(name) not in files:
            raise ValueError(f'目标缺少程序文件：{name}')
    if __package__:
        from . import build_public as public
    else:
        import build_public as public
    _dependencies(files, original, public)
    verify_ui_assets()  # Validate the fresh build receipt before computing any retirement.


def _installer_pins(original, installed, retired, group):
    """Seal just the authenticated template group and policies, not both releases."""
    pins = resource_groups.installer_fingerprints()
    pins['templates'] = pins['templates'][group]
    # Verify even unchanged chunks at install time: an incomplete legacy working
    # copy must not silently lose an imported module or use a stale VC runtime.
    vc = json.loads((release.SOURCE/'docs/components'/VC_RECEIPT).read_bytes())
    targets = {folder+'/'+dll for folder in VC_DIRS for dll in vc}
    pins['inherited'] = {name: row for name, row in installed.items()
                         if original.get(name) == row and
                         (name.startswith(('ui_dist/', 'subtitle_kit/app/')) or name in targets)}
    for name, expected in (pins['templates'] | pins['policy'] | pins['effects']).items():
        if installed.get(name) != expected:
            raise ValueError(f'安装器指纹与合成清单不符：{name}')
    for name, expected in pins['upgrade_from'].items():
        if original.get(name) not in (expected, pins['policy'][name]):
            raise ValueError(f'安装器升级来源不符：{name}')
    for name, expected in pins['retire_only'].items():
        if retired.get(name) != expected:
            raise ValueError(f'安装器停用来源不符：{name}')
    return pins


def _verify_merged(original, changed, retired, installed, *, ui_root=None):
    merged = {n: row for n, row in original.items() if n not in retired}
    merged.update(changed)
    merged.pop(FULL_MANIFEST.name, None)
    if merged != installed:
        raise ValueError('完整文件清单与实际基准及增量合成结果不符。')
    group = resource_groups.verify_delta_resources(original, changed, retired, installed=installed)
    verified = verify_ui_assets(root=ui_root or release.SOURCE, inventory=installed)
    if {n for n in installed if n.startswith('ui_dist/')} != verified['files'].keys():
        raise ValueError('合成清单仍含旧界面文件。')
    return group


def plan(version, reference, files, *, effects_dir=None):
    """Compute the entire receipt and both verifiers in memory before opening any output."""
    validate_target(version)
    if (reference['version'] != BASE_TAG or reference['launcher'] != ORIGINAL_LAUNCHER
            or reference.get('archive_sha256') != INDEX_SHA256 or reference.get('patch_sha256') != PATCH_SHA256):
        raise ValueError(f'累计更新只能使用 v0.4.0 叠加 {BASE_TAG} 累计增量。')
    original = reference['files']
    files = files.copy()
    _check_target(files, original)
    files, inherited = resource_groups.prepare_resources(original, files, effects_dir=effects_dir)
    changed, retired = compare(original, files, inherited=inherited)
    for name in (release.LAUNCHER, 'edit_ui.py', 'ui_dist/index.html'):
        if name not in changed:
            raise ValueError(f'目标版本缺少已更新的程序入口：{name}')
    webview2 = webview2_note(files, changed, original)
    inventories = updated_inventories(reference, version, changed, retired)
    files.update(inventories)
    changed.update({name.as_posix(): release.info(data) for name, data in inventories.items()})
    installed = json.loads(inventories[FULL_MANIFEST])['files']
    group = _verify_merged(original, changed, retired, installed)
    previous = previous_files(reference, changed)
    receipt = dict(_inventory(reference['product'], 'v'+version, release.LAUNCHER, changed),
                   resource_pins=_installer_pins(original, installed, retired, group),
                   base_version=BASE_TAG, base_manifest_sha256=PATCH_SHA256,
                   base_archive_sha256=INDEX_SHA256, base_retired_files=reference['retired_files'],
                   retired_files=retired, legacy_launcher=original[ORIGINAL_LAUNCHER], previous_files=previous)
    return receipt, files, webview2


def stage(directory, version, reference, files, *, effects_dir=None):
    receipt, files, webview2 = plan(version, reference, files, effects_dir=effects_dir)
    changed = receipt['files']
    directory.mkdir(exist_ok=False)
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
    manifest = directory/release.DELTA_MANIFEST
    manifest.write_bytes(release.json_bytes(receipt))
    installer = Path(delta_update.__file__).read_bytes()
    (directory/'应用更新.py').write_bytes(installer.replace(b'__RECEIPT_SHA256__', release.sha256(manifest).encode()))
    staged = {p.relative_to(content).as_posix(): release.info(p) for p in content.rglob('*') if p.is_file()}
    if json.loads(manifest.read_bytes()) != receipt or staged != changed:
        raise ValueError('累计增量包清单与实际内容不符。')
    installed = json.loads((content/FULL_MANIFEST).read_bytes())['files']
    _verify_merged(reference['files'], staged, receipt['retired_files'], installed)
    (directory/release.INSTRUCTIONS).write_text(
        f'自动剪辑工作台 v{version} 累计更新\n\n'
        f'仅用于 v0.4.0 已合并 {BASE_TAG} 累计增量的工作副本，不是同号公测免安装版。不要改动基础包。\n'
        '等任务结束并关闭工作台，先备份工作副本。把增量文件夹放在工作副本外，勿直接覆盖或删除旧文件。\n'
        '在工作副本根目录打开 PowerShell，使用随包 Python（不需要 Git），将下方路径改为实际路径：\n'
        '.\\runtime\\python\\python.exe -I -B "增量包路径\\应用更新.py"\n'
        '以上只做预检；核对无冲突后，在同一命令末尾加空格和 --apply 执行更新。\n'
        '遇到不同内容会停止，请勿强制覆盖。更新中断可重试同一包，必要时从自己的备份恢复。\n'
        '保留「数据」、个人设置和已有素材；精选音效只补缺失项。\n'
        f'{webview2}'
        f'双击「{release.LAUNCHER}」，确认工作台顶栏显示 v{version}。\n'
        f'「{ORIGINAL_LAUNCHER}」已停用但保留在磁盘上，原快捷方式请改为指向「{release.LAUNCHER}」。\n'
        '可运行「校验公测包.cmd」核对更新后的文件。常规校验跳过可编辑的个人数据。\n'
        '增量清单记录本次文件的字节数和 SHA-256。retired_files 列出已停用的旧程序文件，'
        '本包不会自动删除文件。请保留原任务和个人数据。\n', encoding='utf-8-sig')
    return receipt


def verify_score_startup(base, candidate, receipt, probe):
    """Start the packaged worker without the test runner's extra search paths."""
    python = base/'autoedit/asr/python/python.exe'
    if not python.is_file():
        raise FileNotFoundError(f'显式指定的独立环境缺少语音解释器：{python}')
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


def _check_sources(files):
    """A developer build may use Git; the installed updater never requires it."""
    tracked = subprocess.check_output(['git', 'ls-files', '-z', '--', 'engine', 'subtitle_kit/app'],
                                      cwd=release.SOURCE).decode('utf-8').split('\0')
    expected = {Path(name) for name in tracked if name and
                (release.production_engine_path(name) or Path(name).is_relative_to(SUBTITLES))
                and not ui.should_skip_package_file(Path(name)) and Path(name) != CACHE}
    actual = {path for path, source in files.items() if path.parts[0] in ('engine', 'subtitle_kit')
              and isinstance(source, Path) and source.is_relative_to(release.SOURCE/path.parts[0])}
    if expected != actual:
        raise ValueError(f'源码缺失或存在未追踪的发布文件：{sorted(map(str, expected ^ actual))[:5]}')


def publish(version, *, base=None, components=None, output_root=None, probe_runtime=None):
    validate_target(version)
    reference = baseline(base)
    if ui.VERSION != 'v'+version:
        raise ValueError(f'请先统一桌面宿主、启动器与前端版本，当前前端为 {ui.VERSION}。')
    guide = (release.SOURCE/'使用说明.md').read_text(encoding='utf-8-sig')
    notes = release_notes(guide, version)
    destination = Path(output_root or release.RELEASES).resolve()
    output = destination/f'自动剪辑工作台_v{version}_累计增量包'
    for protected in (release.SOURCE, Path(base or release.BASELINE),
                      Path(components or release.SOURCE/'便携组件更新')):
        if output.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(output):
            raise ValueError('输出目录不能与源码、基准或依赖目录重叠。')
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    ui.verify_source_hygiene()
    ui.build_frontend()
    ui.verify_ui_version(ui.UI_DIST_DIR)
    ui.verify_glass_source(ui.UI_DIST_DIR)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination, prefix='.累计构建_') as temp:
        launcher = Path(temp)/release.LAUNCHER
        ui.compile_launcher(launcher, ui.ICON_PATH.resolve())
        target = Path(temp)/'candidate'
        files = public_inputs(launcher, reference, version, notes, components)
        _check_sources(files)
        wuc_build.add_bridge(files)
        effects = delta_update.safe_path(Path(components or release.SOURCE/'便携组件更新'), EFFECTS.as_posix())
        receipt = stage(target, version, reference, files, effects_dir=effects if effects.exists() else None)
        if probe_runtime is not None:
            verify_score_startup(Path(probe_runtime).resolve(strict=True), target, receipt, Path(temp)/'probe')
        else:
            print('未指定独立运行环境，未实测配乐进程启动。', flush=True)
        target.rename(output)
    print(f'{output} · 相对 {reference["version"]} 共 {receipt["file_count"]} 个文件', flush=True)
    return output
