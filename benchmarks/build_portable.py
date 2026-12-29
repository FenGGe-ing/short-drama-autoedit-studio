"""Build and verify the full Windows portable release from local components."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_release import (APPLICATION_ESSENTIAL, HISTORICAL_PORTABLE as BASELINE, LAUNCHER, MANIFEST, RELEASES, SOURCE, VOICE_ESSENTIAL,
                           application_files, files_at, info, json_bytes)
from build_ui_update import (VERSION, verify_glass_source,
                             verify_source_hygiene, verify_ui_version)
import portable_delta
import wuc_build


FOLDER_NAME = f'自动剪辑工作台_{VERSION}_免安装'
FULL_MANIFEST = '完整文件校验.json'
ICON = SOURCE/'launcher/app_icon.ico'
QWEN4_ROOT = Path('autoedit/qwen4')
PORTABLE_RUNTIME = ('autoedit/asr', 'autoedit/licenses', 'autoedit/models/music-vocals.onnx',
                    'runtime/python', 'runtime/ffmpeg.exe', 'runtime/ffprobe.exe', 'LICENSES')
GIB = 1024**3
GUI_PACKAGES = Path('runtime/python/Lib/site-packages')
ASR_PACKAGES = Path('autoedit/asr/python/Lib/site-packages')
SUBTITLE_APP = Path('subtitle_kit/app')
SUBTITLE_VERSION = '0.1.13'
# All 30 files independently matched to v0.4.0 plus the rc.14 component overlay.
SUBTITLE_SHA256 = '89bbbec22ef5a1c5953da6cb9d76974b5a14a15cee7c4d0f6eb10781b3734d62'
WEBVIEW_SHA256 = '9423ed6ed6587ad56f3a8e3eec7686b2cb556ae8d143547102a1591c76b6db62'
WEBVIEW_PACKAGES = (
    'webview', 'pywebview-6.2.1.dist-info', 'bottle.py', 'bottle-0.13.5.dist-info',
    'clr.py', 'clr_loader', 'clr_loader-0.3.1.dist-info', 'pythonnet', 'pythonnet-3.2.1.dist-info',
    'cffi', 'cffi-2.1.1.dist-info', '_cffi_backend.cp312-win_amd64.pyd',
    'pycparser', 'pycparser-3.12.dist-info', 'proxy_tools', 'proxy_tools-0.1.0.dist-info',
)
PORTABLE_ESSENTIAL = (
    'engine/subtitle_workspace.py', 'engine/subtitle_workspace_worker.py',
    'engine/score_workspace.py', 'engine/score_workspace_worker.py',
    'engine/resolve_components/assets/bundled/tail_template.mov',
    'runtime/ffprobe.exe', 'ui_dist/index.html', 'ui_dist/app_icon.ico',
    'autoedit/asr/python/Lib/site-packages/xiaozhi-runtime.pth',
    'runtime/python/Lib/site-packages/torch/__init__.py',
)


def runtime_source(dependencies):
    if dependencies is not None:
        return dependencies.resolve(strict=True)
    # A runtime donor is not a release baseline. Never inherit its engine or settings.
    candidates = [p for p in RELEASES.glob('*_免安装') if (p/'autoedit/model-sources.json').is_file()
                  and all((p/name).exists() for name in PORTABLE_RUNTIME)]
    preferred = RELEASES / BASELINE.name
    if preferred in candidates:
        if info(preferred/FULL_MANIFEST)['sha256'] != '6ef0ea4c4ae9db729097819bd34d8b84a5a8ca3a0ef85401e9b56c493451f1ca':
            raise ValueError('历史免安装运行组件来源清单不符。')
        return preferred.resolve()
    if len(candidates) != 1:
        raise ValueError('请用 --dependencies 指定一份完整的本地语音识别和运行组件目录。')
    return candidates[0].resolve()


def component_digest(records):
    canonical = json.dumps(records, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()


def webview_source(dependencies, overlay):
    if overlay is not None:
        return overlay.resolve(strict=True)
    if (dependencies/GUI_PACKAGES/'webview/__init__.py').is_file():
        return dependencies
    # Locate compatible offline files by content, independently of the app version.
    for receipt in sorted(RELEASES.glob('*/v*_更新校验.json'), reverse=True):
        try:
            records = json.loads(receipt.read_bytes())['files']
            gui = {k: v for k, v in records.items() if k.startswith(GUI_PACKAGES.as_posix() + '/')}
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            continue
        if component_digest(gui) == WEBVIEW_SHA256:
            return receipt.parent
    raise FileNotFoundError('缺少 pywebview 6.2.1 离线依赖，请用 --dependency-overlay 指定已核验的本地更新包。')


def add_component(files, root, target, names, expected_digest, label):
    selected = {}
    for name in names:
        source = root/name
        if not source.exists():
            raise FileNotFoundError(f'{label} 缺少文件或目录 {source}')
        for relative, path in files_at(source, target/name):
            if not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f'{label} 来源路径越界 {path}')
            if relative in files and files[relative] != path and info(files[relative]) != info(path):
                raise ValueError(f'{label} 与运行组件冲突 {relative}')
            selected[relative] = path
    records = {name.as_posix(): info(path) for name, path in selected.items()}
    if component_digest(records) != expected_digest:
        raise ValueError(f'{label} 文件缺失或与已核验来源不符 {root}')
    files.update(selected)
    return records


def add_offline_components(files, dependencies, *, subtitle_kit=None, dependency_overlay=None):
    source = webview_source(dependencies, dependency_overlay)
    if subtitle_kit is None:
        subtitle_kit = SOURCE.parents[1]/'resolve-shortdrama-kit'
        if not subtitle_kit.exists():
            subtitle_kit = source/'subtitle_kit'
    kit = (subtitle_kit/'app').resolve()
    version = kit/'resolve_kit/__init__.py'
    if not version.is_file():
        raise FileNotFoundError(f'缺少字幕尾帧工具 {version}，请用 --subtitle-kit 指定源码目录。')
    if f'__version__ = "{SUBTITLE_VERSION}"' not in version.read_text(encoding='utf-8-sig').splitlines():
        raise ValueError(f'字幕尾帧工具版本须为 v{SUBTITLE_VERSION}，请检查 {version}')
    for name in ('resolve_kit/service.py', 'presets/default_subtitle_preset.json',
                 'presets/subtitle_draft_template.drt'):
        if not (kit/name).is_file():
            raise FileNotFoundError(f'字幕尾帧工具缺少必要文件 {kit/name}')
    checks = add_component(files, kit, SUBTITLE_APP, ('resolve_kit', 'presets'),
                           SUBTITLE_SHA256, f'字幕尾帧工具 v{SUBTITLE_VERSION}')
    checks.update(add_component(files, source/GUI_PACKAGES, GUI_PACKAGES, WEBVIEW_PACKAGES,
                                WEBVIEW_SHA256, 'pywebview 6.2.1 离线依赖'))
    return checks


def add_webview2_installer(files, dependencies):
    """Carry the matching offline installer in full builds, including after a rebase."""
    module = portable_delta.WEBVIEW2_MODULE
    if module not in files:
        raise FileNotFoundError(f'完整便携包缺少 WebView2 启动模块 {module}')
    overlay = SOURCE / '便携组件更新'
    provenance = Path('LICENSES/WebView2-provenance.json')
    root = overlay if (overlay/provenance).exists() or (overlay/'runtime/webview2').exists() else dependencies
    record = json.loads((root/provenance).read_bytes())
    installer = Path(record['package'])
    if installer.parent != Path('runtime/webview2') or installer.suffix.lower() != '.exe':
        raise ValueError('WebView2 来源记录中的安装包路径无效')
    checks = {}
    for name in (provenance, installer):
        path = root/name
        if not path.resolve(strict=True).is_relative_to(root.resolve()):
            raise ValueError(f'WebView2 组件来源路径越界 {name}')
        files[name] = path
        checks[name.as_posix()] = info(path)
    if checks[installer.as_posix()] != {k: record[k] for k in ('bytes', 'sha256')}:
        raise ValueError('WebView2 安装包与来源记录不符')
    checks[module.as_posix()] = info(files[module])
    portable_delta.webview2_note(files, checks, {})
    return checks


def add_qwen4(entries):
    lab = SOURCE/'模型实验'
    profile = json.loads((lab/'qwen4-profile.json').read_text(encoding='utf-8-sig'))
    provenance = profile.pop('verification')
    args = profile['arguments']
    index = args.index('--ple')+1
    shard = (lab/args[index]).resolve()
    # llama-server starts with its executable directory as the working directory.
    args[index] = (Path('../models')/shard.name).as_posix()
    sources = {'model': lab/profile['model'], 'projection': lab/profile['projection'], 'engram': shard}
    for key, path in sources.items():
        if not path.is_file():
            raise FileNotFoundError(f'Qwen4 缺少模型文件 {path}')
        entries[QWEN4_ROOT/'models'/path.name] = path
    runtime = lab/Path(profile['server']).parent
    for name in ('llama-server.exe', 'llama-server-impl.dll'):
        if not (runtime/name).is_file():
            raise FileNotFoundError(f'Qwen4 缺少运行组件 {runtime/name}')
    for path in runtime.iterdir():
        tool_dll = path.name.startswith('llama-') and path.name.endswith('-impl.dll')
        if tool_dll and path.name != 'llama-server-impl.dll':
            continue
        if path.suffix.lower() == '.dll' or path.name in ('llama-server.exe', 'LICENSE-LLVM-OpenMP'):
            entries[QWEN4_ROOT/'runtime'/path.name] = path
    entries[QWEN4_ROOT/'profile.json'] = json_bytes(profile)
    licenses = Path('LICENSES/Qwen4')
    entries[licenses/'Unsloth-Qwen4-LICENSE.txt'] = lab/'downloads/Unsloth-Qwen4-LICENSE.txt'
    entries[licenses/'llama.cpp-LICENSE.txt'] = lab/'downloads/llama.cpp-LICENSE.txt'
    entries[licenses/'校验来源.json'] = json_bytes(dict(
        model='unsloth/Qwen4-35B-A3B-GGUF', runtime=provenance['runtime'], sha256=provenance['sha256']))
    return {QWEN4_ROOT/'models'/asset.name: provenance['sha256'][key] for key, asset in sources.items()}


def unused_component(path):
    if path.is_relative_to(GUI_PACKAGES):
        package = path.relative_to(GUI_PACKAGES).parts[0].casefold()
        # The worker loads NumPy and Pillow from its own site-packages.
        return (package in ('cv2','numpy','numpy.libs','pil')
                or package.startswith(('opencv_python_headless-','numpy-','pillow-')))
    if path.is_relative_to(ASR_PACKAGES):
        package,*inside = path.relative_to(ASR_PACKAGES).parts
        # Gradio is only used by the upstream demo CLI. Keep runtime ASR,
        # alignment and its shared Torch and CUDA libraries.
        return (package in ('gradio','gradio_client','hf_gradio')
                or package.startswith(('gradio-','gradio_client-','hf_gradio-'))
                or package in ('numpy','scipy','pandas','sklearn') and 'tests' in inside)
    return False


def compile_launcher(directory, icon):
    framework = Path(os.environ['SystemRoot'])/'Microsoft.NET/Framework64/v4.0.30319'
    source = SOURCE/'launcher/WindowsLauncher.cs'
    output = directory/LAUNCHER
    subprocess.run([str(framework/'csc.exe'), '/nologo', '/utf8output', '/codepage:65001',
                    '/target:winexe', '/platform:x64', '/optimize+', '/reference:System.Windows.Forms.dll',
                    f'/out:{output}', f'/win32icon:{icon}', str(source)], check=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)
    return output


def portable_files(dependencies=None, *, subtitle_kit=None, dependency_overlay=None):
    """Validate the complete offline file plan before copying any runtime or model."""
    dependencies = runtime_source(dependencies)
    verify_source_hygiene()
    verify_ui_version(SOURCE/'ui_dist')
    verify_glass_source(SOURCE/'ui_dist')
    files = application_files(dependencies, PORTABLE_RUNTIME)
    files = {path: content for path,content in files.items() if not unused_component(path)}
    files.pop(Path('启动自动剪辑.cmd'), None)
    checks = add_offline_components(files, dependencies, subtitle_kit=subtitle_kit,
                                    dependency_overlay=dependency_overlay)
    checks.update(add_webview2_installer(files, dependencies))
    required = set(APPLICATION_ESSENTIAL + VOICE_ESSENTIAL + PORTABLE_ESSENTIAL) - {'启动自动剪辑.cmd'}
    missing = sorted(name for name in required if Path(name) not in files)
    if missing:
        raise FileNotFoundError('完整便携包缺少必要文件 ' + '、'.join(missing))
    provenance = json.loads((dependencies/'autoedit/model-sources.json').read_bytes())
    asr_models = {'Qwen/Qwen3-ASR-0.6B', 'Qwen/Qwen3-ForcedAligner-0.6B'}
    asr_sources = [item for item in provenance if item.get('repo') in asr_models]
    if {item['repo'] for item in asr_sources} != asr_models:
        raise ValueError('语音识别或字词对齐模型的来源记录缺失')
    for model in asr_sources:
        folder = Path('autoedit/asr/models')/model['repo'].split('/')[-1]
        recorded = {row['file']: row for row in model['files']}
        if not {'model.safetensors', 'config.json'} <= recorded.keys():
            raise ValueError(f'语音模型来源清单不完整 {folder}')
        for name, row in recorded.items():
            member = folder/name
            if member not in files or files[member].stat().st_size != row['bytes']:
                raise ValueError(f'语音模型文件缺失或大小不符 {member}')
            if row.get('sha256'):
                checks[member.as_posix()] = dict(bytes=row['bytes'], sha256=row['sha256'])
    files[Path('autoedit/model-sources.json')] = json_bytes(asr_sources)
    expected_models = add_qwen4(files)
    if {path for path in files if path.suffix.casefold() == '.gguf'} != set(expected_models):
        raise ValueError('便携包的决策模型文件与 Qwen4 清单不符')
    required.update(('autoedit/model-sources.json', 'autoedit/qwen4/profile.json',
                     'autoedit/qwen4/runtime/llama-server.exe', 'autoedit/qwen4/runtime/llama-server-impl.dll'))
    checks.update({name: info(files[Path(name)]) for name in sorted(required)})
    for path, content in files.items():
        if path.parts[0] in ('engine', 'ui_dist') or path.is_relative_to(QWEN4_ROOT/'runtime'):
            if path.as_posix() not in checks:
                checks[path.as_posix()] = info(content)
    return files, checks, expected_models


def write_full_manifest(folder, members, verified):
    """Snapshot shipped bytes only. Large models have just been read back and checked."""
    files = {}
    for path in sorted(members):
        key = path.as_posix()
        files[key] = verified.get(key) or info(folder/path)
    payload = dict(product='自动剪辑工作台', version=VERSION, launcher=LAUNCHER,
                   file_count=len(files), total_bytes=sum(v['bytes'] for v in files.values()),
                   files=files)
    receipt = folder / FULL_MANIFEST
    receipt.write_bytes(json_bytes(payload))
    if json.loads(receipt.read_bytes()) != payload:
        raise ValueError('完整便携版文件清单读回不符')
    return payload


def assemble(dependencies=None, icon=ICON, *, subtitle_kit=None, dependency_overlay=None):
    releases = RELEASES.resolve()
    destination = releases/FOLDER_NAME
    if destination.exists():
        raise FileExistsError(destination)
    print('正在核对本地便携组件', flush=True)
    files, checks, expected_models = portable_files(dependencies, subtitle_kit=subtitle_kit,
                                                    dependency_overlay=dependency_overlay)
    wuc_build.add_bridge(files)
    checks[wuc_build.OUTPUT.as_posix()] = info(files[wuc_build.OUTPUT])
    needed = sum(len(v) if isinstance(v, bytes) else v.stat().st_size for v in files.values())
    if shutil.disk_usage(releases).free < needed:
        raise OSError(f'存放完整包的磁盘空间不足，文件合计 {needed/GIB:.2f} GiB。')
    staging = (releases/f'.自动剪辑 便携构建 {uuid4().hex}').resolve()
    if staging.parent != releases:
        raise ValueError('构建目录需要位于发布目录内')
    staging.mkdir()
    try:
        launcher = compile_launcher(staging, icon.resolve())
        total = 0
        for relative, content in files.items():
            path = staging/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                shutil.copyfile(content, path)
            size = path.stat().st_size
            if size != (len(content) if isinstance(content, bytes) else content.stat().st_size):
                raise ValueError(f'复制后的文件大小不符 {relative}')
            if (total + size)//(4*GIB) != total//(4*GIB):
                print(f'已复制 {(total + size)/GIB:.1f} GiB', flush=True)
            total += size

        for relative, fingerprint in expected_models.items():
            model = info(staging/relative)
            if model['sha256'] != fingerprint:
                raise ValueError(f'Qwen4 权重校验不符 {relative}')
            checks[relative.as_posix()] = model
            print(f'已校验 {relative.name}', flush=True)
        checks[launcher.name] = info(launcher)
        for name, expected in checks.items():
            if Path(name) not in expected_models and info(staging/name) != expected:
                raise ValueError(f'完整包文件校验不符 {name}')
        (staging/MANIFEST).write_bytes(json_bytes(checks))
        subprocess.run([str(launcher), '--check'], check=True, cwd=SOURCE, timeout=45,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        print('正在生成完整便携版文件清单…', flush=True)
        members = set(files) | {Path(launcher.name), MANIFEST}
        if {p.relative_to(staging) for p in staging.rglob('*') if p.is_file()} != members:
            raise ValueError('启动自检后便携目录内的文件与清单不同')
        receipt = write_full_manifest(staging, members, checks)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f'{destination}\n{receipt["file_count"]+1} 个文件，{receipt["total_bytes"]/GIB:.2f} GiB', flush=True)
    return destination


def archive():
    source = RELEASES.resolve()/FOLDER_NAME
    manifest = json.loads((source/MANIFEST).read_bytes())
    destination = source.with_name(f'{source.name}.zip')
    if destination.exists():
        raise FileExistsError(destination)
    staged = source.with_name(f'.{source.name}-{uuid4().hex}.partial.zip')
    sizes = {}
    total = 0
    try:
        with ZipFile(staged, 'x', compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as package:
            for file in sorted(source.rglob('*')):
                if not file.is_file():
                    continue
                relative = file.relative_to(source).as_posix()
                member = f'{source.name}/{relative}'
                size = file.stat().st_size
                # The two large quantized GGUFs barely shrink. The visual
                # projector, speech weights and DLLs compress losslessly.
                compression = ZIP_STORED if file.suffix.casefold()=='.gguf' and size>2*GIB else ZIP_DEFLATED
                package.write(file, member, compress_type=compression)
                sizes[member] = size
                if (total + size)//(8*GIB) != total//(8*GIB):
                    print(f'已归档 {(total + size)/GIB:.1f} GiB', flush=True)
                total += size
        print('正在读回完整 ZIP64 压缩包', flush=True)
        with ZipFile(staged) as package:
            entries = {entry.filename: entry.file_size for entry in package.infolist()}
            if entries != sizes or len(package.infolist()) != len(sizes):
                raise ValueError('完整压缩包文件清单不符')
            if json.loads(package.read(f'{source.name}/{MANIFEST}')) != manifest:
                raise ValueError('完整压缩包校验清单读回不符')
            if bad := package.testzip():
                raise ValueError(f'归档数据校验失败 {bad}')
        staged.rename(destination)
    finally:
        staged.unlink(missing_ok=True)
    print(f'{destination}\n{len(sizes)} 个文件，{destination.stat().st_size/GIB:.2f} GiB', flush=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('assemble', 'archive'))
    parser.add_argument('--dependencies', type=Path, help='本地语音识别、FFmpeg 和 Python 运行组件目录')
    parser.add_argument('--subtitle-kit', type=Path, help='含 app 的字幕尾帧工具 v0.1.13 源码目录')
    parser.add_argument('--dependency-overlay', type=Path, help='提供 pywebview 离线依赖的本地更新包')
    parser.add_argument('--icon', type=Path, default=ICON)
    command = parser.parse_args()
    if command.phase == 'assemble':
        assemble(command.dependencies, command.icon, subtitle_kit=command.subtitle_kit,
                 dependency_overlay=command.dependency_overlay)
    else:
        archive()
