"""Build a cumulative folder against the sealed v0.4.0 + rc.14 delta inventories."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import uuid
from zipfile import ZIP_DEFLATED, ZipFile


SOURCE = Path(__file__).resolve().parents[1]
RELEASES = SOURCE.parent/'发布'
BASE_VERSION = '0.4.1-rc.14'
BASELINE = RELEASES/f'自动剪辑工作台_v{BASE_VERSION}_累计增量包'
HISTORICAL_PORTABLE = RELEASES/f'自动剪辑工作台_v{BASE_VERSION}_免安装'
LAUNCHER = '自动剪辑.exe'
LEGACY_VERSION = '0.1.0'
LEGACY_BASELINE = RELEASES/'小吱自动剪辑优化版_0.1.0_免安装'
PACKAGE = '小吱自动剪辑优化版'
APPLICATION_ESSENTIAL = (
    '启动自动剪辑.cmd', 'edit_ui.py', 'edit_job.py', '使用说明.md', 'engine/planner.py',
    'engine/dialogue_selection.py', 'engine/dialogue_variants.py', 'engine/cut_decisions.py',
    'engine/shot_continuity.py', 'engine/picture_join.py', 'engine/story_edit.py',
    'engine/subtitle_timeline.py', 'engine/subtitle_alignment.py', 'engine/review_issues.py',
    'engine/subtitle_language/linebreak_engine.py', 'engine/subtitle_language/script_spelling.py',
    'engine/subtitle_language/jieba-0.42.1.dict.gz', 'engine/subtitle_language/jieba-LICENSE.txt',
    'engine/music_score.py', 'engine/music_sections.py', 'engine/music_arrangement.py', 'engine/sound_library.py',
    'engine/music_match.py', 'engine/music_features.py', 'engine/music_gain.py',
    'engine/sound_events.py', 'engine/dialogue_loudness.py', 'engine/sound_spotting.py',
    'engine/sfx_guide.py', 'engine/sfx_native_meter.py',
    'engine/editorial_audio.py', 'engine/audio_mix_preview.py', 'engine/embedded_music.py',
    'engine/isolation_sound.py', 'engine/music_history.py', 'engine/audio_track_contract.py',
    'engine/native/templates.py', 'engine/native/clips.py', 'engine/native/timeline.py',
    'engine/native/state.py', 'engine/native/isolated_audio.py', 'engine/native_export.py',
    'engine/run_job.py', 'engine/plan_receipt.py', 'engine/task_recovery.py',
    'runtime/python/pythonw.exe', 'runtime/ffmpeg.exe',
    'autoedit/asr/python/python.exe',
)
ESSENTIAL = APPLICATION_ESSENTIAL + (
    'autoedit/runtime/llama-server.exe',
    'autoedit/models/Qwen3.5-4B-Q4_K_M.gguf', 'autoedit/models/mmproj-F16.gguf',
)
VOICE_ESSENTIAL = (
    'autoedit/models/music-vocals.onnx', 'engine/music_vocal.py',
    'autoedit/asr/python/Lib/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.pyd',
)
RUNTIME = ('autoedit','runtime/python','runtime/ffmpeg.exe','runtime/ffprobe.exe','LICENSES')
MANIFEST = Path('主要文件校验.json')
DELTA_MANIFEST = '增量清单.json'
INSTRUCTIONS = '使用增量包.txt'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def info(data):
    if isinstance(data,bytes):
        return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    return dict(bytes=data.stat().st_size,sha256=sha256(data))


def json_bytes(data):
    return json.dumps(data,ensure_ascii=False,indent=2).encode('utf-8')


def files_at(source,relative):
    if source.is_dir():
        for path in source.rglob('*'):
            local=path.relative_to(source)
            if path.is_file() and path.suffix!='.pyc' and '__pycache__' not in local.parts:
                yield relative/local,path
    elif source.is_file():
        yield relative,source
    else:
        raise FileNotFoundError(source)


def voice_assets(subtitle_kit):
    """Select only the CPU inference components needed to analyze music."""
    source=subtitle_kit/'runtime/python/Lib/site-packages'
    target=Path('autoedit/asr/python/Lib/site-packages')
    provenance=json.loads((subtitle_kit/'LICENSES/asset-sources.json').read_text(encoding='utf-8'))['vocal_model']
    model=subtitle_kit/'models/vocal_sep.onnx'
    if sha256(model)!=provenance['sha256']:
        raise ValueError('已有的字幕工具人声模型校验不符')
    excluded={'onnxruntime_providers_cuda.dll','onnxruntime_providers_tensorrt.dll'}
    files={}
    for dependency in ('onnxruntime','flatbuffers','coloredlogs','humanfriendly','google/protobuf'):
        for name,path in files_at(source/dependency,target/dependency):
            if path.name not in excluded:
                files[name]=path
    patterns=('onnxruntime_gpu-*.dist-info','flatbuffers-*.dist-info','protobuf-*.dist-info',
              'coloredlogs-*.dist-info','humanfriendly-*.dist-info')
    for pattern in patterns:
        for metadata in source.glob(pattern):
            files.update(files_at(metadata,target/metadata.name))
    files[Path('autoedit/models/music-vocals.onnx')]=model
    files[Path('LICENSES/配乐人声模型来源.json')]=json_bytes(
        dict(purpose='配乐候选的人声活动测量',provider='CPUExecutionProvider',model=provenance))
    return files


def production_engine_path(name):
    """Keep the full and cumulative portable builds on one engine inventory."""
    relative = Path(name)
    return (relative.is_relative_to('engine') and '..' not in relative.parts
            and not {'test', 'tests', '__pycache__'}.intersection(relative.parts)
            and relative.suffix.lower() not in ('.pyc', '.pyo')
            and relative != Path('engine/music_narrative.py'))  # Retired experimental scorer.


def application_files(dependencies, runtime=RUNTIME):
    locations=[(SOURCE/'engine','engine'),(SOURCE/'edit_job.py','edit_job.py'),
               (SOURCE/'界面.py','edit_ui.py'),(SOURCE/'启动自动剪辑.cmd','启动自动剪辑.cmd'),
               (SOURCE/'使用说明.md','使用说明.md')]
    if (SOURCE/'ui_dist').is_dir():
        locations.append((SOURCE/'ui_dist','ui_dist'))
    locations.extend((dependencies/name,name) for name in runtime)
    return {name:path for directory,relative in locations for name,path in files_at(directory,Path(relative))
            if relative != 'engine' or production_engine_path(name)}


def release_files(dependencies,subtitle_kit=None):
    entries=application_files(dependencies)
    if subtitle_kit is not None:
        entries.update(voice_assets(subtitle_kit))
    names=ESSENTIAL+VOICE_ESSENTIAL if Path(VOICE_ESSENTIAL[0]) in entries else ESSENTIAL
    entries[MANIFEST]=json_bytes({name:info(entries[Path(name)]) for name in names})
    return entries


def legacy_base_manifest(base):
    path=base/MANIFEST
    manifest=json.loads(path.read_text(encoding='utf-8-sig'))
    if len(manifest)!=16 or (base/'engine/native/isolated_audio.py').is_file():
        raise ValueError(f'请提供原始 {LEGACY_VERSION} 底包。当前目录含后续版本文件或校验清单不同。')
    for name,expected in manifest.items():
        file=(base/name).resolve()
        if not file.is_relative_to(base) or not file.is_file() or info(file)!=expected:
            raise ValueError(f'底包文件校验不符 {name}')
    return sha256(path)


def changed_files(base,entries):
    changed={}
    for relative,new in entries.items():
        old=base/relative
        if old.is_file():
            if isinstance(new,bytes):
                if old.read_bytes()==new:
                    continue
            elif old.resolve()==new.resolve() or (old.stat().st_size==new.stat().st_size and sha256(old)==sha256(new)):
                continue
        changed[relative]=new
    return changed


def verify_delta(path,manifest):
    with ZipFile(path) as archive:
        expected={DELTA_MANIFEST,INSTRUCTIONS}
        expected.update('更新文件/'+name for name in manifest['files'])
        if len(archive.namelist())!=len(expected) or set(archive.namelist())!=expected:
            raise ValueError('增量包文件清单不符')
        if json.loads(archive.read(DELTA_MANIFEST))!=manifest:
            raise ValueError('增量清单读回不符')
        for name,row in manifest['files'].items():
            member='更新文件/'+name
            with archive.open(member) as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
            if archive.getinfo(member).file_size!=row['bytes'] or digest!=row['sha256']:
                raise ValueError(f'增量文件校验不符 {name}')


def write_delta(version,destination,changes,*,base_sha=None):
    if not re.fullmatch(r'0\.[12]\.[0-9]+',version) or version==LEGACY_VERSION:
        raise ValueError('历史增量入口仅用于 0.1.x 和 0.2.x。')
    if destination.exists():
        raise FileExistsError(destination)
    manifest=dict(product=PACKAGE,base_version=LEGACY_VERSION,version=version,
                  files={name.as_posix():info(content) for name,content in sorted(changes.items())})
    if base_sha:
        manifest['base_manifest_sha256']=base_sha
    description=f'''小吱自动剪辑优化版 {version} 增量包

比对基准为原始 {LEGACY_VERSION} 便携版。

把「更新文件」里的内容按原相对路径合入从原始 {LEGACY_VERSION} 建立的工作副本。
更新成功后从这个工作副本启动。
「增量清单.json」记录每个更新文件的字节数和 SHA-256。
'''
    staging=destination.with_name(f'.小吱增量-{uuid.uuid4().hex}.zip')
    try:
        with ZipFile(staging,'x',compression=ZIP_DEFLATED,compresslevel=4) as archive:
            archive.writestr(DELTA_MANIFEST,json_bytes(manifest))
            archive.writestr(INSTRUCTIONS,description)
            for name,content in changes.items():
                member='更新文件/'+name.as_posix()
                if isinstance(content,bytes):
                    archive.writestr(member,content)
                else:
                    archive.write(content,member)
        verify_delta(staging,manifest)
        staging.rename(destination)
    finally:
        staging.unlink(missing_ok=True)
    return manifest


def build_legacy(version,base=LEGACY_BASELINE,dependencies=None,subtitle_kit=None):
    base=base.resolve()
    fingerprint=legacy_base_manifest(base)
    entries=release_files((dependencies or base).resolve(),subtitle_kit)
    changes=changed_files(base,entries)
    destination=RELEASES/f'{PACKAGE}_{version}_增量包.zip'
    if destination.resolve().is_relative_to(base):
        raise ValueError('增量包须放在底包目录之外')
    manifest=write_delta(version,destination,changes,base_sha=fingerprint)
    print(f'{destination} · {len(manifest["files"])} 个更新文件',flush=True)
    return destination


def build_backend_overlay(version, base, paths, *, comparison_base=None):
    """Publish changed engine files for an existing EXE portable release."""
    if not re.fullmatch(r'0\.2\.[0-9]+', version):
        raise ValueError('后端增量需要 0.2.x 版本号')
    base = base.resolve(strict=True)
    checks = json.loads((base / MANIFEST).read_bytes())
    reference = None
    if comparison_base is not None:
        comparison_base = comparison_base.resolve(strict=True)
        reference = dict(version=LEGACY_VERSION, manifest_sha256=legacy_base_manifest(comparison_base))
    changes, previous = {}, {}
    for relative in paths:
        name = relative.as_posix()
        if not relative.is_relative_to('engine') or '..' in relative.parts or relative.suffix != '.py':
            raise ValueError(f'后端增量只接收 engine 下的 Python 文件 {name}')
        source = SOURCE / relative
        if not source.is_file() or not source.resolve().is_relative_to(SOURCE.resolve()):
            raise ValueError(f'后端源码不存在或不在源码目录内 {name}')
        installed = base / relative
        if not installed.resolve().is_relative_to(base):
            raise ValueError(f'后端文件不在便携底包内 {name}')
        current = info(installed) if installed.is_file() else None
        if name in checks and current != checks[name]:
            raise ValueError(f'便携底包文件校验不符 {name}')
        content = info(source)
        if content == current:
            continue
        if comparison_base is not None:
            original = comparison_base / relative
            if original.is_file() and info(original) == content:
                continue
        if name not in previous:
            changes[relative] = source
            previous[name] = current
    if not changes:
        raise ValueError('没有后端文件变化')

    releases = RELEASES.resolve()
    destination = releases / f'{PACKAGE}_v{version}_后端增量包'
    if destination.exists():
        raise FileExistsError(destination)
    staging = releases / f'.后端增量-{uuid.uuid4().hex}'
    staging.mkdir()
    try:
        files = {}
        for relative, source in sorted(changes.items()):
            target = staging / '更新文件' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            files[relative.as_posix()] = info(source)
            if info(target) != files[relative.as_posix()]:
                raise ValueError(f'复制后的文件校验不符 {relative}')
        manifest = dict(product=PACKAGE, version=f'v{version}', base_portable=base.name,
                        files=files, previous_files=previous)
        if reference is not None:
            manifest['comparison_base'] = reference
        comparison_note = ('比较基准为原始 0.1.0 便携版。\n' if reference is not None else
                           '可用的 0.1.0 目录曾包含后续更新。本清单独立记录 EXE 工作副本的替换前后校验。\n')
        (staging / DELTA_MANIFEST).write_bytes(json_bytes(manifest))
        (staging / INSTRUCTIONS).write_text(
            f'{PACKAGE} v{version} 后端增量\n\n'
            f'适用于 {base.name} 的工作副本。已合入界面更新的副本也可使用。\n'
            '关闭软件后，把「更新文件」下面的 engine 文件夹合并到便携工作副本的根目录，覆盖同名文件。\n'
            '从工作副本原有的 EXE 启动。新建的任务会使用更新后的后端。\n'
            '「增量清单.json」记录每个目标文件替换前后的字节数和 SHA-256。\n'
            + comparison_note,
            encoding='utf-8',
        )
        staging.rename(destination)
    finally:
        if staging.is_dir() and staging.resolve().parent == releases:
            shutil.rmtree(staging)
    print(f'{destination} · {len(files)} 个更新文件', flush=True)
    return destination


def build(version, base=None, *, components=None, output_root=None, probe_runtime=None):
    """Build directly from the current source without copying the portable runtime."""
    if __package__:
        from .portable_delta import publish
    else:
        from portable_delta import publish
    return publish(version.removeprefix('v'), base=base, components=components,
                   output_root=output_root, probe_runtime=probe_runtime)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version',help='目标版本，如 0.4.1-rc.15 或 0.4.2')
    parser.add_argument('--base',type=Path,help=f'只读 v{BASE_VERSION} 累计增量包目录（含增量清单.json）；不是免安装版。')
    parser.add_argument('--components',type=Path,help='按包内相对路径归集的全部依赖变更，默认使用项目下的便携组件更新目录')
    parser.add_argument('--output-root',type=Path,help='增量候选的独立输出父目录，不可放在基准或源码中')
    parser.add_argument('--probe-runtime',type=Path,help='可选，明确指定可信独立验收环境探测配乐进程启动')
    parser.add_argument('--dependencies',type=Path,help='已有的本地运行组件目录')
    parser.add_argument('--subtitle-kit',type=Path)
    parser.add_argument('--backend-overlay', type=Path, metavar='EXE便携目录')
    parser.add_argument('--backend-comparison-base', type=Path, metavar='原始0.1.0目录')
    parser.add_argument('--backend-file', type=Path, action='append', default=[])
    parser.add_argument('--ui-overlay', type=Path, metavar='已有UI更新包', help='复用已校验的离线依赖，生成便携 UI 增量包')
    parser.add_argument('--previous-sha256', help='上一累计包校验清单的 SHA-256，配合 --ui-overlay 离线接续发布')
    parser.add_argument('--ui-work', type=Path, help='使用含工作件校验清单和 ui_dist 的已验界面')
    parser.add_argument('--score-work', type=Path, help='此次剪辑后端的已验工作件目录')
    parser.add_argument('--score-overlay', type=Path, metavar='配乐后端目录', help='已有的 v0.2.8 配乐音效后端增量包')
    args=parser.parse_args()
    args.version=args.version.removeprefix('v')
    if not re.fullmatch(r'0\.[12]\.[0-9]+(?:-rc\.[0-9]+)?',args.version):
        if any((args.ui_work, args.ui_overlay, args.score_work, args.score_overlay,
                args.backend_overlay, args.backend_file, args.backend_comparison_base, args.previous_sha256,
                args.dependencies, args.subtitle_kit)):
            parser.error(f'累计更新固定以 v0.4.0 叠加 v{BASE_VERSION} 累计增量为基准，请移除旧版增量参数。')
        build(args.version,args.base,components=args.components,output_root=args.output_root,
              probe_runtime=args.probe_runtime)
        raise SystemExit(0)
    if args.components or args.output_root or args.probe_runtime:
        parser.error(f'--components、--output-root 和 --probe-runtime 仅用于以 v{BASE_VERSION} 为基准的累计更新。')
    if (args.ui_work or args.score_work) and not args.ui_overlay:
        parser.error('--ui-work 和 --score-work 用于 --ui-overlay 联合更新')
    if args.previous_sha256 and (not args.ui_overlay or args.base or args.score_work or args.score_overlay
                                 or args.subtitle_kit or args.backend_overlay):
        parser.error('--previous-sha256 仅与已核验的 --ui-overlay 累计包配合使用')
    if args.ui_overlay:
        from build_ui_update import SCORE_OVERLAY, SCORE_WORK, VERSION, build as build_ui_update
        if args.version != VERSION.removeprefix('v'):
            parser.error(f'当前 UI 源码版本为 {VERSION}')
        build_ui_update(dependency_overlay=args.ui_overlay, comparison_base=args.base,
                        ui_work=args.ui_work, score_work=args.score_work or SCORE_WORK,
                        subtitle_kit=args.subtitle_kit, score_overlay=args.score_overlay or SCORE_OVERLAY,
                        previous_sha256=args.previous_sha256)
    elif args.backend_overlay:
        build_backend_overlay(args.version, args.backend_overlay, args.backend_file,
                              comparison_base=args.backend_comparison_base)
    else:
        build_legacy(args.version,args.base or LEGACY_BASELINE,args.dependencies,args.subtitle_kit)
