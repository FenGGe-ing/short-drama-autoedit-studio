"""Build a clean, editable public workbench with the pinned portable builder.
Inputs are explicitly selected local media, a v1 exchange and audited app-local VC files.
Never read a user's installed workbench, settings database, API configuration or media paths.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import build_portable as bp
import build_release as br
import wuc_build
from engine import virtual_library_store as store
from engine.virtual_library import VirtualLibrary
from engine.virtual_library_exchange import import_data
from engine.sfx_favorites import collection

VCPIN = 'fb55ca4cb694396702f6e7e393f30a570db638857a3cca346504253f8d1819a1'
DB = Path('数据/虚拟素材库/library.sqlite')
SFX = Path('sounds/精选音效')
REFERENCE = Path('engine/library_reference_v1.json.gz')
COMPONENT = Path('engine/resolve_components')


def require(truth, message):
    if not truth:
        raise ValueError(message)


def vc_files(kit):
    receipt = kit / 'LICENSES/vc-runtime-sha256.json'
    require(br.sha256(receipt) == VCPIN, 'VC 运行库指纹清单不符')
    entries = {Path('LICENSES/vc-runtime-sha256.json'): receipt}
    for name, digest in json.loads(receipt.read_bytes()).items():
        dll = kit / 'runtime/python' / name
        require(br.sha256(dll) == digest, 'VC 文件校验失败 ' + name)
        for folder in ('runtime/python', 'autoedit/asr/python', 'autoedit/qwen4/runtime'):
            entries[Path(folder)/name] = dll
    return entries


def record_bytes(exchange, temp_root):
    records = import_data(exchange)
    with TemporaryDirectory(dir=temp_root) as scratch:
        root = Path(scratch).resolve()
        api = VirtualLibrary(root)
        try:
            r = api.request('import', {}, selected_path=exchange)
            require(r['ok'] and r['state']['imported'] == len(records), '素材库记录未完整导入')
            r = api.request('enable', dict(enabled=True))
            require(r['ok'] and r['state']['enabled'] and not r['state']['roots'], '初始库状态不正确')
        finally:
            api.close()
        with store.reader(root) as db:
            require(db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok', '库完整性检查失败')
            expected = {r['sha256']: (r['kind'], r['source'], r['analysis']) for r in records}
            actual = {s: (k, o, json.loads(a)) for s,k,o,a in db.execute('SELECT * FROM imported')}
            require(expected == actual, '素材库交换数据回读不符')
            for table in ('roots','files','manual','assets','proofs','published'):
                require(db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == 0, '存在个人库信息')
        return (root/DB).read_bytes(), len(records)


def audio_files(media):
    approved = {r['sha256']:r for r in collection()['favorites']}
    supplied = {}
    for f in sorted(media.iterdir()):
        require(f.is_file() and f.resolve().parent == media and not f.is_symlink(), '只允许独立的精选文件')
        digest = br.sha256(f)
        row = approved.get(digest)
        require(row and digest not in supplied and f.stat().st_size == row['bytes'], '额外或不匹配的录音')
        require(f.suffix.lower()==Path(row['label']).suffix.lower(), '录音扩展名不符')
        require(re.fullmatch(r'音效_[0-9]+_[\u4e00-\u9fffA-Za-z0-9]+\.[A-Za-z0-9]+', f.name),
                '请使用已脱敏的音效文件名 ' + f.name)
        supplied[digest] = f
    require(approved.keys()==supplied.keys(), '精选音效未齐')
    return {SFX/f.name:f for f in supplied.values()}


def private_metadata_removed(source):
    """Remove the project history from the MOV, preserving track atoms and media offsets."""
    data = bytearray(source.read_bytes())
    def child(start, end, expected):
        hits = []
        while start < end:
            length = int.from_bytes(data[start:start+4], 'big')
            require(length >= 8 and start + length <= end, '尾帧文件容器布局不符')
            if data[start+4:start+8] == expected:
                hits.append((start+8, start+length))
            start += length
        require(len(hits) == 1, '尾帧元数据结构不符')
        return hits[0]
    bounds = (0, len(data))
    for name in (b'moov', b'udta', b'XMP_'):
        bounds = child(*bounds, name)
    start, end = bounds
    require(b'xmpmeta' in data[start:end], '未找到待去除的工程信息')
    data[start-4:start] = b'free'
    data[start:end] = bytes(end - start)
    require(b'stRef:filePath' not in data and b'xmpmeta' not in data, '尾帧仍含工程历史')
    return bytes(data)


def public_resources(files):
    """Preserve the template, subtitle style, license and font bytes. Remove private build history."""
    root = COMPONENT/'assets'
    def read(key):
        return json.loads(files[root/key].read_bytes())
    def put(key, obj):
        files[root/key] = br.json_bytes(obj)
    key = 'bundled/tail-template-provenance.json'
    original = read(key)
    record = {k:original[k] for k in ('schema_version','asset','size_bytes','sha256','preserved_content')}
    tail = br.info(files[root/'bundled/tail_template.mov'])
    require(record['size_bytes']==tail['bytes'] and record['sha256']==tail['sha256'], '尾帧原件不符')
    movie = root/'bundled/tail_template.mov'
    files[movie] = private_metadata_removed(files[movie])
    record['sha256'] = br.info(files[movie])['sha256']
    record.update(purpose='Default end-frame template for the portable editing workbench.')
    put(key, record)
    index = 'bundled/manifest.json'
    obj = read(index)
    pin = br.sha256(files[root/index])
    obj['purpose'] = 'Offline font, subtitle and end-frame template inventory.'
    updated = br.info(files[root/key])
    obj['files']['assets/bundled/tail_template.mov'] = dict(sha256=record['sha256'],size_bytes=record['size_bytes'])
    obj['files']['assets/'+key] = dict(sha256=updated['sha256'],size_bytes=updated['bytes'])
    put(index, obj)
    code = COMPONENT/'scripts/bundled_resources.py'
    old = files[code].read_bytes()
    require(old.count(pin.encode()) == 1, '原始资源清单与资源代码不符')
    files[code] = old.replace(pin.encode(), br.info(files[root/index])['sha256'].encode())
    profiles = read('subtitle_profiles/manifest.json')
    profiles.pop('latest_trial', None)
    for profile in profiles['profiles'].values():
        for field in ('preferred_original_source','render_evidence','delivery_restore_evidence',
                      'historical_episode_validation','single_line_qa_evidence'):
            profile.pop(field, None)
    put('subtitle_profiles/manifest.json', profiles)
    fonts = read('subtitle_profiles/font_dependencies.json')
    for font in fonts['fonts']:
        for k in ('historical_source_file','latest_local_validation'):
            font.pop(k, None)
        if 'project_delivery_license' in font:
            font['project_delivery_license']['file'] = font['license_file']
    put('subtitle_profiles/font_dependencies.json', fonts)
    style = read('style_profile_v1.json')
    style['evidence'].pop('source_report', None)
    put('style_profile_v1.json', style)
    defaults = read('defaults.json')
    defaults.update(resolve_python='', python='', ffmpeg='', music_library='', sfx_library='')
    put('defaults.json', defaults)


def public_plan(media, exchange, vc_kit, scratch):
    files, checks, models = bp.portable_files(br.HISTORICAL_PORTABLE)
    vc = vc_files(vc_kit)
    fx = audio_files(media.resolve(strict=True))
    db, count = record_bytes(exchange.resolve(strict=True), scratch)
    # Keep the optional speed-up data next to the editable database. No embedded
    # copy is consulted after all imported classification records are cleared.
    cache = DB.with_name(store.IMPORT_CACHE)
    files[cache] = files.pop(REFERENCE)
    checks.pop(REFERENCE.as_posix(), None)
    files.update(vc)
    files.update(fx)
    files[DB] = db
    public_application(files, bp.VERSION, len(fx), count=count)
    for path, asset in files.items():
        if (path.parts[0] in ('engine','ui_dist') or path in vc or path in fx
                or len(path.parts)==1 or path.name=='portable_check.py'):
            checks[path.as_posix()] = br.info(asset)
    return files, checks, models


def public_application(files, version, effects, *, count=None, notes=''):
    """Apply the same public resource, documentation and verifier layout to both builds."""
    public_resources(files)
    public_documents(files, version, effects, count=count, notes=notes)


def public_documents(files, version, effects, *, count=None, notes=''):
    """The incremental builder already has sanitized, pinned resource metadata."""
    page = (HERE/'公测使用说明.md').read_text(encoding='utf-8-sig')
    if count is None:
        # A cumulative update must never re-seed or inspect an installed library.
        page = page.replace('公测完整免安装版', '公测免安装版')
        page = page.replace('初始导入 {{records}} 条', '更新保留已导入的')
        page = page.replace('请勿将本包覆盖到已有工作台或共享同一份使用中的数据。',
                            '请先备份工作副本，依照增量包中的「使用增量包.txt」进行预检和更新。')
        # Old release notes may describe the historical public-only upgrade path.
        notes = re.sub(r'(?m)^\*\*(?:更新|升级)\*\*[^\n]*$', '', notes)
        page += ('\n本次累计更新起点为 v0.4.0 已合并 v0.4.1-rc.14 累计增量的工作副本，'
                 '不是同号公测免安装版。原入口已停用，请将快捷方式改为「自动剪辑.exe」。\n')
    else:
        page = page.replace('{{records}}', f'{count:,}')
    page = page.replace('{{version}}', version).replace('{{effects}}', str(effects))
    if notes:
        page = page.rstrip() + '\n\n' + notes.strip() + '\n'
    files[Path('使用说明.md')] = page.encode('utf-8')
    files[Path('公测先读.txt')] = page.replace('# ', '').replace('#', '').replace('\n','\r\n').encode('utf-8-sig')
    files[Path('runtime/portable_check.py')] = HERE/'public_check.py'
    files[Path('校验公测包.cmd')] = (
        '@echo off\r\nsetlocal\r\nchcp 65001 >nul\r\n'
        '"%~dp0runtime\\python\\python.exe" -I -B -X utf8 "%~dp0runtime\\portable_check.py"\r\n'
        'set "check_result=%errorlevel%"\r\npause\r\nexit /b %check_result%\r\n').encode('ascii')


def stage_public(dest, media, exchange, vc_kit, *, runtime_cache=None):
    """Construct a new staging directory. Optional cache covers only just-verified runtime copies."""
    dest = dest.resolve()
    if not runtime_cache:
        dest.mkdir(parents=True,exist_ok=False)
    require(dest.is_dir() and dest not in (br.HISTORICAL_PORTABLE.resolve(), br.SOURCE.resolve()), '请选择新建隔离目录')
    files, checks, models = public_plan(media, exchange, vc_kit, dest.parent)
    wuc_build.add_bridge(files)
    checks[wuc_build.OUTPUT.as_posix()] = br.info(files[wuc_build.OUTPUT])
    launcher = bp.compile_launcher(dest, bp.ICON.resolve())
    checked = {}
    for k, content in files.items():
        target = dest / k
        require(not k.anchor and '..' not in k.parts and target.resolve().is_relative_to(dest), '便携文件路径越界')
        key = k.as_posix()
        prior = None if k == wuc_build.OUTPUT else (runtime_cache or {}).get(key)
        if prior and target.is_file() and prior['bytes']==target.stat().st_size:
            require(k.parts[0] in ('runtime','autoedit','LICENSES'), '缓存必须为运行组件')
            metadata = prior
        else:
            target.parent.mkdir(exist_ok=True,parents=True)
            if isinstance(content,bytes):
                target.write_bytes(content)
            else:
                shutil.copyfile(content, target)
            metadata = br.info(target)
        if k in models:
            require(metadata['sha256']==models[k], '随包决策模型不符')
            checks[key] = metadata
        if key in checks:
            require(checks[key] == metadata, '文件校验失败 '+key)
        checked[key] = metadata
    checked[launcher.name] = checks[launcher.name] = br.info(launcher)
    (dest/bp.MANIFEST).write_bytes(br.json_bytes(checks))
    members = {Path(k) for k in checked}|{bp.MANIFEST}
    receipt = bp.write_full_manifest(dest,members,checked)
    actual = {p.relative_to(dest) for p in dest.rglob('*') if p.is_file()}
    require(actual == members | {Path(bp.FULL_MANIFEST)}, '不在发布清单中的文件 '+str(actual-members)[:300])
    return receipt
