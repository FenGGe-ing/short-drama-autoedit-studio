"""Read-only resource checks for cumulative updates; no Resolve or media dependencies.

`base`, `changed` and `retired` are release manifest *files* maps, with POSIX
names and {bytes, sha256} rows. Authenticate the cumulative base before use.
The public archive is a resource allowlist, NOT the selected release base.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat


_ARCHIVES = {
    'v0.4.0': '0be105aac8a9bba83d69ab606e6b96a8a14c4776e5083ca5db930ab30513ff32',
    'v0.4.1-rc.14': '6ef0ea4c4ae9db729097819bd34d8b84a5a8ca3a0ef85401e9b56c493451f1ca',
}
_COMPONENT = 'engine/resolve_components/'
_ASSETS = _COMPONENT + 'assets/'
_LOADER = _COMPONENT + 'scripts/bundled_resources.py'
_POLICY = 'engine/sfx_favorites_v1.json'
_SFX_LOADER = 'engine/sfx_favorites.py'
_CACHE = 'engine/library_reference_v1.json.gz'
_DRAFT = 'subtitle_kit/app/presets/subtitle_draft_template.drt'
# Only these two legacy identities from the approved rc.14 cumulative delta
# (SHA-256 14785dd0f25eceb4ae8f81334dae8a07e9738103d5d73a22241bf47992810d1a).
_OLD_LOADER = {'bytes': 13416, 'sha256': 'ae0fcf42bd1449169ab6ee348c9a0164c4f1984c6b550835cddbd5b1b9e15449'}
_OLD_CACHE = {'bytes': 1530573, 'sha256': 'e4da39b26e9e9517e788761f3c164ad4ea7037b6d9f9046de95bbcc783df2a60'}
_EFFECTS = 'sounds/精选音效/'
_COUNT = 45


def _archive(version):
    path = Path(__file__).with_name('baselines') / (version + '.json')
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != _ARCHIVES[version]:
        raise ValueError(f'资源指纹归档校验失败：{path.name}')
    return json.loads(raw)['files']


def _catalog():
    # The two sealed versions include different MOVs of identical length. The
    # provenance, manifest, loader pin and four companion JSONs travel together.
    public = _archive('v0.4.1-rc.14')
    names = {_LOADER, _DRAFT, _ASSETS + 'defaults.json', _ASSETS + 'style_profile_v1.json'}
    names.update(n for n in public if n.startswith((_ASSETS + 'bundled/', _ASSETS + 'subtitle_profiles/')))
    groups = {version: {n: archive[n] for n in names} for version, archive in (
        ('v0.4.0', _archive('v0.4.0')), ('v0.4.1-rc.14', public))}
    effects = {n: row for n, row in public.items() if n.startswith(_EFFECTS)}
    policy = {n: public[n] for n in (_POLICY, _SFX_LOADER)}
    # Check the runtime's exact policy, not the labels or an exported library.
    raw = (Path(__file__).resolve().parents[1] / _POLICY).read_bytes()
    _require(_POLICY, policy[_POLICY], _info(raw, _POLICY))
    expected = {(r['sha256'], r['bytes'], Path(r['label']).suffix.lower())
                for r in json.loads(raw)['favorites']}
    supplied = {(r['sha256'], r['bytes'], Path(n).suffix.lower()) for n, r in effects.items()}
    if len(effects) != _COUNT or len({r['sha256'] for r in effects.values()}) != _COUNT or expected != supplied:
        raise ValueError('精选清单与公测归档的 45 个独立录音、长度或扩展名不一致')
    return groups, policy, effects


def installer_fingerprints():
    """Build-time JSON-compatible pins for the offline installer, not file contents.

    Match one complete `templates` group. `policy` and `effects` are the required
    final identities. `upgrade_from` is valid only with an unchanged policy JSON;
    `retire_only` never authorizes shipping or removing a modified local file.
    """
    groups, policy, effects = _catalog()
    return {'templates': groups, 'policy': policy, 'effects': effects,
            'upgrade_from': {_SFX_LOADER: _OLD_LOADER.copy()}, 'retire_only': {_CACHE: _OLD_CACHE.copy()}}


def can_retire_cache(name, declared, actual):
    """Check a freshly measured local row before retirement; never delete here."""
    return name == _CACHE and declared == _OLD_CACHE and actual == _OLD_CACHE


def _info(source, name):
    if isinstance(source, bytes):
        return {'bytes': len(source), 'sha256': hashlib.sha256(source).hexdigest()}
    try:
        path = Path(source)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & (
                stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_OFFLINE):
            raise ValueError(f'不是本地常规资源文件：{name}')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        return {'bytes': info.st_size, 'sha256': digest}
    except OSError as exc:
        raise ValueError(f'资源缺失或不可读：{name} ({type(exc).__name__})') from None


def _difference(name, expected, actual):
    def summary(row):
        if not isinstance(row, dict):
            return '缺失或记录无效'
        return f"{row.get('bytes')} bytes SHA-256={row.get('sha256')}"
    return f'{name}：预期 {summary(expected)}，实际 {summary(actual)}'


def _require(name, expected, actual):
    if expected != actual:
        raise ValueError(_difference(name, expected, actual))


def _group(groups, rows, *, partial=False):
    # A source checkout omits binary assets. It may be a different *coherent*
    # group from the base, but must never replace part of the inherited group.
    mismatches = {}
    for version, group in groups.items():
        bad = [name for name in sorted(group) if (not partial or name in rows) and rows.get(name) != group[name]]
        if not bad:
            return version
        mismatches[version] = bad
    version = min(mismatches, key=lambda key: len(mismatches[key]))
    detail = [_difference(n, groups[version][n], rows.get(n)) for n in mismatches[version]]
    raise ValueError(f'模板资源混用或缺失（最接近 {version}）：\n' + '\n'.join(detail))


def _check_name(name, approved):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or path.as_posix() != name or '\\' in name or ':' in name
            or '..' in path.parts or any(p.endswith(('.', ' ')) for p in path.parts)):
        raise ValueError('增量资源路径不规范')
    if name in approved:
        return
    lower = name.casefold()
    if (lower.startswith(('sounds/', _ASSETS + 'bundled/', _ASSETS + 'subtitle_profiles/'))
            or {'数据', '虚拟素材库', 'models', '模型缓存'}.intersection(PurePosixPath(lower).parts)
            or path.name.casefold() == PurePosixPath(_CACHE).name
            or lower in (_LOADER, _POLICY, _SFX_LOADER,
                         _ASSETS + 'defaults.json', _ASSETS + 'style_profile_v1.json')
            or path.suffix.lower() in {'.wav', '.mp3', '.aac', '.flac', '.m4a', '.aif', '.aiff', '.wma', '.ogg',
                                       '.opus', '.webm', '.mxf', '.mov', '.mp4', '.mkv', '.avi', '.drp', '.drt',
                                       '.db', '.sqlite', '.sqlite3', '.bin', '.gguf', '.safetensors', '.onnx',
                                       '.pt', '.pth', '.ckpt'}):
        raise ValueError(f'非许可的增量资源：{name}')


def _donor(directory, effects):
    """Map an explicitly supplied flat directory to *sealed* destination names."""
    root = Path(directory).resolve(strict=True)
    by_hash = {row['sha256']: name for name, row in effects.items()}
    result = {}
    for index, file in enumerate(sorted(root.iterdir()), 1):
        row = _info(file, f'精选来源第 {index} 项')
        name = by_hash.get(row['sha256'])
        if not name or name in result or file.suffix.lower() != Path(name).suffix.lower():
            raise ValueError(f'精选来源第 {index} 项不是批准的独立录音、重复或扩展名不符')
        _require(name, effects[name], row)
        result[name] = file
    return result


def prepare_resources(base, files, *, effects_dir=None):
    """Before compare, INSTEAD of public_resources. No mutation or file writes.

    Return (Path -> Path/bytes inputs, inherited POSIX names). Exclude inherited
    names from retirements. Only missing approved effects are added; supply them
    as canonical inputs or via the explicitly authorized `effects_dir`.
    """
    groups, policy, effects = _catalog()
    group = groups[_group(groups, base)]
    approved = group.keys() | policy.keys() | effects.keys()
    result, source_group, additions = {}, {}, {}
    staged = policy | effects
    for path, source in files.items():
        name = path.as_posix()
        _check_name(name, approved)
        if name in group:
            if name == _DRAFT:
                trusted = Path(__file__).resolve().parents[1] / _DRAFT
                if isinstance(source, bytes) or Path(source).absolute() != trusted or Path(source).resolve() != trusted:
                    raise ValueError(f'只允许仓内原路径的内置字幕草稿模板：{name}')
            source_group[name] = _info(source, name)
            continue
        if name in staged:
            _require(name, staged[name], _info(source, name))
            if name in base and not (name == _SFX_LOADER and base[name] == _OLD_LOADER):
                continue
            additions[name] = staged[name]
        result[path] = source
    _group(groups, source_group, partial=True)
    if effects_dir is not None:
        for name, source in _donor(effects_dir, effects).items():
            if name not in base:
                result.setdefault(Path(name), source)
                additions[name] = effects[name]
    _verify(base, additions, {}, groups, policy, effects)
    return result, approved.intersection(base) - additions.keys()


def _verify(base, changed, retired, groups, policy, effects):
    version = _group(groups, base)
    protected = groups[version].keys() | policy.keys() | effects.keys()
    for name in changed.keys() | retired.keys():
        if name == _CACHE and name in retired and name not in changed:
            if not can_retire_cache(name, retired[name], base.get(name)):
                raise ValueError(f'分类缓存停用来源与核准基准不符：{name}')
            continue
        _check_name(name, protected)
        if changed.get(name) == _OLD_CACHE:
            raise ValueError(f'禁止改名分发旧分类缓存：{name}')
        if (name == _SFX_LOADER and name not in retired and base.get(name) == _OLD_LOADER
                and base.get(_POLICY) == policy[_POLICY] and changed[name] == policy[name]):
            continue
        if name in protected and (name in base or name in retired or name == _SFX_LOADER):
            raise ValueError(f'不得覆盖或停用基准资源：{name}')
    for name, expected in policy.items():
        _require(name, expected, changed.get(name, base.get(name)))
    missing = [name for name in effects if name not in base and name not in changed]
    if missing:
        raise ValueError(f'精选音效缺少 {len(missing)}/{len(effects)} 条，请提供授权来源；首项：{missing[0]}')
    for name, expected in effects.items():
        _require(name, expected, changed.get(name, base.get(name)))
    return version


def verify_delta_resources(base, changed, retired, *, installed=None):
    """Check after compare; repeat with hashed staged rows and final full inventory.

    `installed` is the resulting full manifest's files map, not a projection
    copied from the public export. File enumeration stays with the staging code.
    """
    groups, policy, effects = _catalog()
    version = _verify(base, changed, retired, groups, policy, effects)
    if _CACHE in base and _CACHE not in retired:
        raise ValueError(f'旧分类缓存必须列入停用清单：{_CACHE}')
    if installed is not None:
        if _CACHE in installed:
            raise ValueError(f'完整清单不得继续分发旧分类缓存：{_CACHE}')
        for name in installed.keys() - base.keys() - changed.keys():
            _check_name(name, set())
        for name, expected in (groups[version] | policy | effects).items():
            _require(name, expected, installed.get(name))
    return version


def verify_installation(root, *, pending=None):
    """Read actual installed bytes, never the local copy's exported inventory.

    Before updating, a verified `pending` delta may supply missing effects or the
    pinned loader upgrade. Verify both source rows for that transition. After
    updating omit it. Return the template group, not the app version.
    """
    root = Path(root).resolve(strict=True)
    groups, policy, effects = _catalog()
    templates = next(iter(groups.values()))
    allowed = policy | effects
    pending = {} if pending is None else pending
    rows, changes = {}, {}
    for name in pending:
        if name in templates:
            raise ValueError(f'不得覆盖本地模板资源：{name}')
        _check_name(name, allowed)
    for name in sorted(templates.keys() | allowed.keys()):
        file = root / name
        if not file.resolve().is_relative_to(root):
            raise ValueError(f'资源路径超出安装目录：{name}')
        if name in pending:
            _require(name, allowed[name], pending[name])
            try:
                file.lstat()
            except FileNotFoundError:
                changes[name] = pending[name]
                continue
        rows[name] = _info(file, name)
        if name == _SFX_LOADER and name in pending and rows[name] != pending[name]:
            changes[name] = pending[name]
    return _verify(rows, changes, {}, groups, policy, effects)
