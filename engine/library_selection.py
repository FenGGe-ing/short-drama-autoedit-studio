"""Local library identities shared by planning and both Resolve import paths."""
import hashlib
import os
from pathlib import Path
import re
import stat


_SHA256 = re.compile(r'[0-9a-f]{64}')


# These are local search hints only. Never copy free-form names, directories
# or alternate paths into category or into the portable library exchange.
_MUSIC_FOLDERS = frozenset(
    '亲情 温情 温暖 温馨 治愈 释然 轻松 欢快 喜剧 浪漫 心动 甜蜜 悲伤 伤感 失落 '
    '悬疑 压迫 威胁 对峙 争执 危险 危机 打斗 追逐 反转 揭晓 余波 日常 铺底 '
    '钢琴 弦乐 管弦乐 吉他'.split())
_SFX_NAMES = dict(drum='出场鼓', hit='重音', whoosh='转场', whoosh_hit='扫风重击',
                  ding='提示音', drop='水滴')
_SFX_ALIASES = {'重击': '重音', '冲击': '重音', '冲击声': '重音', '撞击': '重音',
                '扫风': '转场', '轻扫风': '转场', '线索叮': '提示音', '低频鼓': '出场鼓'}
_SFX_LABELS = frozenset((*_SFX_NAMES.values(), *_SFX_ALIASES, '门声', '敲门', '开门', '关门', '拍桌', '脚步', '爆炸'))
_SFX_ACTION = re.compile(r'敲门|开门|关门|拍桌|脚步|爆炸')
_BROADER = {'出场鼓': {'重音'}, '扫风重击': {'重音', '转场'}, '水滴': {'提示音'},
            '敲门': {'门声'}, '开门': {'门声'}, '关门': {'门声'}}


def _folder_hint(path, root, allowed):
    # Only complete category names inside the registered tree, not substrings
    # of project or album titles. A numeric sorting prefix is common.
    for folder in (*reversed(path.parent.relative_to(root).parts), root.name):
        label = re.sub(r'^\d+[\s_.-]+', '', folder.strip())
        if label in allowed:
            return label
    return ''


def _alias_hints(role, path, root, category):
    if role == 'music':
        if category:
            return 2, set()
        label = _folder_hint(path, root, _MUSIC_FOLDERS)
        return (1, {label}) if label else (0, set())

    if __package__:
        from .sound_library import FAMILY_PATTERNS
    else:
        from sound_library import FAMILY_PATTERNS
    named = {_SFX_NAMES[key] for key, pattern in FAMILY_PATTERNS.items()
             if key in _SFX_NAMES and re.search(pattern, path.stem, re.I)}
    named.update(_SFX_ACTION.findall(path.stem))
    stem = re.sub(r'[\s_.-]*\d+$', '', path.stem)
    if stem in _SFX_LABELS:
        named.add(_SFX_ALIASES.get(stem, stem))
    labels = {category, _folder_hint(path, root, _SFX_LABELS)} & _SFX_LABELS
    hints = named | {_SFX_ALIASES.get(label, label) for label in labels}
    return (3 if named else 2 if hints else int(bool(category))), hints


def select_verified_alias(role, canonical, aliases):
    """One deterministic local original per identity, after all scan-stamp checks."""
    # Equal ranks retain the index's stable path order. Keep the chosen file's
    # SHA even when a different container provided the shared PCM identity.
    tags, best_rank = set(), -1
    for original, root, digest, text in aliases:
        rank, hints = _alias_hints(role, original, root, text)
        tags.update(hints)
        if rank > best_rank:
            path, sha, category, best_rank = original, digest, text, rank
    for specific in tuple(tags):
        tags.difference_update(_BROADER.get(specific, ()))
    # Conflicting aliases must never change the selected original's own hints.
    if len(tags) == 1 and (role == 'sfx' or not category):
        label = tags.pop()
        if category != label:
            category = f'{category} {label}'.strip()
    return dict(path=str(path), category=category, sha256=sha, canonical_sha256=canonical)


def _state(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _change_stamp(source):
    # Windows st_ctime is the creation time. Preserve native ChangeTime, too,
    # so an in-place rewrite with restored mtime invalidates the per-write cache.
    if os.name != 'nt' or not re.fullmatch('[A-Za-z]:', source.drive):
        return None
    if __package__:
        from .virtual_library_scan import file_stamp
    else:
        from virtual_library_scan import file_stamp
    return file_stamp(source, source.parent)


def _only_change_time(previous, current):
    identity, stamp = current
    old_identity, old_stamp = previous
    if old_identity != identity or not all(identity[:2]):
        return False
    # file_stamp v1 repeats the device, file ID, size and write time from
    # a separate handle. Only its final Windows ChangeTime may differ.
    prefix = '1:{}:{}:{}:{}:'.format(*identity[:4])
    return all(isinstance(value, str) and value.startswith(prefix)
               and re.fullmatch('[1-9][0-9]*', value[len(prefix):])
               for value in (old_stamp, stamp))


def verify_sha256(path, expected, *, checked=None):
    """Hash once per stable file state within a caller-owned verification pass."""
    if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        raise ValueError('虚拟素材库原文件摘要无效，请重新扫描素材目录。')
    source = Path(path)
    if not source.is_absolute():
        raise ValueError('虚拟素材库原文件缺少本机绝对路径。')
    try:
        before = source.stat()
        if not stat.S_ISREG(before.st_mode) or not before.st_size:
            raise ValueError(f'虚拟素材库原文件不可用，请重新扫描。{source.name}')
        state = _state(before), _change_stamp(source)
        key = os.path.normcase(str(source))
        if checked is not None and key in checked:
            previous, digest = checked[key]
            if (previous, digest) == (state, expected):
                return expected
            # A metadata-only update can also mask a same-size rewrite.
            # Keep the original commitment and renew the cache only after a full read.
            if digest != expected or not _only_change_time(previous, state):
                raise ValueError(f'同一路径的素材已变化或记录不一致，请重新扫描。{source.name}')
        with source.open('rb') as stream:
            # Windows CRT may return a different ctime on a file descriptor.
            opened = _state(os.fstat(stream.fileno()))
            if opened[:4] != state[0][:4]:
                raise ValueError(f'素材文件在核验时发生变化，请重新扫描。{source.name}')
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if _state(os.fstat(stream.fileno())) != opened:
                raise ValueError(f'素材文件在核验时发生变化，请重新扫描。{source.name}')
        if actual != expected or (_state(source.stat()), _change_stamp(source)) != state:
            raise ValueError(f'虚拟素材库原文件内容已变化，请重新扫描后重试。{source.name}')
    except OSError as exc:
        raise ValueError(f'虚拟素材库原文件无法读取，请检查目录是否在线并重新扫描。{source.name}') from exc
    if checked is not None:
        checked[key] = (state, actual)
    return actual


def local_candidates(app_dir, role):
    """None means disabled. An empty list means this role has no usable local files."""
    try:
        if __package__:
            from .virtual_library import get_candidates
        else:
            from virtual_library import get_candidates
    except ModuleNotFoundError as error:
        # An old host without any virtual library may still run the legacy job.
        if (error.name in ('virtual_library', f'{__package__}.virtual_library')
                and not (app_dir/'数据'/'虚拟素材库').exists()):
            return None
        raise ValueError('虚拟素材库组件不完整，请检查工作台更新。') from error
    rows = get_candidates(app_dir, role)
    if rows is None:
        return None
    if not isinstance(rows, list):
        raise ValueError('虚拟素材库返回的本机素材列表无效，请重新扫描。')
    # get_candidates checks the scan stamps. Avoid hashing the entire library
    # again. Recheck accessibility and deduplicate before any sampling quotas.
    results = []
    seen = set()
    versions = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('path'), (str, Path)):
            continue
        digest, canonical = row.get('sha256'), row.get('canonical_sha256')
        if not all(isinstance(value, str) and _SHA256.fullmatch(value) for value in (digest, canonical)):
            continue
        path = Path(row['path'])
        if (not path.is_absolute() or '..' in path.parts or '\x00' in str(path)
                or (os.name == 'nt' and not re.fullmatch('[A-Za-z]:', path.drive))):
            continue
        try:
            info = path.lstat()
        except OSError:
            continue
        if (not stat.S_ISREG(info.st_mode) or not info.st_size
                or getattr(info, 'st_file_attributes', 0) & (stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_OFFLINE)):
            continue
        key = os.path.normcase(str(path))
        if versions.setdefault(key, (digest, canonical)) != (digest, canonical):
            raise ValueError(f'虚拟素材库同一路径的记录冲突，请重新扫描。{path.name}')
        if digest in seen or canonical in seen:
            continue
        seen.update((digest, canonical))
        results.append(dict(path=str(path), category=str(row.get('category') or ''),
                            sha256=digest, canonical_sha256=canonical))
    return results


def verified_path_keys(paths, registered, file_key):
    """Resolve the current name again, even for the task's verified originals."""
    if os.name == 'nt':
        import nt
        final_path = getattr(nt, '_getfinalpathname', None)
    else:
        final_path = None
    for path in paths:
        if final_path is not None and registered:
            name = os.fspath(path)
            # Only a byte-for-byte match of a registered local path with the
            # live Windows handle result can skip Path.resolve's extra work.
            # Any alias, changed casing, failed lookup or new path still
            # goes through the normal Resolve media-key implementation.
            if isinstance(name, str) and re.match(r'^[a-zA-Z]:\\', name):
                key = os.path.normcase(name)
                if key in registered:
                    try:
                        if final_path(name) == '\\\\?\\' + name:
                            yield key
                            continue
                    except (OSError, ValueError):
                        pass
        yield file_key(path)


def bind_originals(job, specs):
    """Pin the identity of each selected local file, not the hash of an equivalent recording."""
    registered = job.get('_virtual_audio')
    if not registered:
        return
    checked = {}
    for row in specs:
        role = row.get('role')
        if role not in registered:
            continue
        path = row.get('path')
        if (not isinstance(path, str) or row.get('library_source') != path
                or row.get(role + '_reference') != 'original'):
            raise ValueError('虚拟素材库选段必须引用本机原文件。')
        expected = registered[role].get(os.path.normcase(path))
        if expected is None:
            raise ValueError(f'入选文件与虚拟素材库的本机登记路径不一致，请重新扫描。{Path(path).name}')
        digest, canonical = expected
        version = row.get('sfx_source_version') or {}
        if row.get('library_sha256', digest) != digest or version.get('sha256', digest) != digest:
            raise ValueError(f'选段使用的录音与本机素材库不一致，请重新扫描。{Path(path).name}')
        verify_sha256(path, digest, checked=checked)
        row.update(library_sha256=digest, library_canonical_sha256=canonical)
