"""Read-only local audio discovery and change detection for the virtual library."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import errno
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import stat
import time
import unicodedata


SUPPORTED_EXTENSIONS = frozenset({
    ".wav", ".wave", ".mp3", ".m4a", ".aac", ".aif", ".aiff", ".aifc",
    ".flac", ".ogg", ".oga", ".opus", ".mka", ".wma", ".mp4",
})
_Cancel = Callable[[], bool] | None
_DEVICE = re.compile(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]) *(?:\.|$)", re.I)
_INVALID = re.compile(r'[<>:"|?*\x00-\x1f]|[ .]$')


def _check_cancel(cancel: _Cancel) -> None:
    if cancel is not None and cancel():
        raise InterruptedError("已停止扫描素材库。")


def _invalid_part(name: str) -> bool:
    return name == ".." or "\x00" in name or (
        os.name == "nt" and bool(_INVALID.search(name) or _DEVICE.match(name)))


def _local_path(path: Path) -> Path:
    if not isinstance(path, Path):
        try:
            path = Path(path)
        except (TypeError, ValueError) as exc:
            raise OSError(errno.EINVAL, "素材路径无效。") from exc
    if (not path.is_absolute() or len(path.parts) < 2
            or os.name == "nt" and not re.fullmatch(r"[a-zA-Z]:", path.drive)
            or any(_invalid_part(part) for part in path.parts[1:])):
        raise OSError(errno.EINVAL, "请选择具体的本机目录或文件，不能使用整盘、设备或跳转路径。", str(path))
    return path


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


if os.name == "nt":
    import ctypes
    from ctypes import wintypes as wt
    import msvcrt

    class _BasicInfo(ctypes.Structure):
        _fields_ = [("created", ctypes.c_int64), ("accessed", ctypes.c_int64),
                    ("written", ctypes.c_int64), ("changed", ctypes.c_int64), ("attributes", wt.DWORD)]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    def _winapi(name, result, *arguments):
        fn = getattr(_kernel, name)
        fn.restype, fn.argtypes = result, arguments
        return fn

    _drive_type = _winapi("GetDriveTypeW", wt.UINT, wt.LPCWSTR)
    _attributes = _winapi("GetFileAttributesW", wt.DWORD, wt.LPCWSTR)
    _open_handle = _winapi("CreateFileW", wt.HANDLE, wt.LPCWSTR, wt.DWORD, wt.DWORD,
                           wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE)
    _close_handle = _winapi("CloseHandle", wt.BOOL, wt.HANDLE)
    _final_path = _winapi("GetFinalPathNameByHandleW", wt.DWORD, wt.HANDLE, wt.LPWSTR, wt.DWORD, wt.DWORD)
    _handle_info = _winapi("GetFileInformationByHandleEx", wt.BOOL, wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD)

    def _win_open(path: Path, *, stable=False) -> int:
        # Deny concurrent writers and deleters only for a full recheck. Open a final
        # reparse point itself, never its target. Reject it before reading.
        handle = _open_handle(str(path), 0x80000000, 1 if stable else 7, None, 3, 0x00200000 | 0x00100000, None)
        if handle == wt.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            buf = ctypes.create_unicode_buffer(max(260, 2 * len(str(path)) + 8))
            count = _final_path(handle, buf, len(buf), 0)
            if not count:
                raise ctypes.WinError(ctypes.get_last_error())
            actual = buf.value.removeprefix("\\\\?\\") if count < len(buf) else None
            if actual is None or (actual != str(path) and Path(actual) != path):
                raise OSError(errno.EACCES, "素材的实际位置与登记路径不一致。", str(path))
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
        except BaseException:
            _close_handle(handle)
            raise

    def _change_time(fd: int) -> int:
        # On Windows st_ctime is creation time. ChangeTime also reflects an
        # in-place rewrite whose size and last-write timestamp were restored.
        info = _BasicInfo()
        if not _handle_info(msvcrt.get_osfhandle(fd), 0, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.attributes & (stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_OFFLINE):
            raise OSError(errno.EACCES, "跳过链接或离线素材。")
        return info.changed


def _check_directories(path: Path) -> None:
    # Check ancestors from the drive outwards before touching descendants.
    current = path.anchor
    if os.name == "nt" and _drive_type(current) not in (2, 3, 5, 6):
        raise OSError(errno.ENODEV, "请使用已连接的本机存储设备。", current)
    for part in path.parts[1:]:
        current += part
        if os.name == "nt":
            attrs = _attributes(current)
            if attrs == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())
            linked = attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT
            directory = attrs & stat.FILE_ATTRIBUTE_DIRECTORY
        else:
            info = os.lstat(current)
            linked, directory = _is_link(info), stat.S_ISDIR(info.st_mode)
        if linked:
            raise OSError(errno.EACCES, "不能使用链接、联接点或重解析目录。", current)
        if not directory:
            raise NotADirectoryError(errno.ENOTDIR, "路径不是目录。", current)
        current += os.sep


def normalize_root(path: Path) -> Path:
    """Reject redirects before canonicalizing a host-selected directory."""
    root = _local_path(path)
    _check_directories(root)
    if os.name == "nt":
        # Normalize case for SQLite keys, never silently accept redirection.
        canonical = root.resolve(strict=True)
        if canonical != root:
            raise OSError(errno.EACCES, "目录实际位置与选择的路径不符。", str(root))
        return canonical
    return root


def directory_stamp(path: Path) -> int:
    """A cheap rescan hint only. Existing file proofs still guard all selections."""
    _check_directories(_local_path(path))
    info = path.stat(follow_symlinks=False)
    if _is_link(info) or not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(str(path))
    return info.st_mtime_ns


def read_directory(directory, cancel, excluded):
    children, files = [], []
    with os.scandir(directory) as entries:
        for entry in entries:
            _check_cancel(cancel)
            path = directory / entry.name
            if path in excluded or _invalid_part(entry.name):
                continue
            info = entry.stat(follow_symlinks=False)
            if _is_link(info):
                continue
            if stat.S_ISDIR(info.st_mode):
                children.append(path)
            elif stat.S_ISREG(info.st_mode) and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(path)
    return sorted(children), sorted(files)


def iter_audio_files(root: Path, *, cancel: _Cancel = None, exclude: Iterable[Path] = (), directories=None) -> Iterator[Path]:
    """Yield local regular files only. Propagate partial directory failures."""
    _check_cancel(cancel)
    root = normalize_root(root)
    if isinstance(exclude, (str, os.PathLike)):
        exclude = (exclude,)
    excluded = {Path(p) for p in exclude}
    if any(root.is_relative_to(p) for p in excluded):
        return
    todo = [root]
    while todo:
        _check_cancel(cancel)
        directory = todo.pop()
        if directories is not None:
            directories[directory] = directory_stamp(directory)
        elif directory != root:
            _check_directories(directory)
        children, files = read_directory(directory, cancel, excluded)
        todo.extend(reversed(children))
        for path in files:
            _check_cancel(cancel)
            yield path


def _open_file(path: Path) -> int:
    if os.name == "nt":
        return _win_open(path)
    return os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)


def _reader(path: Path):
    _check_directories(path.parent)
    return os.fdopen(_open_file(path), "rb", buffering=0)


def _stamp(fd: int) -> str:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or _is_link(info):
        raise OSError(errno.EACCES, "素材必须是本机普通文件。")
    changed = _change_time(fd) if os.name == "nt" else info.st_ctime_ns
    return f"1:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{changed}"


@lru_cache(maxsize=1024)
def _registered_parent(root: str, directory: str) -> Path:
    # Cache only the lexical check on exact spellings. Drives and directory
    # entries can change even between adjacent files in the same folder.
    base, parent = _local_path(root), _local_path(directory)
    if not parent.is_relative_to(base):
        raise OSError(errno.EACCES, "文件不在已登记目录内。", directory)
    return parent


def file_stamp(path: Path, root: Path) -> str:
    """A cache validity check, never a substitute for a file's SHA-256."""
    if not isinstance(root, Path):
        root = _local_path(root)
    if not isinstance(path, Path):
        path = _local_path(path)
    if not path.name or _invalid_part(path.name):
        raise OSError(errno.EINVAL, "素材路径无效。", str(path))
    _check_directories(_registered_parent(str(root), str(path.parent)))
    # The metadata check only needs the descriptor. Constructing a stream
    # would stat the same handle again, for every recording in the index.
    fd = _open_file(path)
    try:
        return _stamp(fd)
    finally:
        os.close(fd)


_V1_STAMP = re.compile(r"1:([1-9][0-9]{0,19}):([1-9][0-9]{0,19}):([1-9][0-9]{0,19}):"
                       r"([1-9][0-9]{0,19}):([1-9][0-9]{0,19})")


class ChangeTimeRechecks:
    """Bound extra reads per candidate query. Never update scan proofs or cache a hash."""

    def __init__(self):
        self.files_left = 128
        self.bytes_left = 1024 * 1024 * 1024
        self.seconds_left = 8.0

    def verify(self, path: Path, root: Path, published, current, sha) -> bool:
        # Only the final Windows ChangeTime can advance. A full file digest,
        # never the canonical recording ID, must match the published file.
        if (os.name != "nt" or not self.files_left or self.seconds_left <= 0 or not isinstance(published, str)
                or not isinstance(current, str) or not isinstance(sha, str)
                or not re.fullmatch(r"[0-9a-f]{64}", sha)):
            return False
        old, live = _V1_STAMP.fullmatch(published), _V1_STAMP.fullmatch(current)
        if (not old or not live or old.groups()[:4] != live.groups()[:4]
                or int(live[5]) <= int(old[5])):
            return False
        size = int(live[3])
        if size > self.bytes_left:
            return False
        self.files_left -= 1
        self.bytes_left -= size
        started = time.monotonic()
        deadline = started + self.seconds_left
        try:
            return (self._read(path, root, current, sha, size, deadline)
                    and time.monotonic() <= deadline)
        finally:
            # Count failed opens and reads too, but not the ordinary metadata scan.
            self.seconds_left -= time.monotonic() - started

    @staticmethod
    def _read(path, root, current, sha, size, deadline):
        path = _local_path(path)
        _check_directories(_registered_parent(str(root), str(path.parent)))
        fd = _win_open(path, stable=True)
        try:
            if _stamp(fd) != current:
                return False
            digest = hashlib.sha256()
            remaining = size
            while remaining:
                if time.monotonic() >= deadline:
                    return False
                block = os.read(fd, min(remaining, 1024 * 1024))
                if not block:
                    return False
                digest.update(block)
                remaining -= len(block)
            return (time.monotonic() < deadline and not os.read(fd, 1) and _stamp(fd) == current
                    and digest.hexdigest() == sha and file_stamp(path, root) == current)
        finally:
            os.close(fd)


def hash_file(path: Path, *, cancel: _Cancel = None) -> str:
    """Hash every byte from one read-only handle. Reject changes during reads."""
    _check_cancel(cancel)
    digest = hashlib.sha256()
    with _reader(_local_path(path)) as stream:
        before = _stamp(stream.fileno())
        while True:
            _check_cancel(cancel)
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
        if before != _stamp(stream.fileno()):
            raise OSError(errno.EBUSY, "素材在读取过程中发生变化，请重新扫描。", str(path))
    return digest.hexdigest()


# Only explicit role words and neutral, fixed categories leave this function.
# In particular no arbitrary directory, album title or mood is exported.
_MUSIC = re.compile(r"音乐|配乐|伴奏|原声带|乐曲|(?<![a-z])(?:bgm|music|ost|soundtrack|instrumental)(?![a-z])")
_EFFECT = re.compile(r"音效|拟音|效果音|环境声|(?<![a-z])(?:sfx|fx|foley|sound[ _-]*effects?)(?![a-z])")
_TAGS = {
    "sfx": (
        ("转场", r"转场|扫风|掠过|嗖|唰|s?who+sh|woo+sh"),
        ("重音", r"重音|重击|撞击|冲击声|低频鼓|出场鼓|trailer[ _-]*hit|\bimpact\b"),
        ("提示音", r"提示音|梦幻叮|叮咚|铃声|\b(?:chime|ding)\b"),
        ("脚步", r"脚步|footsteps?"), ("水滴", r"水滴|water[ _-]*drop"),
        ("门声", r"开门声|关门声|敲门|门铃"), ("爆炸", r"爆炸声|爆破声|\bexplosion\b"),
    ),
    "music": (("钢琴", r"钢琴|\bpiano\b"), ("管弦乐", r"管弦乐|\borchestral?\b"),
              ("弦乐", r"弦乐|\bstrings\b"), ("吉他", r"吉他|\bguitar\b")),
}


def text_hint(path: Path, root: Path) -> tuple[str, str]:
    """Use only the file and registered directory labels, closest first."""
    path, root = Path(path), Path(root)
    if path == root or not path.is_relative_to(root) or ".." in path.parts:
        return "unknown", ""
    labels = (path.stem, *reversed(path.parent.relative_to(root).parts), root.name)
    labels = [unicodedata.normalize("NFKC", name).casefold().replace("_", " ") for name in labels]
    kind = "unknown"
    for name in labels:
        music, effect = _MUSIC.search(name), _EFFECT.search(name)
        if music and effect:
            break
        if music or effect:
            kind = "music" if music else "sfx"
            break
    for name in labels:
        for tag, pattern in _TAGS["sfx" if kind == "unknown" else kind]:
            if re.search(pattern, name):
                return ("sfx" if kind == "unknown" else kind), tag
    return kind, ""
