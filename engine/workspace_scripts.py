"""Remember only a script path per Resolve project and workspace."""

import hashlib
import json
from pathlib import Path
import threading

from .native.state import write


_lock = threading.Lock()


def _path(value):
    if not isinstance(value, str):
        raise ValueError("请选择 DOCX 或 TXT 剧本。")
    value = value.strip()
    if not value:
        return ""
    if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
        value = value[1:-1].strip()
    path = Path(value)
    if (not path.is_absolute() or path.suffix.lower() not in (".docx", ".txt")
            or any(ord(c) < 32 for c in value)):
        raise ValueError("请提供 DOCX 或 TXT 剧本的完整路径。")
    return str(path)


def _exists(path):
    try:
        return bool(path) and Path(path).is_file()
    except OSError:
        return False


def request(app_dir, action, payload=None):
    """A missing file stays visible on restore. A clear removes only the preference."""
    try:
        if action not in ("get", "set") or not isinstance(payload, dict):
            raise ValueError("剧本路径操作无效。")
        scope = payload.get("scope")
        project = payload.get("project_id")
        if scope not in ("score", "subtitle"):
            raise ValueError("未知的剧本工作区。")
        if not isinstance(project, str) or not project.strip():
            raise ValueError("请打开达芬奇工程并刷新时间线。")
        key = hashlib.sha256(project.strip().encode("utf-8")).hexdigest()
        record = Path(app_dir) / "数据" / "剧本路径" / f"{key}.{scope}.json"
        if action == "get":
            with _lock:
                try:
                    data = record.read_text(encoding="utf-8-sig")
                except FileNotFoundError:
                    return dict(ok=True, path="", exists=False)
            saved = json.loads(data)
            if not isinstance(saved, dict) or not isinstance(saved.get("path"), str):
                raise ValueError("保存的剧本路径无效，请重新选择。")
            path = _path(saved["path"])
            return dict(ok=True, path=path, exists=_exists(path))

        path = _path(payload.get("path"))
        if path and not _exists(path):
            raise ValueError("剧本不存在或暂时无法访问，请重新选择。")
        with _lock:
            if path:
                record.parent.mkdir(parents=True, exist_ok=True)
                write(record, {"path": path})
            else:
                record.unlink(missing_ok=True)
        return dict(ok=True, path=path, exists=bool(path))
    except (UnicodeError, json.JSONDecodeError):
        error = "无法读取保存的剧本路径，请重新选择。"
    except ValueError as exc:
        error = str(exc)
    except OSError:
        error = "无法读写剧本路径记录，请检查工作台数据目录的权限和可用空间。"
    return dict(ok=False, path="", exists=False, error=error)
