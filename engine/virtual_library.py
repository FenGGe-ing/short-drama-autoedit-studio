"""Local-only library API shared by the desktop host and both editorial workers."""

from __future__ import annotations

from copy import deepcopy
from itertools import groupby
import os
from pathlib import Path
import sqlite3
import threading

if __package__:
    from . import virtual_library_scan as scan, virtual_library_store as store
    from .library_selection import select_verified_alias
    from .virtual_library_exchange import export_data, import_data
else:
    import virtual_library_scan as scan
    import virtual_library_store as store
    from library_selection import select_verified_alias
    from virtual_library_exchange import export_data, import_data


_ACTIONS = {
    "status": (), "add": ("role",), "remove": ("path",), "enable": ("enabled",),
    "scan": ("full",), "cancel": (), "review": ("offset", "limit"),
    "classify": ("path", "kind"), "import": (), "export": (), "clear_imports": (),
}
_PICKERS = ("add", "import", "export")


def get_candidates(app_dir, role):
    """None opts out. An enabled but empty or unavailable role returns an empty list."""
    if role not in store.ROLES:
        raise ValueError("素材用途必须是 music 或 sfx。")
    try:
        with store.reader(Path(app_dir).resolve()) as db:
            if db is None or not db.execute("SELECT enabled FROM settings").fetchone()[0]:
                return None
            # The by_role index visits full rows in canonical hash order.
            # Keep its working set in the private read connection only.
            db.execute("PRAGMA cache_size=-16384")
            db.row_factory = None
            rows = list(db.execute("""
                SELECT p.path,p.root,p.stamp,p.sha,p.canonical,p.category
                  FROM published p JOIN roots r ON p.root=r.path
                 WHERE p.kind=? AND r.online=1 ORDER BY p.canonical,p.path
            """, (role,)))
    except (sqlite3.Error, OSError) as exc:
        # Do not fall back to a machine-specific library on an index error.
        raise ValueError(f"无法读取虚拟素材库，请检查目录和索引权限。{exc}") from exc
    result = []
    roots = {}
    rechecks = scan.ChangeTimeRechecks()
    for canonical, group in groupby(rows, key=lambda row: row[4]):
        if not store.HASH.fullmatch(canonical):
            continue
        aliases = []
        for name, root, stamp, sha, _, category in group:
            if root not in roots:
                roots[root] = Path(root)
            path, root = Path(name), roots[root]
            if not store.HASH.fullmatch(sha) or path.suffix.lower() not in scan.SUPPORTED_EXTENSIONS:
                continue
            try:
                current = scan.file_stamp(path, root)
                if current != stamp and not rechecks.verify(path, root, stamp, current, sha):
                    continue
            except (OSError, ValueError):
                continue
            # Only a currently valid local copy may contribute a name or a hint.
            aliases.append((path, root, sha, category))
        if aliases:
            result.append(select_verified_alias(role, canonical, aliases))
    return result


def _arguments(action, payload, selected_path, overwrite):
    args = {} if payload is None else payload
    if (not isinstance(action, str) or action not in _ACTIONS or not isinstance(args, dict)
            or args.keys() - _ACTIONS[action] or type(overwrite) is not bool
            or (selected_path is not None and action not in _PICKERS) or (overwrite and action != "export")):
        raise ValueError("虚拟素材库操作参数无效。")
    if action in ("remove", "classify"):
        path = args.get("path")
        if not isinstance(path, str) or not path or len(path) > 32767 or "\0" in path:
            raise ValueError("请指定已登记的条目。")
    if action == "add" and args.get("role") not in (*store.ROLES, "auto"):
        raise ValueError("请选择目录用途。")
    if action == "classify" and args.get("kind") not in (*store.ROLES, "ignore"):
        raise ValueError("请选择有效的素材分类。")
    if action == "enable" and type(args.get("enabled")) is not bool:
        raise ValueError("启用状态无效。")
    if action == "scan" and type(args.get("full", False)) is not bool:
        raise ValueError("扫描方式无效。")
    if action == "review":
        offset, limit = args.get("offset", 0), args.get("limit", 40)
        if type(offset) is not int or type(limit) is not int or not 0 <= offset <= 2**31-1 or not 1 <= limit <= 200:
            raise ValueError("待确认列表每次可读取 1 到 200 项。")
    return args


class VirtualLibrary:
    def __init__(self, app_dir, *, runtime_dir=None):
        self.app_dir = Path(app_dir).resolve()
        self.runtime = Path(runtime_dir).resolve() if runtime_dir else self.app_dir / "runtime"
        self._state_lock = threading.RLock()
        self._operation = threading.Lock()
        self._cancel = threading.Event()
        self._closed = False
        self._thread = None
        self._observer = None
        self._state = store.empty_state()
        self._read_error = ""
        if __package__:
            from .sfx_favorites import bundled
        else:
            from sfx_favorites import bundled
        self._bundled_count = len(bundled(self.app_dir))
        self._reload()

    def _reload(self):
        try:
            with store.reader(self.app_dir) as db:
                state = store.snapshot(db)
        except (sqlite3.Error, ValueError, OSError) as exc:
            with self._state_lock:
                self._read_error = f"素材库索引读取失败。{exc}"
                self._state.update(phase="error", message=self._read_error)
        else:
            with self._state_lock:
                self._read_error = ""
                self._state = state

    def _reply(self, error="", **extra):
        with self._state_lock:
            answer = dict(ok=not error, state=deepcopy(self._state), **extra)
        if self._bundled_count:
            answer["state"]["bundled_sfx"] = self._bundled_count
        if error:
            answer["error"] = error
        return answer

    def request(self, action, payload=None, *, selected_path=None, overwrite=False):
        """Only the native dialog adapter supplies selected_path and overwrite."""
        try:
            args = _arguments(action, payload, selected_path, overwrite)
            if action == "status":
                if self._read_error:
                    self._reload()
                return self._reply(self._read_error)
            if self._closed:
                return self._reply("工作台正在关闭。")
            if action == "cancel":
                with self._state_lock:
                    if not self._state["busy"] or self._thread is None:
                        return self._reply("当前没有正在扫描的素材目录。")
                    self._cancel.set()
                    self._state.update(phase="stopping", message="正在停止扫描，保留已完成的核验。")
                    return self._reply()
            if action == "review":
                with store.reader(self.app_dir) as db:
                    items, total = store.review(db, args.get("offset", 0), args.get("limit", 40))
                return self._reply(items=items, total=total)
            if not self._operation.acquire(blocking=False):
                return self._reply("素材库正在处理其他操作。")
            try:
                with self._state_lock:
                    if self._state["busy"]:
                        return self._reply("请先等待扫描结束或停止扫描。")
                if action in _PICKERS and selected_path is None:
                    return self._reply(cancelled=True)
                if action == "scan":
                    return self._start(args.get("full", False))
                return self._change(action, args, selected_path, overwrite)
            finally:
                self._operation.release()
        except (ValueError, OSError, RuntimeError, TypeError, sqlite3.Error) as exc:
            return self._reply(str(exc) or "无法处理虚拟素材库请求。")

    def _change(self, action, args, selected_path, overwrite):
        if action == "add":
            root = scan.normalize_root(Path(selected_path))
            if root.is_relative_to(store.index_path(self.app_dir).parent):
                raise ValueError("请选择个人索引以外的素材目录。")
        elif action in ("import", "export"):
            path = Path(selected_path)
            if not path.is_absolute() or path.is_relative_to(store.index_path(self.app_dir).parent):
                raise ValueError("请选择独立的本地素材库 JSON 文件。")
            if action == "export":
                with store.reader(self.app_dir) as db:
                    if db is None:
                        raise ValueError("素材库为空，没有可导出的素材。")
                    count = export_data(path, store.export_rows(db), overwrite=overwrite)
                with self._state_lock:
                    self._state.update(phase="exported", message=f"已导出 {count} 条素材记录，不含原音和个人路径。")
                return self._reply()
            records = import_data(path)
        elif action in ("remove", "classify") and not store.index_path(self.app_dir).is_file():
            raise ValueError("素材尚未登记。")

        with store.writer(self.app_dir) as db:
            if action == "add":
                key = os.path.normcase(str(root))
                registered = next((p for p, in db.execute("SELECT path FROM roots") if os.path.normcase(p) == key), None)
                with db:
                    db.execute("""INSERT INTO roots(path,role,online) VALUES (?,?,1)
                                  ON CONFLICT(path) DO UPDATE SET role=excluded.role""",
                               (registered or str(root), args["role"]))
                    db.execute("UPDATE settings SET enabled=1")
                    if registered:
                        store.publish(db)
                message = "已登记素材目录。"
            elif action == "remove":
                with db:
                    if not db.execute("DELETE FROM roots WHERE path=?", (args["path"],)).rowcount:
                        raise ValueError("只能移除已登记的目录。")
                    db.execute("DELETE FROM proofs WHERE NOT EXISTS (SELECT 1 FROM files WHERE files.path=proofs.path)")
                    store.publish(db)
                message = "已移除目录登记，原文件保留。"
            elif action == "enable":
                with db:
                    db.execute("UPDATE settings SET enabled=?", (int(args["enabled"]),))
                message = "已启用虚拟素材库。" if args["enabled"] else "已关闭虚拟素材库，原索引保留。"
            elif action == "classify":
                store.classify(db, args["path"], args["kind"])
                message = "已更新分类，同时应用于已核验的相同副本。"
            elif action == "import":
                added, conflicts = store.merge_hints(db, records)
                message = (f"新增 {added} 条导入记录，跳过冲突 {conflicts} 条。"
                           "只有本机扫描核验的文件可参与选曲。")
            elif action == "clear_imports":
                with db:
                    if store.index_path(self.app_dir).with_name(store.IMPORT_CACHE).is_file():
                        db.execute("UPDATE assets SET ref_sha='',ref_kind='',ref_category='' "
                                   "WHERE sha IN (SELECT sha FROM imported)")
                    removed = db.execute("DELETE FROM imported").rowcount
                    store.publish(db)
                message = f"已清除 {removed} 条导入记录。本机目录、原音频和随包精选均已保留。"
            else:
                raise ValueError("不支持的操作。")
            state = store.snapshot(db)
        with self._state_lock:
            self._state = state
            self._read_error = ""
            self._state.update(phase="imported" if action == "import" else "idle", message=message)
        if self._observer and action in ("add", "remove", "enable"):
            self._observer.sync(state)
        if action == "add":
            return self._start(False, updates={root: None})
        if action == "enable" and args["enabled"]:
            return self._check_changes()
        return self._reply()

    def enable_observation(self):
        """Only the desktop host owns subscriptions, never short-lived workers."""
        if __package__:
            from .virtual_library_observer import Observer
        else:
            from virtual_library_observer import Observer
        self._observer = Observer(self.app_dir, self._changed)

    def _changed(self, updates):
        if not self._operation.acquire(blocking=False):
            return False
        try:
            with self._state_lock:
                if self._closed or not self._state["enabled"]:
                    return True
                if self._state["busy"]:
                    return False
                registered = {Path(row["path"]) for row in self._state["roots"]}
                selected = {k: v for k, v in updates.items() if k in registered}
                if selected:
                    self._start(False, updates=selected)
                return True
        finally:
            self._operation.release()

    def _check_changes(self):
        if __package__:
            from .virtual_library_changes import on_open
        else:
            from virtual_library_changes import on_open
        if self._state["phase"] == "interrupted":
            return self._start(False)
        updates = on_open(self.app_dir, lambda: self._closed)
        if updates and not self._closed:
            return self._start(False, updates=updates)
        return self._reply()

    def start_maintenance(self):
        with self._operation:
            with self._state_lock:
                if self._closed or self._state["busy"] or not self._state["enabled"] or not self._state["roots"]:
                    return
            if self._observer:
                self._observer.sync(self._state)
            try:
                self._check_changes()
            except (OSError, ValueError, sqlite3.Error) as exc:
                with self._state_lock:
                    self._state.update(phase="error", message=f"素材目录状态读取失败，请核对变化。{exc}")

    def _start(self, full, *, updates=None):
        with self._state_lock:
            if self._closed:
                return self._reply("工作台正在关闭。")
            if not self._state["enabled"] or not self._state["roots"]:
                return self._reply("请先启用虚拟素材库并添加素材目录。")
            self._cancel.clear()
            self._state.update(busy=True, phase="scanning", message="正在检查素材目录。",
                               progress={"done": 0, "total": 0})
            self._thread = threading.Thread(target=self._worker, args=(full, updates), daemon=True, name="library-scan")
            try:
                self._thread.start()
            except RuntimeError:
                self._thread = None
                self._state.update(busy=False, phase="error", message="无法启动扫描线程。")
                raise
            return self._reply()

    def _progress(self, phase, message, done, total):
        with self._state_lock:
            if not self._cancel.is_set():
                self._state.update(phase=phase, message=message, progress={"done": done, "total": total})

    def _worker(self, full, updates):
        state = None
        try:
            if __package__:
                from .virtual_library_index import maintain
            else:
                from virtual_library_index import maintain
            with store.writer(self.app_dir) as db:
                phase, message = maintain(db, store.index_path(self.app_dir).parent, self.runtime,
                                          full=full, cancel=self._cancel.is_set, progress=self._progress, updates=updates)
                state = store.snapshot(db)
            if self._observer:
                self._observer.sync(state)
        except InterruptedError:
            phase, message = "cancelled", "扫描已停止，已保留上次索引和本次核验进度。"
        except Exception as exc:
            phase, message = "error", f"扫描未完成，请检查目录、运行组件和写入权限。{exc}"
        with self._state_lock:
            if state is not None:
                state["progress"] = self._state["progress"]
                self._state = state
            self._state.update(busy=False, phase=phase, message=message)
            self._thread = None

    def close(self):
        with self._state_lock:
            self._closed = True
            self._cancel.set()
        if self._observer:
            self._observer.close()
