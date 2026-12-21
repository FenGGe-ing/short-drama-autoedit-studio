"""Desktop boundary for the local library. Only native pickers can grant file access."""

from pathlib import Path
import threading


_FIELDS = {
    "status": (), "add": ("role",), "remove": ("path",), "enable": ("enabled",),
    "scan": ("full",), "cancel": (), "import": (), "export": (),
    "review": ("offset", "limit"), "classify": ("path", "kind"), "clear_imports": (),
}


def _empty_state():
    return dict(enabled=False, busy=False, phase="idle", message="", roots=[], last_scan="",
                counts=dict(total=0, music=0, sfx=0, duplicates=0, missing=0, pending=0, failed=0, matched=0),
                progress=dict(done=0, total=0))


def _save_dialog(window):
    # Do our own confirmation after checking the final suffix. This prevents
    # a double prompt and never authorizes overwriting a non-JSON selection.
    from System.Windows.Forms import DialogResult, SaveFileDialog

    dialog = SaveFileDialog()
    try:
        dialog.Filter = "虚拟素材库 (*.json)|*.json"
        dialog.FileName = "虚拟素材库.json"
        dialog.DefaultExt = "json"
        dialog.AddExtension = True
        dialog.RestoreDirectory = True
        dialog.OverwritePrompt = False
        return str(dialog.FileName) if dialog.ShowDialog(window.native) == DialogResult.OK else None
    finally:
        dialog.Dispose()


def _pick(action, window):
    if action == "export":
        selected = _save_dialog(window)
    else:
        from webview import FileDialog

        selected = window.create_file_dialog(
            FileDialog.FOLDER if action == "add" else FileDialog.OPEN, allow_multiple=False,
            directory=str(Path.home()),
            file_types=() if action == "add" else ("虚拟素材库 (*.json)",),
        )
    if not selected:
        return None
    if isinstance(selected, (tuple, list)):
        [selected] = selected
    path = Path(selected)
    if not path.is_absolute() or ":" in path.name:
        raise ValueError("请选择完整的本地路径。")
    if action == "add":
        return path, False
    if path.suffix.casefold() != ".json" or path.is_symlink():
        raise ValueError("请选择 JSON 素材库文件。")
    overwrite = action == "export" and path.exists()
    if overwrite:
        if not path.is_file():
            raise ValueError("导出目标必须是 JSON 文件。")
        if window.create_confirmation_dialog("确认覆盖素材库文件", f"将替换以下文件的全部内容，确定继续吗？\n{path}") is not True:
            return None
    return path, overwrite


class VirtualLibraryBridge:
    """Serialize mutations independently of the UI lock. Poll and cancel stay available."""

    def __init__(self, app_dir, installation):
        self._app_dir = Path(app_dir)
        self._installation = installation
        self._backend = None
        self._lifecycle = threading.Lock()
        self._mutating = threading.Lock()
        self._closed = False
        self._started = False

    def _runtime_dir(self):
        runtime = self._app_dir / "runtime"
        if (not self._installation or (self._app_dir / "edit_ui.py").is_file()
                or all((runtime / name).is_file() for name in ("ffmpeg.exe", "ffprobe.exe"))):
            return runtime
        # Only a development checkout may use an external installation. Use
        # the startup setting, never any path from a browser request.
        other = (self._app_dir / self._installation).resolve() / "runtime"
        if (self._app_dir / "界面.py").is_file() and all(
                (other / name).is_file() for name in ("ffmpeg.exe", "ffprobe.exe")):
            return other
        return runtime

    def _ensure_backend(self):
        # Caller owns _mutating. Never hold _lifecycle over disk I/O.
        if self._closed:
            raise RuntimeError("工作台正在关闭。")
        if self._backend is None:
            if __package__:
                from .virtual_library import VirtualLibrary
            else:
                from virtual_library import VirtualLibrary
            backend = VirtualLibrary(self._app_dir, runtime_dir=self._runtime_dir())
            backend.enable_observation()
            with self._lifecycle:
                if not self._closed:
                    self._backend = backend
                    return backend
            backend.close()
            raise RuntimeError("工作台正在关闭。")
        return self._backend

    def start_once(self):
        with self._lifecycle:
            if self._started or self._closed:
                return
            self._started = True
        threading.Thread(target=self._maintain, name="library-startup", daemon=True).start()

    def _maintain(self):
        try:
            if (self._app_dir / "数据" / "虚拟素材库").is_dir():
                with self._mutating:
                    self._ensure_backend().start_maintenance()
        except (OSError, ImportError, RuntimeError, ValueError):
            # A missing component or unusable disk must not block UI startup.
            # The next explicit request will retry initialization and report it.
            return

    def close(self):
        with self._lifecycle:
            if self._closed:
                return
            self._closed = True
            backend = self._backend
        if backend is not None:
            try:
                backend.close()
            except (OSError, RuntimeError):
                # Don't strand the desktop after it has accepted a close.
                pass

    def error(self, message):
        state = _empty_state()
        if self._backend is not None and not self._closed:
            try:
                state = self._backend.request("status")["state"]
            except Exception:
                pass
        return {"ok": False, "error": message, "state": state}

    def request(self, action, payload, window, invoke):
        if self._closed:
            return self.error("工作台正在关闭。")
        options = {} if payload is None else payload
        if (not isinstance(action, str) or action not in _FIELDS or not isinstance(options, dict)
                or options.keys() - _FIELDS[action]
                or action == "add" and options.get("role") not in ("auto", "music", "sfx")):
            return self.error("虚拟素材库操作参数无效。")
        acquired = False
        try:
            if self._backend is not None and action in ("status", "cancel"):
                return self._backend.request(action, options)
            acquired = self._mutating.acquire(blocking=False)
            if not acquired:
                if action == "status":
                    # Startup can overlap the first browser poll. Keep polling
                    # until the backend is ready, without blocking on SQLite.
                    state = _empty_state()
                    state.update(busy=True, phase="starting", message="正在读取虚拟素材库。")
                    return {"ok": True, "state": state}
                return self.error("虚拟素材库正在处理其他操作，请稍后再试。")
            backend = self._ensure_backend()
            if action not in ("add", "import", "export", "clear_imports"):
                return backend.request(action, options)
            snapshot = backend.request("status")
            if not snapshot["ok"]:
                return snapshot
            if snapshot["state"]["busy"]:
                return {**snapshot, "ok": False, "error": "请等待当前素材库任务结束。"}
            if window is None:
                return self.error("窗口尚未就绪。")
            if action == "clear_imports":
                count = snapshot["state"].get("imported", 0)
                if not count:
                    return snapshot
                confirmed = invoke(lambda: window.create_confirmation_dialog(
                    "清除导入记录",
                    f"清除全部 {count:,} 条导入分类记录？本机目录、手动分类、原音频和随包精选会保留。"))
                if self._closed or confirmed is not True:
                    return {**snapshot, "cancelled": True}
                return backend.request(action, options)
            selection = invoke(lambda: _pick(action, window))
            if self._closed:
                return self.error("工作台正在关闭。")
            if selection is None:
                return {**snapshot, "cancelled": True}
            path, overwrite = selection
            return backend.request(action, options, selected_path=path, overwrite=overwrite)
        except ImportError:
            return self.error("素材库组件缺失，请完整合入更新包。")
        except ValueError:
            return self.error("请选择有效的素材目录或 JSON 素材库文件。")
        except Exception:
            return self.error("素材库操作失败，请检查本机文件与目录权限。")
        finally:
            if acquired:
                self._mutating.release()
