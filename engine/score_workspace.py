"""Launch and monitor the standalone Resolve music and sound effects worker."""

from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Thread
import time
from uuid import uuid4

if __package__:
    from .model_api import active_profile
    from .native.state import read, write
else:
    from model_api import active_profile
    from native.state import read, write


ACTIVE_FILE = "active.json"
LOG_FILE = "运行日志.txt"
CANCEL_FILE = "cancel.requested"
PENDING = {"queued", "running"}
TERMINAL = {"completed", "failed", "cancelled"}
JOB_ID = re.compile(r"[0-9a-f]{32}")
LOG_BATCH_BYTES = 256 * 1024


@contextmanager
def _workspace_lock(root):
    """Serialize launches, status reconciliation and cancellation across app windows."""
    with (root / "workspace.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            yield


def confirm_worker_launch(work):
    """Enter the worker only after its launch is recorded by the desktop service."""
    work = Path(work).resolve(strict=True)
    with _workspace_lock(work.parent):
        launch = _read_launch(work.parent)
        if launch is None:
            raise RuntimeError("配乐音效工作进程未完成登记。")
        if launch.get("job_id") != work.name or launch.get("pid") != os.getpid():
            raise RuntimeError("配乐音效工作进程与已登记的任务不匹配。")


def _read_snapshot(path):
    """Bound contention with an atomic replace while holding the workspace lock."""
    for delay in (0.005, 0.01, 0.02, 0.04, 0.08, None):
        try:
            return read(path)
        except PermissionError as error:
            code = getattr(error, "winerror", None)
            if os.name != "nt" or delay is None or not (
                    code in (5, 32, 33) or (code is None and error.errno == errno.EACCES)):
                raise
            time.sleep(delay)


def _read_launch(root):
    try:
        launch = _read_snapshot(root / ACTIVE_FILE)
    except FileNotFoundError:
        return None
    if (not isinstance(launch, dict) or type(launch.get("pid")) is not int
            or not isinstance(launch.get("process_token"), str) or not launch["process_token"]):
        raise RuntimeError("配乐音效工作进程登记无效。")
    return launch


def _live_process_token(pid):
    """Identify a live worker across desktop restarts without signalling it."""
    if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        raise ValueError("配乐音效工作进程登记无效。")
    if os.name != "nt":
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        fields = stat.rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None

    import _winapi
    import ctypes
    from ctypes import wintypes

    # SYNCHRONIZE and PROCESS_QUERY_LIMITED_INFORMATION. A PID can be reused.
    try:
        handle = _winapi.OpenProcess(0x00101000, False, pid)
    except OSError as error:
        if getattr(error, "winerror", None) == 87:
            return None
        raise
    try:
        if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0:
            return None
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, *((ctypes.POINTER(wintypes.FILETIME),) * 4))
        kernel.GetProcessTimes.restype = wintypes.BOOL
        created, exited, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                      ctypes.byref(kernel_time), ctypes.byref(user_time)):
            raise ctypes.WinError(ctypes.get_last_error())
        return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
    finally:
        _winapi.CloseHandle(handle)


def _complete_log_lines(path, after):
    if type(after) is not int or after < 0:
        raise ValueError("配乐音效日志位置无效。")
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        if after:
            raise ValueError("配乐音效日志位置已变化，请从头读取。") from None
        return [], 0, False
    with stream:
        size = os.fstat(stream.fileno()).st_size
        if after > size:
            raise ValueError("配乐音效日志位置已变化，请从头读取。")
        if after:
            stream.seek(after - 1)
            if stream.read(1) != b"\n":
                raise ValueError("请使用上次返回的配乐音效日志位置。")
        chunk = stream.read(min(size - after, LOG_BATCH_BYTES))
        if b"\n" not in chunk and after + len(chunk) < size:
            chunk += stream.readline(size - after - len(chunk))
    complete_bytes = chunk.rfind(b"\n") + 1
    complete = chunk[:complete_bytes].decode("utf-8", errors="replace")
    lines = [line.removesuffix("\r") for line in complete.split("\n")[:-1]]
    return lines, after + complete_bytes, complete_bytes > 0 and len(chunk) + after < size


def _selection_status(request, state):
    timeline_ids = request.get("timeline_ids")
    if not isinstance(timeline_ids, list):
        timeline_ids = [request.get("timeline_id")]
    timeline_ids = [value for value in timeline_ids if isinstance(value, str) and value]
    names = request.get("timeline_names")
    if not isinstance(names, dict):
        names = {}
    status = {"project_id": request.get("project_id"), "timeline_ids": timeline_ids,
              "include_music": request.get("include_music", True),
              "include_sfx": request.get("include_sfx", True), "state": state,
              "items": [{"source_timeline_id": timeline_id, "source_timeline_name": names.get(timeline_id, ""),
                         "state": state} for timeline_id in timeline_ids]}
    if len(timeline_ids) == 1:
        status["source_timeline_id"] = timeline_ids[0]
    return status


def finish_interrupted(items, message, *, cancelled=False):
    """A stopped batch has at most one in-flight edit. Keep settled results intact."""
    for item in items:
        if item["state"] == "queued":
            item.update(state="skipped", error=None)
        elif item["state"] == "running":
            item.update(state="cancelled" if cancelled else "failed", error=None if cancelled else message)


def _fail(work, status, message):
    finish_interrupted(status["items"], message)
    status = {**status, "state": "failed", "message": message, "error": message}
    write(work / "status.json", status)
    return status


def _verified_copy(work, index, project_id, source_id):
    """Trust only this job's receipt written after native save and readback."""
    try:
        record = read(work / f"时间线_{index:03d}" / "副本记录.json")
    except (OSError, ValueError):
        return None
    if (not isinstance(record, dict) or record.get("state") != "completed"
            or record.get("job_id") != work.name or not project_id or record.get("project_id") != project_id
            or not source_id or record.get("source_timeline_id") != source_id):
        return None
    result = record.get("result")
    identity = ("project_id", "source_timeline_id", "timeline_id", "timeline_name")
    if (not isinstance(result, dict) or result.get("timeline_id") == source_id
            or any(not isinstance(result.get(k), str) or not result[k] or result[k] != record.get(k) for k in identity)
            or any(type(result.get(k)) is not int or result[k] < 0 for k in ("music_clips", "sound_effects"))):
        return None
    return record


class ScoreWorkspace:
    """Desktop request boundary for the independent audio task."""

    def __init__(self, app_dir, *, work_root=None):
        self.app_dir = Path(app_dir).resolve()
        default_root = self.app_dir / "数据" / "配乐音效任务"
        self.work_root = Path(default_root if work_root is None else work_root).resolve()
        self._worker = None
        self.context_reader = None

    def _path(self, value):
        text = os.fspath(value).strip().strip('"').strip()
        if not text:
            raise ValueError("请输入有效的路径。")
        path = Path(text).expanduser()
        return (self.app_dir / path).resolve()

    def _command(self, installation, resolve_home):
        installation = self._path(installation) if installation else self.app_dir
        python = installation / "autoedit/asr/python/python.exe"
        if not python.is_file():
            raise ValueError("找不到所选离线组件中的便携语音识别运行环境。")
        if not resolve_home:
            raise ValueError("请设置 DaVinci Resolve 安装目录。")
        resolve_home = self._path(resolve_home)
        if resolve_home.is_file():
            resolve_home = resolve_home.parent
        if not (resolve_home / "fusionscript.dll").is_file():
            raise ValueError("DaVinci Resolve 安装目录需要包含 fusionscript.dll。")
        worker = Path(__file__).with_name("score_workspace_worker.py")
        if not worker.is_file():
            raise RuntimeError("配乐音效工作组件缺失，请检查更新包是否已合入。")
        return [str(python), "-E", "-s", "-X", "utf8", "-B", "-u", str(worker)], installation, resolve_home

    def _job_dir(self, job_id, *, registered=False):
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError("配乐音效任务编号无效。")
        path = self.work_root / job_id
        if path.resolve() != path or (not registered and not (path / "request.json").is_file()):
            raise ValueError("找不到该配乐音效任务。")
        return path

    @staticmethod
    def _status(work):
        status = _read_snapshot(work / "status.json")
        if (not isinstance(status, dict) or status.get("job_id") != work.name
                or not isinstance(status.get("state"), str) or status["state"] not in PENDING | TERMINAL):
            raise RuntimeError("配乐音效任务状态记录无效。")
        if "items" not in status:
            # Older jobs can still be polled or cancelled if their selection metadata is unavailable.
            try:
                request = read(work / "request.json")
            except (OSError, ValueError):
                request = {}
            if not isinstance(request, dict):
                request = {}
            selection = _selection_status({"timeline_id": status.get("source_timeline_id"), **request},
                                          status["state"])
            for item in selection["items"]:
                if status.get("error"):
                    item["error"] = status["error"]
            if len(selection["items"]) == 1 and "result" in status:
                selection["items"][0]["result"] = status["result"]
            return {**selection, **status}
        if not isinstance(status["items"], list) or any(
                not isinstance(item, dict) or not isinstance(item.get("state"), str) for item in status["items"]):
            raise RuntimeError("配乐音效任务分项记录无效。")
        return status

    def _stopped_status(self, work, message):
        """Reconcile only when no worker owns the job. Never repair a live status."""
        try:
            status = self._status(work)
        except (FileNotFoundError, ValueError, RuntimeError):
            request = read(work / "request.json")
            if not isinstance(request, dict) or request.get("job_id") != work.name:
                raise RuntimeError("配乐音效任务记录无法核实，请查看运行日志。") from None
            status = {"job_id": work.name, **_selection_status(request, "queued")}
        if status["state"] not in PENDING:
            return status
        items = status["items"]
        for index, item in enumerate(items, 1):
            if item["state"] not in PENDING:
                continue
            record = _verified_copy(work, index, status.get("project_id"), item.get("source_timeline_id"))
            if record:
                item.update(state="completed", result=record["result"], error=None)
                if isinstance(record.get("source_timeline_name"), str) and record["source_timeline_name"]:
                    item["source_timeline_name"] = record["source_timeline_name"]
            elif (work / f"时间线_{index:03d}").is_dir():
                # A crash may have left only the per-item directory and an incomplete receipt.
                item["state"] = "running"
        saved = [item["result"] for item in items if item["state"] == "completed"
                 and isinstance(item.get("result"), dict) and item["result"].get("timeline_id")]
        review_count = sum(bool(result.get("audio_review_required")) for result in saved)
        summary = f"已恢复 {len(saved)} 条保存并读回核对的副本记录。" if saved else ""
        if review_count:
            summary += f"其中 {review_count} 条音频需复核。"
        if not items or len(saved) != len(items):
            return _fail(work, status, message + summary)
        if len(items) == 1:
            status["result"] = items[0]["result"]
        status.update(state="completed", stage="completed", progress=100, error=None, message=summary)
        status["warnings"] = [*(status.get("warnings") or []), message]
        write(work / "status.json", status)
        return status

    def _owned_active_job(self):
        worker = self._worker
        return worker[0] if worker is not None and worker[1].poll() is None else None

    def _active_job(self):
        owned = self._owned_active_job()
        if owned is not None:
            # The process handle outlives a missing, damaged or locked registration.
            return owned
        launch = _read_launch(self.work_root)
        if launch is None:
            return None
        work = self._job_dir(launch.get("job_id"), registered=True)
        exit_code = None
        if self._worker is not None and self._worker[0] == work:
            exit_code = self._worker[1].poll()
            if exit_code is None:
                return work
            self._worker = None
        else:
            token = _live_process_token(launch["pid"])
            if token is not None and token == launch["process_token"]:
                return work
        # A stale registration must not block all future launches if the
        # stopped job's files were moved or damaged. The PID was checked above.
        try:
            if (work / "request.json").is_file():
                code = f"（退出码 {exit_code}）" if exit_code is not None else ""
                self._stopped_status(work, f"配乐音效工作进程意外退出{code}，请查看运行日志。")
        finally:
            (self.work_root / ACTIVE_FILE).unlink(missing_ok=True)
        return None

    def _selection(self, payload):
        project_id = payload.get("project_id")
        timeline_ids = payload.get("timeline_ids", [payload.get("timeline_id")])
        if not isinstance(project_id, str) or not project_id.strip():
            raise ValueError("请刷新 Resolve 工程并选择时间线。")
        if not isinstance(timeline_ids, list) or not timeline_ids:
            raise ValueError("请选择至少一条 Resolve 时间线。")
        if any(not isinstance(value, str) or not value or value != value.strip() or not value.isprintable()
               for value in timeline_ids):
            raise ValueError("时间线编号无效，请刷新 Resolve 工程后重新选择。")
        if len(set(timeline_ids)) != len(timeline_ids):
            raise ValueError("所选时间线重复，请重新选择。")
        include_music = payload.get("include_music", True)
        include_sfx = payload.get("include_sfx", True)
        if type(include_music) is not bool or type(include_sfx) is not bool:
            raise ValueError("配乐和音效开关参数无效。")
        if not (include_music or include_sfx):
            raise ValueError("请至少开启配乐或音效中的一项。")
        selected = {"project_id": project_id, "timeline_ids": timeline_ids,
                    "include_music": include_music, "include_sfx": include_sfx}
        mode = payload.get("analysis_mode", "balanced")
        if mode not in ("balanced", "thorough", "ultra"):
            raise ValueError("请重新选择分析模式。")
        selected["analysis_mode"] = mode
        if include_music and payload.get("script"):
            if not isinstance(payload["script"], str):
                raise ValueError("请用路径文本指定配乐剧本。")
            if __package__:
                from .episode_context import script_stamp
            else:
                from episode_context import script_stamp
            script = self._path(payload["script"])
            if script.suffix.lower() not in (".docx", ".txt") or not script.is_file():
                raise ValueError("请选择有效的分集剧本 TXT 或 DOCX，或清空剧本，仅按时间线配乐。")
            selected.update(script=str(script), script_sha256=script_stamp(script))
        if len(timeline_ids) == 1:
            selected["timeline_id"] = timeline_ids[0]
        names = payload.get("timeline_names")
        if isinstance(names, dict):
            selected_names = {timeline_id: names[timeline_id] for timeline_id in timeline_ids
                              if isinstance(names.get(timeline_id), str) and names[timeline_id].strip()}
            if selected_names:
                selected["timeline_names"] = selected_names
        for key, enabled in (("music_file", include_music), ("sfx_file", include_sfx)):
            if enabled and (value := payload.get(key)):
                # Keep the configured fallback, but avoid resolving or opening
                # dormant paths before the worker selects the actual source.
                text = os.fspath(value).strip().strip('"').strip()
                if text:
                    selected[key] = str(self.app_dir / os.path.expanduser(text))
        if remote := active_profile(self.app_dir):
            selected["model_api"] = remote
        elif mode == "ultra":
            raise ValueError("超精细模式仅用于外接模型，请先启用模型 API。")
        elif value := payload.get("model_profile_file"):
            from edit_job import profile_from_file

            profile = self._path(value)
            if not profile.is_file():
                raise ValueError("请选择有效的实验模型配置文件。")
            profile_from_file(profile)
            selected["model_profile_file"] = str(profile)
        if value := payload.get("cache_root"):
            cache = self._path(value)
            parent = next((path for path in (cache, *cache.parents) if path.exists()), None)
            if parent is None or not parent.is_dir():
                raise ValueError("请选择有效的证据缓存目录。")
            selected["cache_root"] = str(cache)
        return selected

    def _start(self, payload, installation, resolve_home):
        selected = self._selection(payload)
        command, installation, resolve_home = self._command(installation, resolve_home)
        work = self.work_root / uuid4().hex
        work.mkdir()
        write(work / "request.json", {"job_id": work.name, "installation": str(installation),
                                      "resolve_home": str(resolve_home), **selected})
        status = {"job_id": work.name, **_selection_status(selected, "queued"),
                  "message": "正在启动配乐音效任务。"}
        write(work / "status.json", status)
        try:
            with (work / LOG_FILE).open("ab") as log:
                process = subprocess.Popen([*command, "--work", str(work)], cwd=self.app_dir,
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            Thread(target=process.wait, daemon=True).start()
            token = _live_process_token(process.pid)
            if token is None:
                raise RuntimeError(f"工作进程已退出（退出码 {process.poll()}）。")
            write(self.work_root / ACTIVE_FILE,
                  {"job_id": work.name, "pid": process.pid, "process_token": token})
        except (OSError, RuntimeError) as error:
            status = _fail(work, status, f"无法启动配乐音效任务。{error}")
            active = None
        else:
            self._worker = (work, process)
            active = work
        return self._job_data(work, status, 0), active

    @staticmethod
    def _job_data(work, status, after):
        lines, cursor, has_more = _complete_log_lines(work / LOG_FILE, after)
        return {**status, "log_lines": lines, "next_after": cursor, "has_more": has_more,
                "cancel_requested": (work / CANCEL_FILE).exists()}

    def _job_request(self, action, payload, active):
        work = self._job_dir(payload.get("job_id"))
        status = self._status(work) if work == active else self._stopped_status(
            work, "未找到仍在运行的配乐音效工作进程，请查看运行日志。")
        data = self._job_data(work, status, payload.get("after", 0))
        if action == "cancel" and status["state"] in PENDING:
            (work / CANCEL_FILE).touch(exist_ok=True)
            data["cancel_requested"] = True
        return data

    def _context(self, installation, resolve_home):
        command, installation, resolve_home = self._command(installation, resolve_home)
        try:
            process = subprocess.run([*command, "--context", "--installation", str(installation),
                                      "--resolve-home", str(resolve_home)], cwd=self.app_dir,
                                     stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                                     errors="replace", timeout=45,
                                     env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("读取 Resolve 工程和时间线超时。") from error
        lines = process.stdout.strip().split("\n")
        try:
            result = json.loads(lines[-1])
        except ValueError:
            result = None
        if isinstance(result, dict) and result.get("ok") is False:
            raise RuntimeError(result.get("error") or "无法读取 Resolve 工程和时间线。")
        if process.returncode or not isinstance(result, dict) or not isinstance(result.get("timelines"), list):
            detail = process.stderr.strip().splitlines()
            raise RuntimeError(detail[-1] if detail else "无法读取 Resolve 工程和时间线。")
        return result

    def request(self, action, payload, installation, resolve_home):
        """Return the desktop bridge envelope for context, start, status or cancel."""
        active = None
        checking = False
        try:
            if action == "overview":
                action = "context"
            if action == "poll":
                action = "status"
            if payload is None:
                payload = {}
            if action not in ("context", "start", "status", "cancel") or not isinstance(payload, dict):
                raise ValueError("配乐音效操作参数无效。")
            discover = action == "status" and "job_id" not in payload
            checking = True
            if discover:
                try:
                    self.work_root.stat()
                except FileNotFoundError:
                    if self._owned_active_job() is None:
                        return {"ok": True, "data": None, "busy": False, "active_job_id": None}
                    raise
            self.work_root.mkdir(parents=True, exist_ok=True)
            with _workspace_lock(self.work_root):
                active = self._active_job()
                checking = False
                if action in ("context", "start") and active is not None:
                    raise RuntimeError("请等待当前配乐音效任务结束。")
                if action == "start":
                    data, active = self._start(payload, installation, resolve_home)
                elif discover:
                    data = self._job_data(active, self._status(active), payload.get("after", 0)) if active else None
                elif action in ("status", "cancel"):
                    data = self._job_request(action, payload, active)
            if action == "context":
                if self.context_reader is not None:
                    _, component, home = self._command(installation, resolve_home)
                    data = self.context_reader(component, home, payload.get("refresh") is True)
                else:
                    data = self._context(installation, resolve_home)
            response = {"ok": True, "data": data}
        except (OSError, TypeError, ValueError, RuntimeError, RecursionError) as error:
            # _start can also fail to read logs *after* recording the worker.
            if active is None and self._worker is not None:
                try:
                    active = self._owned_active_job()
                except OSError:
                    checking = True
            if checking:
                return {"ok": False, "busy": True, "status_unknown": True,
                        "active_job_id": active.name if active else None,
                        "error": f"暂时无法核实配乐音效任务，请检查任务目录并重试。{error}"}
            response = {"ok": False, "error": str(error)}
        return {**response, "busy": active is not None, "active_job_id": active.name if active else None}
