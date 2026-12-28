"""Desktop connection to the private Resolve subtitle and tail-frame worker."""

import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import threading
import time


RESPONSE_PREFIX = "SUBTITLE_WORKSPACE "


class SubtitleWorkspace:
    def __init__(self, application: Path):
        self.application = application
        self.process = None
        self.busy = False
        self._lock = threading.RLock()
        self._replies = Queue()
        self._sequence = 0
        self._connection = None

    def _start(self, installation, resolve_home):
        roots = (self.application, Path(installation or self.application))
        component = next((root for root in roots if
                          (root / "autoedit/asr/python/python.exe").is_file()), None)
        if component is None:
            raise RuntimeError("找不到便携包里的语音识别运行组件。")
        bundled = self.application / "subtitle_kit/app"
        if not (bundled / "resolve_kit/service.py").is_file():
            # Development checkout. The portable update carries the toolkit beside the app.
            bundled = self.application.parents[1] / "resolve-shortdrama-kit/app"
        if not (bundled / "resolve_kit/service.py").is_file():
            raise RuntimeError("字幕尾帧组件缺失，请重新合入更新包。")
        data = self.application / "字幕尾帧任务"
        data.mkdir(exist_ok=True)
        command = [
            str(component / "autoedit/asr/python/python.exe"), "-E", "-s", "-X", "utf8", "-B", "-u",
            str(Path(__file__).with_name("subtitle_workspace_worker.py")),
            "--application", str(self.application), "--component", str(component),
            "--kit", str(bundled), "--data", str(data), "--resolve-home", str(resolve_home or ""),
        ]
        with (data / "运行日志.txt").open("ab") as log:
            self.process = subprocess.Popen(
                command, cwd=self.application, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self._replies = Queue()
        threading.Thread(target=self._read, args=(self.process, self._replies), daemon=True).start()

    @staticmethod
    def _read(process, replies):
        try:
            with process.stdout as stream:
                for line in stream:
                    if line.startswith(RESPONSE_PREFIX):
                        replies.put(json.loads(line[len(RESPONSE_PREFIX):]))
        finally:
            replies.put(None)

    def request(self, action, payload, installation, resolve_home):
        with self._lock:
            connection = self._paths(installation, resolve_home)
            if (self.process is not None and self.process.poll() is None
                    and self._connection is not None and connection != self._connection
                    and action in {"overview", "timeline_details", "parse_script", "score_context", "start"}):
                if self.busy:
                    raise RuntimeError("请等当前字幕尾帧任务结束后再切换运行目录。")
                previous = self.close()
                try:
                    previous.wait(timeout=5)
                except subprocess.TimeoutExpired as error:
                    raise RuntimeError("原工作进程正在退出，请稍后刷新时间线。") from error
            if self.process is None or self.process.poll() is not None:
                self.busy = False
                self._start(*connection)
                self._connection = connection
            self._sequence += 1
            sequence = self._sequence
            request = {"id": sequence, "action": action, "payload": payload}
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as error:
                raise RuntimeError("字幕尾帧工作进程已退出，请刷新工作区。") from error
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                try:
                    result = self._replies.get(timeout=max(0, deadline - time.monotonic()))
                except Empty:
                    break
                if result is None:
                    self.busy = False
                    raise RuntimeError("字幕尾帧工作进程未能启动，请查看「字幕尾帧任务」中的运行日志。")
                if result.get("id") == sequence:
                    self.busy = bool(result["busy"])
                    return result
            raise RuntimeError("达芬奇或字幕尾帧组件响应超时，请刷新任务状态。")

    def _paths(self, installation, resolve_home):
        component = (self.application / (installation or "")).resolve()
        if (self.application / "autoedit/asr/python/python.exe").is_file():
            component = self.application
        if not resolve_home:
            return str(component), ""
        home = (self.application / resolve_home).resolve()
        return str(component), str(home.parent if home.is_file() else home)

    def close(self):
        """Request cooperative shutdown by closing stdin, and return the process to wait for."""
        with self._lock:
            process, self.process = self.process, None
            self.busy = False
            if process and process.stdin:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            return process
