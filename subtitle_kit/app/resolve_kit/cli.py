"""UTF-8 command line client for the running Resolve ShortDrama Kit service."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from threading import Event
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .config import DATA_DIR


SERVICE_NAME = "resolve-shortdrama-kit"
DEFAULT_URL = "http://127.0.0.1:8765"
DEFAULT_WAIT_SECONDS = 300
ACTIVE_STATUSES = {"pending", "queued", "running", "committing"}
FAILED_STATUSES = {"failed", "cancelled"}
API_PREFIX = "/api/v1"


class ClientError(Exception):
    def __init__(self, code: str, message: str, *, details=None, status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details
        self.status_code = status_code

    def as_payload(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _loopback_url(value: str) -> str:
    try:
        parsed = urlsplit(value.strip())
        valid = (
            parsed.scheme == "http"
            and parsed.hostname in ("127.0.0.1", "localhost")
            and parsed.username is None
            and parsed.password is None
            and parsed.path in ("", "/")
            and not parsed.query
            and not parsed.fragment
        )
        port = parsed.port if parsed.port is not None else 80
        if valid and 0 < port < 65536:
            return f"http://127.0.0.1:{port}"
    except ValueError:
        pass
    raise ClientError("INVALID_SERVICE_URL", "服务地址须使用 http://127.0.0.1 或 http://localhost。")


def discover_url(url: str | None = None) -> str:
    configured = url if url is not None else os.environ.get("RESOLVE_KIT_URL", "").strip()
    if configured:
        return _loopback_url(configured)
    env_dir = os.environ.get("RESOLVE_KIT_DATA_DIR", "").strip()
    directory = Path(env_dir).expanduser().resolve() if env_dir else DATA_DIR
    try:
        discovery = json.loads((directory / "service.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return DEFAULT_URL
    if isinstance(discovery, dict):
        if isinstance(discovery.get("url"), str):
            return _loopback_url(discovery["url"])
        port = discovery.get("port")
        if type(port) is int:
            return _loopback_url(f"http://127.0.0.1:{port}")
    return DEFAULT_URL


def _path_segment(value: str | int) -> str:
    return quote(str(value), safe="")


class KitClient:
    def __init__(self, url: str | None = None, *, timeout: float = 120):
        self.url = discover_url(url)
        self.timeout = timeout
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())
        self._verified = False

    def _request(self, method: str, path: str, payload=None, *, timeout: float | None = None):
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
            try:
                body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise ClientError("INVALID_REQUEST", "请求参数无法编码为 JSON。") from exc
        request = Request(f"{self.url}{API_PREFIX}{path}", data=body, headers=headers, method=method)
        try:
            with self._opener.open(request, timeout=self.timeout if timeout is None else timeout) as response:
                return json.loads(response.read().decode("utf-8-sig"))
        except HTTPError as exc:
            try:
                with exc:
                    data = json.loads(exc.read().decode("utf-8-sig"))
                error = data.get("error") if isinstance(data, dict) else None
            except (OSError, ValueError):
                error = None
            if isinstance(error, dict):
                raise ClientError(
                    str(error.get("code", "HTTP_ERROR")),
                    str(error.get("message", "本机服务返回请求错误。")),
                    details=error.get("details"),
                    status_code=exc.code,
                ) from None
            raise ClientError("HTTP_ERROR", f"本机服务返回 HTTP {exc.code}。", status_code=exc.code) from None
        except (OSError, URLError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, TimeoutError):
                raise ClientError("SERVICE_TIMEOUT", "等待本机服务响应超时。", details={"url": self.url}) from None
            raise ClientError(
                "SERVICE_UNAVAILABLE", "未连接到 Resolve ShortDrama Kit。请先启动工具。", details={"url": self.url}
            ) from None
        except (ValueError, UnicodeError):
            raise ClientError("INVALID_SERVICE_RESPONSE", "本机服务响应不是有效 JSON。", details={"url": self.url}) from None

    def health(self, *, ready_only: bool = False):
        path = "/health?ready_only=true" if ready_only else "/health"
        result = self._request("GET", path, timeout=10 if ready_only else None)
        if not isinstance(result, dict) or result.get("service") != SERVICE_NAME:
            raise ClientError("INVALID_SERVICE_RESPONSE", "该地址未运行 Resolve ShortDrama Kit。", details={"url": self.url})
        self._verified = True
        return result

    def request(self, method: str, path: str, payload=None, *, timeout: float | None = None):
        if not self._verified:
            self.health(ready_only=True)
        return self._request(method, path, payload, timeout=timeout)

    def parse_script(self, path: str):
        local_path = str(Path(path).expanduser().resolve())
        return self.request("POST", "/scripts/parse", {"path": local_path})

    def run_job(self, kind: str, params: dict[str, Any]):
        payload = dict(params)
        script = payload.pop("script_path", None)
        if script:
            if payload.get("script_id"):
                raise ClientError("INVALID_REQUEST", "剧本路径和现有剧本 ID 只能选一项。")
            parsed = self.parse_script(script)
            if not isinstance(parsed, dict) or not parsed.get("script_id"):
                raise ClientError("INVALID_SERVICE_RESPONSE", "本机服务未返回已解析的剧本 ID。")
            payload["script_id"] = parsed["script_id"]
        return self.request("POST", f"/jobs/{kind}", payload)

    def job(self, job_id: str):
        return self.request("GET", f"/jobs/{_path_segment(job_id)}")

    def get_flagged(self, job_id: str, episode: str | int | None = None, *, job: dict | None = None):
        base = f"/jobs/{_path_segment(job_id)}/episodes"
        if episode is not None:
            return self.request("GET", f"{base}/{_path_segment(episode)}/cues?flagged_only=true")
        job = job if job is not None else self.job(job_id)
        episodes = []
        if job.get("kind") in ("subtitles", "pipeline"):
            for item in job.get("episodes", []):
                if item.get("status") in ("review", "ready", "completed") and item.get("ep_key") is not None:
                    episode_result = self.get_flagged(job_id, item["ep_key"])
                    if episode_result.get("cues"):
                        episodes.append(episode_result)
        return {"job_id": job_id, "status": job.get("status"), "episodes": episodes}

    def patch_cues(self, job_id: str, episode: str | int, payload: dict):
        path = f"/jobs/{_path_segment(job_id)}/episodes/{_path_segment(episode)}/cues"
        return self.request("PATCH", path, payload)

    def commit(self, job_id: str, payload: dict):
        return self.request("POST", f"/jobs/{_path_segment(job_id)}/commit", payload)

    def wait_for_job(
        self,
        job: dict,
        timeout_seconds: float = DEFAULT_WAIT_SECONDS,
        *,
        cancel: Event | None = None,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        job_id = job.get("job_id") if isinstance(job, dict) else None
        if not job_id:
            raise ClientError("INVALID_SERVICE_RESPONSE", "本机服务未返回任务 ID。")
        deadline = time.monotonic() + timeout_seconds
        path = f"/jobs/{_path_segment(job_id)}"
        while job.get("status") in ACTIVE_STATUSES:
            if progress:
                progress(job)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ClientError(
                    "JOB_WAIT_TIMEOUT", "等待任务超时，任务仍可通过任务 ID 查询。",
                    details={"job_id": job_id, "status": job.get("status")},
                )
            interval = min(0.6, remaining)
            if cancel is None:
                time.sleep(interval)
            elif cancel.wait(interval):
                raise ClientError("REQUEST_CANCELLED", "已结束等待。", details={"job_id": job_id})
            remaining = deadline - time.monotonic()
            if remaining > 0:
                job = self.request("GET", path, timeout=min(self.timeout, remaining))
        return job


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(message)


def _positive_timeout(value: str) -> float:
    try:
        result = float(value)
    except ValueError:
        result = 0
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("等待时间须为正数。")
    return result


def _wait_arguments(parser) -> None:
    parser.add_argument("--wait", action="store_true", help="等待任务进入审核、完成或失败状态。")
    parser.add_argument("--timeout", type=_positive_timeout, default=DEFAULT_WAIT_SECONDS, metavar="SECONDS")


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="输出 UTF-8 JSON。")
    common.add_argument("--url", default=argparse.SUPPRESS, help="显式指定正在运行的本机服务地址。")
    parser = _Parser(prog="resolve-kit", description="达芬奇短剧字幕与尾帧命令行工具。", parents=[common])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", parents=[common], help="检查环境与 Resolve 状态。")
    commands.add_parser("timelines", parents=[common], help="列出当前项目时间线。")
    script = commands.add_parser("parse-script", parents=[common], help="解析 .docx 或 .txt 剧本。")
    script.add_argument("path")
    for kind, title in (("subtitles", "批量加字幕"), ("endframe", "批量做尾帧"), ("pipeline", "字幕与尾帧一条龙")):
        submit = commands.add_parser(f"run-{kind}", parents=[common], help=title)
        submit.set_defaults(kind=kind)
        submit.add_argument("timeline_names", nargs="*", metavar="TIMELINE")
        choices = submit.add_mutually_exclusive_group()
        choices.add_argument("--timeline", action="append", help="时间线 ID 或名称，可重复。")
        choices.add_argument("--timelines", nargs="+", metavar="TIMELINE")
        submit.add_argument("--profile", dest="profile_name")
        submit.add_argument("--commit-mode", choices=("review", "auto_clean", "auto_all"))
        submit.add_argument("--overwrite-policy", choices=("refuse", "archive_owned", "archive"))
        if kind == "endframe":
            submit.add_argument("--preview-only", action=argparse.BooleanOptionalAction, default=None)
        else:
            script_source = submit.add_mutually_exclusive_group()
            script_source.add_argument("--script-path", "--script", dest="script_path")
            script_source.add_argument("--script-id")
            submit.add_argument("--dialogue-track", dest="dialogue_tracks", action="append", type=int)
            submit.add_argument("--vocal-separation", action=argparse.BooleanOptionalAction, default=None)
            submit.add_argument("--use-llm", action=argparse.BooleanOptionalAction, default=None)
        _wait_arguments(submit)
    flagged = commands.add_parser("get-flagged", parents=[common], help="列出一集或整批任务的疑难字幕。")
    flagged.add_argument("job_id")
    flagged.add_argument("episode", nargs="?")
    patch = commands.add_parser("patch-cues", parents=[common], help="用 JSON 编辑字幕。")
    patch.add_argument("job_id")
    patch.add_argument("episode")
    patch.add_argument("file", nargs="?", metavar="JSON_FILE")
    patch.add_argument("--file", dest="input_file", help="JSON 文件路径，或 - 从标准输入读取。")
    patch.add_argument("--realign", action=argparse.BooleanOptionalAction, default=None)
    commit = commands.add_parser("commit", parents=[common], help="提交指定任务写回 Resolve。")
    commit.add_argument("job_id")
    commit.add_argument("--episode", dest="episodes", action="append")
    commit.add_argument("--stage", choices=("subtitle", "endframe"), help="指定写回字幕或尾帧")
    commit.add_argument("--force", action=argparse.BooleanOptionalAction, default=None, help="确认写回疑似黑场的尾帧")
    commit.add_argument("--continue-endframe", action=argparse.BooleanOptionalAction, default=None)
    commit.add_argument("--overwrite-policy", choices=("refuse", "archive_owned", "archive"))
    _wait_arguments(commit)
    status = commands.add_parser("job-status", parents=[common], help="读取任务状态。")
    status.add_argument("job_id")
    _wait_arguments(status)
    commands.add_parser("mcp", parents=[common], help="启动 8 工具 stdio MCP 服务。")
    return parser


def _selected(args, *fields: str) -> dict[str, Any]:
    return {name: value for name in fields if (value := getattr(args, name, None)) is not None}


def _patch_body(args) -> dict:
    if args.file and args.input_file:
        raise _UsageError("请仅指定一份字幕修改 JSON 文件。")
    filename = args.input_file or args.file or "-"
    try:
        if filename == "-":
            if sys.stdin.isatty():
                raise _UsageError("请提供 JSON 文件或通过管道发送 JSON。")
            source = getattr(sys.stdin, "buffer", sys.stdin).read()
            text = source.decode("utf-8-sig") if isinstance(source, bytes) else source
        else:
            text = Path(filename).read_text(encoding="utf-8-sig")
        value = json.loads(text)
    except (OSError, ValueError) as exc:
        raise _UsageError(f"无法读取字幕修改 JSON。{exc}") from None
    if isinstance(value, list):
        value = {"cues": value}
    if not isinstance(value, dict):
        raise _UsageError("字幕修改 JSON 须是数组或对象。")
    if args.realign is not None:
        value["realign"] = args.realign
    return value


def _invoke(client: KitClient, args):
    command = args.command
    if command == "doctor":
        return client.health()
    if command == "timelines":
        return client.request("GET", "/resolve/timelines")
    if command == "parse-script":
        return client.parse_script(args.path)
    if command == "get-flagged":
        return client.get_flagged(args.job_id, args.episode)
    if command == "patch-cues":
        return client.patch_cues(args.job_id, args.episode, _patch_body(args))
    if command == "commit":
        result = client.commit(
            args.job_id, _selected(args, "episodes", "stage", "force", "overwrite_policy", "continue_endframe"),
        )
    elif command == "job-status":
        result = client.job(args.job_id)
    else:
        if args.timeline_names and (args.timeline or args.timelines):
            raise _UsageError("请只用一种方式指定时间线。")
        timelines = args.timeline or args.timelines or args.timeline_names
        if not timelines:
            raise _UsageError("至少需要一条时间线。")
        fields = _selected(
            args, "script_id", "script_path", "profile_name", "commit_mode", "overwrite_policy", "dialogue_tracks",
            "vocal_separation", "use_llm", "preview_only",
        )
        result = client.run_job(args.kind, {"timelines": timelines, **fields})
    return client.wait_for_job(result, args.timeout) if args.wait else result


def _write_output(value, *, machine: bool) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=None if machine else 2))


def main(argv: list[str] | None = None) -> int:
    values = argv if argv is not None else sys.argv[1:]
    machine = "--json" in values
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = _build_parser()
    try:
        args = parser.parse_args(values)
        if args.command == "mcp":
            from .mcp_server import main as mcp_main

            return mcp_main([], url=getattr(args, "url", None))
        result = _invoke(KitClient(getattr(args, "url", None)), args)
        _write_output(result, machine=machine)
        return 1 if isinstance(result, dict) and result.get("status") in FAILED_STATUSES else 0
    except (_UsageError, ClientError) as exc:
        error = exc if isinstance(exc, ClientError) else ClientError("USAGE_ERROR", str(exc))
        if machine:
            _write_output(error.as_payload(), machine=True)
        else:
            print(error.message, file=sys.stderr)
            if isinstance(exc, _UsageError):
                print(parser.format_usage().rstrip(), file=sys.stderr)
        return 2 if isinstance(exc, _UsageError) else 1
    except KeyboardInterrupt:
        if machine:
            _write_output(ClientError("REQUEST_INTERRUPTED", "已中断等待。").as_payload(), machine=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
