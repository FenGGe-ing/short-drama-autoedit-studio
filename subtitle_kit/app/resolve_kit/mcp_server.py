"""Eight Resolve ShortDrama Kit tools over the MCP UTF-8 stdio transport."""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from typing import Any

from . import __version__
from .cli import DEFAULT_WAIT_SECONDS, FAILED_STATUSES, SERVICE_NAME, ClientError, KitClient


MODERN_VERSION = "2026-07-28"
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SUPPORTED_VERSIONS = [MODERN_VERSION, *LEGACY_VERSIONS]
MCP_META = "io.modelcontextprotocol/"
SERVER_INFO = {"name": SERVICE_NAME, "title": "Resolve ShortDrama Kit", "version": __version__}
CAPABILITIES = {"tools": {}}
INSTRUCTIONS = "请先启动 Resolve ShortDrama Kit。字幕任务默认先写回可用字幕，错误条目留待审校。修改之后可通过 commit_job 再写回。"


def _schema(properties: dict | None = None, required: tuple[str, ...] = ()) -> dict:
    return {"type": "object", "properties": properties or {}, "required": list(required), "additionalProperties": False}


def _tool(name: str, description: str, inputs: dict, *, read_only: bool = False) -> dict:
    return {
        "name": name, "description": description, "inputSchema": inputs,
        "annotations": {"readOnlyHint": read_only, "openWorldHint": name in ("run_subtitles", "run_pipeline")},
    }


STRING = {"type": "string", "minLength": 1}
IDENTIFIER = {"anyOf": [STRING, {"type": "integer", "minimum": 1}]}
BOOLEAN = {"type": "boolean"}
WAIT_FIELDS = {
    "wait": {"type": "boolean", "default": True, "description": "等待审校或执行结束。关闭时返回可查询的任务 ID。"},
    "timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "default": DEFAULT_WAIT_SECONDS},
}
OVERWRITE_POLICY = {"type": "string", "enum": ["refuse", "archive_owned", "archive"]}
JOB_FIELDS = {
    "timelines": {"type": "array", "items": IDENTIFIER, "minItems": 1, "description": "当前工程时间线 ID 或名称。"},
    "commit_mode": {"type": "string", "enum": ["review", "auto_clean", "auto_all"],
                    "description": "字幕和一条龙默认自动写回可用字幕。单独制作尾帧默认先预览。"},
    "profile_name": STRING,
    "overwrite_policy": OVERWRITE_POLICY,
    **WAIT_FIELDS,
}
SUBTITLE_FIELDS = {
    "script_path": {**STRING, "description": "本机 .docx/.txt 路径。与 script_id 二选一。"},
    "script_id": STRING,
    "dialogue_tracks": {"type": "array", "items": {"type": "integer", "minimum": 1}},
    "vocal_separation": BOOLEAN,
    "use_llm": BOOLEAN,
}
CUE_LIST = {
    "type": "array", "minItems": 1,
    "items": _schema({
        "cue_idx": {"type": "integer", "minimum": 0},
        "text": {"type": "string"},
        "start_frame": {"type": "integer", "minimum": 0},
        "end_frame": {"type": "integer", "minimum": 1, "description": "排他出点。"},
    }, ("cue_idx",)),
}


TOOLS = [
    _tool("doctor", "检查当前 Resolve 工程、模型和字幕预设的状态。", _schema(), read_only=True),
    _tool("list_timelines", "查看当前工程的时间线、帧率、对白轨和已有字幕。", _schema(), read_only=True),
    _tool("run_subtitles", "发起批量字幕任务，返回任务 ID、分集统计及待审疑难句。",
          _schema({**JOB_FIELDS, **SUBTITLE_FIELDS}, ("timelines",))),
    _tool("get_flagged_cues", "查看一集或整个字幕任务的疑难句。",
          _schema({"job_id": STRING, "episode": IDENTIFIER}, ("job_id",)), read_only=True),
    _tool("update_cues", "改字、调帧并重新审计。传入一个 episode 和 cues，或用 episodes 批量修改多集。",
          _schema({
              "job_id": STRING,
              "episode": IDENTIFIER,
              "cues": CUE_LIST,
              "realign": {**BOOLEAN, "default": True},
              "episodes": {
                  "type": "array", "minItems": 1,
                  "items": _schema({"episode": IDENTIFIER, "cues": CUE_LIST, "realign": BOOLEAN}, ("episode", "cues")),
              },
          }, ("job_id",))),
    _tool("commit_job", "将可用字幕或已确认的尾帧写回 Resolve。一条龙任务默认继续尾帧，遇到黑场警告等待确认。",
          _schema({
              "job_id": STRING,
              "episodes": {"type": "array", "items": IDENTIFIER, "minItems": 1},
              "stage": {"type": "string", "enum": ["subtitle", "endframe"], "description": "指定写回字幕或尾帧。已有工具尾帧会随字幕更新。"},
              "force": {**BOOLEAN, "description": "确认写回疑似黑场或未能检查的尾帧。"},
              "continue_endframe": {**BOOLEAN, "default": True, "description": "关闭后先停在一条龙尾帧预览。"},
              "overwrite_policy": OVERWRITE_POLICY,
              **WAIT_FIELDS,
          }, ("job_id",))),
    _tool("run_endframe", "批量分析或制作尾帧，返回逐集预览或写回验收结果。",
          _schema({**JOB_FIELDS, "preview_only": BOOLEAN}, ("timelines",))),
    _tool("run_pipeline", "发起字幕到尾帧的一条龙任务，返回分集状态、疑难句或最终验收。",
          _schema({**JOB_FIELDS, **SUBTITLE_FIELDS}, ("timelines",))),
]
TOOL_NAMES = {tool["name"]: tool for tool in TOOLS}


def _matches(value, schema: dict) -> bool:
    if "anyOf" in schema:
        return any(_matches(value, sub) for sub in schema["anyOf"])
    types = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}
    expected = schema["type"]
    if expected == "number":
        try:
            return type(value) in (int, float) and math.isfinite(value) and value > schema.get("exclusiveMinimum", -math.inf)
        except OverflowError:
            return False
    if type(value) is not types[expected]:
        return False
    if expected == "object":
        properties = schema["properties"]
        return all(name in value for name in schema["required"]) and all(
            name in properties and _matches(item, properties[name]) for name, item in value.items()
        )
    if expected == "array":
        return len(value) >= schema.get("minItems", 0) and all(_matches(item, schema["items"]) for item in value)
    if expected == "string":
        return len(value.strip()) >= schema.get("minLength", 0) and ("enum" not in schema or value in schema["enum"])
    return value >= schema.get("minimum", -math.inf)


class RpcError(Exception):
    def __init__(self, code: int, message: str, data=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def reply(self, request_id) -> dict:
        error = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _result(request_id, data: dict, modern: bool) -> dict:
    if modern:
        data = {"resultType": "complete", **data, "_meta": {f"{MCP_META}serverInfo": SERVER_INFO}}
    return {"jsonrpc": "2.0", "id": request_id, "result": data}


def _tool_result(value, error: bool = False) -> dict:
    structured = value if isinstance(value, dict) else {"items": value}
    return {
        "content": [{"type": "text", "text": json.dumps(structured, ensure_ascii=False, separators=(",", ":"))}],
        "structuredContent": structured,
        "isError": error,
    }


def _update_cues(client: KitClient, values: dict, cancel: Event):
    job_id = values["job_id"]
    realign = values.get("realign", True)
    batch = values.get("episodes")
    if batch is None:
        if "episode" not in values or "cues" not in values:
            raise ClientError("INVALID_REQUEST", "请同时提供 episode 和 cues，或提供 episodes 批量修改。")
        return client.patch_cues(job_id, values["episode"], {"cues": values["cues"], "realign": realign}), False
    if "episode" in values or "cues" in values:
        raise ClientError("INVALID_REQUEST", "请只用一种方式指定待修改的集和字幕。")
    outputs = []
    failed = False
    for entry in batch:
        if cancel.is_set():
            break
        episode = entry["episode"]
        try:
            edited = client.patch_cues(job_id, episode, {"cues": entry["cues"], "realign": entry.get("realign", realign)})
            outputs.append({"episode": episode, "result": edited})
        except ClientError as exc:
            failed = True
            outputs.append({"episode": episode, **exc.as_payload()})
    return {"job_id": job_id, "episodes": outputs}, failed


def _invoke(name: str, arguments: dict, client: KitClient, cancel: Event, progress):
    if name == "doctor":
        return client.health(), False
    if name == "list_timelines":
        return client.request("GET", "/resolve/timelines"), False
    if name == "get_flagged_cues":
        return client.get_flagged(arguments["job_id"], arguments.get("episode")), False
    if name == "update_cues":
        return _update_cues(client, arguments, cancel)

    payload = dict(arguments)
    wait = payload.pop("wait", True)
    timeout = payload.pop("timeout_seconds", DEFAULT_WAIT_SECONDS)
    if name == "commit_job":
        job_id = payload.pop("job_id")
        payload.setdefault("continue_endframe", True)
        job = client.commit(job_id, payload)
    else:
        job = client.run_job(name.removeprefix("run_"), payload)
    if wait:
        job = client.wait_for_job(job, timeout, cancel=cancel, progress=progress)
    if wait and name in {"run_subtitles", "run_pipeline"} and job.get("status") in {"review", "completed"}:
        flagged = client.get_flagged(job["job_id"], job=job)
        job = {**job, "flagged": flagged["episodes"]}
    return job, job.get("status") in FAILED_STATUSES


def _invalid_json_constant(value: str):
    raise ValueError(f"Invalid JSON constant {value}")


def serve(source, sink, client_factory=KitClient) -> None:
    output_lock = Lock()
    pending_lock = Lock()
    pending: dict[str | int, Event] = {}

    def send(message: dict):
        line = (json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        with output_lock:
            sink.write(line)
            sink.flush()

    def execute(request_id, name, arguments, modern, progress_token, cancellation):
        progress_count = 0
        last_progress = None

        def on_progress(job):
            nonlocal progress_count, last_progress
            current = job.get("status"), job.get("updated_at")
            if progress_token is None or current == last_progress or cancellation.is_set():
                return
            last_progress = current
            progress_count += 1
            send({"jsonrpc": "2.0", "method": "notifications/progress", "params": {
                "progressToken": progress_token, "progress": progress_count,
                "message": f"{job['job_id']} · {job['status']}",
            }})

        response = None
        try:
            if not _matches(arguments, TOOL_NAMES[name]["inputSchema"]):
                raise ClientError("INVALID_REQUEST", "工具参数与 tools/list 返回的输入定义不符。")
            if not cancellation.is_set():
                value, failed = _invoke(name, arguments, client_factory(), cancellation, on_progress)
                response = _result(request_id, _tool_result(value, failed), modern)
        except ClientError as exc:
            response = _result(request_id, _tool_result(exc.as_payload(), True), modern)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            response = RpcError(-32603, "Internal error").reply(request_id)
        finally:
            with pending_lock:
                pending.pop(request_id, None)
                if response is not None and not cancellation.is_set():
                    send(response)

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="resolve-kit-mcp") as workers:
        for line in source:
            if not line.strip():
                continue
            try:
                message = json.loads(line.decode("utf-8"), parse_constant=_invalid_json_constant)
            except (UnicodeError, ValueError):
                send(RpcError(-32700, "Parse error").reply(None))
                continue

            request_id = message.get("id") if isinstance(message, dict) else None
            if (
                not isinstance(message, dict) or message.get("jsonrpc") != "2.0"
                or not isinstance(message.get("method"), str)
                or ("id" in message and type(request_id) not in (str, int))
            ):
                send(RpcError(-32600, "Invalid request").reply(request_id if type(request_id) in (str, int) else None))
                continue

            method = message["method"]
            params = message.get("params", {})
            if "id" not in message:
                if method == "notifications/cancelled" and isinstance(params, dict):
                    cancelled_id = params.get("requestId")
                    if type(cancelled_id) in (str, int):
                        with pending_lock:
                            if cancelled_id in pending:
                                pending[cancelled_id].set()
                continue

            try:
                if not isinstance(params, dict):
                    raise RpcError(-32602, "Invalid params")
                meta = params.get("_meta", message.get("_meta", {}))
                if not isinstance(meta, dict):
                    raise RpcError(-32602, "Invalid request metadata")
                requested = meta.get(f"{MCP_META}protocolVersion")
                modern = method == "server/discover" or requested is not None
                if modern and not isinstance(requested, str):
                    raise RpcError(-32602, "Missing or invalid protocol version")
                if modern and requested != MODERN_VERSION:
                    raise RpcError(-32022, "Unsupported protocol version", {"supported": SUPPORTED_VERSIONS, "requested": requested})
                if modern and not isinstance(meta.get(f"{MCP_META}clientCapabilities"), dict):
                    raise RpcError(-32602, "Missing client capabilities")

                if method == "server/discover":
                    response = {"supportedVersions": SUPPORTED_VERSIONS, "capabilities": CAPABILITIES, "instructions": INSTRUCTIONS}
                elif method == "initialize" and not modern:
                    proposed = params.get("protocolVersion")
                    negotiated = proposed if proposed in LEGACY_VERSIONS else LEGACY_VERSIONS[0]
                    response = {"protocolVersion": negotiated, "capabilities": CAPABILITIES, "serverInfo": SERVER_INFO,
                                "instructions": INSTRUCTIONS}
                elif method == "ping":
                    response = {}
                elif method == "tools/list":
                    response = {"tools": TOOLS}
                elif method == "tools/call":
                    name = params.get("name")
                    arguments = params.get("arguments", {})
                    if not isinstance(name, str) or name not in TOOL_NAMES:
                        raise RpcError(-32602, "Unknown tool")
                    if not isinstance(arguments, dict):
                        raise RpcError(-32602, "Invalid tool arguments")
                    progress_token = meta.get("progressToken")
                    if type(progress_token) not in (str, int):
                        progress_token = None
                    cancellation = Event()
                    with pending_lock:
                        if request_id in pending:
                            raise RpcError(-32600, "Request ID is already in use")
                        if len(pending) >= 16:
                            error = ClientError("MCP_BUSY", "本机接口正忙，请稍后重试。")
                            send(_result(request_id, _tool_result(error.as_payload(), True), modern))
                            continue
                        pending[request_id] = cancellation
                    workers.submit(execute, request_id, name, arguments, modern, progress_token, cancellation)
                    continue
                else:
                    raise RpcError(-32601, "Method not found")
                send(_result(request_id, response, modern))
            except RpcError as exc:
                send(exc.reply(request_id))


def main(argv: list[str] | None = None, *, url: str | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve ShortDrama Kit stdio MCP 服务。")
    parser.add_argument("--url", default=url, help="显式指定本机服务地址。")
    args = parser.parse_args(argv)
    try:
        serve(sys.stdin.buffer, sys.stdout.buffer, lambda: KitClient(args.url))
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
