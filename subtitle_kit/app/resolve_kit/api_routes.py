"""HTTP routes for the local Resolve ShortDrama Kit service."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import re
import sys
import time
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import APP_ROOT, BUNDLE_ROOT, DATA_DIR
from .service import KitError


router = APIRouter(prefix="/api/v1")
SERVICE_NAME = "resolve-shortdrama-kit"
SCRIPT_LIMIT = 32 * 1024 * 1024
EVENT_NAME = re.compile(r"[A-Za-z0-9_.-]+\Z")


class RequestBody(BaseModel):
    model_config = ConfigDict(extra="allow")

    def supplied(self) -> dict[str, Any]:
        return self.model_dump(exclude_unset=True)


class JobInput(RequestBody):
    timelines: list[str | int] = Field(min_length=1, max_length=250)
    commit_mode: Literal["review", "auto_clean", "auto_all"] | None = None
    script_id: str | None = None
    script_mapping: dict[str, str | int | None] | None = None
    hotwords: list[str] | None = None
    profile_name: str | None = None
    profile: dict[str, Any] | None = None
    overwrite_policy: Literal["refuse", "archive_owned", "archive"] | None = None
    dialogue_tracks: list[int] | None = None
    vocal_separation: bool = False
    use_llm: bool = False
    preview_only: bool | None = None


class JobDeleteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_ids: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(min_length=1, max_length=100)


class CueEdit(RequestBody):
    cue_idx: int = Field(ge=0)
    text: str | None = None
    start_frame: int | None = Field(default=None, ge=0)
    end_frame: int | None = Field(default=None, ge=1)
    realign: bool | None = None


class CueInsertion(RequestBody):
    model_config = ConfigDict(extra="forbid")
    start_frame: int = Field(ge=0, strict=True)
    end_frame: int = Field(ge=1, strict=True)
    text: str = Field(min_length=1)
    realign: bool = False


class CuePatch(RequestBody):
    model_config = ConfigDict(extra="forbid")
    cues: list[CueEdit] = Field(
        default_factory=list, validation_alias=AliasChoices("cues", "edits", "updates")
    )
    insertions: list[CueInsertion] = Field(default_factory=list)
    deletions: list[Annotated[int, Field(ge=0, strict=True)]] = Field(default_factory=list)
    revision: float | None = None
    realign: bool = False


class CommitInput(RequestBody):
    episodes: list[str | int] | None = None
    stage: Literal["subtitle", "endframe"] | None = None
    force: bool = False
    continue_endframe: bool = False
    overwrite_policy: Literal["refuse", "archive_owned", "archive"] | None = None


class EndFrameAdjust(BaseModel):
    offset_frames: int


class ProfileBody(RequestBody):
    name: str | None = None
    subtitle: dict[str, Any] | None = None
    endframe: dict[str, Any] | None = None


class ScriptPatch(RequestBody):
    hotwords: list[str] | None = None


class LLMTestInput(RequestBody):
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None


def _reject(status: int, code: str, message: str) -> None:
    raise HTTPException(status, detail={"code": code, "message": message})


async def _read_body(request: Request, limit: int) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            _reject(413, "SCRIPT_TOO_LARGE", "剧本大小上限为 32 MiB。")
        body.extend(chunk)
    return bytes(body)


def _multipart_file(content_type: str, body: bytes) -> tuple[str, bytes]:
    headers = (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode("latin1")
    message = BytesParser(policy=policy.default).parsebytes(headers + body)
    if message.is_multipart():
        for part in message.iter_parts():
            if part.get_content_disposition() != "form-data":
                continue
            if part.get_param("name", header="content-disposition") != "file":
                continue
            filename = part.get_filename()
            data = part.get_payload(decode=True)
            if filename and isinstance(data, bytes):
                return filename, data
    _reject(422, "SCRIPT_UPLOAD_INVALID", "请在 multipart 表单的 file 字段上传剧本。")


@router.get("/health", tags=["环境"], summary="检查 Resolve、模型与字幕预设")
def health(request: Request, ready_only: Annotated[bool, Query(description="只检查本机 HTTP 服务是否可用")] = False):
    identity = {"service": SERVICE_NAME, "version": __version__}
    if ready_only:
        return {"ok": True, **identity}
    return {**request.app.state.service.health(), **identity}


@router.get("/resolve/timelines", tags=["环境"], summary="列出当前工程时间线与音轨")
def timelines(request: Request):
    return request.app.state.service.list_timelines()


@router.get("/resolve/presets", tags=["环境"], summary="列出可用字幕预设和内置兜底")
def presets(request: Request):
    return request.app.state.service.list_presets()


@router.post("/models/release", tags=["环境"], summary="释放空闲模型占用的显存")
def release_models(request: Request):
    return request.app.state.service.release_models()


@router.post("/llm/test", tags=["环境"], summary="测试指定的可选 LLM 连接")
def test_llm(request: Request, payload: LLMTestInput | None = None):
    return request.app.state.service.test_llm(payload.supplied() if payload else {})


@router.get("/integrations/mcp", tags=["环境"], summary="生成本地 MCP 客户端配置")
def mcp_config(request: Request):
    shim = BUNDLE_ROOT / "resolve-kit.exe"
    if shim.is_file():
        command, args = str(shim), ["mcp"]
    else:
        command, args = sys.executable, ["-B", "-m", "resolve_kit.mcp_server"]
    config = {"PYTHONPATH": str(APP_ROOT), "RESOLVE_KIT_DATA_DIR": str(DATA_DIR)}
    if not getattr(request.app.state, "publishes_discovery", False):
        config["RESOLVE_KIT_URL"] = str(request.base_url).rstrip("/")
    return {"mcpServers": {SERVICE_NAME: {"command": command, "args": args, "env": config}}}


@router.get("/profiles", tags=["项目配置"], summary="列出按剧保存的配置")
def list_profiles(request: Request):
    return request.app.state.service.list_profiles()


@router.post("/profiles", tags=["项目配置"], summary="保存一套按剧配置")
def save_profile(request: Request, payload: ProfileBody):
    return request.app.state.service.save_profile(payload.supplied())


@router.get("/profiles/{name}", tags=["项目配置"], summary="读取按剧配置")
def get_profile(request: Request, name: str):
    return request.app.state.service.get_profile(name)


@router.put("/profiles/{name}", tags=["项目配置"], summary="更新按剧配置")
def put_profile(request: Request, name: str, payload: ProfileBody):
    data = payload.supplied()
    if data.get("name") not in (None, name):
        _reject(422, "PROFILE_NAME_MISMATCH", "路径和请求体中的配置名称须一致。")
    return request.app.state.service.save_profile({**data, "name": name})


@router.delete("/profiles/{name}", tags=["项目配置"], summary="删除按剧配置")
def delete_profile(request: Request, name: str):
    return request.app.state.service.delete_profile(name)


SCRIPT_UPLOAD_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {"path": {"type": "string", "description": "本机剧本路径"}},
                            "required": ["path"],
                        },
                        {
                            "type": "object",
                            "properties": {
                                "filename": {"type": "string"},
                                "content_base64": {"type": "string", "contentEncoding": "base64"},
                            },
                            "required": ["filename", "content_base64"],
                        },
                    ]
                }
            },
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {"file": {"type": "string", "format": "binary"}},
                    "required": ["file"],
                }
            },
            "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
        },
    }
}


@router.post(
    "/scripts/parse",
    tags=["剧本"],
    summary="解析合集剧本并提取热词",
    openapi_extra=SCRIPT_UPLOAD_SCHEMA,
)
async def parse_script(
    request: Request,
    name: Annotated[str | None, Query(description="以文件内容作为请求体时填写文件名")] = None,
):
    service = request.app.state.service
    header = request.headers.get("content-type", "")
    content_type = header.partition(";")[0].strip().lower()
    if content_type == "application/json":
        raw = await _read_body(request, (SCRIPT_LIMIT + 2) // 3 * 4 + 8192)
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeError):
            _reject(422, "SCRIPT_UPLOAD_INVALID", "剧本请求体必须是有效 JSON。")
        if not isinstance(payload, dict):
            _reject(422, "SCRIPT_UPLOAD_INVALID", "剧本请求体必须是 JSON 对象。")
        path = payload.get("path")
        if isinstance(path, str) and path.strip():
            return await run_in_threadpool(service.parse_script, path=path)
        name = payload.get("filename", payload.get("name"))
        encoded = payload.get("content_base64")
        if not isinstance(name, str) or not isinstance(encoded, str):
            _reject(422, "SCRIPT_UPLOAD_INVALID", "请给出剧本路径，或文件名和 Base64 内容。")
        try:
            data = await run_in_threadpool(base64.b64decode, encoded, validate=True)
        except (ValueError, binascii.Error):
            _reject(422, "SCRIPT_UPLOAD_INVALID", "剧本 Base64 内容无效。")
    elif content_type == "multipart/form-data":
        raw = await _read_body(request, SCRIPT_LIMIT + 8192)
        name, data = await run_in_threadpool(_multipart_file, header, raw)
    elif name:
        data = await _read_body(request, SCRIPT_LIMIT)
    else:
        _reject(415, "SCRIPT_UPLOAD_INVALID", "请上传剧本文件，或用 JSON 指定本机路径。")

    if not name or not name.strip() or not data:
        _reject(422, "SCRIPT_UPLOAD_INVALID", "请提供有效的剧本文件名和内容。")
    if len(data) > SCRIPT_LIMIT:
        _reject(413, "SCRIPT_TOO_LARGE", "剧本大小上限为 32 MiB。")
    filename = name.replace("\\", "/").rsplit("/", 1)[-1]
    return await run_in_threadpool(service.parse_script, name=filename, data=data)


@router.get("/scripts/{script_id}", tags=["剧本"], summary="读取已解析的剧本和集数配对")
def get_script(request: Request, script_id: str):
    return request.app.state.service.get_script(script_id)


@router.patch("/scripts/{script_id}", tags=["剧本"], summary="更新剧本热词")
def update_script(request: Request, script_id: str, payload: ScriptPatch):
    return request.app.state.service.update_script(script_id, payload.supplied())


@router.post("/jobs/subtitles", status_code=202, tags=["任务"], summary="发起批量字幕任务")
def run_subtitles(request: Request, payload: JobInput):
    return request.app.state.service.submit("subtitles", payload.supplied())


@router.post("/jobs/endframe", status_code=202, tags=["任务"], summary="发起批量尾帧任务")
def run_endframe(request: Request, payload: JobInput):
    return request.app.state.service.submit("endframe", payload.supplied())


@router.post("/jobs/pipeline", status_code=202, tags=["任务"], summary="发起字幕与尾帧一条龙任务")
def run_pipeline(request: Request, payload: JobInput):
    return request.app.state.service.submit("pipeline", payload.supplied())


@router.get("/jobs", tags=["任务"], summary="列出近期任务")
def list_jobs(request: Request, limit: Annotated[int, Query(ge=1, le=100)] = 30):
    return request.app.state.service.list_jobs(limit=limit)


@router.delete("/jobs", tags=["任务"], summary="删除所选任务的本地记录")
def delete_jobs(request: Request, payload: JobDeleteInput):
    return request.app.state.service.delete_jobs(payload.job_ids)


@router.get("/jobs/{job_id}", tags=["任务"], summary="查看任务与分集状态")
def get_job(request: Request, job_id: str):
    return request.app.state.service.get_job(job_id)


@router.post("/jobs/{job_id}/cancel", tags=["任务"], summary="请求取消任务")
def cancel_job(request: Request, job_id: str):
    return request.app.state.service.cancel_job(job_id)


@router.post("/jobs/{job_id}/episodes/{ep}/retry", tags=["任务"], summary="重试指定集")
def retry_episode(request: Request, job_id: str, ep: str):
    return request.app.state.service.retry_episode(job_id, ep)


@router.post("/jobs/{job_id}/commit", tags=["任务"], summary="将已审内容写回 Resolve")
def commit_job(request: Request, job_id: str, payload: CommitInput | None = None):
    return request.app.state.service.commit_job(job_id, payload.supplied() if payload else {})


async def _event_stream(request: Request, job_id: str, after: int):
    service = request.app.state.service
    is_stopping = getattr(request.app.state, "is_stopping", lambda: False)
    cursor = after
    last_write = time.monotonic()
    yield "retry: 1500\n\n"
    while not is_stopping() and not await request.is_disconnected():
        try:
            events = await run_in_threadpool(service.list_events, job_id, cursor)
        except KitError as exc:
            if exc.code == "JOB_NOT_FOUND":
                return
            raise
        for event in events:
            seq = int(event["seq"])
            if seq <= cursor:
                continue
            name = str(event.get("type") or event.get("event") or "message")
            if not EVENT_NAME.fullmatch(name):
                name = "message"
            data = json.dumps(jsonable_encoder(event), ensure_ascii=False, separators=(",", ":"))
            yield f"id: {seq}\nevent: {name}\ndata: {data}\n\n"
            cursor = seq
            last_write = time.monotonic()
        if time.monotonic() - last_write >= 10:
            yield ": heartbeat\n\n"
            last_write = time.monotonic()
        await asyncio.sleep(0.45)


@router.get(
    "/jobs/{job_id}/events",
    tags=["任务"],
    summary="订阅任务、分集和进度事件",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def job_events(
    request: Request,
    job_id: str,
    after: Annotated[int, Query(ge=0)] = 0,
    last_event_id: Annotated[int | None, Header(ge=0)] = None,
):
    await run_in_threadpool(request.app.state.service.get_job, job_id)
    return StreamingResponse(
        _event_stream(request, job_id, max(after, last_event_id or 0)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@router.get("/jobs/{job_id}/episodes/{ep}/cues", tags=["字幕审校"], summary="查看字幕及其审核标记")
def get_cues(request: Request, job_id: str, ep: str, flagged_only: bool = False):
    return request.app.state.service.get_cues(job_id, ep, flagged_only=flagged_only)


@router.patch("/jobs/{job_id}/episodes/{ep}/cues", tags=["字幕审校"], summary="批量修改、新增或删除字幕")
def patch_cues(request: Request, job_id: str, ep: str, payload: CuePatch):
    return request.app.state.service.patch_cues(job_id, ep, payload.supplied())


@router.get(
    "/jobs/{job_id}/episodes/{ep}/audio",
    tags=["字幕审校"],
    summary="播放原声片段",
    response_class=Response,
    responses={200: {"content": {"audio/wav": {"schema": {"type": "string", "format": "binary"}}}}},
)
def episode_audio(
    request: Request,
    job_id: str,
    ep: str,
    start_frame: Annotated[int | None, Query(ge=0)] = None,
    seconds: Annotated[float, Query(gt=0, le=30)] = 3,
):
    audio = request.app.state.service.get_audio(job_id, ep, start_frame=start_frame, seconds=seconds)
    return Response(audio, media_type="audio/wav")


@router.get("/jobs/{job_id}/episodes/{ep}/waveform", tags=["字幕审校"], summary="查看指定区间的 10ms 波形")
def episode_waveform(
    request: Request,
    job_id: str,
    ep: str,
    start_frame: Annotated[int | None, Query(ge=0)] = None,
    end_frame: Annotated[int | None, Query(ge=1)] = None,
):
    return request.app.state.service.get_waveform(job_id, ep, start_frame=start_frame, end_frame=end_frame)


@router.get(
    "/jobs/{job_id}/episodes/{ep}/endframe_thumb",
    tags=["尾帧预览"],
    summary="查看当前定格底片缩略图",
    response_class=FileResponse,
    responses={200: {"content": {"image/*": {"schema": {"type": "string", "format": "binary"}}}}},
)
def endframe_thumb(request: Request, job_id: str, ep: str):
    path = Path(request.app.state.service.get_thumb(job_id, ep))
    if not path.is_file():
        _reject(404, "THUMBNAIL_NOT_READY", "该集的尾帧缩略图暂未生成。")
    return FileResponse(path)


@router.post("/jobs/{job_id}/episodes/{ep}/endframe_adjust", tags=["尾帧预览"], summary="移动定格底片并更新预览")
@router.patch("/jobs/{job_id}/episodes/{ep}/endframe", include_in_schema=False)
def adjust_endframe(request: Request, job_id: str, ep: str, payload: EndFrameAdjust):
    return request.app.state.service.adjust_endframe(job_id, ep, payload.offset_frames)
