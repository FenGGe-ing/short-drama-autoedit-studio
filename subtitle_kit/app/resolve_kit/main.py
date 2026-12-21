"""Loopback-only application server and portable launcher entry point."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import socket
import sys
import tempfile
import threading
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .api_routes import SERVICE_NAME, router
from .config import DATA_DIR, WEB_DIR
from .service import KitError, KitService


LOGGER = logging.getLogger(__name__)
LOOPBACK_HOST = re.compile(r"(127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?\Z", re.IGNORECASE)
DEFAULT_PORT = 8765


def error_response(status_code: int, code: str, message: str, details=None, headers=None):
    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder({"error": {"code": code, "message": message, "details": details}}),
        headers=headers,
    )


def _authority(value: str) -> tuple[str, int] | None:
    match = LOOPBACK_HOST.fullmatch(value)
    if match:
        host, port = match.groups()
        port_number = int(port) if port is not None else 80
        if 0 < port_number < 65536:
            return host.lower(), port_number
    return None


class LoopbackRequests:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        hosts = [value.decode("latin1") for name, value in scope["headers"] if name == b"host"]
        origins = [value.decode("latin1") for name, value in scope["headers"] if name == b"origin"]
        host = _authority(hosts[0]) if len(hosts) == 1 else None
        if not host:
            response = error_response(400, "INVALID_HOST", "请使用工具启动器提供的本机地址。")
            await response(scope, receive, send)
            return
        if origins:
            same_origin = len(origins) == 1 and origins[0].startswith("http://") and _authority(origins[0][7:]) == host
            if not same_origin:
                response = error_response(403, "ORIGIN_FORBIDDEN", "此接口只接受同源页面或本机客户端的请求。")
                await response(scope, receive, send)
                return

        async def protect_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.extend([
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"cross-origin-resource-policy", b"same-origin"),
                ])
                if scope["path"].startswith("/api/") and not any(name == b"cache-control" for name, _ in headers):
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, protect_headers)


def create_app(service: KitService | None = None, web_dir: Path = WEB_DIR) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        # Resolve the native runtime and recover jobs before accepting requests.
        active = service if service is not None else KitService()
        application.state.service = active
        try:
            on_startup = getattr(application.state, "on_startup", None)
            if on_startup is not None:
                on_startup()
            yield
        finally:
            await run_in_threadpool(active.close)

    application = FastAPI(
        title="Resolve ShortDrama Kit",
        version=__version__,
        description="通过本机接口管理达芬奇短剧字幕、尾帧和批量审校。",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    if service is not None:
        application.state.service = service
    application.add_middleware(LoopbackRequests)

    @application.exception_handler(KitError)
    async def service_error(_request: Request, exc: KitError):
        return error_response(exc.status_code, exc.code, exc.message, exc.details)

    @application.exception_handler(RequestValidationError)
    async def bad_request(_request: Request, exc: RequestValidationError):
        issues = [{"loc": issue["loc"], "type": issue["type"], "message": issue["msg"]} for issue in exc.errors()]
        return error_response(422, "INVALID_REQUEST", "请求参数格式无效。", issues)

    @application.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException):
        if isinstance(exc.detail, dict) and "code" in exc.detail and "message" in exc.detail:
            return error_response(exc.status_code, exc.detail["code"], exc.detail["message"], exc.detail.get("details"), exc.headers)
        return error_response(exc.status_code, f"HTTP_{exc.status_code}", str(exc.detail), headers=exc.headers)

    @application.exception_handler(Exception)
    async def unexpected_error(_request: Request, exc: Exception):
        LOGGER.error("Unhandled service error", exc_info=exc)
        return error_response(500, "INTERNAL_ERROR", "处理请求时出错。请查看服务日志。")

    @application.get("/docs", response_class=HTMLResponse, include_in_schema=False)
    def docs():
        return _DOCS

    application.include_router(router)
    if web_dir.is_dir():
        application.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return application


_DOCS = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resolve ShortDrama Kit OpenAPI</title>
<link rel="icon" type="image/x-icon" href="/favicon.ico">
<style>
:root {color-scheme:light dark;font:16px system-ui} body {max-width:54rem;margin:2rem auto;padding:0 1rem}
nav {display:flex;gap:1.1rem;flex-wrap:wrap} details {margin:.5rem 0;border:1px solid #78828a;border-radius:.4rem;padding:.7rem}
summary {cursor:pointer} code {overflow-wrap:anywhere} label {display:block;margin:.8rem 0}
label input,textarea {display:block;min-width:50%;max-width:100%;font:inherit} textarea {width:95%;min-height:5rem}
pre {white-space:pre-wrap;overflow-wrap:anywhere;max-height:20rem;overflow:auto} button {font:inherit;cursor:pointer}
.method {font-weight:650;margin-right:.6rem} .summary {display:block;margin-left:1.2rem;font-size:.9rem}
</style></head><body>
<h1>Resolve ShortDrama Kit API</h1>
<nav><a href="/">返回工作台</a><a href="/openapi.json">OpenAPI JSON</a></nav>
<main id="operations"></main>
<script>
const operations = document.querySelector('#operations');
const add = (parent, tag, text = '', className = '') => {
  const el = document.createElement(tag);
  el.textContent = text; el.className = className; parent.append(el); return el;
};
function render(path, method, config) {
  const group = add(operations, 'details');
  const title = add(group, 'summary');
  add(title, 'span', method.toUpperCase(), 'method');
  add(title, 'code', path);
  add(title, 'span', config.summary || '', 'summary');
  const form = add(group, 'form');
  const parameters = (config.parameters || []).map(param => {
    const input = add(add(form, 'label', `${param.name} (${param.in})`), 'input');
    input.required = Boolean(param.required);
    input.placeholder = param.description || param.schema.description || '';
    return [param, input];
  });
  const formats = config.requestBody?.content || {};
  let body, upload;
  if (formats['application/json']) {
    body = add(add(form, 'label', 'JSON 请求体'), 'textarea');
    body.placeholder = '{}';
  }
  if (formats['multipart/form-data']) {
    upload = add(add(form, 'label', '上传剧本文件'), 'input');
    upload.type = 'file'; upload.accept = '.docx,.txt';
  }
  const run = add(form, 'button', '发送请求');
  const output = add(group, 'pre');
  const responseSpec = add(group, 'details');
  add(responseSpec, 'summary', '请求与响应定义');
  add(responseSpec, 'pre', JSON.stringify({requestBody: config.requestBody, responses: config.responses}, null, 2));
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30000);
    const query = new URLSearchParams();
    const init = {method, headers: {}, signal: controller.signal};
    let url = path;
    for (const [param, field] of parameters) {
      if (!field.value) continue;
      if (param.in === 'path') url = url.replace(`{${param.name}}`, encodeURIComponent(field.value));
      if (param.in === 'query') query.append(param.name, field.value);
      if (param.in === 'header') init.headers[param.name] = field.value;
    }
    if (upload?.files.length) {
      init.body = new FormData(); init.body.append('file', upload.files[0]);
    } else if (body && (body.value.trim() || config.requestBody.required)) {
      init.body = body.value.trim() || '{}'; init.headers['Content-Type'] = 'application/json';
    }
    run.disabled = true; output.textContent = '等待响应…';
    try {
      const response = await fetch(url + (query.size ? '?' + query : ''), init);
      const media = response.headers.get('Content-Type') || '';
      output.textContent = `${response.status} ${response.statusText}`;
      if (media.includes('text/event-stream')) {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        try {
          for (let i = 0; i < 5; i += 1) {
            const {done, value} = await reader.read();
            if (done) break;
            output.textContent += '\\n' + decoder.decode(value, {stream: true});
          }
        } finally { await reader.cancel().catch(() => {}); }
      } else if (media.includes('application/json')) {
        output.textContent += '\\n' + JSON.stringify(await response.json(), null, 2);
      } else if (media.startsWith('audio/') || media.startsWith('image/')) {
        output.textContent += `\\n${media} · ${(await response.blob()).size} 字节`;
      } else {
        output.textContent += '\\n' + (await response.text());
      }
    } catch (error) { output.textContent += '\\n' + error.message; }
    finally { clearTimeout(timer); run.disabled = false; }
  });
}
fetch('/openapi.json').then(result => result.json()).then(spec => {
  for (const [path, methods] of Object.entries(spec.paths)) {
    for (const [method, config] of Object.entries(methods)) render(path, method, config);
  }
}).catch(error => { operations.textContent = error.message; });
</script></body></html>"""


app = create_app()


@contextmanager
def _service_lock():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "service.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("这个数据目录已由另一个 Resolve ShortDrama Kit 服务使用。") from exc
        yield


@contextmanager
def _discovery(port: int):
    target = DATA_DIR / "service.json"
    info = {"service": SERVICE_NAME, "url": f"http://127.0.0.1:{port}", "port": port, "pid": os.getpid()}
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=DATA_DIR, prefix=".service-", delete=False) as temporary:
        temporary.write(json.dumps(info))
    temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(target)
        yield
    finally:
        temporary_path.unlink(missing_ok=True)
        try:
            current = json.loads(target.read_text(encoding="utf-8-sig"))
            if isinstance(current, dict) and current.get("pid") == info["pid"]:
                target.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass


def _read_launcher_pipe() -> None:
    if sys.stdin is None:
        return
    descriptor = sys.stdin.fileno()
    if os.name != "nt":
        while os.read(descriptor, 8192):
            pass
        return

    # An idle synchronous read can block a Windows model child while it opens stdin.
    # Poll the launcher's pipe so a read is only pending when bytes are available.
    import ctypes
    import msvcrt
    from ctypes import wintypes
    from time import sleep

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    read_file = kernel.ReadFile
    read_file.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD, wintypes.LPVOID]
    read_file.restype = wintypes.BOOL
    file_type = kernel.GetFileType
    file_type.argtypes, file_type.restype = [wintypes.HANDLE], wintypes.DWORD
    peek_pipe = kernel.PeekNamedPipe
    peek_pipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPDWORD]
    peek_pipe.restype = wintypes.BOOL
    handle = msvcrt.get_osfhandle(descriptor)
    is_pipe = file_type(handle) == 3  # FILE_TYPE_PIPE
    buffer = ctypes.create_string_buffer(8192)
    available = wintypes.DWORD(len(buffer))
    count = wintypes.DWORD()
    while True:
        if is_pipe:
            if not peek_pipe(handle, None, 0, None, ctypes.byref(available), None):
                return
            if not available.value:
                sleep(0.2)
                continue
        if not read_file(handle, buffer, min(len(buffer), available.value), ctypes.byref(count), None) or not count.value:
            return


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="启动 Resolve ShortDrama Kit 本机服务。")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="回环端口。使用 0 时自动分配。")
    parser.add_argument("--stop-on-stdin-close", action="store_true", help="输入管道关闭时结束服务。")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port 须在 0 到 65535 之间。")

    try:
        with _service_lock(), socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            if os.name == "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.bind(("127.0.0.1", args.port))
            listener.listen(socket.SOMAXCONN)
            port = listener.getsockname()[1]
            app.state.publishes_discovery = True
            server = uvicorn.Server(uvicorn.Config(
                app, host="127.0.0.1", port=port, proxy_headers=False, timeout_graceful_shutdown=5
            ))
            app.state.is_stopping = lambda: server.should_exit
            if args.stop_on_stdin_close:
                def await_launcher_close():
                    try:
                        _read_launcher_pipe()
                    except (OSError, ValueError):
                        pass
                    finally:
                        server.should_exit = True

                watcher = threading.Thread(target=await_launcher_close, name="launcher-exit", daemon=True)
                app.state.on_startup = watcher.start
            with _discovery(port):
                server.run(sockets=[listener])
            return 0 if server.started or server.should_exit else 1
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
