"""FastAPI 版 Web 路由层：替换原 ``http.server`` 处理器，复用 WebChannel 业务方法。

端点路径、状态码与 JSON 形状保持与旧实现一致，WebUI 无需改动；SSE 通过
``StreamingResponse`` 输出，阻塞的渠道方法统一下沉到线程池，避免占住 uvicorn
事件循环。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import queue
import re
import secrets
import time
import uuid
from collections import Counter
from typing import Any
from urllib.parse import urlencode, urlparse

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..config import ConfigError
from ..session.export import MAX_BUNDLE_BYTES, BundleError, BundleExistsError
from ..utils import credentials
from ..utils.errors import classify_exception, error_code_for_status, retryable_status
from ..utils.observability import (
    current_request_id,
    log_event,
    reset_request_id,
    set_request_id,
)
from .openai_api import (
    chunk_payload,
    completion_payload,
    error_payload,
    model_list,
    parse_chat_request,
    sse_bytes,
)

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_MAX_BODY_BYTES = 128 * 1024
_MAX_UPLOAD_BYTES = 6 * 1024 * 1024
_MAX_UPLOAD_CHARS = 2_000_000
_MAX_SESSION_BUNDLE_BYTES = MAX_BUNDLE_BYTES
_MAX_IMAGE_BYTES = 8 * 1024 * 1024
_MAX_IMAGES_PER_MESSAGE = 4
_MODE_TEMPERATURES = {
    "creative": 1.1,
    "balanced": 0.7,
    "expert": 0.2,
}
_SSE_PING_SECONDS = 15.0
logger = logging.getLogger(__name__)
_HTTP_COUNTERS: Counter[tuple[str, int]] = Counter()
_HTTP_DURATION_SUM = 0.0
_HTTP_DURATION_COUNT = 0
_HISTORY_TIMEOUT = 5.0
_API_TURN_TIMEOUT = 600.0
_SETUP_TIMEOUT = 40.0
_KNOWLEDGE_TIMEOUT = 120.0

_SECURITY_HEADERS = {
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
}


def _json(payload: dict, status: int = 200) -> JSONResponse:
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    request_id = current_request_id()
    if request_id:
        headers["X-Request-ID"] = request_id
    return JSONResponse(payload, status_code=status, headers=headers)


def _error(
    status: int,
    message: str,
    *,
    code: str | None = None,
    retryable: bool | None = None,
) -> JSONResponse:
    request_id = current_request_id()
    payload = {
        "error": message,
        "code": code or error_code_for_status(status),
        "retryable": retryable_status(status) if retryable is None else retryable,
        "request_id": request_id or None,
    }
    response = _json(payload, status)
    if payload["retryable"] and status in {429, 503, 504}:
        response.headers["Retry-After"] = "1"
    log_event(
        logger,
        "http.error.response",
        level=logging.WARNING if status < 500 else logging.ERROR,
        status=status,
        code=payload["code"],
        retryable=payload["retryable"],
    )
    return response


def _html(body: bytes) -> HTMLResponse:
    return HTMLResponse(
        content=body,
        headers={"Cache-Control": "no-store", **_SECURITY_HEADERS},
    )


def _valid_session(value: Any) -> str | None:
    return value if isinstance(value, str) and _SESSION_RE.match(value) else None


async def _read_json(
    request: Request, *, limit: int = _MAX_BODY_BYTES, allow_empty: bool = False
) -> dict | JSONResponse:
    """读取并校验 JSON 请求体；失败直接返回响应对象。"""
    raw_length = request.headers.get("content-length")
    try:
        length = int(raw_length or 0)
    except ValueError:
        return _error(400, "Content-Length 不合法")
    if length <= 0:
        if allow_empty:
            return {}
        return _error(400, "请求体为空")
    if length > limit:
        return _error(413, "请求体过大")
    try:
        body = await request.body()
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _error(400, "请求体必须是 UTF-8 JSON")
    if not isinstance(payload, dict):
        return _error(400, "请求体必须是 JSON 对象")
    return payload


def create_app(channel: Any) -> FastAPI:
    """为一个 WebChannel 实例构建 FastAPI 应用。"""
    from .web import _PROVIDER_TEMPLATES

    app = FastAPI(
        title="mini_agent web",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    async def _on_agent_loop(coro, timeout: float):
        loop = channel._loop
        if loop is None or loop.is_closed():
            raise RuntimeError("服务尚未启动")
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return await asyncio.to_thread(future.result, timeout)

    async def _call(func, *args, **kwargs):
        return await asyncio.to_thread(func, *args, **kwargs)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        log_event(
            logger,
            "http.validation_error",
            level=logging.WARNING,
            method=request.method,
            path=request.url.path,
        )
        return _error(422, "请求参数校验失败", code="validation_error", retryable=False)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        if exc.status_code == 404:
            return _error(404, "接口不存在")
        if exc.status_code == 405:
            return _error(405, "方法不允许")
        return _error(exc.status_code, str(exc.detail))

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception):
        spec = classify_exception(exc)
        log_event(
            logger,
            "http.error",
            level=logging.ERROR,
            method=request.method,
            path=request.url.path,
            code=spec.code,
            status=spec.status,
        )
        logger.exception("未处理的 HTTP 异常: %s", exc)
        return _error(spec.status, spec.message, code=spec.code, retryable=spec.retryable)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or ""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", request_id):
            request_id = uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        set_request_id(request_id)
        started = time.perf_counter()
        log_event(
            logger,
            "http.request.start",
            method=request.method,
            path=request.url.path,
        )
        remote = request.client.host if request.client is not None else ""
        raw_host = request.headers.get("host") or ""
        hostname = (urlparse(f"//{raw_host}").hostname or "").lower()
        if not channel.allow_remote:
            if remote not in _LOOPBACK_HOSTS:
                return _error(403, "只允许本机访问")
            if hostname and hostname not in _LOOPBACK_HOSTS:
                return _error(403, "Host 不在允许范围内")
            origin = request.headers.get("origin")
            if origin:
                parsed = urlparse(origin)
                if parsed.scheme != "http" or parsed.hostname not in _LOOPBACK_HOSTS:
                    return _error(403, "Origin 不在允许范围内")
        else:
            public_hosts = set(channel.public_hosts)
            if public_hosts and hostname and hostname not in public_hosts:
                if hostname not in _LOOPBACK_HOSTS:
                    return _error(403, "Host 不在 web_public_hosts 中")
            origin = request.headers.get("origin")
            if origin:
                parsed = urlparse(origin)
                origin_host = (parsed.hostname or "").lower()
                if origin_host not in _LOOPBACK_HOSTS and origin_host != hostname:
                    if origin_host not in public_hosts:
                        return _error(403, "Origin 不在允许范围内")

        token = channel.auth_token
        auth_exempt = request.url.path in ("/healthz", "/readyz", "/favicon.ico")
        if token and not auth_exempt and not request.url.path.startswith("/v1/"):
            supplied = ""
            auth_header = request.headers.get("authorization") or ""
            if auth_header.lower().startswith("bearer "):
                supplied = auth_header[7:].strip()
            if not supplied:
                supplied = request.cookies.get("mini_agent_web", "")
            if not supplied:
                query_token = request.query_params.get("token") or ""
                if query_token and request.method == "GET":
                    if secrets.compare_digest(query_token, token):
                        params = [
                            (key, value)
                            for key, value in request.query_params.multi_items()
                            if key != "token"
                        ]
                        target = request.url.path
                        if params:
                            target += "?" + urlencode(params)
                        response = RedirectResponse(target, status_code=302)
                        response.set_cookie(
                            "mini_agent_web",
                            token,
                            max_age=7 * 24 * 3600,
                            httponly=True,
                            samesite="lax",
                            secure=request.url.scheme == "https",
                            path="/",
                        )
                        return response
                return _error(
                    401,
                    "缺少访问令牌：请使用带 ?token=... 的链接打开一次以写入 cookie",
                )
            if not secrets.compare_digest(supplied, token):
                return _error(401, "访问令牌无效")
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        duration = (time.perf_counter() - started) * 1000
        _HTTP_COUNTERS[(request.method, response.status_code)] += 1
        global _HTTP_DURATION_SUM, _HTTP_DURATION_COUNT
        _HTTP_DURATION_SUM += duration
        _HTTP_DURATION_COUNT += 1
        log_event(
            logger,
            "http.request.end",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round(duration, 1),
        )
        return response

    # ------------------------------------------------------------------
    # 静态页与健康检查
    # ------------------------------------------------------------------
    @app.get("/")
    @app.get("/index.html")
    async def index():
        if not channel.ready:
            return RedirectResponse("/setup", status_code=302)
        return _html(channel.index_bytes)

    @app.get("/setup")
    async def setup_page():
        body = channel.setup_bytes
        if not body:
            return _error(503, "设置页未加载")
        return _html(body)

    @app.get("/healthz")
    async def healthz():
        return _json({"ok": True, "service": "mini_agent"})

    @app.get("/readyz")
    async def readyz():
        data = channel._readiness()
        ok = bool(data.get("ready"))
        return _json({"ok": ok, **data}, 200 if ok else 503)

    @app.get("/favicon.ico")
    async def favicon():
        return Response(status_code=204)

    @app.get("/metrics")
    async def metrics():
        """最小 Prometheus 文本指标；只暴露低基数计数，不暴露会话内容。"""
        lines: list[str] = []
        for (method, status), value in sorted(_HTTP_COUNTERS.items()):
            lines.append(
                f'mini_agent_http_requests_total{{method="{method}",status="{status}"}} {value}'
            )
        lines.append(
            f"mini_agent_http_request_duration_seconds_sum {_HTTP_DURATION_SUM / 1000:.6f}"
        )
        lines.append(
            f"mini_agent_http_request_duration_seconds_count {_HTTP_DURATION_COUNT}"
        )
        try:
            status = await _call(channel.status)
            stats = status.get("stats", {}) if isinstance(status, dict) else {}
            for key in ("turns_total", "turns_failed", "tool_calls_total", "tokens_total"):
                lines.append(f"mini_agent_{key} {int(stats.get(key, 0) or 0)}")
            lines.append(
                f"mini_agent_active_sessions {int(status.get('active_sessions', 0) or 0)}"
            )
        except Exception:
            logger.exception("读取 metrics 状态失败")
        return Response("\n".join(lines) + "\n", media_type="text/plain")

    # ------------------------------------------------------------------
    # 只读 API
    # ------------------------------------------------------------------
    @app.get("/api/status")
    async def api_status():
        return _json(channel.status())

    @app.get("/api/config")
    async def api_config():
        return _json(channel.config_overview())

    @app.get("/api/setup")
    async def api_setup():
        data = channel._readiness()
        payload = dict(data)
        payload.update(
            {
                "setup_required": not bool(data.get("ready")),
                "setup_token_required": bool(channel.setup_token),
                "providers": _PROVIDER_TEMPLATES,
                "keyring_available": credentials.keyring_available(),
            }
        )
        return _json(payload)

    @app.get("/api/history")
    async def api_history(session: str = ""):
        if _valid_session(session) is None:
            return _error(400, "session 必须是 1-64 位字母、数字、下划线或连字符")
        try:
            messages = await _call(channel.history, session)
        except TimeoutError:
            return _error(503, "读取会话历史超时，请稍后重试")
        return _json({"session": session, "messages": messages})

    @app.get("/api/memory")
    async def api_memory(session: str = ""):
        if _valid_session(session) is None:
            return _error(400, "session 必须是 1-64 位字母、数字、下划线或连字符")
        entries = channel.memory_entries(session)
        user_entries = channel.user_memory_entries(session)
        return _json(
            {
                "session": session,
                "enabled": entries is not None,
                "entries": entries or [],
                "user_entries": user_entries or [],
            }
        )

    @app.post("/api/memory/delete")
    async def api_memory_delete(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        session = payload.get("session")
        entry_id = payload.get("entry_id")
        scope = payload.get("scope", "session")
        if _valid_session(session) is None:
            return _error(400, "session 不合法")
        if (
            not isinstance(entry_id, str)
            or not entry_id.strip()
            or len(entry_id) > 128
            or any(ch.isspace() for ch in entry_id)
        ):
            return _error(400, "entry_id 不合法")
        if scope not in ("session", "user"):
            return _error(400, "scope 必须是 session 或 user")
        removed = await _call(channel.delete_memory, session, entry_id.strip(), scope)
        if not removed:
            return _error(404, "记忆不存在或已删除")
        return _json({"ok": True, "entry_id": entry_id})

    @app.post("/api/memory/clear")
    async def api_memory_clear(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        session = payload.get("session")
        scope = payload.get("scope", "session")
        if _valid_session(session) is None:
            return _error(400, "session 不合法")
        if scope not in ("session", "user", "all"):
            return _error(400, "scope 必须是 session / user / all")
        removed = await _call(channel.clear_memory, session, scope)
        return _json({"ok": True, "removed": removed, "scope": scope})

    @app.post("/api/memory/cleanup")
    async def api_memory_cleanup(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        session = payload.get("session")
        scope = payload.get("scope", "all")
        if _valid_session(session) is None:
            return _error(400, "session 不合法")
        if scope not in ("session", "user", "all"):
            return _error(400, "scope 必须是 session / user / all")
        result = await _call(channel.cleanup_memory, session, scope)
        return _json(result)

    @app.get("/api/todos")
    async def api_todos(session: str = ""):
        if _valid_session(session) is None:
            return _error(400, "session 必须是 1-64 位字母、数字、下划线或连字符")
        items = channel.todo_items(session)
        return _json(
            {"session": session, "enabled": items is not None, "items": items or []}
        )

    @app.get("/api/tasks")
    async def api_tasks(session: str = ""):
        if _valid_session(session) is None:
            return _error(400, "session 必须是 1-64 位字母、数字、下划线或连字符")
        try:
            tasks = await _call(channel.tasks, session)
        except TimeoutError:
            return _error(503, "读取后台任务超时，请稍后重试")
        return _json(
            {
                "session": session,
                "enabled": channel.subagents_enabled(),
                "tasks": tasks,
            }
        )

    @app.get("/api/workspaces")
    async def api_workspaces():
        try:
            data = await _call(channel.workspace_overview)
        except TimeoutError:
            return _error(503, "读取工作区超时，请稍后重试")
        return _json(data)

    @app.post("/api/workspaces")
    async def api_workspace_create(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > 40:
            return _error(400, "工作区名称必须是 1-40 个字符")
        try:
            result = await _call(channel.create_workspace, name.strip())
        except ValueError as exc:
            return _error(400, str(exc))
        except RuntimeError as exc:
            return _error(503, str(exc))
        except TimeoutError:
            return _error(504, "创建工作区超时")
        return _json(result)

    @app.post("/api/workspaces/rename")
    async def api_workspace_rename(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        workspace = payload.get("workspace")
        name = payload.get("name")
        if _valid_session(workspace) is None:
            return _error(400, "workspace 不合法")
        if not isinstance(name, str) or not name.strip() or len(name) > 40:
            return _error(400, "工作区名称必须是 1-40 个字符")
        try:
            result = await _call(channel.rename_workspace, workspace, name.strip())
        except ValueError as exc:
            return _error(400, str(exc))
        except RuntimeError as exc:
            return _error(503, str(exc))
        except TimeoutError:
            return _error(504, "重命名工作区超时")
        return _json(result)

    @app.post("/api/workspaces/delete")
    async def api_workspace_delete(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        workspace = payload.get("workspace")
        confirm_name = payload.get("confirm_name")
        if _valid_session(workspace) is None:
            return _error(400, "workspace 不合法")
        if not isinstance(confirm_name, str) or not confirm_name.strip():
            return _error(400, "需要二次确认工作区名称")
        overview = await _call(channel.workspace_overview)
        target = next(
            (
                item
                for item in overview.get("workspaces", [])
                if item.get("id") == workspace
            ),
            None,
        )
        if target is None:
            return _error(400, "工作区不存在")
        if confirm_name.strip() != target.get("name"):
            return _error(400, "确认名称与工作区名称不一致")
        try:
            result = await _call(channel.delete_workspace, workspace)
        except ValueError as exc:
            return _error(400, str(exc))
        except RuntimeError as exc:
            return _error(409, str(exc))
        except TimeoutError:
            return _error(504, "删除工作区超时")
        return _json(result)

    @app.post("/api/session/workspace")
    async def api_session_workspace(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        session = payload.get("session")
        workspace = payload.get("workspace")
        if _valid_session(session) is None:
            return _error(400, "session 不合法")
        if _valid_session(workspace) is None:
            return _error(400, "workspace 不合法")
        try:
            result = await _call(channel.move_session, session, workspace)
        except ValueError as exc:
            return _error(400, str(exc))
        except RuntimeError as exc:
            return _error(503, str(exc))
        except TimeoutError:
            return _error(504, "移动会话超时")
        return _json(result)

    @app.get("/api/sessions")
    async def api_sessions():
        try:
            items = await _call(channel.list_sessions)
        except TimeoutError:
            return _error(503, "读取会话列表超时，请稍后重试")
        return _json({"sessions": items})

    @app.get("/api/runs")
    async def api_runs(session: str = "", limit: int = 20):
        if session and _valid_session(session) is None:
            return _error(400, "session 必须是 1-64 位字母、数字、下划线或连字符")
        limit = max(1, min(int(limit), 100))
        return _json(
            {"session": session, "runs": channel.runs(session or None, limit)}
        )

    @app.get("/api/metrics")
    async def api_metrics():
        return _json(channel.metrics())

    @app.get("/api/knowledge")
    async def api_knowledge():
        return _json(channel.knowledge_overview())

    @app.get("/api/session/export")
    async def api_session_export(session: str = ""):
        if _valid_session(session) is None:
            return _error(400, "session 必须是 1-64 位字母、数字、下划线或连字符")
        try:
            bundle = await _call(channel.export_session, session)
        except ValueError as exc:
            return _error(400, str(exc))
        except TimeoutError:
            return _error(503, "导出会话超时，请稍后重试")
        body = json.dumps(bundle, ensure_ascii=False, indent=2).encode("utf-8")
        return Response(
            content=body,
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{session}-bundle.json"',
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/uploads/{upload_id}")
    async def api_upload_get(upload_id: str):
        try:
            path = channel.image_upload_path(upload_id)
        except (ValueError, FileNotFoundError):
            return _error(404, "图片不存在")
        data = path.read_bytes()
        mime = _IMAGE_MIME.get(path.suffix.lower(), "application/octet-stream")
        return Response(
            content=data,
            media_type=mime,
            headers={
                "Cache-Control": "private, max-age=3600",
                "X-Content-Type-Options": "nosniff",
            },
        )

    # ------------------------------------------------------------------
    # SSE：会话事件流
    # ------------------------------------------------------------------
    @app.get("/api/stream")
    async def api_stream(session: str = ""):
        if _valid_session(session) is None:
            return _error(400, "session 必须是 1-64 位字母、数字、下划线或连字符")
        stream = channel.subscribe(session)
        if stream is None:
            return _error(429, "同时打开的前端窗口过多")

        async def events():
            try:
                yield b"retry: 2000\n\n"
                yield (
                    "data: "
                    + json.dumps({"type": "ready", "session": session}, ensure_ascii=False)
                    + "\n\n"
                ).encode("utf-8")
                while not channel.stopping:
                    try:
                        event = await asyncio.to_thread(
                            stream.get, timeout=_SSE_PING_SECONDS
                        )
                    except queue.Empty:
                        yield b": ping\n\n"
                        continue
                    if event is None:
                        break
                    yield (
                        "data: "
                        + json.dumps(event, ensure_ascii=False)
                        + "\n\n"
                    ).encode("utf-8")
            finally:
                channel.unsubscribe(session, stream)

        return StreamingResponse(
            events(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "X-Content-Type-Options": "nosniff",
                "Connection": "close",
            },
        )

    # ------------------------------------------------------------------
    # 写入 API
    # ------------------------------------------------------------------
    @app.post("/api/message")
    async def api_message(request: Request):
        if not channel.ready:
            return _json(
                {"error": "尚未完成配置，请先在设置页完成配置", "setup": "/setup"},
                409,
            )
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        session = payload.get("session")
        text = payload.get("text")
        images_payload = payload.get("images") or []
        if _valid_session(session) is None:
            return _error(400, "session 必须是 1-64 位字母、数字、下划线或连字符")
        if (
            not isinstance(images_payload, list)
            or len(images_payload) > _MAX_IMAGES_PER_MESSAGE
        ):
            return _error(
                400, f"images 必须是不超过 {_MAX_IMAGES_PER_MESSAGE} 个的数组"
            )
        image_paths: list[str] = []
        for item in images_payload:
            try:
                image_paths.append(str(channel.image_upload_path(item)))
            except (ValueError, FileNotFoundError):
                return _error(400, "图片引用无效或已过期")
        if not isinstance(text, str):
            text = ""
        if not text.strip() and not image_paths:
            return _error(400, "消息不能为空")
        if not text.strip():
            text = "请查看这张图片。"
        if len(text) > channel.max_input_chars:
            return _error(
                413,
                f"消息过长：{len(text)} 字符，上限 {channel.max_input_chars} 字符",
            )
        workspace = payload.get("workspace")
        if workspace is not None and not _valid_session(workspace):
            return _error(400, "workspace 不合法")
        mode = payload.get("mode")
        raw_temperature = payload.get("temperature")
        temperature = None
        if raw_temperature is not None:
            if isinstance(raw_temperature, bool) or not isinstance(
                raw_temperature, (int, float)
            ):
                return _error(400, "temperature 必须是数字")
            temperature = float(raw_temperature)
            if not 0 <= temperature <= 2:
                return _error(400, "temperature 必须在 0..2 之间")
        elif mode is not None:
            if mode not in _MODE_TEMPERATURES:
                return _error(400, "mode 必须是 creative / balanced / expert")
            temperature = _MODE_TEMPERATURES[mode]
        try:
            await _call(
                lambda: channel.publish(
                    session,
                    text,
                    images=image_paths,
                    temperature=temperature,
                    workspace=workspace,
                    request_id=current_request_id(),
                )
            )
        except TimeoutError:
            return _error(429, "服务繁忙，请稍后重试")
        except RuntimeError as exc:
            return _error(503, str(exc))
        return _json({"ok": True, "session": session}, 202)

    @app.post("/api/stop")
    async def api_stop(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        session = payload.get("session")
        if _valid_session(session) is None:
            return _error(400, "session 不合法")
        try:
            stopped = await _on_agent_loop(channel.stop_generation(session), 10.0)
        except TimeoutError:
            return _error(504, "停止生成超时，请稍后重试")
        except RuntimeError as exc:
            return _error(503, str(exc))
        return _json({"ok": True, "stopped": stopped})

    @app.post("/api/quit")
    async def api_quit(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        if payload.get("confirm") is not True:
            return _error(400, "退出需要显式确认")
        if not channel.request_quit():
            return _error(501, "当前启动方式不支持从界面退出，请回到终端按 Ctrl+C")
        return _json({"ok": True, "message": "服务正在退出"})

    @app.post("/api/approval")
    async def api_approval(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        approval_id = payload.get("approval_id")
        approved = payload.get("approved")
        if (
            not isinstance(approval_id, str)
            or not _SESSION_RE.match(approval_id)
            or not isinstance(approved, bool)
        ):
            return _error(400, "approval_id 或 approved 不合法")
        try:
            resolved = await _call(channel.resolve_approval, approval_id, approved)
        except TimeoutError:
            return _error(504, "确认结果提交超时")
        return _json({"ok": resolved})

    @app.post("/api/interaction")
    async def api_interaction(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        request_id = payload.get("request_id")
        status = payload.get("status")
        if (
            not isinstance(request_id, str)
            or not _SESSION_RE.match(request_id)
            or status not in ("approved", "denied", "selected", "cancelled")
        ):
            return _error(400, "request_id 或 status 不合法")
        data = {
            "status": status,
            "selected": payload.get("selected"),
            "text": payload.get("text"),
            "remember": payload.get("remember", "once"),
        }
        try:
            resolved = await _call(channel.resolve_interaction, request_id, data)
        except TimeoutError:
            return _error(504, "交互结果提交超时")
        return _json({"ok": resolved})

    @app.post("/api/session/delete")
    async def api_session_delete(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        session = payload.get("session")
        if _valid_session(session) is None:
            return _error(400, "session 不合法")
        try:
            result = await _on_agent_loop(channel.delete_session(session), 20.0)
        except TimeoutError:
            return _error(504, "删除会话超时")
        except RuntimeError as exc:
            return _error(503, str(exc))
        return _json(result)

    @app.post("/api/session/import")
    async def api_session_import(request: Request):
        payload = await _read_json(request, limit=_MAX_SESSION_BUNDLE_BYTES)
        if isinstance(payload, JSONResponse):
            return payload
        session = payload.get("session")
        bundle = payload.get("bundle")
        overwrite = payload.get("overwrite", False)
        if _valid_session(session) is None:
            return _error(400, "session 不合法")
        if not isinstance(bundle, dict):
            return _error(400, "bundle 必须是 JSON 对象")
        if not isinstance(overwrite, bool):
            return _error(400, "overwrite 必须是布尔值")
        try:
            result = await _call(
                channel.import_session, session, bundle, overwrite=overwrite
            )
        except BundleExistsError as exc:
            return _error(409, str(exc))
        except (BundleError, ValueError) as exc:
            return _error(400, str(exc))
        except TimeoutError:
            return _error(504, "导入会话超时，请稍后重试")
        return _json(result)

    @app.post("/api/tasks/cancel")
    async def api_task_cancel(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        task_id = payload.get("task_id")
        if (
            not isinstance(task_id, str)
            or not _SESSION_RE.match(task_id)
            or len(task_id) > 64
        ):
            return _error(400, "task_id 不合法")
        try:
            cancelled = await _call(channel.cancel_task, task_id)
        except TimeoutError:
            return _error(504, "取消任务超时，请稍后重试")
        return _json({"ok": cancelled, "task_id": task_id})

    @app.post("/api/upload")
    async def api_upload(request: Request):
        payload = await _read_json(request, limit=_MAX_IMAGE_BYTES * 2)
        if isinstance(payload, JSONResponse):
            return payload
        filename = payload.get("filename")
        encoded = payload.get("data")
        if (
            not isinstance(filename, str)
            or not filename.strip()
            or len(filename) > 200
        ):
            return _error(400, "filename 不合法")
        if not isinstance(encoded, str) or not encoded.strip():
            return _error(400, "data 必须是非空 base64 字符串")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            return _error(400, "data 不是合法的 base64")
        if len(data) > _MAX_IMAGE_BYTES:
            return _error(413, f"图片超过 {_MAX_IMAGE_BYTES // (1024 * 1024)} MB 上限")
        try:
            result = await _call(channel.save_image_upload, filename, data)
        except ValueError as exc:
            return _error(400, str(exc))
        return _json(result)

    # ------------------------------------------------------------------
    # 知识库写操作
    # ------------------------------------------------------------------
    @app.post("/api/knowledge/import")
    async def api_knowledge_import(request: Request):
        payload = await _read_json(request, limit=_MAX_UPLOAD_BYTES)
        if isinstance(payload, JSONResponse):
            return payload
        name = payload.get("name")
        content = payload.get("content")
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 200
            or os.path.basename(name) != name
            or "\x00" in name
            or name in (".", "..")
        ):
            return _error(400, "文档名必须是 1-200 字符的纯文件名")
        if not isinstance(content, str) or not content.strip():
            return _error(400, "文档内容不能为空")
        if len(content) > _MAX_UPLOAD_CHARS:
            return _error(413, f"文档过长：上限 {_MAX_UPLOAD_CHARS} 字符")
        if "\x00" in content[:4096]:
            return _error(400, "文档看起来是二进制内容")
        try:
            result = await _call(
                channel.run_knowledge_action,
                "import",
                {"name": name.strip(), "content": content},
            )
        except ValueError as exc:
            return _error(400, str(exc))
        except RuntimeError as exc:
            return _error(503, str(exc))
        except TimeoutError:
            return _error(504, "文档摄入超时，请稍后重试")
        return _json(result)

    @app.post("/api/knowledge/delete")
    async def api_knowledge_delete(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        source = payload.get("source")
        if not isinstance(source, str) or not source.strip() or len(source) > 200:
            return _error(400, "source 必须是 1-200 个字符")
        try:
            result = await _call(
                channel.run_knowledge_action, "delete", {"source": source.strip()}
            )
        except RuntimeError as exc:
            return _error(503, str(exc))
        except TimeoutError:
            return _error(504, "删除文档超时")
        return _json(result)

    @app.post("/api/knowledge/reindex")
    async def api_knowledge_reindex(request: Request):
        payload = await _read_json(request, allow_empty=True)
        if isinstance(payload, JSONResponse):
            return payload
        try:
            result = await _call(channel.run_knowledge_action, "reindex", {})
        except RuntimeError as exc:
            return _error(503, str(exc))
        except TimeoutError:
            return _error(504, "重建索引超时")
        return _json(result)

    # ------------------------------------------------------------------
    # 配置与首启设置
    # ------------------------------------------------------------------
    @app.post("/api/model")
    async def api_model(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        model = payload.get("model")
        api_base = payload.get("api_base")
        api_key = payload.get("api_key")
        if not isinstance(model, str) or not model.strip() or len(model) > 200:
            return _error(400, "模型名必须是 1-200 个字符")
        if (
            not isinstance(api_base, str)
            or not api_base.strip()
            or len(api_base) > 2048
        ):
            return _error(400, "端点地址必须是 1-2048 个字符的 http(s) 地址")
        if api_key is not None and (
            not isinstance(api_key, str) or len(api_key) > 8192
        ):
            return _error(400, "API 密钥格式不合法")
        try:
            result = await _call(
                channel.run_setup_action,
                "save",
                {
                    "model": model.strip(),
                    "api_base": api_base.strip(),
                    "api_key": api_key,
                },
            )
        except ConfigError as exc:
            return _error(400, str(exc))
        except credentials.CredentialsError as exc:
            return _error(400, str(exc))
        except TimeoutError:
            return _error(504, "保存模型连接超时")
        except RuntimeError as exc:
            return _error(503, str(exc))
        except Exception:  # noqa: BLE001
            import logging

            logging.getLogger(__name__).exception("保存模型连接失败")
            return _error(500, "服务器内部错误")
        return _json(result)

    @app.post("/api/config")
    async def api_config_post(request: Request):
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        try:
            result = await _call(channel.run_config_action, payload)
        except (ConfigError, ValueError) as exc:
            return _error(400, str(exc))
        except RuntimeError as exc:
            return _error(503, str(exc))
        except TimeoutError:
            return _error(504, "应用配置超时，请稍后重试")
        except Exception:  # noqa: BLE001
            import logging

            logging.getLogger(__name__).exception("应用运行时配置失败")
            return _error(500, "服务器内部错误")
        return _json(result)

    async def _setup_post(request: Request, kind: str) -> JSONResponse:
        readiness = channel._readiness()
        if kind == "save" and readiness.get("ready"):
            return _error(409, "配置已完成，设置接口已关闭")
        expected = channel.setup_token
        if not expected:
            return _error(503, "设置接口未启用，请重启后使用终端打印的设置链接")
        provided = request.headers.get("x-setup-token") or ""
        if not secrets.compare_digest(provided, expected):
            return _error(403, "设置令牌无效或已失效，请使用启动时打印的设置链接")
        payload = await _read_json(request)
        if isinstance(payload, JSONResponse):
            return payload
        model = payload.get("model")
        api_base = payload.get("api_base")
        api_key = payload.get("api_key")
        if not isinstance(model, str) or not model.strip() or len(model) > 200:
            return _error(400, "模型名必须是 1-200 个字符")
        if (
            not isinstance(api_base, str)
            or not api_base.strip()
            or len(api_base) > 2048
        ):
            return _error(400, "端点地址必须是 1-2048 个字符的 http(s) 地址")
        if api_key is not None and (
            not isinstance(api_key, str) or len(api_key) > 8192
        ):
            return _error(400, "API 密钥格式不合法")
        data = {
            "model": model.strip(),
            "api_base": api_base.strip(),
            "api_key": api_key,
        }
        try:
            result = await _call(channel.run_setup_action, kind, data)
        except ConfigError as exc:
            return _error(400, str(exc))
        except credentials.CredentialsError as exc:
            return _error(400, str(exc))
        except TimeoutError:
            return _error(504, "操作超时，请重试")
        except RuntimeError as exc:
            return _error(503, str(exc))
        except Exception:  # noqa: BLE001
            import logging

            logging.getLogger(__name__).exception("设置请求失败")
            return _error(500, "服务器内部错误")
        if kind == "save" and result.get("ok"):
            channel.invalidate_setup_token()
        return _json(result)

    @app.post("/api/setup")
    async def api_setup_save(request: Request):
        return await _setup_post(request, "save")

    @app.post("/api/setup/test")
    async def api_setup_test(request: Request):
        return await _setup_post(request, "test")

    # ------------------------------------------------------------------
    # OpenAI 兼容 API
    # ------------------------------------------------------------------
    def _api_authorized(request: Request) -> bool:
        token = channel.api_token
        if not token:
            return True
        provided = request.headers.get("authorization") or ""
        return secrets.compare_digest(provided, f"Bearer {token}")

    @app.get("/v1/models")
    async def v1_models(request: Request):
        if not _api_authorized(request):
            return _json(error_payload("无效的 bearer token", code="unauthorized"), 401)
        model = getattr(channel, "_model", "") or "mini-agent"
        return _json(model_list(model))

    @app.post("/v1/chat/completions")
    async def v1_chat(request: Request):
        if not _api_authorized(request):
            return _json(error_payload("无效的 bearer token", code="unauthorized"), 401)
        payload = await _read_json(request, limit=1024 * 1024)
        if isinstance(payload, JSONResponse):
            return payload
        try:
            params = parse_chat_request(payload)
        except ValueError as exc:
            return _json(error_payload(str(exc)), 400)
        model = params.model or getattr(channel, "_model", "") or "mini-agent"
        loop = channel._loop
        if loop is None or loop.is_closed():
            return _json(
                error_payload("服务尚未启动", code="service_unavailable"), 503
            )

        if not params.stream:
            try:
                outbound = await _on_agent_loop(
                    channel.api_chat(params.text, params.user), _API_TURN_TIMEOUT
                )
            except TimeoutError:
                return _json(error_payload("模型响应超时", code="timeout"), 504)
            except Exception as exc:  # noqa: BLE001
                import logging

                logging.getLogger(__name__).exception("OpenAI API 回合失败")
                return _json(
                    error_payload(f"{type(exc).__name__}: {exc}", code="internal_error"),
                    500,
                )
            if outbound.retryable:
                return _json(
                    error_payload(outbound.text or "请求被限流", code="rate_limited"), 429
                )
            if outbound.error:
                return _json(error_payload(outbound.error, code="internal_error"), 500)
            return _json(
                completion_payload(
                    model, outbound.text or "", outbound.usage, session=params.user
                )
            )

        events: queue.Queue = queue.Queue()

        async def push(delta: str) -> None:
            if delta:
                events.put(("delta", delta))

        async def run_stream() -> None:
            try:
                outbound = await channel.api_chat(
                    params.text, params.user, on_delta=push
                )
                events.put(("done", outbound))
            except Exception as exc:  # noqa: BLE001
                events.put(("error", exc))
            finally:
                events.put(("end", None))

        asyncio.run_coroutine_threadsafe(run_stream(), loop)

        async def chunks():
            first = True
            finished = False
            while True:
                try:
                    kind, value = await asyncio.to_thread(
                        events.get, timeout=_API_TURN_TIMEOUT
                    )
                except queue.Empty:
                    break
                if kind == "end":
                    break
                if kind == "delta":
                    delta = (
                        {"role": "assistant", "content": value}
                        if first
                        else {"content": value}
                    )
                    first = False
                    yield sse_bytes(
                        chunk_payload(model, delta=delta, session=params.user)
                    )
                elif kind == "done":
                    outbound = value
                    if outbound.retryable:
                        yield sse_bytes(
                            error_payload(
                                outbound.text or "请求被限流", code="rate_limited"
                            )
                        )
                    elif outbound.error:
                        yield sse_bytes(
                            error_payload(outbound.error, code="internal_error")
                        )
                    else:
                        if first:
                            yield sse_bytes(
                                chunk_payload(
                                    model,
                                    delta={
                                        "role": "assistant",
                                        "content": outbound.text or "",
                                    },
                                    session=params.user,
                                )
                            )
                        yield sse_bytes(
                            chunk_payload(
                                model,
                                delta={},
                                finish_reason="stop",
                                session=params.user,
                            )
                        )
                    yield b"data: [DONE]\n\n"
                    finished = True
                elif kind == "error":
                    yield sse_bytes(
                        error_payload(
                            f"{type(value).__name__}: {value}", code="internal_error"
                        )
                    )
                    yield b"data: [DONE]\n\n"
                    finished = True
            if not finished:
                yield b"data: [DONE]\n\n"

        return StreamingResponse(
            chunks(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app