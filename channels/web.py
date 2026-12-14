"""Web 渠道：内置单页聊天前端（FastAPI + SSE），业务逻辑与传输层分离。

它和 CLI/Echo 一样只是总线的一个"进出口"：浏览器 POST 消息 ->
``publish_inbound``；Agent 的流式增量与最终回复 -> SSE。会话键固定为
``web:<session>``，与 CLI 的 ``cli:local``、Echo 的 ``echo:peer:*`` 完全隔离。

本模块只保留渠道业务能力（会话、记忆、清单、知识库、审批、任务、导出、
上传与 OpenAI 兼容会话）；HTTP 路由在 :mod:`mini_agent.channels.web_app`，
由 FastAPI + uvicorn 承载。路径与响应形状见 ``web_app.create_app``。

安全边界（刻意保持最小）：

- 只监听回环地址，且校验 Host / Origin，降低 DNS rebinding 风险；
- 没有登录与鉴权。对外提供服务必须由反向代理补上认证与 TLS；
- 页面内容全部经 HTML 转义后再渲染，不执行模型输出里的原始标签；
- 请求体大小、会话 ID、同时打开的流数量都有上限。

设置接口的安全约束：令牌由启动时生成的随机串提供，经 URL fragment 交给页面
（不出现在访问日志里），POST 时放在 ``X-Setup-Token`` 头；保存成功后立即失效；
密钥不回显、不写日志、不进配置。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import queue
import re
import secrets
import threading
import time
from pathlib import Path

from ..bus import InboundMessage, MessageBus, OutboundMessage
from ..session.export import (
    BundleExistsError,
    build_bundle,
    decode_messages,
    validate_bundle,
)
from ..agent.tools.policy import workspace_root
from .base import Channel

logger = logging.getLogger(__name__)

_MAX_IMAGE_BYTES = 8 * 1024 * 1024
_UPLOAD_DIRNAME = ".mini_agent_uploads"
_UPLOAD_ID_RE = re.compile(r"^[a-f0-9]{24}\.(png|jpe?g|gif|webp)$")
_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_MAX_UPLOAD_BYTES = 6 * 1024 * 1024
# 超限请求体最多丢弃到这个大小；再大就直接断开，避免被 Content-Length 拖住。
_MAX_APPROVAL_ARGS_CHARS = 4_000
_MAX_EVENT_BACKLOG = 512
_MAX_STREAMS = 64
_MAX_PANEL_ITEMS = 200
_HISTORY_TIMEOUT = 5.0
_PUBLISH_TIMEOUT = 5.0
_SETUP_TIMEOUT = 40.0
_KNOWLEDGE_TIMEOUT = 120.0
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
_WEBUI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui")
_INDEX_FILE = os.path.join(_WEBUI_DIR, "index.html")
_SETUP_FILE = os.path.join(_WEBUI_DIR, "setup.html")

# 首启向导里的服务商模板；只是预填表单，用户仍可改成任意兼容端点。
_PROVIDER_TEMPLATES = [
    {
        "id": "dashscope",
        "label": "阿里云百炼 / DashScope",
        "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "models": ["qwen-plus", "qwen-max", "qwen-turbo"],
        "key_url": "https://bailian.console.aliyun.com/",
        "key_hint": "DashScope API-KEY（sk- 开头）",
    },
    {
        "id": "openai",
        "label": "OpenAI",
        "api_base": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini", "gpt-4o"],
        "key_url": "https://platform.openai.com/api-keys",
        "key_hint": "OpenAI API Key（sk- 开头）",
    },
    {
        "id": "ollama",
        "label": "本地 Ollama",
        "api_base": "http://127.0.0.1:11434/v1",
        "models": ["qwen2.5:7b", "llama3.1:8b"],
        "key_url": "",
        "key_hint": "本地服务通常不校验密钥，可留空",
    },
]


class WebChannel(Channel):
    name = "web"

    def __init__(
        self,
        bus: MessageBus,
        port: int = 8767,
        host: str = "127.0.0.1",
        *,
        allow_remote: bool = False,
        auth_token: str = "",
        public_hosts: list[str] | None = None,
    ) -> None:
        super().__init__(bus)
        if host not in _LOOPBACK_HOSTS and not allow_remote:
            raise ValueError(
                "Web 渠道没有登录鉴权，默认只允许回环地址；"
                "容器/反代部署请显式设置 web_allow_remote=true"
            )
        self.host = host
        self.port = port
        self._allow_remote = bool(allow_remote) or host not in _LOOPBACK_HOSTS
        self._auth_token = (auth_token or "").strip()
        self._public_hosts = [
            item.strip().lower()
            for item in (public_hosts or [])
            if isinstance(item, str) and item.strip()
        ]
        self._server: object | None = None
        self._bound_port = 0
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._index_bytes = b""
        self._setup_html = b""
        self._stopping = False

        self._sessions = None
        self._memory = None
        self._todos = None
        self._knowledge = None
        self._loop_ref = None
        self._model = ""
        self._stream = True
        self._max_input_chars = 20_000
        self._version = ""
        self._approval_timeout = 120.0
        self._policy_info: dict = {}
        self._disclosure: dict = {}

        # 首启设置：令牌只在启动时生成并通过终端打印的链接交付；
        # preflight/on_setup/on_test 由 MiniBot 注入，保持渠道与 SDK 解耦。
        self._setup_token = ""
        self._preflight = None
        self._on_setup = None
        self._on_test = None
        # 运行时配置：snapshot 只读（HTTP 线程），apply 桥接到事件循环。
        self._config_snapshot = None
        self._on_config = None
        # 停机回调由 CLI 注入；库模式直接使用 WebChannel 时没有该入口。
        self._on_quit = None
        # OpenAI 兼容 API 的可选 bearer token；空表示只靠回环 + Host/Origin 防护。
        self._api_token = ""
        self._vision_enabled = False

        # sender(session id) -> 打开的 SSE 连接队列；同一会话可以开多个标签页。
        self._subs: dict[str, set[queue.Queue]] = {}
        self._subs_lock = threading.Lock()
        # approval_id -> Future；只在事件循环线程里读写。
        self._approvals: dict[str, asyncio.Future[bool]] = {}
        # interaction request_id -> Future[dict]；结构化人工决策。
        self._interactions: dict[str, asyncio.Future[dict]] = {}

    # ------------------------------------------------------------------
    # 装配与生命周期
    # ------------------------------------------------------------------
    def configure(
        self,
        *,
        sessions=None,
        memory=None,
        todos=None,
        knowledge=None,
        loop=None,
        model: str = "",
        stream: bool = True,
        max_input_chars: int = 20_000,
        version: str = "",
        approval_timeout: float = 120.0,
        policy_info: dict | None = None,
        disclosure: dict | None = None,
        preflight=None,
        on_setup=None,
        on_test=None,
        config_snapshot=None,
        on_config=None,
        api_bearer_token: str = "",
        vision_enabled: bool = False,
    ) -> None:
        """注入只读查询依赖与首启设置回调；由 MiniBot 在渠道创建后调用。"""
        self._sessions = sessions
        self._memory = memory
        self._todos = todos
        self._knowledge = knowledge
        self._loop_ref = loop
        self._model = model
        self._stream = stream
        self._max_input_chars = max_input_chars
        self._version = version
        self._approval_timeout = max(1.0, float(approval_timeout))
        self._policy_info = dict(policy_info or {})
        self._disclosure = dict(disclosure or {})
        self._preflight = preflight
        self._on_setup = on_setup
        self._on_test = on_test
        self._config_snapshot = config_snapshot
        self._on_config = on_config
        self._api_token = (api_bearer_token or "").strip()
        self._vision_enabled = bool(vision_enabled)

    def update_model(self, model: str, max_input_chars: int | None = None) -> None:
        """热更新展示用的模型信息（保存首启设置后调用）。"""
        self._model = model
        if max_input_chars:
            self._max_input_chars = max_input_chars

    def update_runtime(
        self,
        *,
        stream: bool | None = None,
        max_input_chars: int | None = None,
        approval_timeout: float | None = None,
        policy_info: dict | None = None,
        disclosure: dict | None = None,
    ) -> None:
        """热更新状态接口展示的运行时信息。"""
        if stream is not None:
            self._stream = bool(stream)
        if max_input_chars:
            self._max_input_chars = max_input_chars
        if approval_timeout is not None:
            self._approval_timeout = max(1.0, float(approval_timeout))
        if policy_info is not None:
            self._policy_info = dict(policy_info)
        if disclosure is not None:
            self._disclosure = dict(disclosure)

    def config_overview(self) -> dict:
        """HTTP 线程调用：返回可编辑配置快照，绝不包含密钥。"""
        provider = self._config_snapshot
        if provider is None:
            return {"enabled": False, "config": {}, "readonly": {}}
        data = provider() or {}
        data.setdefault("enabled", True)
        return data

    def run_config_action(self, payload: dict) -> dict:
        """HTTP 线程调用：把配置修改桥接到事件循环执行。"""
        callback = self._on_config
        loop = self._loop
        if callback is None or loop is None or loop.is_closed():
            raise RuntimeError("运行时配置接口未启用")
        future = asyncio.run_coroutine_threadsafe(callback(payload), loop)
        return future.result(timeout=_SETUP_TIMEOUT)

    @property
    def setup_token(self) -> str:
        """当前进程的设置令牌；仅供 CLI 打印设置链接与测试使用。"""
        return self._setup_token

    def invalidate_setup_token(self) -> None:
        """一次性令牌：保存成功后立即失效。"""
        self._setup_token = ""

    def run_setup_action(self, kind: str, payload: dict) -> dict:
        """HTTP 线程调用：把设置/测试请求桥接到事件循环。"""
        loop = self._loop
        callback = self._on_setup if kind == "save" else self._on_test
        if callback is None or loop is None or loop.is_closed():
            raise RuntimeError("设置接口未启用")
        future = asyncio.run_coroutine_threadsafe(callback(payload), loop)
        return future.result(timeout=_SETUP_TIMEOUT)

    def _readiness(self) -> dict:
        """读取 MiniBot 的预检摘要；未注入时按"可用"处理，保持渠道可独立使用。"""
        provider = self._preflight
        if provider is None:
            return {"status": "ready", "ready": True}
        try:
            data = provider() or {}
        except Exception:  # noqa: BLE001 - 状态查询失败不能让健康检查崩掉
            logger.exception("读取就绪状态失败")
            return {"status": "blocked", "ready": False}
        data.setdefault("ready", data.get("status") == "ready")
        return data

    @property
    def ready(self) -> bool:
        return bool(self._readiness().get("ready"))

    @property
    def bound_port(self) -> int:
        """实际监听端口；测试里用 0 让系统分配时也能拿到真实值。"""
        return int(self._bound_port or self.port)

    @property
    def stopping(self) -> bool:
        return self._stopping

    @property
    def allow_remote(self) -> bool:
        return self._allow_remote

    @property
    def auth_token(self) -> str:
        return self._auth_token

    @property
    def public_hosts(self) -> list[str]:
        return list(self._public_hosts)

    @property
    def max_input_chars(self) -> int:
        return self._max_input_chars

    @property
    def index_bytes(self) -> bytes:
        return self._index_bytes

    @property
    def setup_bytes(self) -> bytes:
        return self._setup_html

    async def start(self) -> None:
        if self._server is not None:
            return
        self._loop = asyncio.get_running_loop()
        try:
            with open(_INDEX_FILE, "rb") as handle:
                self._index_bytes = handle.read()
            with open(_SETUP_FILE, "rb") as handle:
                self._setup_html = handle.read()
        except OSError as exc:
            raise RuntimeError(f"Web 前端文件缺失或不可读: {exc.filename}") from exc

        self._setup_token = secrets.token_urlsafe(32)
        self._stopping = False

        from .web_app import create_app

        import uvicorn

        app = create_app(self)
        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
            lifespan="off",
            timeout_graceful_shutdown=2,
            server_header=False,
            date_header=False,
        )
        server = uvicorn.Server(config)
        self._server = server
        self._thread = threading.Thread(
            target=server.run,
            name="mini-agent-web",
            daemon=True,
        )
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while not server.started:
            if time.monotonic() > deadline:
                server.should_exit = True
                raise RuntimeError("Web 服务启动超时")
            await asyncio.sleep(0.05)
        try:
            self._bound_port = int(server.servers[0].sockets[0].getsockname()[1])
        except Exception:
            self._bound_port = self.port
        if self._allow_remote and not self._auth_token:
            logger.warning(
                "Web 已允许远程访问但未设置 web_auth_token；"
                "请确保反向代理负责认证，或配置 web_auth_token 后重启"
            )
        if self._auth_token:
            logger.info("Web 访问令牌已启用；首次访问请用 ?token=... 写入 cookie")
        logger.info("Web 前端已启动: http://%s:%d", self.host, self.bound_port)

    async def stop(self) -> None:
        server = self._server
        if server is None:
            return
        self._stopping = True
        with self._subs_lock:
            streams = [item for group in self._subs.values() for item in group]
            self._subs.clear()
        for stream in streams:
            with contextlib.suppress(queue.Full):
                stream.put_nowait(None)

        self._server = None
        try:
            server.should_exit = True
        except Exception:
            logger.debug("通知 uvicorn 停机失败", exc_info=True)
        thread, self._thread = self._thread, None
        if thread is not None:
            await asyncio.to_thread(thread.join, 10.0)
        self._bound_port = 0
        logger.info("Web 前端已停止")

    def set_quit_handler(self, handler) -> None:
        """注入进程级停机回调；未注入时退出接口返回 501。"""
        self._on_quit = handler if callable(handler) else None

    def request_quit(self) -> bool:
        """HTTP 线程调用：稍后触发停机，让退出响应先发出去。"""
        handler = self._on_quit
        if handler is None:
            return False
        timer = threading.Timer(0.3, handler)
        timer.daemon = True
        timer.start()
        return True

    # ------------------------------------------------------------------
    # 总线
    # ------------------------------------------------------------------
    def publish(
        self,
        session: str,
        text: str,
        images: list[str] | None = None,
        temperature: float | None = None,
        workspace: str | None = None,
        request_id: str = "",
    ) -> None:
        """HTTP 线程调用：把一条消息发布进总线，最多等待 5 秒。"""
        loop = self._loop
        if loop is None or loop.is_closed():
            raise RuntimeError("Web 服务尚未启动")
        key = self.session_key(session)
        sessions = self._sessions

        async def deliver() -> None:
            if workspace and sessions is not None and hasattr(
                sessions, "move_session"
            ):
                sessions.move_session(key, workspace)
            await self.bus.publish_inbound(
                InboundMessage(
                    channel=self.name,
                    sender=session,
                    text=text,
                    images=list(images or []),
                    temperature=temperature,
                    session_key_override=key,
                    request_id=request_id,
                )
            )

        future = asyncio.run_coroutine_threadsafe(deliver(), loop)
        future.result(timeout=_PUBLISH_TIMEOUT)

    async def send(self, msg: OutboundMessage) -> None:
        """事件循环调用：把增量/事件/最终回复扇出给该会话的所有 SSE 连接。"""
        if self._stopping:
            return
        if msg.event:
            event = dict(msg.event)
            event.setdefault("text", msg.text)
            event.setdefault("session", msg.to)
            if msg.side_effects:
                event["side_effects"] = msg.side_effects
            self._fanout(msg.to, event)
            return
        if msg.partial:
            event = {"type": "delta", "session": msg.to, "text": msg.text}
        else:
            event = {
                "type": "final",
                "session": msg.to,
                "text": msg.text,
                "streamed": msg.streamed,
                "citations": msg.citations or [],
                "usage": msg.usage,
                "error": msg.error,
                "retryable": msg.retryable,
                "side_effects": msg.side_effects or [],
            }
        self._fanout(msg.to, event)

    def _fanout(self, session: str, event: dict) -> None:
        with self._subs_lock:
            targets = list(self._subs.get(session, ()))
        for target in targets:
            try:
                target.put_nowait(event)
            except queue.Full:
                logger.debug("Web 会话 %s 的事件积压已满，丢弃一条事件", session)

    async def request_approval(
        self,
        *,
        session_key: str,
        sender: str,
        tool_name: str,
        arguments: dict,
    ) -> bool:
        """把副作用工具的执行请求推给浏览器，等待用户确认或超时拒绝。"""
        session = self._session_part(session_key)
        loop = self._loop or asyncio.get_running_loop()
        approval_id = secrets.token_urlsafe(12)
        future: asyncio.Future[bool] = loop.create_future()
        self._approvals[approval_id] = future
        preview = json.dumps(arguments, ensure_ascii=False)
        if len(preview) > _MAX_APPROVAL_ARGS_CHARS:
            preview = preview[:_MAX_APPROVAL_ARGS_CHARS] + "…"
        self._fanout(
            session,
            {
                "type": "approval",
                "approval_id": approval_id,
                "tool": tool_name,
                "arguments": preview,
                "session": session,
                "timeout": self._approval_timeout,
            },
        )
        try:
            return await asyncio.wait_for(future, timeout=self._approval_timeout)
        except asyncio.TimeoutError:
            logger.info("工具确认超时（%s），按拒绝处理", tool_name)
            return False
        finally:
            self._approvals.pop(approval_id, None)

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        """HTTP 线程调用：把用户的确认结果送回事件循环。"""
        loop = self._loop
        if loop is None or loop.is_closed():
            return False

        async def resolve() -> bool:
            future = self._approvals.get(approval_id)
            if future is None or future.done():
                return False
            future.set_result(bool(approved))
            return True

        return asyncio.run_coroutine_threadsafe(resolve(), loop).result(
            timeout=_PUBLISH_TIMEOUT
        )

    async def request_interaction(self, *, session_key: str, sender: str, request):
        """把结构化人工决策推给浏览器，等待用户选择或超时。"""
        from ..agent.interaction import InteractionResult

        session = self._session_part(session_key)
        loop = self._loop or asyncio.get_running_loop()
        request_id = getattr(request, "request_id", "") or secrets.token_urlsafe(12)
        request.request_id = request_id
        future: asyncio.Future[dict] = loop.create_future()
        self._interactions[request_id] = future
        self._fanout(
            session,
            {
                "type": "interaction",
                "request_id": request_id,
                "kind": request.kind,
                "title": request.title,
                "detail": request.detail,
                "options": request.options,
                "allow_free_text": request.allow_free_text,
                "risk": request.risk,
                "scope_options": request.scope_options,
                "timeout": request.timeout,
                "session": session,
            },
        )
        try:
            data = await asyncio.wait_for(future, timeout=request.timeout)
        except asyncio.TimeoutError:
            return InteractionResult(request_id, "timeout", text="等待用户确认超时。")
        finally:
            self._interactions.pop(request_id, None)
        return InteractionResult(
            request_id,
            str(data.get("status") or "denied"),
            selected=data.get("selected"),
            text=data.get("text"),
            remember=str(data.get("remember") or "once"),
        )

    def resolve_interaction(self, request_id: str, payload: dict) -> bool:
        """HTTP 线程调用：把结构化决策结果送回事件循环。"""
        loop = self._loop
        if loop is None or loop.is_closed():
            return False

        async def resolve() -> bool:
            future = self._interactions.get(request_id)
            if future is None or future.done():
                return False
            future.set_result(dict(payload))
            return True

        return asyncio.run_coroutine_threadsafe(resolve(), loop).result(
            timeout=_PUBLISH_TIMEOUT
        )

    async def stop_generation(self, session: str) -> bool:
        loop_ref = self._loop_ref
        if loop_ref is None:
            return False
        return await loop_ref.cancel_turn(self.session_key(session))

    @staticmethod
    def session_key(session: str) -> str:
        return f"web:{session}"

    @staticmethod
    def _session_part(key: str) -> str:
        return key[4:] if key.startswith("web:") else key

    # ------------------------------------------------------------------
    # 只读查询（供 HTTP 线程调用）
    # ------------------------------------------------------------------
    def status(self) -> dict:
        readiness = self._readiness()
        loop_ref = self._loop_ref
        stats: dict = {}
        live: list = []
        resume_enabled = False
        if loop_ref is not None:
            try:
                stats = loop_ref.stats()
            except Exception:
                logger.exception("读取运行指标失败")
            try:
                live = loop_ref.live_status()
                resume_enabled = bool(getattr(loop_ref, "resume_enabled", False))
            except Exception:
                logger.exception("读取实时回合状态失败")
        journal = getattr(loop_ref, "run_journal", None)
        session_backend = "sqlite" if journal is not None else "jsonl"
        state_db = (
            str(getattr(getattr(journal, "db", None), "path", ""))
            if journal is not None
            else ""
        )
        knowledge_stats = None
        if self._knowledge is not None:
            try:
                knowledge_stats = self._knowledge.stats()
            except Exception:  # noqa: BLE001 - 状态查询失败不影响主界面
                logger.exception("读取知识库状态失败")
        return {
            "service": "mini_agent",
            "version": self._version,
            "model": self._model,
            "stream": self._stream,
            "max_input_chars": self._max_input_chars,
            "memory_enabled": bool(self._memory is not None and self._memory.enabled),
            "todos_enabled": bool(self._todos is not None and self._todos.enabled),
            "knowledge_enabled": self._knowledge is not None,
            "knowledge": knowledge_stats,
            "session_key_prefix": "web:",
            "loopback_only": not self._allow_remote,
            "web_host": self.host,
            "web_auth_required": bool(self._auth_token),
            "approval_timeout": self._approval_timeout,
            "policy": self._policy_info,
            "disclosure": self._disclosure,
            "can_quit": self._on_quit is not None,
            "ready": bool(readiness.get("ready")),
            "setup_required": not bool(readiness.get("ready")),
            "readiness": readiness.get("status"),
            "stats": stats,
            "live": live,
            "resume_enabled": resume_enabled,
            "vision_enabled": self._vision_enabled,
            "session_backend": session_backend,
            "state_db": state_db,
        }

    def runs(self, session: str | None = None, limit: int = 20) -> list[dict]:
        """最近的回合账本：状态、耗时、工具数、错误原因。"""
        journal = getattr(self._loop_ref, "run_journal", None)
        if journal is None:
            return []
        key = self.session_key(session) if session else None
        try:
            records = journal.recent(key, max(1, min(int(limit), 100)))
        except Exception:
            logger.exception("读取回合账本失败")
            return []
        return [
            {
                "run_id": record.run_id,
                "session": self._session_part(record.session_key),
                "status": record.status,
                "created_at": record.created_at,
                "updated_at": record.updated_at,
                "iterations": record.iterations,
                "tool_count": record.tool_count,
                "usage": record.usage,
                "answer": (record.answer or "")[:2_000],
                "error": record.error,
            }
            for record in records
        ]

    def metrics(self) -> dict:
        """单进程运行指标 + 实时回合；用于 curl/监控采集。"""
        loop_ref = self._loop_ref
        if loop_ref is None:
            return {"service": "mini_agent", "stats": {}, "live": []}
        return {
            "service": "mini_agent",
            "stats": loop_ref.stats(),
            "live": loop_ref.live_status(),
        }

    def history(self, session: str) -> list[dict[str, object]]:
        """读取会话历史；只在事件循环线程里访问 SessionManager。"""
        sessions = self._sessions
        loop = self._loop
        if sessions is None or loop is None or loop.is_closed():
            return []
        key = self.session_key(session)

        async def load() -> list[dict[str, object]]:
            record = sessions.get_or_create(key)
            messages: list[dict[str, object]] = []
            for message in record.messages:
                if message.role not in ("user", "assistant") or not message.content:
                    continue
                item: dict[str, object] = {
                    "role": message.role,
                    "content": message.content,
                }
                metadata = getattr(message, "metadata", None)
                if isinstance(metadata, dict):
                    for field in ("citations", "tools", "usage"):
                        if metadata.get(field):
                            item[field] = metadata[field]
                messages.append(item)
            return messages

        future = asyncio.run_coroutine_threadsafe(load(), loop)
        return future.result(timeout=_HISTORY_TIMEOUT)

    def _turn_running(self, session_key: str) -> bool:
        loop_ref = self._loop_ref
        checker = getattr(loop_ref, "is_turn_active", None)
        if not callable(checker):
            return False
        return bool(checker(session_key))

    def list_sessions(self) -> list[dict[str, object]]:
        """服务端会话列表；只返回 Web 前缀且至少有一条消息的会话。"""
        sessions = self._sessions
        loop = self._loop
        if sessions is None or loop is None or loop.is_closed():
            return []

        async def load() -> list[dict[str, object]]:
            items = sessions.list_sessions(prefix="web:")
            result: list[dict[str, object]] = []
            for item in items:
                if int(item.get("messages") or 0) <= 0:
                    continue
                key = str(item.get("key", ""))
                record = sessions.get_or_create(key)
                if not any(
                    message.role != "system" for message in record.messages
                ):
                    continue
                result.append(
                    {
                        "session": self._session_part(key),
                        "title": item.get("title") or "新对话",
                        "updated_at": item.get("updated_at") or "",
                        "messages": int(item.get("messages") or 0),
                        "workspace": str(item.get("workspace") or "default"),
                        "running": self._turn_running(key),
                    }
                )
            return result

        future = asyncio.run_coroutine_threadsafe(load(), loop)
        return future.result(timeout=_HISTORY_TIMEOUT)

    def _session_op(self, func, *args):
        sessions = self._sessions
        loop = self._loop
        if sessions is None or loop is None or loop.is_closed():
            raise RuntimeError("会话存储未启用")
        if not hasattr(sessions, "list_workspaces"):
            raise RuntimeError("当前会话后端不支持工作区")

        async def run():
            return func(*args)

        future = asyncio.run_coroutine_threadsafe(run(), loop)
        return future.result(timeout=_HISTORY_TIMEOUT)

    def workspace_overview(self) -> dict:
        sessions = self._sessions
        if sessions is None or not hasattr(sessions, "list_workspaces"):
            return {
                "enabled": False,
                "default": "default",
                "workspaces": [{"id": "default", "name": "默认工作区", "sessions": 0}],
            }
        try:
            workspaces = self._session_op(sessions.list_workspaces)
        except TimeoutError:
            raise
        except Exception:
            logger.exception("读取工作区失败")
            workspaces = [{"id": "default", "name": "默认工作区", "sessions": 0}]
        return {"enabled": True, "default": "default", "workspaces": workspaces}

    def create_workspace(self, name: str) -> dict:
        sessions = self._sessions
        if sessions is None:
            raise RuntimeError("会话存储未启用")
        return self._session_op(sessions.create_workspace, name)

    def rename_workspace(self, workspace: str, name: str) -> dict:
        sessions = self._sessions
        if sessions is None:
            raise RuntimeError("会话存储未启用")
        return self._session_op(sessions.rename_workspace, workspace, name)

    def delete_workspace(self, workspace: str) -> dict:
        sessions = self._sessions
        if sessions is None:
            raise RuntimeError("会话存储未启用")
        items = self._session_op(sessions.list_sessions, "web:")
        keys = [
            str(item.get("key", ""))
            for item in items
            if str(item.get("workspace") or "default") == workspace
        ]
        for key in keys:
            if self._turn_running(key):
                raise RuntimeError(f"会话 {self._session_part(key)} 正在生成，无法删除工作区")
        removed = self._session_op(sessions.delete_workspace, workspace)
        return {"ok": True, "workspace": workspace, "sessions_removed": removed}

    def move_session(self, session: str, workspace: str) -> dict:
        sessions = self._sessions
        if sessions is None:
            raise RuntimeError("会话存储未启用")
        key = self.session_key(session)
        self._session_op(sessions.move_session, key, workspace)
        return {"ok": True, "session": session, "workspace": workspace}

    def subagents_enabled(self) -> bool:
        """是否装配了子代理管理器（决定任务面板是否可用）。"""
        loop_ref = self._loop_ref
        return loop_ref is not None and getattr(loop_ref, "subagents", None) is not None

    def tasks(self, session: str) -> list[dict]:
        """某会话的后台子代理任务；桥接到事件循环读取，避免跨线程迭代。"""
        loop = self._loop
        manager = getattr(self._loop_ref, "subagents", None)
        if manager is None or loop is None or loop.is_closed():
            return []
        key = self.session_key(session)

        async def load() -> list[dict]:
            return manager.list_statuses(key)

        future = asyncio.run_coroutine_threadsafe(load(), loop)
        return future.result(timeout=_HISTORY_TIMEOUT)

    def cancel_task(self, task_id: str) -> bool:
        """HTTP 线程调用：取消单个后台子代理任务。"""
        loop = self._loop
        manager = getattr(self._loop_ref, "subagents", None)
        if manager is None or loop is None or loop.is_closed():
            return False

        async def cancel() -> bool:
            return await manager.cancel_task(task_id)

        future = asyncio.run_coroutine_threadsafe(cancel(), loop)
        return bool(future.result(timeout=_PUBLISH_TIMEOUT))

    async def delete_session(self, session: str) -> dict[str, int | bool]:
        """删除会话正文、长期记忆与任务清单；先停止该会话的进行中回合。"""
        key = self.session_key(session)
        stopped = await self.stop_generation(session)
        subagents = 0
        loop = self._loop_ref
        if loop is not None and getattr(loop, "subagents", None) is not None:
            subagents = await loop.subagents.cancel_session(key)
        sessions = self._sessions
        if sessions is not None:
            await asyncio.to_thread(sessions.delete, key)
        memory = 0
        if self._memory is not None:
            memory = await asyncio.to_thread(self._memory.clear, key)
        todos = 0
        if self._todos is not None:
            todos = await asyncio.to_thread(self._todos.clear, key)
        return {
            "ok": True,
            "stopped": stopped,
            "subagents_cancelled": subagents,
            "memory_removed": memory,
            "todos_removed": todos,
        }

    def save_image_upload(self, filename: str, data: bytes) -> dict:
        """保存一张上传图片；返回可放进消息的 id。"""
        suffix = Path(filename).suffix.lower()
        if suffix not in _IMAGE_MIME:
            raise ValueError(f"不支持的图片格式 {suffix or '(无扩展名)'}")
        if not data:
            raise ValueError("图片内容为空")
        if len(data) > _MAX_IMAGE_BYTES:
            raise ValueError(
                f"图片超过 {_MAX_IMAGE_BYTES // (1024 * 1024)} MB 上限"
            )
        directory = workspace_root() / _UPLOAD_DIRNAME
        directory.mkdir(parents=True, exist_ok=True)
        upload_id = f"{hashlib.sha256(data).hexdigest()[:24]}{suffix}"
        (directory / upload_id).write_bytes(data)
        return {"id": upload_id, "bytes": len(data)}

    def image_upload_path(self, upload_id: str) -> Path:
        """把上传 id 解析为工作区内的图片路径；非法 id 直接拒绝。"""
        if not isinstance(upload_id, str) or not _UPLOAD_ID_RE.match(upload_id):
            raise ValueError("upload id 不合法")
        path = workspace_root() / _UPLOAD_DIRNAME / upload_id
        if not path.is_file():
            raise FileNotFoundError(upload_id)
        return path

    @property
    def api_token(self) -> str:
        return self._api_token

    async def api_chat(self, text: str, session: str, on_delta=None):
        """OpenAI API 回合：复用 AgentLoop 的会话/工具/限流链路。"""
        loop_ref = self._loop_ref
        if loop_ref is None:
            raise RuntimeError("AgentLoop 未装配，OpenAI API 不可用")
        return await loop_ref.handle_text(
            channel="api",
            sender=session,
            text=text,
            session_key=f"api:{session}",
            on_delta=on_delta,
        )

    def export_session(self, session: str) -> dict:
        """导出会话正文、摘要、记忆与清单为单个 bundle（只读）。"""
        sessions = self._sessions
        loop = self._loop
        if sessions is None or loop is None or loop.is_closed():
            raise RuntimeError("会话存储未启用")
        key = self.session_key(session)

        async def build() -> dict:
            record = sessions.get_or_create(key)
            if len(record.messages) <= 1 and not getattr(record, "summary", ""):
                raise ValueError("会话为空或不存在")
            memory = self._memory.entries(key) if self._memory is not None else []
            todos = self._todos.items(key) if self._todos is not None else []
            return build_bundle(key, record, memory, todos)

        future = asyncio.run_coroutine_threadsafe(build(), loop)
        return future.result(timeout=_HISTORY_TIMEOUT)

    def import_session(
        self, session: str, bundle: dict, *, overwrite: bool = False
    ) -> dict:
        """把 bundle 导入为指定会话；覆盖时需要显式 overwrite。"""
        data = validate_bundle(bundle)
        messages, summary, summary_messages = decode_messages(data["session"])
        sessions = self._sessions
        loop = self._loop
        if sessions is None or loop is None or loop.is_closed():
            raise RuntimeError("会话存储未启用")
        key = self.session_key(session)

        async def run() -> dict:
            if sessions.exists(key) and not overwrite:
                raise BundleExistsError(
                    "目标会话已存在；如需覆盖请设置 overwrite=true"
                )
            await sessions.import_session(
                key,
                messages,
                summary=summary,
                summary_messages=summary_messages,
            )
            memory_count = 0
            if self._memory is not None:
                await asyncio.to_thread(self._memory.clear, key)
                for entry in data.get("memory") or []:
                    text = str(entry.get("text") or "")
                    if text.strip():
                        await asyncio.to_thread(self._memory.add, key, text)
                        memory_count += 1
            todo_count = 0
            if self._todos is not None:
                await asyncio.to_thread(self._todos.clear, key)
                raw = data.get("todos") or []
                if raw:
                    items = await asyncio.to_thread(self._todos.write, key, raw)
                    todo_count = len(items)
            return {
                "ok": True,
                "session": session,
                "messages": len(messages),
                "memory": memory_count,
                "todos": todo_count,
            }

        future = asyncio.run_coroutine_threadsafe(run(), loop)
        return future.result(timeout=max(_HISTORY_TIMEOUT, 20.0))

    # ------------------------------------------------------------------
    # 知识库管理
    # ------------------------------------------------------------------
    def knowledge_overview(self) -> dict:
        kb = self._knowledge
        if kb is None:
            return {"enabled": False, "stats": None, "sources": []}
        return {
            "enabled": True,
            "stats": kb.stats(),
            "sources": kb.list_sources(),
        }

    def run_knowledge_action(self, action: str, payload: dict) -> dict:
        """HTTP 线程调用：把知识库写操作桥接到事件循环。"""
        kb = self._knowledge
        loop = self._loop
        if kb is None or loop is None or loop.is_closed():
            raise RuntimeError("知识库未启用")

        name = str(payload.get("name") or "").strip()
        content = payload.get("content")
        source = str(payload.get("source") or "").strip()

        async def run() -> dict:
            if action == "import":
                if not isinstance(content, str):
                    raise ValueError("content 必须是文本")
                count = await kb.ingest(
                    content, source=name, replace_source=True
                )
                return {
                    "ok": True,
                    "source": name,
                    "chunks": count,
                    "stats": kb.stats(),
                    "persist_error": kb.last_persist_error,
                }
            if action == "delete":
                removed = await kb.delete_source(source)
                return {
                    "ok": True,
                    "source": source,
                    "removed": removed,
                    "stats": kb.stats(),
                }
            if action == "reindex":
                count = await kb.reindex(force=True)
                return {
                    "ok": True,
                    "vectors": count,
                    "stats": kb.stats(),
                    "persist_error": kb.last_persist_error,
                }
            raise ValueError(f"未知知识库操作: {action}")

        future = asyncio.run_coroutine_threadsafe(run(), loop)
        return future.result(timeout=_KNOWLEDGE_TIMEOUT)

    def memory_entries(self, session: str) -> list[dict[str, str]] | None:
        store = self._memory
        if store is None:
            return None
        entries = store.entries(self.session_key(session))
        return [
            {"id": entry.id, "text": entry.text, "created_at": entry.created_at}
            for entry in reversed(entries[-_MAX_PANEL_ITEMS:])
        ]

    def _memory_scope_keys(self, session: str, scope: str) -> list[tuple[str, str]]:
        loop_ref = self._loop_ref
        user_id = getattr(loop_ref, "memory_user_id", "local") if loop_ref else "local"
        keys = {
            "session": [("当前会话", self.session_key(session))],
            "user": [("用户级", f"user:{user_id}")],
            "all": [
                ("当前会话", self.session_key(session)),
                ("用户级", f"user:{user_id}"),
            ],
        }
        return keys.get(scope, keys["session"])

    def user_memory_entries(self, session: str) -> list[dict[str, str]] | None:
        store = self._memory
        if store is None:
            return None
        loop_ref = self._loop_ref
        user_id = getattr(loop_ref, "memory_user_id", "local") if loop_ref else "local"
        entries = store.entries(f"user:{user_id}")
        return [
            {"id": entry.id, "text": entry.text, "created_at": entry.created_at}
            for entry in reversed(entries[-_MAX_PANEL_ITEMS:])
        ]

    def delete_memory(self, session: str, entry_id: str, scope: str = "session") -> bool:
        store = self._memory
        if store is None:
            return False
        for _label, key in self._memory_scope_keys(session, scope):
            if store.remove(key, entry_id):
                return True
        return False

    def clear_memory(self, session: str, scope: str = "session") -> int:
        store = self._memory
        if store is None:
            return 0
        removed = 0
        for _label, key in self._memory_scope_keys(session, scope):
            removed += store.clear(key)
        return removed

    def cleanup_memory(self, session: str, scope: str = "all") -> dict[str, object]:
        """清理重复/空记忆：同一作用域内按规范化文本保留最新一条。"""
        from ..memory.store import normalize_text

        store = self._memory
        if store is None:
            return {"removed": 0, "remaining": 0, "scopes": {}}
        removed = 0
        remaining = 0
        scopes: dict[str, int] = {}
        for label, key in self._memory_scope_keys(session, scope):
            entries = store.entries(key)
            seen: set[str] = set()
            scope_removed = 0
            # 从新到旧保留，删除更早的重复项与空项。
            for entry in reversed(entries):
                normalized = normalize_text(entry.text)
                if not normalized or normalized in seen:
                    if store.remove(key, entry.id):
                        scope_removed += 1
                    continue
                seen.add(normalized)
            scopes[label] = scope_removed
            removed += scope_removed
            remaining += len(store.entries(key))
        return {"removed": removed, "remaining": remaining, "scopes": scopes}

    def todo_items(self, session: str) -> list[dict[str, str]] | None:
        store = self._todos
        if store is None:
            return None
        return [
            {
                "content": item.content,
                "status": item.status,
                "updated_at": item.updated_at,
            }
            for item in store.items(self.session_key(session))[-_MAX_PANEL_ITEMS:]
        ]

    # ------------------------------------------------------------------
    # SSE 订阅
    # ------------------------------------------------------------------
    def subscribe(self, session: str) -> queue.Queue | None:
        with self._subs_lock:
            total = sum(len(group) for group in self._subs.values())
            if total >= _MAX_STREAMS:
                return None
            stream: queue.Queue = queue.Queue(maxsize=_MAX_EVENT_BACKLOG)
            self._subs.setdefault(session, set()).add(stream)
        return stream

    def unsubscribe(self, session: str, stream: queue.Queue) -> None:
        with self._subs_lock:
            group = self._subs.get(session)
            if group is None:
                return
            group.discard(stream)
            if not group:
                self._subs.pop(session, None)
