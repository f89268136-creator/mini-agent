"""飞书（Lark）渠道：用官方 ``lark-oapi`` WebSocket 长连接收发消息。

设计要点：

- 不依赖公网回调地址：SDK 主动连飞书，适合本机/内网部署；
- ``lark_oapi`` 是可选依赖，只在 ``start()`` 时导入；没装时给出安装提示；
- SDK 的 WebSocket 客户端会占用模块级事件循环并阻塞，因此放在专用线程
  上运行；事件回调通过 ``run_coroutine_threadsafe`` 投回主事件循环；
- 入站只处理文本消息；群聊默认只响应 @ 机器人的消息；
- 出站优先 CardKit 流式卡片（增量合并、最终帧去重、429/5xx 重试），
  失败/短回答回退普通文本；长文本按字符分片。
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from ..bus import InboundMessage, MessageBus, OutboundMessage
from .base import Channel

logger = logging.getLogger(__name__)

_DEDUPE_LIMIT = 1_000
_FEISHU_DOMAIN = "https://open.feishu.cn"
_LARK_DOMAIN = "https://open.larksuite.com"
_STREAM_ELEMENT_ID = "streaming_md"

# CardKit 写接口的瞬时错误重试：只重试限流/网关类错误，权限/参数错误立即失败。
_CARD_RETRY_ATTEMPTS = 3
_CARD_RETRY_BASE_SECONDS = 0.2
_CARD_TRANSIENT_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})


@dataclass
class _StreamMetrics:
    """飞书流式输出的轻量计数器，供基准/线上排障读取。"""

    card_create: int = 0
    card_update: int = 0
    card_close: int = 0
    card_retry: int = 0
    card_retry_success: int = 0
    card_fail: int = 0
    final_skip: int = 0
    text_fallback: int = 0
    tail_fallback: int = 0

# 飞书控制台可能同时订阅了阅读回执、表情回应、机器人入群等事件。
# mini_agent 只处理消息事件；其余事件注册空处理器，避免 SDK 刷
# "processor not found" 错误日志。
_OPTIONAL_EVENT_HANDLERS = (
    "register_p2_im_message_message_read_v1",
    "register_p2_im_message_reaction_created_v1",
    "register_p2_im_message_reaction_deleted_v1",
    "register_p2_im_chat_access_event_bot_p2p_chat_entered_v1",
    "register_p2_im_chat_member_bot_added_v1",
    "register_p2_im_chat_member_bot_deleted_v1",
)


def _ignore_event(_data: Any) -> None:
    return None


def split_text(text: str, max_chars: int, max_chunks: int) -> list[str]:
    """把回复切成飞书可发送的若干段；超长时截断并附提示。"""
    normalized = (text or "").replace("\r\n", "\n").strip()
    if not normalized:
        return []
    if max_chars < 1:
        max_chars = 1
    chunks: list[str] = []
    remaining = normalized
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break
        window = remaining[:max_chars]
        cut = max(window.rfind("\n"), window.rfind(" "))
        if cut < max_chars // 2:
            cut = max_chars
        piece = remaining[:cut].rstrip()
        if piece:
            chunks.append(piece)
        remaining = remaining[cut:].lstrip()
    if len(chunks) <= max_chunks:
        return chunks
    kept = chunks[: max(1, max_chunks)]
    kept[-1] += "\n…（内容过长，已截断）"
    return kept


@dataclass
class _StreamState:
    """单个 chat 的 CardKit 流式卡片状态。"""

    text: str = ""
    card_id: str | None = None
    sequence: int = 0
    last_edit: float = 0.0
    last_sent_len: int = 0
    last_text: str = ""
    failed: bool = False
    final: bool = False
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    worker: asyncio.Task[None] | None = None


class _FeishuWsRunner:
    """在一个专用事件循环上运行 lark-oapi WebSocket 客户端。

    SDK 把事件循环保存在模块级变量 ``lark_oapi.ws.client.loop`` 中，
    并且 ``Client.start()`` 是阻塞的；这里按 nanobot 验证过的做法，
    用私有 ``_connect`` / ``_ping_loop`` / ``_disconnect`` 原语驱动它。
    """

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._client: Any = None
        self._client_task: asyncio.Task[None] | None = None
        self._receive_task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._receive_loop: Any = None
        self._auto_reconnect = True

    def start(self, client: Any) -> None:
        """启动专用线程并连接；连接失败时抛 RuntimeError。"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._ready.clear()
            self._thread = threading.Thread(
                target=self._run_loop, name="feishu-ws", daemon=True
            )
            self._thread.start()
        if not self._ready.wait(timeout=10) or self._loop is None:
            raise RuntimeError("飞书 WebSocket 未能在 10 秒内启动")
        future = asyncio.run_coroutine_threadsafe(
            self._start_client(client), self._loop
        )
        future.result(timeout=10)

    def stop(self) -> None:
        """停止客户端并退出专用事件循环。"""
        loop = self._loop
        if loop is None:
            return
        try:
            future = asyncio.run_coroutine_threadsafe(self._stop_client(), loop)
            future.result(timeout=10)
        except Exception:  # noqa: BLE001 - 停机的尽力而为
            logger.warning("停止飞书 WebSocket 客户端失败", exc_info=True)
        with suppress(Exception):
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None
        self._loop = None

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            import lark_oapi.ws.client as ws_client

            ws_client.loop = loop
            self._loop = loop
            self._ready.set()
            loop.run_forever()
        finally:
            with suppress(Exception):
                loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    async def _start_client(self, client: Any) -> None:
        await self._stop_client()
        self._client = client
        self._stop_event = asyncio.Event()
        self._receive_loop = client._receive_message_loop
        self._auto_reconnect = client._auto_reconnect

        async def tracked_receive() -> None:
            task = asyncio.current_task()
            if task is not None:
                self._receive_task = task
            try:
                await self._receive_loop()
            finally:
                self._receive_task = None

        client._receive_message_loop = tracked_receive
        self._client_task = asyncio.create_task(
            self._client_main(client, self._stop_event)
        )

    async def _stop_client(self) -> None:
        client = self._client
        if client is None:
            return
        if self._stop_event is not None:
            self._stop_event.set()
        with suppress(Exception):
            client._auto_reconnect = False
        if self._receive_task is not None:
            self._receive_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._receive_task
        if self._client_task is not None:
            self._client_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._client_task
        with suppress(Exception):
            await client._disconnect()
        if self._receive_loop is not None:
            with suppress(Exception):
                client._receive_message_loop = self._receive_loop
        with suppress(Exception):
            client._auto_reconnect = self._auto_reconnect
        self._client = None
        self._client_task = None
        self._receive_task = None

    async def _client_main(self, client: Any, stop_event: asyncio.Event) -> None:
        ping_task: asyncio.Task[None] | None = None
        while not stop_event.is_set():
            try:
                await client._connect()
                ping_task = asyncio.create_task(client._ping_loop())
                await stop_event.wait()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - 断线后退避重连
                logger.warning("飞书 WebSocket 连接失败，5 秒后重试", exc_info=True)
                with suppress(Exception):
                    await client._disconnect()
                if not stop_event.is_set():
                    await asyncio.sleep(5)
            finally:
                if ping_task is not None:
                    ping_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await ping_task
                    ping_task = None
                with suppress(Exception):
                    await client._disconnect()


class FeishuChannel(Channel):
    """飞书渠道：WebSocket 收事件，REST API 发文本消息。"""

    name = "feishu"

    def __init__(
        self,
        bus: MessageBus,
        *,
        app_id: str,
        app_secret: str,
        domain: str = "feishu",
        group_policy: str = "mention",
        allowed_chats: list[str] | None = None,
        max_message_chars: int = 3_500,
        max_chunks: int = 5,
        stream_enabled: bool = True,
        stream_interval: float = 0.2,
        stream_min_chars: int = 80,
        stream_min_new_chars: int = 20,
        runner: Any | None = None,
    ) -> None:
        super().__init__(bus)
        if not app_id or not app_secret:
            raise ValueError("飞书渠道未连接：运行 workloom feishu-login 扫码授权")
        if domain not in ("feishu", "lark"):
            raise ValueError("domain 必须是 feishu 或 lark")
        if group_policy not in ("mention", "open", "off"):
            raise ValueError("group_policy 必须是 mention / open / off")
        self.app_id = app_id
        self.app_secret = app_secret
        self.domain = domain
        self.group_policy = group_policy
        self.allowed_chats = set(allowed_chats or [])
        self.max_message_chars = max(200, int(max_message_chars))
        self.max_chunks = max(1, int(max_chunks))
        self.stream_enabled = bool(stream_enabled)
        self.stream_interval = max(0.0, float(stream_interval))
        self.stream_min_chars = max(0, int(stream_min_chars))
        self.stream_min_new_chars = max(1, int(stream_min_new_chars))
        self._runner = runner or _FeishuWsRunner()
        self._client: Any = None
        self._ws_client: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._bot_open_id: str | None = None
        self._running = False
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._streams: dict[str, _StreamState] = {}
        self._stream_metrics = _StreamMetrics()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    async def start(self) -> None:
        if self._running:
            return
        lark = self._load_lark()
        if self._client is None:
            self._client = self._build_client(lark)
        builder = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(self._on_message_sync)
        )
        for register_name in _OPTIONAL_EVENT_HANDLERS:
            register = getattr(builder, register_name, None)
            if callable(register):
                builder = register(_ignore_event)
        handler = builder.build()
        ws_client = self._build_ws_client(lark, handler)
        # 先置运行状态与主循环：WebSocket 可能立刻送来事件。
        self._running = True
        self._loop = asyncio.get_running_loop()
        self._ws_client = ws_client
        # CardKit 子模块首次 import 在本机可能耗时很久（实测 15 秒），
        # 放到后台预热，避免第一次流式回复被 import 卡住。
        if self.stream_enabled and getattr(lark, "__name__", "") == "lark_oapi":
            threading.Thread(
                target=self._warm_stream_api,
                name="feishu-cardkit-warm",
                daemon=True,
            ).start()
        try:
            await asyncio.to_thread(self._runner.start, ws_client)
        except Exception:
            self._running = False
            self._loop = None
            with suppress(Exception):
                await asyncio.to_thread(self._runner.stop)
            raise
        self._bot_open_id = await asyncio.to_thread(self._fetch_bot_open_id)
        logger.info(
            "飞书渠道已启动（domain=%s，group_policy=%s）",
            self.domain,
            self.group_policy,
        )

    async def stop(self) -> None:
        if not self._running:
            return
        states = list(self._streams.values())
        for state in states:
            if state.worker is not None:
                state.worker.cancel()
        if states:
            await asyncio.gather(
                *(s.worker for s in states if s.worker is not None),
                return_exceptions=True,
            )
        for state in states:
            if state.card_id:
                with suppress(Exception):
                    await asyncio.to_thread(
                        self._close_stream_card_sync,
                        state.card_id,
                        state.sequence + 1,
                    )
        self._streams.clear()
        self._running = False
        self._loop = None
        try:
            await asyncio.to_thread(self._runner.stop)
        except Exception:  # noqa: BLE001 - 停机不阻断其它渠道
            logger.warning("停止飞书渠道失败", exc_info=True)
        self._ws_client = None

    async def send(self, msg: OutboundMessage) -> None:
        """发送增量/最终消息：优先用 CardKit 流式卡片，失败回退普通文本。"""
        if msg.partial:
            if self.stream_enabled:
                self._buffer_delta(msg.to, msg.text or "")
            return
        if msg.event:
            return
        text = (msg.text or "").strip()
        if not self._running or self._client is None:
            return

        state = self._streams.get(msg.to)
        if state is not None:
            if text:
                state.text = text
            state.final = True
            state.wake.set()
            if state.worker is not None:
                with suppress(asyncio.CancelledError):
                    await state.worker
            await self._finish_stream_state(msg.to, state)
            return

        if not text:
            return
        await self._send_text_chunks(msg.to, text)

    def _buffer_delta(self, chat_id: str, delta: str) -> None:
        """只入缓冲并唤醒后台更新任务，绝不阻塞出站分发器。"""
        if not chat_id or not delta or not self._running or self._client is None:
            return
        state = self._streams.get(chat_id)
        if state is None:
            state = _StreamState()
            self._streams[chat_id] = state
        state.text += delta
        if state.failed:
            return
        state.wake.set()
        if state.worker is None or state.worker.done():
            state.worker = asyncio.create_task(
                self._stream_worker(chat_id, state),
                name=f"feishu-stream:{chat_id}",
            )

    async def _stream_worker(self, chat_id: str, state: _StreamState) -> None:
        """后台按节流/字符阈值更新卡片，不占用出站分发器。"""
        try:
            while True:
                await state.wake.wait()
                state.wake.clear()
                if state.card_id is None:
                    if state.final:
                        return  # 短回答：最终消息直接走文本，不创建卡片
                    if len(state.text.strip()) < self.stream_min_chars:
                        continue
                    card_id = await asyncio.to_thread(
                        self._create_stream_card_sync, chat_id, state.text
                    )
                    if not card_id:
                        state.failed = True
                        return
                    state.card_id = card_id
                    state.sequence = 1
                    state.last_edit = time.monotonic()
                    state.last_sent_len = len(state.text)
                    state.last_text = state.text
                    continue

                if state.final:
                    return
                grew = len(state.text) - state.last_sent_len
                if (
                    time.monotonic() - state.last_edit < self.stream_interval
                    and grew < self.stream_min_new_chars
                ):
                    continue

                state.sequence += 1
                ok = await asyncio.to_thread(
                    self._update_stream_text_sync,
                    state.card_id,
                    state.text,
                    state.sequence,
                )
                if ok:
                    state.last_edit = time.monotonic()
                    state.last_sent_len = len(state.text)
                    state.last_text = state.text
                else:
                    state.failed = True
                    return
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - 单条流失败不能拖垮渠道
            logger.warning("飞书流式更新任务异常", exc_info=True)
            state.failed = True

    async def _finish_stream_state(self, chat_id: str, state: _StreamState) -> None:
        self._streams.pop(chat_id, None)
        text = state.text.strip()
        updated = False
        if state.card_id and not state.failed and text:
            if text != state.last_text:
                state.sequence += 1
                updated = await asyncio.to_thread(
                    self._update_stream_text_sync,
                    state.card_id,
                    text,
                    state.sequence,
                )
                if updated:
                    state.last_text = text
                    state.last_sent_len = len(text)
            else:
                # 最后一次增量已由后台 worker 写入卡片，避免重复 API 调用。
                self._stream_metrics.final_skip += 1
        if state.card_id:
            state.sequence += 1
            with suppress(Exception):
                await asyncio.to_thread(
                    self._close_stream_card_sync, state.card_id, state.sequence
                )
        if updated or not text:
            return
        if state.card_id and state.last_sent_len > 0:
            # 卡片已经显示过前面部分，只补发未成功写入的尾部，避免用户看到重复全文。
            tail = state.text[state.last_sent_len :].strip()
            if tail:
                self._stream_metrics.tail_fallback += 1
                await self._send_text_chunks(chat_id, f"（续）\n{tail}")
            return
        self._stream_metrics.text_fallback += 1
        # 卡片不可用、短回答或更新失败：退回普通文本分片。
        await self._send_text_chunks(chat_id, text)

    async def _send_text_chunks(self, chat_id: str, text: str) -> None:
        for chunk in split_text(text, self.max_message_chars, self.max_chunks):
            ok = await asyncio.to_thread(self._send_text_sync, chat_id, chunk)
            if not ok:
                break

    def stream_metrics(self) -> dict[str, int]:
        """返回飞书流式输出的累计计数（不重置），供基准/监控读取。"""
        metrics = self._stream_metrics
        return {
            "card_create": metrics.card_create,
            "card_update": metrics.card_update,
            "card_close": metrics.card_close,
            "card_retry": metrics.card_retry,
            "card_retry_success": metrics.card_retry_success,
            "card_fail": metrics.card_fail,
            "final_skip": metrics.final_skip,
            "text_fallback": metrics.text_fallback,
            "tail_fallback": metrics.tail_fallback,
        }

    def reset_stream_metrics(self) -> None:
        self._stream_metrics = _StreamMetrics()

    # ------------------------------------------------------------------
    # 入站
    # ------------------------------------------------------------------
    def _on_message_sync(self, data: Any) -> None:
        """SDK 线程回调：把事件投递到主事件循环。"""
        if not self._running or self._loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._on_message(data), self._loop)
        except RuntimeError:
            logger.debug("主事件循环已关闭，丢弃飞书消息")

    async def _on_message(self, data: Any) -> None:
        try:
            event = getattr(data, "event", None)
            message = getattr(event, "message", None)
            sender = getattr(event, "sender", None)
            if message is None or sender is None:
                return
            if getattr(sender, "sender_type", "") in ("bot", "app"):
                return

            message_id = getattr(message, "message_id", "") or ""
            chat_id = getattr(message, "chat_id", "") or ""
            chat_type = getattr(message, "chat_type", "") or ""
            message_type = getattr(message, "message_type", "") or ""
            if not (message_id and chat_id and chat_type and message_type):
                logger.debug("忽略字段不全的飞书消息事件")
                return
            if self.allowed_chats and chat_id not in self.allowed_chats:
                return
            if chat_type == "group":
                if self.group_policy == "off":
                    return
                if self.group_policy == "mention" and not self._is_bot_mentioned(
                    message
                ):
                    return

            if message_id in self._seen:
                return
            self._seen[message_id] = None
            while len(self._seen) > _DEDUPE_LIMIT:
                self._seen.popitem(last=False)

            if message_type != "text":
                logger.debug("暂不处理飞书消息类型 %s", message_type)
                return
            text = self._extract_text(message)
            if not text:
                return
            await self.bus.publish_inbound(
                InboundMessage(
                    channel=self.name,
                    sender=chat_id,
                    text=text,
                    session_key_override=f"{self.name}:{chat_id}",
                )
            )
        except Exception:  # noqa: BLE001 - 单条坏消息不能拖垮渠道
            logger.exception("处理飞书消息失败")

    def _is_bot_mentioned(self, message: Any) -> bool:
        raw = getattr(message, "content", "") or ""
        if "@_all" in raw:
            return True
        mentions = getattr(message, "mentions", None) or []
        if not mentions:
            return False
        if self._bot_open_id is None:
            # 拿不到机器人 open_id 时，任意 @ 都视为可能在叫机器人。
            return True
        for mention in mentions:
            identity = getattr(mention, "id", None)
            open_id = getattr(identity, "open_id", None) if identity else None
            if open_id and open_id == self._bot_open_id:
                return True
        return False

    def _extract_text(self, message: Any) -> str:
        raw = getattr(message, "content", "") or ""
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return ""
        if not isinstance(payload, dict):
            return ""
        text = payload.get("text")
        if not isinstance(text, str):
            return ""
        for mention in getattr(message, "mentions", None) or []:
            key = getattr(mention, "key", "") or ""
            if not key:
                continue
            identity = getattr(mention, "id", None)
            open_id = getattr(identity, "open_id", None) if identity else None
            if self._bot_open_id and open_id == self._bot_open_id:
                text = text.replace(key, "", 1).strip()
            else:
                name = getattr(mention, "name", "") or ""
                text = text.replace(key, f"@{name}" if name else key)
        return " ".join(text.split()).strip()

    @staticmethod
    def _warm_stream_api() -> None:
        try:
            import lark_oapi.api.cardkit.v1  # noqa: F401
        except Exception:  # noqa: BLE001 - 预热失败不影响主流程
            logger.debug("预热飞书 CardKit 模块失败", exc_info=True)

    # ------------------------------------------------------------------
    # 出站
    # ------------------------------------------------------------------
    def _send_content_sync(self, chat_id: str, msg_type: str, content: str) -> bool:
        if not chat_id or self._client is None:
            return False
        try:
            from lark_oapi.api.im.v1 import (
                CreateMessageRequest,
                CreateMessageRequestBody,
            )
        except ImportError:
            logger.error("缺少 lark-oapi，无法发送飞书消息")
            return False
        try:
            request = (
                CreateMessageRequest.builder()
                .receive_id_type("chat_id")
                .request_body(
                    CreateMessageRequestBody.builder()
                    .receive_id(chat_id)
                    .msg_type(msg_type)
                    .content(content)
                    .build()
                )
                .build()
            )
            response = self._client.im.v1.message.create(request)
            if not response.success():
                logger.error(
                    "飞书消息发送失败: code=%s msg=%s log_id=%s",
                    getattr(response, "code", None),
                    getattr(response, "msg", None),
                    _response_log_id(response),
                )
                return False
            return True
        except Exception:  # noqa: BLE001 - 发送失败只记日志
            logger.exception("飞书消息发送异常")
            return False

    def _send_text_sync(self, chat_id: str, text: str) -> bool:
        return self._send_content_sync(
            chat_id, "text", json.dumps({"text": text}, ensure_ascii=False)
        )

    # ------------------------------------------------------------------
    # CardKit 流式卡片
    # ------------------------------------------------------------------
    @staticmethod
    def _is_transient_card_exception(exc: BaseException) -> bool:
        name = type(exc).__name__.lower()
        if any(hint in name for hint in ("timeout", "connection", "ratelimit", "overload", "temporary")):
            return True
        text = str(exc)
        return any(code in text for code in ("408", "409", "429", "500", "502", "503", "504"))

    def _card_request(self, action: str, call, request):
        """执行一次 CardKit 写请求；429/5xx/网络异常做有限退避重试。

        非瞬时错误（权限、参数、缺少 CardKit 能力）立即返回失败，不浪费时间。
        返回 SDK 的 response；异常耗尽时返回 None。
        """
        for attempt in range(1, _CARD_RETRY_ATTEMPTS + 1):
            last_attempt = attempt >= _CARD_RETRY_ATTEMPTS
            transient = True
            response = None
            try:
                response = call(request)
            except Exception as exc:  # noqa: BLE001 - 网络/SDK 异常统一分类
                transient = self._is_transient_card_exception(exc)
                if last_attempt or not transient:
                    self._stream_metrics.card_fail += 1
                    logger.warning("飞书 CardKit %s失败: %s", action, exc, exc_info=True)
                    return None
            else:
                if response.success():
                    if attempt > 1:
                        self._stream_metrics.card_retry_success += 1
                    return response
                code = getattr(response, "code", 0)
                try:
                    code_int = int(code)
                except (TypeError, ValueError):
                    code_int = 0
                transient = code_int in _CARD_TRANSIENT_CODES
                if last_attempt or not transient:
                    self._stream_metrics.card_fail += 1
                    return response
            self._stream_metrics.card_retry += 1
            delay = min(_CARD_RETRY_BASE_SECONDS * (2 ** (attempt - 1)), 1.0)
            delay *= random.uniform(0.8, 1.2)
            logger.warning(
                "飞书 CardKit %s瞬时失败（第 %d/%d 次），%.2fs 后重试",
                action,
                attempt,
                _CARD_RETRY_ATTEMPTS,
                delay,
            )
            time.sleep(delay)
        self._stream_metrics.card_fail += 1
        return None

    def _create_stream_card_sync(self, chat_id: str, initial_text: str = "") -> str | None:
        """创建 CardKit 流式卡片（带首段文本）并发送到会话，返回 card_id。"""
        if not chat_id or self._client is None:
            return None
        try:
            from lark_oapi.api.cardkit.v1 import (
                CreateCardRequest,
                CreateCardRequestBody,
            )
        except ImportError:
            logger.warning("当前 lark-oapi 不支持 CardKit，流式输出回退为文本")
            return None
        card_json = {
            "schema": "2.0",
            "config": {
                "wide_screen_mode": True,
                "update_multi": True,
                "streaming_mode": True,
            },
            "body": {
                "elements": [
                    {
                        "tag": "markdown",
                        "content": initial_text,
                        "element_id": _STREAM_ELEMENT_ID,
                    }
                ]
            },
        }
        try:
            request = (
                CreateCardRequest.builder()
                .request_body(
                    CreateCardRequestBody.builder()
                    .type("card_json")
                    .data(json.dumps(card_json, ensure_ascii=False))
                    .build()
                )
                .build()
            )
            response = self._card_request(
                "创建卡片", self._client.cardkit.v1.card.create, request
            )
            if response is None or not response.success():
                logger.warning(
                    "创建飞书流式卡片失败: code=%s msg=%s",
                    getattr(response, "code", None),
                    getattr(response, "msg", None),
                )
                return None
            card_id = getattr(response.data, "card_id", None)
            if not card_id:
                return None
            content = json.dumps(
                {"type": "card", "data": {"card_id": card_id}},
                ensure_ascii=False,
            )
            if not self._send_content_sync(chat_id, "interactive", content):
                return None
            self._stream_metrics.card_create += 1
            return card_id
        except Exception:  # noqa: BLE001
            logger.warning("创建飞书流式卡片异常", exc_info=True)
            return None

    def _update_stream_text_sync(
        self, card_id: str, text: str, sequence: int
    ) -> bool:
        """更新流式卡片里的 markdown 元素。"""
        try:
            from lark_oapi.api.cardkit.v1 import (
                ContentCardElementRequest,
                ContentCardElementRequestBody,
            )
        except ImportError:
            return False
        try:
            request = (
                ContentCardElementRequest.builder()
                .card_id(card_id)
                .element_id(_STREAM_ELEMENT_ID)
                .request_body(
                    ContentCardElementRequestBody.builder()
                    .content(text)
                    .sequence(sequence)
                    .build()
                )
                .build()
            )
            response = self._card_request(
                "更新卡片", self._client.cardkit.v1.card_element.content, request
            )
            if response is None or not response.success():
                logger.debug(
                    "更新飞书流式卡片失败: code=%s msg=%s",
                    getattr(response, "code", None),
                    getattr(response, "msg", None),
                )
                return False
            self._stream_metrics.card_update += 1
            return True
        except Exception:  # noqa: BLE001
            logger.debug("更新飞书流式卡片异常", exc_info=True)
            return False

    def _close_stream_card_sync(self, card_id: str, sequence: int) -> bool:
        """关闭卡片的 streaming_mode，让会话列表退出“生成中”。"""
        try:
            from lark_oapi.api.cardkit.v1 import (
                SettingsCardRequest,
                SettingsCardRequestBody,
            )
        except ImportError:
            return False
        try:
            settings = json.dumps(
                {"config": {"streaming_mode": False}}, ensure_ascii=False
            )
            request = (
                SettingsCardRequest.builder()
                .card_id(card_id)
                .request_body(
                    SettingsCardRequestBody.builder()
                    .settings(settings)
                    .sequence(sequence)
                    .uuid(str(uuid.uuid4()))
                    .build()
                )
                .build()
            )
            response = self._card_request(
                "关闭卡片", self._client.cardkit.v1.card.settings, request
            )
            if response is None or not response.success():
                logger.debug(
                    "关闭飞书流式卡片失败: code=%s msg=%s",
                    getattr(response, "code", None),
                    getattr(response, "msg", None),
                )
                return False
            self._stream_metrics.card_close += 1
            return True
        except Exception:  # noqa: BLE001
            logger.debug("关闭飞书流式卡片异常", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # SDK 装配（子类/测试可覆写）
    # ------------------------------------------------------------------
    def _load_lark(self) -> Any:
        try:
            import lark_oapi as lark
        except ImportError as exc:
            raise RuntimeError(
                "飞书渠道需要 lark-oapi：pip install \"workloom[feishu]\""
            ) from exc
        return lark

    def _domain_value(self, lark: Any) -> str:
        if self.domain == "lark":
            with suppress(ImportError):
                from lark_oapi.core.const import LARK_DOMAIN

                return LARK_DOMAIN
            return _LARK_DOMAIN
        with suppress(ImportError):
            from lark_oapi.core.const import FEISHU_DOMAIN

            return FEISHU_DOMAIN
        return _FEISHU_DOMAIN

    def _build_client(self, lark: Any) -> Any:
        return (
            lark.Client.builder()
            .app_id(self.app_id)
            .app_secret(self.app_secret)
            .domain(self._domain_value(lark))
            .log_level(lark.LogLevel.INFO)
            .build()
        )

    def _build_ws_client(self, lark: Any, handler: Any) -> Any:
        return lark.ws.Client(
            self.app_id,
            self.app_secret,
            domain=self._domain_value(lark),
            event_handler=handler,
            log_level=lark.LogLevel.INFO,
        )

    def _fetch_bot_open_id(self) -> str | None:
        """通过 /open-apis/bot/v3/info 取机器人 open_id，用于精确 @ 判断。"""
        client = self._client
        if client is None:
            return None
        try:
            import lark_oapi as lark

            request = (
                lark.BaseRequest.builder()
                .http_method(lark.HttpMethod.GET)
                .uri("/open-apis/bot/v3/info")
                .token_types({lark.AccessTokenType.APP})
                .build()
            )
            response = client.request(request)
            if not response.success():
                logger.warning(
                    "读取飞书机器人信息失败: code=%s msg=%s",
                    getattr(response, "code", None),
                    getattr(response, "msg", None),
                )
                return None
            payload = json.loads(response.raw.content)
            data = payload.get("data") or payload
            bot = data.get("bot") or {}
            open_id = bot.get("open_id")
            return open_id if isinstance(open_id, str) else None
        except Exception:  # noqa: BLE001 - 拿不到就退化为任意 @
            logger.warning("读取飞书机器人信息异常", exc_info=True)
            return None


def _response_log_id(response: Any) -> str:
    get_log_id = getattr(response, "get_log_id", None)
    if callable(get_log_id):
        with suppress(Exception):
            return str(get_log_id())
    return ""