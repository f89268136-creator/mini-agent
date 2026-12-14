"""OpenAI 兼容 API 的协议转换（由 FastAPI 路由层调用，纯函数便于单测）。

只负责“OpenAI 请求/响应 JSON 与 SSE 文本”的纯函数，便于单测与将来换传输层。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass

_USER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ChatParams:
    """一次 `/v1/chat/completions` 请求解析后的最小参数集。"""

    text: str
    stream: bool
    user: str
    model: str | None = None


def normalize_user(value: object) -> str:
    """把 ``user`` 字段收敛成合法会话键；非法值用哈希避免串号。"""
    if isinstance(value, str) and _USER_RE.match(value.strip()):
        return value.strip()
    if isinstance(value, str) and value.strip():
        digest = hashlib.sha256(value.strip().encode("utf-8")).hexdigest()[:16]
        return f"u_{digest}"
    return "default"


def _content_text(content: object) -> str:
    """从 content 字符串或 OpenAI 的 content 数组里取纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                raise ValueError("content 数组的元素必须是对象")
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif item.get("type") == "image_url":
                raise ValueError("当前版本暂不支持 image_url 内容")
            else:
                raise ValueError("content 数组只支持 text 类型")
        return "".join(parts)
    raise ValueError("message.content 必须是字符串或 content 数组")


def parse_chat_request(payload: dict) -> ChatParams:
    """校验并提取首版支持字段；失败抛 ``ValueError``（调用方映射 400）。"""
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    stream = payload.get("stream", False)
    if stream is not None and not isinstance(stream, bool):
        raise ValueError("stream 必须是布尔值")
    model = payload.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError("model 必须是字符串")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 必须是非空数组")
    text = ""
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("messages 的元素必须是对象")
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"不支持的 role: {role!r}")
        content = _content_text(message.get("content"))
        if role == "user":
            text = content
        elif role == "system" and not text:
            # 首版：把首条 system 当作前置上下文拼进提问（不改变会话历史）。
            text = f"[系统指令]\n{content}\n\n"
    if not text.strip():
        raise ValueError("最后一条 user 消息不能为空")
    return ChatParams(
        text=text,
        stream=bool(stream),
        user=normalize_user(payload.get("user")),
        model=model.strip() if isinstance(model, str) else None,
    )


def model_list(model: str) -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": model or "mini-agent",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "mini-agent",
            }
        ],
    }


def completion_payload(
    model: str,
    answer: str,
    usage: dict | None,
    *,
    session: str,
) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model or "mini-agent",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }
        ],
        "usage": usage
        or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "session_id": session,
    }


def chunk_payload(
    model: str,
    *,
    delta: dict,
    finish_reason: str | None = None,
    session: str | None = None,
) -> dict:
    payload = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model or "mini-agent",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if session:
        payload["session_id"] = session
    return payload


def sse_bytes(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"


from ..utils.observability import current_request_id


_RETRYABLE_CODES = frozenset({"rate_limited", "timeout", "service_unavailable"})


def error_payload(
    message: str,
    *,
    code: str = "invalid_request_error",
    retryable: bool | None = None,
) -> dict:
    if retryable is None:
        retryable = code in _RETRYABLE_CODES
    return {
        "error": {
            "message": message,
            "type": code,
            "code": code,
            "retryable": retryable,
            "request_id": current_request_id() or None,
        }
    }