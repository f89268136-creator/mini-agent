"""会话导出/导入：正文、摘要、长期记忆与任务清单打成单个 JSON bundle。

格式带 ``schema_version``，导入侧严格校验后再写库；导出只读，不改动任何状态。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

SCHEMA_VERSION = 1
MAX_BUNDLE_BYTES = 10 * 1024 * 1024


class BundleError(ValueError):
    """bundle 结构不合法（调用方映射 400）。"""


class BundleExistsError(ValueError):
    """目标会话已存在且未允许覆盖（调用方映射 409）。"""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_bundle(session_key: str, session, memory, todos) -> dict[str, Any]:
    """把会话对象与记忆/清单条目序列化成一个可下载 JSON 对象。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "exported_at": _now(),
        "session_key": session_key,
        "session": {
            "summary": getattr(session, "summary", "") or "",
            "summary_messages": int(getattr(session, "summary_messages", 0) or 0),
            "messages": [
                message.to_dict(include_metadata=True)
                for message in getattr(session, "messages", [])
            ],
        },
        "memory": [entry.to_dict() for entry in memory],
        "todos": [item.to_dict() for item in todos],
    }


def validate_bundle(data: object) -> dict[str, Any]:
    """校验 bundle 外形；不做具体消息解析（交给会话层）。"""
    if not isinstance(data, dict):
        raise BundleError("导入内容必须是 JSON 对象")
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise BundleError(
            f"不支持的 bundle 版本 {version!r}（当前只支持 {SCHEMA_VERSION}）"
        )
    session = data.get("session")
    if not isinstance(session, dict):
        raise BundleError("bundle.session 必须是对象")
    messages = session.get("messages")
    if not isinstance(messages, list):
        raise BundleError("bundle.session.messages 必须是数组")
    for item in messages:
        if not isinstance(item, dict) or not isinstance(item.get("role"), str):
            raise BundleError("bundle 中的消息必须是带 role 的对象")
    for field in ("memory", "todos"):
        values = data.get(field, [])
        if values is None:
            data[field] = []
            continue
        if not isinstance(values, list):
            raise BundleError(f"bundle.{field} 必须是数组")
    for entry in data.get("memory") or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
            raise BundleError("bundle.memory 的条目必须包含 text 字符串")
    for item in data.get("todos") or []:
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            raise BundleError("bundle.todos 的条目必须包含 content 字符串")
    return data


def decode_messages(session: dict[str, Any]):
    """把 bundle 里的消息字典转成 ``Message`` 列表；坏行直接报错而不是跳过。"""
    from ..session.manager import _message_from_dict

    messages = []
    for raw in session.get("messages") or []:
        try:
            messages.append(_message_from_dict(raw))
        except (KeyError, TypeError, ValueError) as exc:
            raise BundleError(f"消息无法解析: {exc}") from exc
    summary = str(session.get("summary") or "")
    summary_messages = int(session.get("summary_messages") or 0)
    return messages, summary, summary_messages