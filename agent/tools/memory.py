"""长期记忆工具：模型显式保存 / 检索 / 删除会话级或用户级事实。

作用域由 ``scope`` 参数选择：

- ``session``：仅当前会话（默认，行为与旧版一致）；
- ``user``：同一用户的所有会话共享，需要配置 ``memory_cross_session=true``。

具体 owner（哪个会话、哪个用户）来自 ``ContextVar``，模型只能选枚举，
不能伪造 session_key / user_id。
"""

from __future__ import annotations

from ...memory.scope import current_scope
from ...memory.store import MemoryEntry, get_memory_store
from .registry import register_tool

_SAVE_SCOPES = ("session", "user")
_READ_SCOPES = ("all", "session", "user")

_SAVE_PARAMETERS = {
    "type": "object",
    "properties": {
        "text": {
            "type": "string",
            "description": "要记住的事实、偏好或约定，单条不超过 2000 字符",
        },
        "scope": {
            "type": "string",
            "enum": list(_SAVE_SCOPES),
            "description": (
                "session=只对当前会话有意义；user=跨会话长期有效"
                "（身份、偏好、长期约定，需开启 memory_cross_session）"
            ),
        },
    },
    "required": ["text"],
}

_SEARCH_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "检索关键词"},
        "limit": {"type": "integer", "description": "返回条数，1..20，默认 5"},
        "scope": {
            "type": "string",
            "enum": list(_READ_SCOPES),
            "description": "all=会话+用户；session=仅当前会话；user=仅用户级",
        },
    },
    "required": ["query"],
}

_LIST_PARAMETERS = {
    "type": "object",
    "properties": {
        "limit": {"type": "integer", "description": "最多显示条数，默认 20，上限 100"},
        "scope": {
            "type": "string",
            "enum": list(_READ_SCOPES),
            "description": "all=会话+用户；session=仅当前会话；user=仅用户级",
        },
    },
}

_FORGET_PARAMETERS = {
    "type": "object",
    "properties": {
        "entry_id": {"type": "string", "description": "记忆 id，来自 memory_list/search"},
        "scope": {
            "type": "string",
            "enum": list(_READ_SCOPES),
            "description": "在哪个作用域删除；默认 session",
        },
    },
    "required": ["entry_id"],
}


def _memory_available() -> bool:
    store = get_memory_store()
    return store is not None and store.enabled


def _store_error() -> str:
    store = get_memory_store()
    if store is None:
        return "长期记忆未配置（只有 MiniBot 会装配长期记忆）。"
    if not store.enabled:
        return "长期记忆已禁用（memory_enabled=false）。"
    if current_scope() is None:
        return "无法确定当前会话，长期记忆操作被拒绝。"
    return ""


def _clamp_limit(value: int, default: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(number, maximum))


def _resolve(scope: str, *, allow_all: bool) -> tuple[str, str]:
    """校验 scope 并返回规范化值；出错时返回 (\"\", 错误信息)。"""
    value = (scope or "session").strip().lower()
    allowed = _READ_SCOPES if allow_all else _SAVE_SCOPES
    if value not in allowed:
        return "", f"scope 只能是 {' / '.join(allowed)}。"
    if value == "all":
        return value, ""
    context = current_scope()
    if context is None:
        return "", "无法确定当前会话，长期记忆操作被拒绝。"
    if context.key(value) is None:
        return "", "跨会话记忆未启用（memory_cross_session=false）。"
    return value, ""


def _scoped_keys(value: str) -> list[tuple[str, str]]:
    """把 scope 解析成 [(标签, 存储键)]；user 未启用时自动略过。"""
    context = current_scope()
    if context is None:
        return []
    if value == "all":
        keys = [("会话", context.session_key)]
        user_key = context.key("user")
        if user_key is not None:
            keys.append(("用户", user_key))
        return keys
    key = context.key(value)
    if key is None:
        return []
    return [("会话" if value == "session" else "用户", key)]


@register_tool(
    available=_memory_available,
    parameters=_SAVE_PARAMETERS,
    side_effect_kind="memory",
)
def memory_save(text: str, scope: str = "session") -> str:
    """把值得长期记住的事实、偏好或约定写入长期记忆。

    ``scope="session"`` 只对当前会话生效；``scope="user"`` 写入用户级记忆，
    该用户的所有会话都能看到（需要开启 memory_cross_session）。
    """
    error = _store_error()
    if error:
        return error
    value, problem = _resolve(scope, allow_all=False)
    if problem:
        return f"保存失败：{problem}"

    store = get_memory_store()
    context = current_scope()
    assert store is not None and context is not None
    key = context.key(value)
    if key is None:  # 理论上 _resolve 已拦住
        return "保存失败：该作用域不可用。"
    try:
        entry, duplicate = store.add(key, text)
    except (ValueError, RuntimeError) as exc:
        return f"保存失败：{exc}"
    if duplicate:
        return f"这条记忆已存在（id={entry.id}），未重复保存。"
    scope_label = "用户级" if value == "user" else "当前会话"
    return (
        f"已保存{scope_label}长期记忆（id={entry.id}，"
        f"该作用域共 {store.count(key)} 条）。"
    )


@register_tool(
    available=_memory_available,
    parameters=_SEARCH_PARAMETERS,
)
def memory_search(query: str, limit: int = 5, scope: str = "all") -> str:
    """在长期记忆里检索相关条目；默认同时搜索当前会话与用户级记忆。"""
    error = _store_error()
    if error:
        return error
    value, problem = _resolve(scope, allow_all=True)
    if problem:
        return problem

    store = get_memory_store()
    assert store is not None
    limit = _clamp_limit(limit, 5, 20)
    hits: list[tuple[str, MemoryEntry]] = []
    for label, key in _scoped_keys(value):
        hits.extend((label, entry) for entry in store.search(key, query, limit=limit))

    if not hits:
        return "没有检索到相关记忆。"
    # 同一段文字可能同时存在于会话与用户级，展示时按文本去重，保留更新的。
    unique: list[tuple[str, MemoryEntry]] = []
    seen: set[str] = set()
    for label, entry in sorted(hits, key=lambda item: item[1].created_at, reverse=True):
        if entry.text in seen:
            continue
        seen.add(entry.text)
        unique.append((label, entry))
    unique = unique[:limit]
    lines = [f"找到 {len(unique)} 条相关记忆（新的在前）："]
    lines.extend(
        f"[{label}] [{entry.id}] {entry.created_at[:10]} {entry.text}"
        for label, entry in unique
    )
    return "\n".join(lines)


@register_tool(
    available=_memory_available,
    parameters=_LIST_PARAMETERS,
)
def memory_list(limit: int = 20, scope: str = "session") -> str:
    """列出长期记忆条目与可删除的 id；默认只看当前会话。"""
    error = _store_error()
    if error:
        return error
    value, problem = _resolve(scope, allow_all=True)
    if problem:
        return problem

    store = get_memory_store()
    assert store is not None
    limit = _clamp_limit(limit, 20, 100)
    sections: list[str] = []
    for label, key in _scoped_keys(value):
        entries = store.entries(key)
        if not entries:
            sections.append(f"{label}长期记忆：暂无。")
            continue
        shown = list(reversed(entries))[:limit]
        sections.append(
            f"{label}长期记忆（共 {len(entries)} 条，显示最近 {len(shown)} 条）："
        )
        sections.extend(
            f"[{entry.id}] {entry.created_at[:10]} {entry.text}"
            for entry in shown
        )
    return "\n".join(sections) if sections else "当前没有可用的记忆作用域。"


@register_tool(
    available=_memory_available,
    parameters=_FORGET_PARAMETERS,
    side_effect_kind="memory",
)
def memory_forget(entry_id: str, scope: str = "session") -> str:
    """按 id 删除一条长期记忆；id 来自 memory_list / memory_search。"""
    error = _store_error()
    if error:
        return error
    value, problem = _resolve(scope, allow_all=True)
    if problem:
        return problem

    store = get_memory_store()
    assert store is not None
    key_input = entry_id.strip()
    if not key_input:
        return "entry_id 不能为空。"

    for label, key in _scoped_keys(value):
        if store.remove(key, key_input):
            return f"已从{label}长期记忆删除 {key_input}。"
    return f"没有找到 id 为 {key_input} 的记忆（作用域：{value}）。"