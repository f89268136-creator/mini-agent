"""把"当前会话与用户身份"传给工具线程。

工具函数只拿得到模型给的参数，拿不到 AgentLoop 的 session_key / user_id。
这里用 ContextVar 在每次处理消息时设置作用域；``asyncio.to_thread`` 会复制
执行上下文，因此记忆工具在工作线程里仍能读到正确的作用域。

作用域只在 AgentLoop 内部设置，模型无法通过工具参数伪造 owner：
``memory_save(scope="user")`` 里的 ``user`` 是枚举，具体 user_key 来自这里。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class MemoryScope:
    """一次请求可用的记忆作用域。"""

    session_key: str
    # 跨会话记忆的 owner；仅在 cross_session=True 时可用。
    user_key: str | None = None
    cross_session: bool = False

    def key(self, scope: str) -> str | None:
        """把作用域名解析成存储键；不可用时返回 None。"""
        if scope == "session":
            return self.session_key
        if scope == "user" and self.cross_session and self.user_key:
            return f"user:{self.user_key}"
        return None


_current: ContextVar[MemoryScope | None] = ContextVar(
    "mini_agent_memory_scope", default=None
)


def current_scope() -> MemoryScope | None:
    return _current.get()


def current_memory_scope() -> str | None:
    """当前会话键；保持旧接口，todo 等工具只依赖会话。"""
    scope = _current.get()
    return scope.session_key if scope is not None else None


@contextmanager
def memory_scope(
    session_key: str,
    *,
    user_key: str | None = None,
    cross_session: bool = False,
) -> Iterator[None]:
    token = _current.set(
        MemoryScope(
            session_key=session_key,
            user_key=user_key,
            cross_session=cross_session,
        )
    )
    try:
        yield
    finally:
        _current.reset(token)