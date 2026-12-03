"""混合记忆后端：会话记忆用本地 JSONL，用户级跨会话记忆用 Mem0。

- ``session_key`` 开头的 key → 本地 ``MemoryStore``（精确、零依赖、可审计）；
- ``user:<user_id>`` 开头的 key → ``Mem0Store``（语义召回、自动抽取/合并）。

ContextBuilder、记忆工具和 /memory 命令都只依赖 ``MemoryBackend`` 接口，
因此不需要知道当前 key 由哪个后端处理。
"""

from __future__ import annotations

from .store import MemoryBackend, MemoryEntry


class HybridMemoryBackend:
    """按 key 前缀把请求路由到本地后端或 Mem0。"""

    def __init__(self, session: MemoryBackend, user: MemoryBackend):
        self.session = session
        self.user = user
        self.enabled = bool(session.enabled and user.enabled)

    @staticmethod
    def _is_user_key(key: str) -> bool:
        return key.startswith("user:")

    def _backend(self, key: str) -> MemoryBackend:
        return self.user if self._is_user_key(key) else self.session

    def entries(self, key: str) -> list[MemoryEntry]:
        return self._backend(key).entries(key)

    def count(self, key: str) -> int:
        return self._backend(key).count(key)

    def search(self, key: str, query: str, limit: int = 5) -> list[MemoryEntry]:
        return self._backend(key).search(key, query, limit=limit)

    def render(self, key: str, max_chars: int, query: str = "") -> str:
        return self._backend(key).render(key, max_chars, query)

    def add(self, key: str, text: str) -> tuple[MemoryEntry, bool]:
        return self._backend(key).add(key, text)

    def remove(self, key: str, entry_id: str) -> bool:
        return self._backend(key).remove(key, entry_id)

    def clear(self, key: str) -> int:
        return self._backend(key).clear(key)

    def close(self) -> None:
        for backend in (self.session, self.user):
            close = getattr(backend, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - 关闭失败不影响退出
                    pass