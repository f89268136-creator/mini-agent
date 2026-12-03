"""长期记忆：按会话/用户隔离的 JSONL 存储、作用域与提示词注入。"""

from .factory import build_memory_backend
from .hybrid import HybridMemoryBackend
from .scope import (
    MemoryScope,
    current_memory_scope,
    current_scope,
    memory_scope,
)
from .store import (
    MAX_ENTRY_CHARS,
    MemoryBackend,
    MemoryEntry,
    MemoryStore,
    configure_memory_store,
    get_memory_store,
)

__all__ = [
    "MAX_ENTRY_CHARS",
    "MemoryBackend",
    "MemoryEntry",
    "MemoryScope",
    "MemoryStore",
    "HybridMemoryBackend",
    "build_memory_backend",
    "configure_memory_store",
    "get_memory_store",
    "current_memory_scope",
    "current_scope",
    "memory_scope",
]
