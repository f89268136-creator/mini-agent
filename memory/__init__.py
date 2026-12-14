"""长期记忆：默认写入用户级 SQLite 状态库；JSONL 仅作旧配置兼容后端。"""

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
