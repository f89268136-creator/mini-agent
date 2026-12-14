"""长期记忆后端工厂：默认 Mem0（LLM 抽取 + 本地 Qdrant）；local/hybrid 保留为可选。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .store import MemoryBackend, MemoryStore

if TYPE_CHECKING:
    from ..config import MiniConfig
    from ..state.db import StateDB

logger = logging.getLogger(__name__)


def _build_local(config: MiniConfig, db: "StateDB | None") -> MemoryBackend:
    """本地记忆：有状态库就写 SQLite，否则退回旧 JSONL。"""
    if db is not None:
        from ..state.memory_store import SQLiteMemoryStore

        return SQLiteMemoryStore(
            db,
            user_id=config.user_id,
            max_entries=config.memory_max_entries,
            enabled=config.memory_enabled,
            directory=config.memory_dir,
        )
    return MemoryStore(
        config.memory_dir,
        max_entries=config.memory_max_entries,
        enabled=config.memory_enabled,
    )


def build_memory_backend(
    config: MiniConfig, db: "StateDB | None" = None
) -> MemoryBackend:
    """按 ``memory_backend`` 构造后端；Mem0 只在启用记忆时才导入。"""
    if config.memory_backend == "mem0" and config.memory_enabled:
        from .mem0_store import Mem0Store

        return Mem0Store(
            model=config.model,
            api_key=config.api_key,
            api_base=config.api_base,
            embedding_model=config.mem0_embedding_model or config.embedding_model,
            embedding_dims=config.mem0_embedding_dims,
            directory=config.mem0_dir,
            max_entries=config.memory_max_entries,
            enabled=True,
            custom_categories=config.mem0_custom_categories,
        )

    if config.memory_backend == "hybrid" and config.memory_enabled:
        from .hybrid import HybridMemoryBackend

        session = _build_local(config, db)
        try:
            from .mem0_store import Mem0Store

            user: MemoryBackend = Mem0Store(
                model=config.model,
                api_key=config.api_key,
                api_base=config.api_base,
                embedding_model=config.mem0_embedding_model
                or config.embedding_model,
                embedding_dims=config.mem0_embedding_dims,
                directory=config.mem0_dir,
                max_entries=config.memory_max_entries,
                enabled=True,
                custom_categories=config.mem0_custom_categories,
            )
        except Exception as exc:  # noqa: BLE001 - 缺依赖/初始化失败时保持可用
            logger.warning(
                "Mem0 不可用，用户级记忆回退本地 MemoryStore：%s", exc
            )
            user = _build_local(config, db)
        return HybridMemoryBackend(session, user)

    return _build_local(config, db)
