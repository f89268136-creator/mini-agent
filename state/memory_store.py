"""SQLite 长期记忆：会话级/用户级记忆都进同一个状态库。

保留原 ``MemoryBackend`` 接口（entries/search/render/add/remove/clear），
把 JSONL 文件换成 ``memory_entries`` 表；首次启用时从旧
``.mini_agent_memory/*.jsonl`` 一次性导入，旧文件保留。

搜索仍是本地关键词打分（与 JSONL 版一致），不依赖嵌入服务；
Mem0 仍由 ``memory_backend=mem0`` / ``hybrid`` 单独负责用户级语义记忆。
"""

from __future__ import annotations

import json
import logging
import os
import uuid

from ..memory.store import (
    MAX_ENTRY_CHARS,
    MemoryEntry,
    _query_terms,
    normalize_text,
    render_entries,
)
from ..utils.naming import recover_key_from_filename
from .db import StateDB, now_iso

logger = logging.getLogger(__name__)

_MAX_SEARCH_RESULTS = 20


class SQLiteMemoryStore:
    """按 scope_key 隔离的长期记忆（scope_key 即 session_key 或 user:<id>）。"""

    def __init__(
        self,
        db: StateDB,
        *,
        user_id: str = "local",
        max_entries: int = 200,
        enabled: bool = True,
        directory: str | None = None,
    ) -> None:
        self.db = db
        self.user_id = str(user_id or "local").strip() or "local"
        self.max_entries = max(1, int(max_entries))
        self.enabled = bool(enabled)
        self.directory = directory
        if self.enabled and directory:
            self.migrate_from_jsonl(directory)

    # ------------------------------------------------------------------
    # 读
    # ------------------------------------------------------------------
    def entries(self, key: str) -> list[MemoryEntry]:
        if not self.enabled:
            return []
        rows = self.db.query(
            "SELECT entry_id, text, created_at FROM memory_entries"
            " WHERE user_id = ? AND scope_key = ? ORDER BY id",
            (self.user_id, key),
        )
        return [
            MemoryEntry(
                id=str(row["entry_id"]),
                text=str(row["text"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def count(self, key: str) -> int:
        if not self.enabled:
            return 0
        row = self.db.query_one(
            "SELECT COUNT(*) AS total FROM memory_entries"
            " WHERE user_id = ? AND scope_key = ?",
            (self.user_id, key),
        )
        return int(row["total"]) if row is not None else 0

    def search(self, key: str, query: str, limit: int = 5) -> list[MemoryEntry]:
        lowered, terms = _query_terms(query)
        if not lowered:
            return []
        limit = max(1, min(int(limit), _MAX_SEARCH_RESULTS))
        scored: list[tuple[int, int, MemoryEntry]] = []
        for index, entry in enumerate(self.entries(key)):
            text = entry.text.lower()
            score = 5 if lowered in text else 0
            for term in terms:
                hits = text.count(term)
                if hits:
                    score += min(hits, 3)
            if score:
                scored.append((score, index, entry))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [entry for _, _, entry in scored[:limit]]

    def render(self, key: str, max_chars: int, query: str = "") -> str:
        return render_entries(self.entries(key), max_chars)

    # ------------------------------------------------------------------
    # 写
    # ------------------------------------------------------------------
    def add(self, key: str, text: str) -> tuple[MemoryEntry, bool]:
        if not self.enabled:
            raise RuntimeError("长期记忆已禁用（memory_enabled=false）")
        normalized = normalize_text(text)
        if not normalized:
            raise ValueError("记忆内容不能为空")
        if len(normalized) > MAX_ENTRY_CHARS:
            raise ValueError(f"单条记忆不能超过 {MAX_ENTRY_CHARS} 字符")

        created_at = now_iso()
        with self.db.transaction() as connection:
            existing = connection.execute(
                "SELECT entry_id FROM memory_entries"
                " WHERE user_id = ? AND scope_key = ? AND text = ?"
                " ORDER BY id DESC LIMIT 1",
                (self.user_id, key, normalized),
            ).fetchone()
            if existing is not None:
                entry_id = str(existing["entry_id"])
                connection.execute(
                    "DELETE FROM memory_entries"
                    " WHERE user_id = ? AND scope_key = ? AND entry_id = ?",
                    (self.user_id, key, entry_id),
                )
            else:
                entry_id = uuid.uuid4().hex[:12]
            connection.execute(
                "INSERT INTO memory_entries"
                "(user_id, scope_key, entry_id, text, created_at)"
                " VALUES(?, ?, ?, ?, ?)",
                (self.user_id, key, entry_id, normalized, created_at),
            )
            connection.execute(
                "DELETE FROM memory_entries WHERE user_id = ? AND scope_key = ?"
                " AND id NOT IN ("
                "  SELECT id FROM memory_entries WHERE user_id = ? AND scope_key = ?"
                "  ORDER BY id DESC LIMIT ?)",
                (self.user_id, key, self.user_id, key, self.max_entries),
            )
        return (
            MemoryEntry(id=entry_id, text=normalized, created_at=created_at),
            existing is not None,
        )

    def remove(self, key: str, entry_id: str) -> bool:
        if not self.enabled:
            return False
        with self.db.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM memory_entries"
                " WHERE user_id = ? AND scope_key = ? AND entry_id = ?",
                (self.user_id, key, entry_id),
            )
        return bool(cursor.rowcount)

    def clear(self, key: str) -> int:
        if not self.enabled:
            return 0
        with self.db.transaction() as connection:
            total = connection.execute(
                "SELECT COUNT(*) AS total FROM memory_entries"
                " WHERE user_id = ? AND scope_key = ?",
                (self.user_id, key),
            ).fetchone()["total"]
            connection.execute(
                "DELETE FROM memory_entries WHERE user_id = ? AND scope_key = ?",
                (self.user_id, key),
            )
        return int(total or 0)

    # ------------------------------------------------------------------
    # JSONL -> SQLite 一次性迁移
    # ------------------------------------------------------------------
    def migrate_from_jsonl(self, directory: str) -> None:
        flag_key = f"memory_jsonl_imported:{self.user_id}"
        if self.db.get_meta(flag_key):
            return
        if not os.path.isdir(directory):
            self.db.set_meta(flag_key, now_iso())
            return

        imported = 0
        for name in sorted(os.listdir(directory)):
            if not name.endswith(".jsonl"):
                continue
            key = recover_key_from_filename(name[: -len(".jsonl")])
            if key is None:
                logger.warning("无法从旧记忆文件名反推 scope，已跳过: %s", name)
                continue
            if self.count(key) > 0:
                continue
            entries: list[MemoryEntry] = []
            try:
                with open(os.path.join(directory, name), encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entries.append(MemoryEntry.from_dict(json.loads(line)))
                        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                            continue
            except OSError as exc:
                logger.warning("读取旧记忆文件失败 %s: %s", name, exc)
                continue
            if not entries:
                continue
            with self.db.transaction() as connection:
                connection.executemany(
                    "INSERT OR IGNORE INTO memory_entries"
                    "(user_id, scope_key, entry_id, text, created_at)"
                    " VALUES(?, ?, ?, ?, ?)",
                    [
                        (
                            self.user_id,
                            key,
                            entry.id,
                            entry.text,
                            entry.created_at,
                        )
                        for entry in entries[-self.max_entries :]
                    ],
                )
            imported += len(entries)

        self.db.set_meta(flag_key, now_iso())
        if imported:
            logger.info(
                "已从 JSONL 迁移 %d 条记忆到状态库: %s", imported, self.db.path
            )


__all__ = ["SQLiteMemoryStore"]