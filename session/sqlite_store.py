"""SQLite 会话后端：按 user_id + session_key 保存会话与消息。

它复用 :class:`~mini_agent.session.manager.SessionManager` 的内存缓存、
保存水位线与历史裁剪逻辑，只替换"落盘"部分。消息以原始 OpenAI JSON
负载存储，因此工具调用、metadata、用量等字段不需要逐列映射。

首次切换后端时会把同目录下已有的 ``*.jsonl`` + ``*.meta.json`` 导入一次；
旧文件保留不删，便于回滚。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime

from ..state.db import StateDB
from ..utils.naming import recover_key_from_filename, safe_key
from .manager import Session, SessionManager, _message_from_dict

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")





class SQLiteSessionManager(SessionManager):
    """把会话正文与摘要写入用户级 SQLite 库。"""

    def __init__(
        self,
        storage_dir: str,
        system_prompt: str,
        history_limit: int = 50,
        *,
        db: StateDB | None = None,
        db_path: str | None = None,
        user_id: str = "local",
        migrate: bool = True,
    ) -> None:
        super().__init__(storage_dir, system_prompt, history_limit)
        if db is not None and db_path is not None:
            raise ValueError("db 与 db_path 只能指定一个")
        self.db = db or StateDB(db_path or os.path.join(storage_dir, "state.db"))
        clean_user = str(user_id or "local").strip() or "local"
        self.user_id = clean_user
        if migrate:
            self._migrate_jsonl()
        self._ensure_default_workspace()

    # ------------------------------------------------------------------
    # 读
    # ------------------------------------------------------------------
    def _load_from_disk(self, key: str) -> Session:
        row = self.db.query_one(
            "SELECT summary, summary_messages FROM sessions"
            " WHERE user_id = ? AND session_key = ?",
            (self.user_id, key),
        )
        summary = str(row["summary"]) if row is not None else ""
        summary_messages = int(row["summary_messages"]) if row is not None else 0

        messages = []
        bad_lines = 0
        records = self.db.query(
            "SELECT seq, payload FROM messages"
            " WHERE user_id = ? AND session_key = ? ORDER BY seq",
            (self.user_id, key),
        )
        for record in records:
            try:
                payload = json.loads(str(record["payload"]))
                messages.append(_message_from_dict(payload))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                bad_lines += 1
                if bad_lines <= 3:
                    logger.warning(
                        "会话 %s 的第 %s 条消息损坏，已跳过: %s",
                        key,
                        record["seq"],
                        exc,
                    )
        if bad_lines:
            logger.warning(
                "会话 %s 共有 %d 条消息损坏，将在下次保存时重写", key, bad_lines
            )
            self._needs_rewrite.add(key)
        return Session(
            key=key,
            messages=messages,
            summary=summary,
            summary_messages=summary_messages,
        )

    def exists(self, key: str) -> bool:
        return key in self._cache or self._session_exists(key)

    def list_sessions(self, prefix: str = "") -> list[dict[str, object]]:
        rows = self.db.query(
            "SELECT s.session_key, s.title, s.updated_at,"
            " COALESCE(w.workspace_id, 'default') AS workspace_id,"
            " COUNT(m.seq) AS message_count"
            " FROM sessions s LEFT JOIN messages m"
            " ON m.user_id = s.user_id AND m.session_key = s.session_key"
            " LEFT JOIN session_workspaces w"
            " ON w.user_id = s.user_id AND w.session_key = s.session_key"
            " WHERE s.user_id = ? AND substr(s.session_key, 1, ?) = ?"
            " GROUP BY s.session_key, s.title, s.updated_at, w.workspace_id"
            " ORDER BY s.updated_at DESC",
            (self.user_id, len(prefix), prefix),
        )
        items: dict[str, dict[str, object]] = {}
        for row in rows:
            key = str(row["session_key"])
            items[key] = {
                "key": key,
                "title": str(row["title"] or "新对话"),
                "updated_at": str(row["updated_at"] or ""),
                "messages": int(row["message_count"] or 0),
                "workspace": str(row["workspace_id"] or "default"),
            }
        for key, session in self._cache.items():
            if not key.startswith(prefix) or key in items:
                continue
            items[key] = {
                "key": key,
                "title": self._session_title(session),
                "updated_at": "",
                "messages": len(session.messages),
                "workspace": self.session_workspace(key),
            }
        return sorted(
            items.values(), key=lambda item: str(item["updated_at"]), reverse=True
        )

    

    # ------------------------------------------------------------------
    # 写
    # ------------------------------------------------------------------
    async def _save_locked(self, session: Session) -> None:
        await asyncio.to_thread(self._save_blocking, session)

    def _save_blocking(self, session: Session) -> None:
        saved = self._saved_counts.get(session.key, 0)
        must_rewrite = (
            session.key in self._needs_rewrite or len(session.messages) < saved
        )
        now = _now_iso()
        with self.db.transaction() as connection:
            if must_rewrite:
                connection.execute(
                    "DELETE FROM messages WHERE user_id = ? AND session_key = ?",
                    (self.user_id, session.key),
                )
            start = 0 if must_rewrite else saved
            rows = [
                (
                    self.user_id,
                    session.key,
                    start + index,
                    json.dumps(message.to_dict(include_metadata=True), ensure_ascii=False),
                )
                for index, message in enumerate(session.messages[start:])
            ]
            if rows:
                connection.executemany(
                    "INSERT OR REPLACE INTO messages"
                    "(user_id, session_key, seq, payload) VALUES(?, ?, ?, ?)",
                    rows,
                )
            connection.execute(
                "INSERT INTO sessions"
                "(user_id, session_key, title, summary, summary_messages,"
                " created_at, updated_at) VALUES(?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(user_id, session_key) DO UPDATE SET"
                " title = excluded.title,"
                " summary = excluded.summary,"
                " summary_messages = excluded.summary_messages,"
                " updated_at = excluded.updated_at",
                (
                    self.user_id,
                    session.key,
                    self._session_title(session),
                    session.summary,
                    session.summary_messages,
                    now,
                    now,
                ),
            )
        self._saved_counts[session.key] = len(session.messages)
        self._needs_rewrite.discard(session.key)

    def delete(self, key: str) -> None:
        self._cache.pop(key, None)
        self._saved_counts.pop(key, None)
        self._needs_rewrite.discard(key)
        with self.db.transaction() as connection:
            connection.execute(
                "DELETE FROM run_events WHERE run_id IN"
                "(SELECT run_id FROM runs WHERE user_id = ? AND session_key = ?)",
                (self.user_id, key),
            )
            connection.execute(
                "DELETE FROM tool_ledger WHERE run_id IN"
                "(SELECT run_id FROM runs WHERE user_id = ? AND session_key = ?)",
                (self.user_id, key),
            )
            connection.execute(
                "DELETE FROM runs WHERE user_id = ? AND session_key = ?",
                (self.user_id, key),
            )
            connection.execute(
                "DELETE FROM messages WHERE user_id = ? AND session_key = ?",
                (self.user_id, key),
            )
            connection.execute(
                "DELETE FROM sessions WHERE user_id = ? AND session_key = ?",
                (self.user_id, key),
            )
            connection.execute(
                "DELETE FROM session_workspaces"
                " WHERE user_id = ? AND session_key = ?",
                (self.user_id, key),
            )

    # ------------------------------------------------------------------
    # 工作区
    # ------------------------------------------------------------------
    def _ensure_default_workspace(self) -> None:
        now = _now_iso()
        with self.db.transaction() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO workspaces"
                "(user_id, workspace_id, name, created_at, updated_at)"
                " VALUES(?, 'default', '默认工作区', ?, ?)",
                (self.user_id, now, now),
            )

    def list_workspaces(self) -> list[dict[str, object]]:
        rows = self.db.query(
            "SELECT workspace_id, name FROM workspaces"
            " WHERE user_id = ?"
            " ORDER BY CASE WHEN workspace_id = 'default' THEN 0 ELSE 1 END,"
            " created_at, workspace_id",
            (self.user_id,),
        )
        counts: dict[str, int] = {}
        for row in self.db.query(
            "SELECT workspace_id, COUNT(*) AS total FROM session_workspaces"
            " WHERE user_id = ? GROUP BY workspace_id",
            (self.user_id,),
        ):
            counts[str(row["workspace_id"])] = int(row["total"] or 0)
        unmapped = self.db.query_one(
            "SELECT COUNT(*) AS total FROM sessions s"
            " LEFT JOIN session_workspaces w"
            " ON w.user_id = s.user_id AND w.session_key = s.session_key"
            " WHERE s.user_id = ? AND w.session_key IS NULL",
            (self.user_id,),
        )
        counts["default"] = counts.get("default", 0) + int(
            (unmapped["total"] if unmapped is not None else 0) or 0
        )
        return [
            {
                "id": str(row["workspace_id"]),
                "name": str(row["name"]),
                "sessions": int(counts.get(str(row["workspace_id"]), 0)),
            }
            for row in rows
        ]

    def create_workspace(self, name: str) -> dict[str, object]:
        name = (name or "").strip()
        if not name:
            raise ValueError("工作区名称不能为空")
        if len(name) > 40:
            raise ValueError("工作区名称不能超过 40 个字符")
        workspace_id = "ws_" + uuid.uuid4().hex[:8]
        now = _now_iso()
        with self.db.transaction() as connection:
            connection.execute(
                "INSERT INTO workspaces"
                "(user_id, workspace_id, name, created_at, updated_at)"
                " VALUES(?, ?, ?, ?, ?)",
                (self.user_id, workspace_id, name, now, now),
            )
        return {"id": workspace_id, "name": name, "sessions": 0}

    def rename_workspace(self, workspace_id: str, name: str) -> dict[str, object]:
        name = (name or "").strip()
        if not name:
            raise ValueError("工作区名称不能为空")
        if len(name) > 40:
            raise ValueError("工作区名称不能超过 40 个字符")
        with self.db.transaction() as connection:
            updated = connection.execute(
                "UPDATE workspaces SET name = ?, updated_at = ?"
                " WHERE user_id = ? AND workspace_id = ?",
                (name, _now_iso(), self.user_id, workspace_id),
            )
            if updated.rowcount == 0:
                raise ValueError("工作区不存在")
        return {"id": workspace_id, "name": name}

    def delete_workspace(self, workspace_id: str) -> int:
        if workspace_id == "default":
            raise ValueError("默认工作区不能删除")
        rows = self.db.query(
            "SELECT session_key FROM session_workspaces"
            " WHERE user_id = ? AND workspace_id = ?",
            (self.user_id, workspace_id),
        )
        keys = [str(row["session_key"]) for row in rows]
        for key in keys:
            self.delete(key)
        with self.db.transaction() as connection:
            connection.execute(
                "DELETE FROM workspaces"
                " WHERE user_id = ? AND workspace_id = ?",
                (self.user_id, workspace_id),
            )
            connection.execute(
                "DELETE FROM session_workspaces"
                " WHERE user_id = ? AND workspace_id = ?",
                (self.user_id, workspace_id),
            )
        return len(keys)

    def move_session(self, key: str, workspace_id: str) -> None:
        if workspace_id != "default":
            exists = self.db.query_one(
                "SELECT 1 FROM workspaces"
                " WHERE user_id = ? AND workspace_id = ?",
                (self.user_id, workspace_id),
            )
            if exists is None:
                raise ValueError("工作区不存在")
        with self.db.transaction() as connection:
            connection.execute(
                "INSERT INTO session_workspaces"
                "(user_id, session_key, workspace_id, updated_at)"
                " VALUES(?, ?, ?, ?)"
                " ON CONFLICT(user_id, session_key) DO UPDATE SET"
                " workspace_id = excluded.workspace_id,"
                " updated_at = excluded.updated_at",
                (self.user_id, key, workspace_id, _now_iso()),
            )

    def session_workspace(self, key: str) -> str:
        row = self.db.query_one(
            "SELECT workspace_id FROM session_workspaces"
            " WHERE user_id = ? AND session_key = ?",
            (self.user_id, key),
        )
        return str(row["workspace_id"]) if row is not None else "default"

    def _path(self, key: str) -> str:
        return str(self.db.path)

    # ------------------------------------------------------------------
    # JSONL -> SQLite 一次性迁移
    # ------------------------------------------------------------------
    def _migrate_jsonl(self) -> None:
        """把旧目录导入一次；meta 缺失时按文件名反推会话键。"""
        flag_key = f"jsonl_imported:{self.user_id}"
        if self.db.get_meta(flag_key):
            return
        if not os.path.isdir(self.storage_dir):
            self.db.set_meta(flag_key, _now_iso())
            return

        imported = 0
        imported_keys: set[str] = set()

        # 第一遍：有 meta 的文件，key 是权威来源。
        for name in sorted(os.listdir(self.storage_dir)):
            if not name.endswith(".meta.json"):
                continue
            meta_path = os.path.join(self.storage_dir, name)
            try:
                with open(meta_path, encoding="utf-8") as handle:
                    meta = json.load(handle)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(meta, dict):
                continue
            key = meta.get("key")
            if not isinstance(key, str) or not key:
                continue
            if key in imported_keys or self._session_exists(key):
                continue
            source = os.path.join(self.storage_dir, f"{safe_key(key)}.jsonl")
            if not os.path.isfile(source):
                continue
            messages = self._read_jsonl(source)
            if not messages:
                continue
            self._import_session(
                key,
                messages,
                title=str(meta.get("title") or ""),
                summary=str(meta.get("summary") or ""),
                summary_messages=int(meta.get("summary_messages") or 0),
                updated_at=str(meta.get("updated_at") or _now_iso()),
            )
            imported_keys.add(key)
            imported += 1

        # 第二遍：早期版本可能只写 jsonl、不写 meta。
        for name in sorted(os.listdir(self.storage_dir)):
            if not name.endswith(".jsonl"):
                continue
            stem = name[: -len(".jsonl")]
            if os.path.exists(os.path.join(self.storage_dir, f"{stem}.meta.json")):
                continue
            key = recover_key_from_filename(stem)
            if key is None:
                logger.warning("无法从旧会话文件名反推会话键，已跳过: %s", name)
                continue
            if key in imported_keys or self._session_exists(key):
                continue
            source = os.path.join(self.storage_dir, name)
            messages = self._read_jsonl(source)
            if not messages:
                continue
            try:
                mtime = datetime.fromtimestamp(os.path.getmtime(source))
                updated_at = mtime.astimezone().isoformat(timespec="seconds")
            except OSError:
                updated_at = _now_iso()
            self._import_session(key, messages, updated_at=updated_at)
            imported_keys.add(key)
            imported += 1

        self.db.set_meta(flag_key, _now_iso())
        if imported:
            logger.info(
                "已从 JSONL 迁移 %d 个会话到用户级状态库: %s", imported, self.db.path
            )

    def _session_exists(self, key: str) -> bool:
        return (
            self.db.query_one(
                "SELECT 1 FROM sessions WHERE user_id = ? AND session_key = ?",
                (self.user_id, key),
            )
            is not None
        )

    def _import_session(
        self,
        key: str,
        messages: list,
        *,
        title: str = "",
        summary: str = "",
        summary_messages: int = 0,
        updated_at: str | None = None,
    ) -> None:
        timestamp = updated_at or _now_iso()
        with self.db.transaction() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO messages"
                "(user_id, session_key, seq, payload) VALUES(?, ?, ?, ?)",
                [
                    (
                        self.user_id,
                        key,
                        index,
                        json.dumps(
                            message.to_dict(include_metadata=True),
                            ensure_ascii=False,
                        ),
                    )
                    for index, message in enumerate(messages)
                ],
            )
            connection.execute(
                "INSERT OR REPLACE INTO sessions"
                "(user_id, session_key, title, summary, summary_messages,"
                " created_at, updated_at) VALUES(?, ?, ?, ?, ?, ?, ?)",
                (
                    self.user_id,
                    key,
                    title
                    or self._session_title(Session(key=key, messages=messages)),
                    summary,
                    summary_messages,
                    timestamp,
                    timestamp,
                ),
            )

    @staticmethod
    def _read_jsonl(path: str) -> list:
        messages = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    messages.append(_message_from_dict(json.loads(line)))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
        return messages