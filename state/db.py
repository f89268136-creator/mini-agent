"""用户级 SQLite 状态库：一份数据库承载该用户的会话、消息与回合日志。

为什么需要它（对应 30 天运行要求）：

- **单文件、可迁移**：会话不再散落成 ``*.jsonl`` + ``*.meta.json`` 两套文件，
  schema 版本与迁移集中在一处；
- **事务边界**：一个回合的消息、摘要、运行时记录可以在同一事务里提交，
  崩溃后要么全在、要么全不在；
- **WAL + FULL**：进程崩溃不会丢已提交事务；读请求不阻塞写；
- **按 user_id 隔离**：同一进程未来接多个用户时，不必再复制目录。

限制：单进程写入模型。多进程同时写同一路径不在支持范围内（SQLite 会
串行化写，但业务层没有跨进程锁）。
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import sqlite3
import threading
import weakref
from datetime import datetime
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 5

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    user_id TEXT NOT NULL,
    session_key TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    summary_messages INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, session_key)
);

CREATE TABLE IF NOT EXISTS workspaces (
    user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, workspace_id)
);

CREATE TABLE IF NOT EXISTS session_workspaces (
    user_id TEXT NOT NULL,
    session_key TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, session_key)
);

CREATE INDEX IF NOT EXISTS idx_session_workspace
    ON session_workspaces(user_id, workspace_id);

CREATE TABLE IF NOT EXISTS messages (
    user_id TEXT NOT NULL,
    session_key TEXT NOT NULL,
    seq INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (user_id, session_key, seq)
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    session_key TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT '',
    sender TEXT NOT NULL DEFAULT '',
    request_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    user_text TEXT NOT NULL DEFAULT '',
    prompt_start INTEGER NOT NULL DEFAULT 0,
    session_baseline INTEGER NOT NULL DEFAULT 0,
    state_json TEXT NOT NULL DEFAULT '[]',
    iterations INTEGER NOT NULL DEFAULT 0,
    tool_count INTEGER NOT NULL DEFAULT 0,
    usage_json TEXT,
    answer TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_pending
    ON runs(status, updated_at);

CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (run_id, seq)
);

CREATE TABLE IF NOT EXISTS tool_ledger (
    run_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    side_effect_kind TEXT NOT NULL DEFAULT '',
    request_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, tool_call_id)
);

CREATE TABLE IF NOT EXISTS memory_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (user_id, scope_key, entry_id)
);

CREATE INDEX IF NOT EXISTS idx_memory_scope
    ON memory_entries(user_id, scope_key, id);

CREATE TABLE IF NOT EXISTS todos (
    user_id TEXT NOT NULL,
    session_key TEXT NOT NULL,
    position INTEGER NOT NULL,
    content TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, session_key, position)
);
"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# 进程退出时统一收尾：测试/嵌入式场景可能忘了 stop()，不能让连接在
# interpreter 关闭阶段才被回收（那会触发 ResourceWarning）。
_DATABASES: "weakref.WeakSet[StateDB]" = weakref.WeakSet()


def _close_all_databases() -> None:
    for database in list(_DATABASES):
        try:
            database.close()
        except Exception:  # noqa: BLE001 - 退出阶段不能抛
            pass


atexit.register(_close_all_databases)


class StateDB:
    """线程安全的 SQLite 连接封装（每线程一个连接，WAL 模式）。"""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).expanduser()
        if not self.path.parent.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                self.path.parent.chmod(0o700)
        self._local = threading.local()
        self._init_lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []
        self._connection_lock = threading.Lock()
        _DATABASES.add(self)
        with self._init_lock:
            connection = self.connection()
            connection.executescript(_SCHEMA)
            self._migrate(connection)

    # ------------------------------------------------------------------
    # 连接与事务
    # ------------------------------------------------------------------
    def connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(
                str(self.path),
                timeout=5.0,
                check_same_thread=False,
                isolation_level=None,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=5000")
            self._local.connection = connection
            with self._connection_lock:
                self._connections.append(connection)
        return connection

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """立即写事务；嵌套调用退化为同一事务，避免自锁。"""
        connection = self.connection()
        if connection.in_transaction:
            yield connection
            return
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
        except BaseException:
            connection.rollback()
            raise
        else:
            connection.commit()

    def query(self, sql: str, parameters: tuple = ()) -> list[sqlite3.Row]:
        return list(self.connection().execute(sql, parameters))

    def query_one(self, sql: str, parameters: tuple = ()) -> sqlite3.Row | None:
        return self.connection().execute(sql, parameters).fetchone()

    # ------------------------------------------------------------------
    # 维护
    # ------------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.query_one("SELECT value FROM meta WHERE key = ?", (key,))
        return str(row["value"]) if row is not None else None

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                (key, value),
            )

    def backup(self, destination: str | os.PathLike[str]) -> Path:
        """一致性备份到另一个 SQLite 文件（可在运行中执行）。"""
        target = Path(destination).expanduser()
        if target.resolve() == self.path.resolve():
            raise ValueError("备份目标不能是状态库自身")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        # sqlite3 的上下文管理器只提交事务，不会关闭连接；必须显式 close。
        copied = sqlite3.connect(str(target))
        try:
            self.connection().backup(copied)
        finally:
            copied.close()
        return target

    def vacuum(self) -> None:
        self.connection().execute("VACUUM")

    def close(self) -> None:
        """关闭本对象创建的全部连接（含工作线程里的连接）。"""
        with self._connection_lock:
            connections, self._connections = self._connections, []
        for connection in connections:
            try:
                connection.close()
            except sqlite3.Error:
                pass
        self._local.connection = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - 解释器退出阶段不能抛
            pass

    # ------------------------------------------------------------------
    # schema 迁移
    # ------------------------------------------------------------------
    def _migrate(self, connection: sqlite3.Connection) -> None:
        row = connection.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
        current = int(row["value"]) if row is not None else 0
        if current > SCHEMA_VERSION:
            raise RuntimeError(
                f"状态库 schema 版本 {current} 高于当前程序支持的 {SCHEMA_VERSION}；"
                "请升级 workloom 后再打开"
            )
        if current == SCHEMA_VERSION:
            return
        # v1 -> v2：runs 增加 session_baseline（恢复时校验会话未被改动）。
        if current == 1:
            columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(runs)")
            }
            if "session_baseline" not in columns:
                connection.execute(
                    "ALTER TABLE runs ADD COLUMN"
                    " session_baseline INTEGER NOT NULL DEFAULT 0"
                )
        # v4 -> v5：request_id 串 HTTP/回合/工具；tool ledger 记录副作用类型。
        if current < 5:
            run_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(runs)")
            }
            if "request_id" not in run_columns:
                connection.execute(
                    "ALTER TABLE runs ADD COLUMN request_id TEXT NOT NULL DEFAULT ''"
                )
            ledger_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(tool_ledger)")
            }
            if "side_effect_kind" not in ledger_columns:
                connection.execute(
                    "ALTER TABLE tool_ledger ADD COLUMN"
                    " side_effect_kind TEXT NOT NULL DEFAULT ''"
                )
            if "request_id" not in ledger_columns:
                connection.execute(
                    "ALTER TABLE tool_ledger ADD COLUMN"
                    " request_id TEXT NOT NULL DEFAULT ''"
                )
        # v0 -> v1：初始建表由 _SCHEMA 完成，这里只记录版本。
        with self.transaction() as tx:
            tx.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
        logger.info("状态库 schema 已升级到 v%s: %s", SCHEMA_VERSION, self.path)


__all__ = ["SCHEMA_VERSION", "StateDB", "now_iso"]