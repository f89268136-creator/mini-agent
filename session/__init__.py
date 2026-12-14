"""会话功能包（对应 nanobot 的 session/）。

    manager.py      Session + SessionManager（JSONL 兼容后端）
    sqlite_store.py 用户级 SQLite 会话后端（生产默认）
    todo.py         任务清单：SQLiteTodoStore（默认）/ TodoStore（JSONL 兼容）
"""

from .manager import Session, SessionManager
from .sqlite_store import SQLiteSessionManager

__all__ = ["Session", "SessionManager", "SQLiteSessionManager"]
