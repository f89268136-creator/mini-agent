"""回合日志（run journal）：崩溃续跑的断点，也是"刚才为什么这么做"的账本。

一次用户回合的生命周期：

    start  -> status=running，保存本轮 prompt 全文与会话基线
    step   -> 每次模型回复/工具结果后覆盖 state_json（最新消息快照）
    event  -> 工具开始/结束、意图等结构化事件（审计用，不参与重放）
    finish -> completed / failed / interrupted，写入最终回答与用量

进程被 kill 时 status 停在 running；下次启动 :meth:`RunJournal.pending`
会找到它，由 AgentLoop 从 state_json 继续，而不是把整轮重做。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from ..providers.base import Message
from .db import StateDB, now_iso

logger = logging.getLogger(__name__)

PENDING_STATUSES = ("running", "resuming")
FINISHED_STATUSES = ("completed", "failed", "interrupted", "abandoned")


@dataclass(frozen=True)
class RunRecord:
    """一条回合记录；``messages`` 是最近一次保存的完整消息快照。"""

    run_id: str
    user_id: str
    session_key: str
    channel: str
    sender: str
    status: str
    user_text: str
    prompt_start: int
    session_baseline: int
    request_id: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    iterations: int = 0
    tool_count: int = 0
    usage: dict[str, Any] | None = None
    answer: str | None = None
    error: str | None = None
    created_at: str = ""
    updated_at: str = ""


def _parse_usage(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


class RunJournal:
    def __init__(self, db: StateDB, user_id: str = "local") -> None:
        self.db = db
        self.user_id = str(user_id or "local").strip() or "local"

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def start(
        self,
        *,
        session_key: str,
        channel: str,
        sender: str,
        user_text: str,
        prompt: list[Message],
        prompt_start: int,
        baseline: int,
        intent: dict[str, Any] | None = None,
        request_id: str = "",
    ) -> str:
        run_id = (
            "run_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:8]
        )
        state = [
            message.to_dict(include_metadata=True) for message in prompt
        ]
        timestamp = now_iso()
        with self.db.transaction() as connection:
            connection.execute(
                "INSERT INTO runs"
                "(run_id, user_id, session_key, channel, sender, status,"
                " user_text, prompt_start, session_baseline, state_json,"
                " created_at, updated_at, request_id)"
                " VALUES(?, ?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    self.user_id,
                    session_key,
                    channel,
                    sender,
                    user_text,
                    prompt_start,
                    baseline,
                    json.dumps(state, ensure_ascii=False),
                    timestamp,
                    timestamp,
                    request_id,
                ),
            )
        if intent:
            self.event(run_id, "intent", intent)
        return run_id

    def step(self, run_id: str, messages: list[Message]) -> None:
        """保存最新消息快照；调用点决定重放能从哪一步继续。"""
        state = [
            message.to_dict(include_metadata=True) for message in messages
        ]
        tools = sum(1 for message in state if message.get("role") == "tool")
        with self.db.transaction() as connection:
            connection.execute(
                "UPDATE runs SET state_json = ?, iterations = iterations + 1,"
                " tool_count = ?, updated_at = ? WHERE run_id = ?",
                (
                    json.dumps(state, ensure_ascii=False),
                    tools,
                    now_iso(),
                    run_id,
                ),
            )

    def event(self, run_id: str, kind: str, payload: dict[str, Any] | None = None) -> None:
        with self.db.transaction() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next FROM run_events"
                " WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            connection.execute(
                "INSERT INTO run_events(run_id, seq, kind, payload, created_at)"
                " VALUES(?, ?, ?, ?, ?)",
                (
                    run_id,
                    int(row["next"]) if row is not None else 1,
                    kind,
                    json.dumps(payload or {}, ensure_ascii=False),
                    now_iso(),
                ),
            )

    def tool_done(
        self,
        run_id: str,
        call_id: str,
        name: str,
        result: str,
        *,
        ok: bool = True,
        side_effect_kind: str = "",
        request_id: str = "",
    ) -> None:
        """记录已执行完的工具；结果未知的调用不写 ledger。"""
        status = "done" if ok else "failed"
        with self.db.transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO tool_ledger"
                "(run_id, tool_call_id, tool_name, status, result,"
                " side_effect_kind, request_id, created_at)"
                " VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    call_id,
                    name,
                    status,
                    result[:4_000],
                    side_effect_kind,
                    request_id,
                    now_iso(),
                ),
            )
        self.event(
            run_id,
            "tool_end",
            {"id": call_id, "name": name, "ok": ok, "result": result[:4_000]},
        )

    def tool_meta(
        self,
        run_id: str,
        call_id: str,
        *,
        side_effect_kind: str = "",
        request_id: str = "",
    ) -> None:
        """给已完成的 tool_ledger 补副作用类型/请求 id，不覆盖结果。"""
        if not side_effect_kind and not request_id:
            return
        with self.db.transaction() as connection:
            connection.execute(
                "UPDATE tool_ledger SET side_effect_kind = ?, request_id = ?"
                " WHERE run_id = ? AND tool_call_id = ?",
                (side_effect_kind, request_id, run_id, call_id),
            )

    def finish(
        self,
        run_id: str,
        status: str,
        *,
        answer: str | None = None,
        error: str | None = None,
        usage: dict[str, Any] | None = None,
        iterations: int | None = None,
        tool_count: int | None = None,
    ) -> None:
        if status not in FINISHED_STATUSES and status != "resuming":
            raise ValueError(f"非法 run 状态: {status!r}")
        with self.db.transaction() as connection:
            connection.execute(
                "UPDATE runs SET status = ?, answer = ?, error = ?, usage_json = ?,"
                " iterations = COALESCE(?, iterations),"
                " tool_count = COALESCE(?, tool_count), updated_at = ?"
                " WHERE run_id = ?",
                (
                    status,
                    answer,
                    error,
                    json.dumps(usage, ensure_ascii=False) if usage else None,
                    iterations,
                    tool_count,
                    now_iso(),
                    run_id,
                ),
            )

    def mark(self, run_id: str, status: str, error: str | None = None) -> None:
        self.finish(run_id, status, error=error)

    # ------------------------------------------------------------------
    # 读取
    # ------------------------------------------------------------------
    def load(self, run_id: str) -> RunRecord | None:
        row = self.db.query_one(
            "SELECT * FROM runs WHERE run_id = ? AND user_id = ?",
            (run_id, self.user_id),
        )
        return self._record(row) if row is not None else None

    def pending(
        self, older_than_seconds: float = 0.0, limit: int = 100
    ) -> list[RunRecord]:
        cutoff = (
            datetime.now().astimezone() - timedelta(seconds=max(0.0, older_than_seconds))
        ).isoformat(timespec="seconds")
        rows = self.db.query(
            "SELECT * FROM runs WHERE user_id = ? AND status IN ('running', 'resuming')"
            " AND updated_at <= ? ORDER BY created_at LIMIT ?",
            (self.user_id, cutoff, max(1, limit)),
        )
        return [self._record(row) for row in rows]

    def load_tool_ledger(self, run_id: str) -> dict[str, tuple[str, bool, str]]:
        """读取某回合已执行的工具账本：call_id -> (name, ok, result)。

        续跑时据此直接回灌结果而不是重放副作用工具；result 在落账时已截断。
        """
        rows = self.db.query(
            "SELECT tool_call_id, tool_name, status, result FROM tool_ledger"
            " WHERE run_id = ?",
            (run_id,),
        )
        return {
            str(row["tool_call_id"]): (
                str(row["tool_name"]),
                str(row["status"]) == "done",
                str(row["result"] or ""),
            )
            for row in rows
        }

    def count_pending(self) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS total FROM runs"
            " WHERE user_id = ? AND status IN ('running', 'resuming')",
            (self.user_id,),
        )
        return int(row["total"]) if row is not None else 0

    def recent(
        self, session_key: str | None = None, limit: int = 20
    ) -> list[RunRecord]:
        if session_key:
            rows = self.db.query(
                "SELECT * FROM runs WHERE user_id = ? AND session_key = ?"
                " ORDER BY created_at DESC LIMIT ?",
                (self.user_id, session_key, max(1, limit)),
            )
        else:
            rows = self.db.query(
                "SELECT * FROM runs WHERE user_id = ?"
                " ORDER BY created_at DESC LIMIT ?",
                (self.user_id, max(1, limit)),
            )
        return [self._record(row) for row in rows]

    # ------------------------------------------------------------------
    # 保留策略
    # ------------------------------------------------------------------
    def prune(self, days: float = 30.0) -> int:
        """删除已结束且超过保留期的回合，返回删除条数；运行中的不动。"""
        cutoff = (
            datetime.now().astimezone() - timedelta(days=max(0.0, days))
        ).isoformat(timespec="seconds")
        rows = self.db.query(
            "SELECT run_id FROM runs WHERE user_id = ? AND status != 'running'"
            " AND status != 'resuming' AND updated_at < ?",
            (self.user_id, cutoff),
        )
        run_ids = [str(row["run_id"]) for row in rows]
        if not run_ids:
            return 0
        with self.db.transaction() as connection:
            for start in range(0, len(run_ids), 400):
                chunk = run_ids[start : start + 400]
                marks = ",".join("?" for _ in chunk)
                connection.execute(
                    f"DELETE FROM run_events WHERE run_id IN ({marks})", chunk
                )
                connection.execute(
                    f"DELETE FROM tool_ledger WHERE run_id IN ({marks})", chunk
                )
                connection.execute(
                    f"DELETE FROM runs WHERE run_id IN ({marks})", chunk
                )
        return len(run_ids)

    def _record(self, row: sqlite3.Row) -> RunRecord:
        try:
            state = json.loads(str(row["state_json"]))
        except (json.JSONDecodeError, TypeError, ValueError):
            state = []
        return RunRecord(
            run_id=str(row["run_id"]),
            user_id=str(row["user_id"]),
            session_key=str(row["session_key"]),
            channel=str(row["channel"] or ""),
            sender=str(row["sender"] or ""),
            status=str(row["status"]),
            user_text=str(row["user_text"] or ""),
            prompt_start=int(row["prompt_start"] or 0),
            session_baseline=int(row["session_baseline"] or 0),
            request_id=str(row["request_id"] or ""),
            messages=state if isinstance(state, list) else [],
            iterations=int(row["iterations"] or 0),
            tool_count=int(row["tool_count"] or 0),
            usage=_parse_usage(row["usage_json"]),
            answer=row["answer"],
            error=row["error"],
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
        )


__all__ = ["RunJournal", "RunRecord", "FINISHED_STATUSES", "PENDING_STATUSES"]