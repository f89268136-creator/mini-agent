"""回合级 checkpoint：持久化运行状态 + 工作区文件快照。

组成：
- ``RunCheckpoint`` / ``CheckpointStore``：run_id、status、agent_state、
  conversation_pointer、pending_action、workspace_snapshot、version；
- ``TurnCheckpoint``：工作区文件的按需备份、恢复与提交。

P0 当前覆盖：
- ``write_file`` / ``edit_file`` 修改前调用 :func:`current_checkpoint` 的
  ``capture`` 保存原文件；备份本身失败（I/O 错误）时工具拒绝写入，
  避免"写成功但无法回滚"的 fail-open；
- ``AgentLoop`` 每轮创建 RunCheckpoint，回合失败时回滚工作区，成功时提交；
- ``run_shell``、外部 API、memory/todo/knowledge 的强回滚仍不在覆盖范围内。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class _Entry:
    path: str
    existed: bool
    backup: str | None
    mode: int | None
    skipped_large: bool = False
    capture_failed: bool = False


class TurnCheckpoint:
    """为一个回合保存被修改文件的原始版本。"""

    def __init__(
        self,
        root: str | os.PathLike[str],
        session_key: str,
        *,
        max_file_mb: int = 50,
    ) -> None:
        if max_file_mb < 1:
            raise ValueError("checkpoint_max_file_mb 必须 >= 1")
        self.root = Path(root).expanduser()
        self.session_key = session_key
        self.max_file_bytes = max_file_mb * 1024 * 1024
        digest = hashlib.sha256(session_key.encode("utf-8", "replace")).hexdigest()[:16]
        self.directory = self.root / digest / uuid.uuid4().hex
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.RLock()

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    @property
    def file_count(self) -> int:
        return len(self._entries)

    @classmethod
    def restored(
        cls, root: str | os.PathLike[str], session_key: str
    ) -> "TurnCheckpoint":
        """从磁盘恢复一个已存在的 checkpoint（跨进程恢复路径）。

        正常工作区的目录是 ``root/<digest>/<uuid>``，uuid 只有创建者知道；
        恢复时通过 glob 找到已写入的 manifest 并接管其所在目录。
        """
        instance = cls(root, session_key)
        candidates = sorted(
            instance.root.glob("*/*/manifest.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            instance.directory = candidates[0].parent
            instance.restore_manifest()
        return instance

    def restore_manifest(self) -> int:
        """从 manifest 恢复已捕获的条目；返回恢复的条目数。

        进程重启后的跨进程恢复路径（``CheckpointStore.load``）必须调用本方法，
        否则 rollback 面对的是空条目表——恢复 0 个文件还会删掉备份。
        ``max_file_bytes`` 也按 manifest 中保存的值还原，避免新建实例的
        默认值与捕获时的口径不一致。
        """
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 0
        with self._lock:
            stored_mb = data.get("max_file_mb")
            if isinstance(stored_mb, int) and stored_mb >= 1:
                self.max_file_bytes = stored_mb * 1024 * 1024
            entries = data.get("entries")
            if not isinstance(entries, list):
                return 0
            restored = 0
            for item in entries:
                if not isinstance(item, dict):
                    continue
                path = item.get("path")
                if not isinstance(path, str) or not path:
                    continue
                backup = item.get("backup")
                mode = item.get("mode")
                self._entries[path] = _Entry(
                    path=path,
                    existed=bool(item.get("existed")),
                    backup=backup if isinstance(backup, str) else None,
                    mode=mode if isinstance(mode, int) else None,
                    skipped_large=bool(item.get("skipped_large")),
                    capture_failed=bool(item.get("capture_failed")),
                )
                restored += 1
            return restored

    def capture(self, path: str | os.PathLike[str]) -> bool:
        """保存 path 在本次修改前的状态；同一路径只保存一次。

        文件不存在也会记录，rollback 时删除新建文件。超过大小上限的文件
        只记录但无法恢复，避免一次写入把 checkpoint 目录撑爆。

        返回 ``False`` 表示备份本身失败（通常是 I/O 错误）；调用方应拒绝继续
        写入，否则回合失败时无法保证恢复。超大/非普通文件仍返回 ``True``，
        但会标记 ``skipped_large``，回滚时明确跳过。
        """
        target = Path(path).expanduser()
        try:
            target = target.resolve()
        except OSError:
            target = target.absolute()
        key = str(target)
        with self._lock:
            if key in self._entries:
                return not self._entries[key].capture_failed
            entry = _Entry(path=key, existed=False, backup=None, mode=None)
            try:
                if target.exists():
                    if not target.is_file():
                        entry.skipped_large = True
                        logger.warning("checkpoint 跳过非普通文件：%s", target)
                    elif target.stat().st_size > self.max_file_bytes:
                        entry.skipped_large = True
                        logger.warning(
                            "checkpoint 跳过超过 %s MB 的文件：%s",
                            self.max_file_bytes // (1024 * 1024),
                            target,
                        )
                    else:
                        backup = self.directory / "files" / hashlib.sha256(
                            key.encode("utf-8", "replace")
                        ).hexdigest()
                        backup.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(target, backup)
                        entry.existed = True
                        entry.backup = str(backup)
                        entry.mode = target.stat().st_mode
            except OSError as exc:
                logger.warning("checkpoint 保存失败 %s：%s", target, exc)
                entry.skipped_large = True
                entry.capture_failed = True
            self._entries[key] = entry
            self._write_manifest()
            return not entry.capture_failed

    def rollback(self) -> int:
        """恢复所有已捕获文件；返回尝试恢复的条目数。"""
        with self._lock:
            entries = list(reversed(list(self._entries.values())))
            restored = 0
            for entry in entries:
                target = Path(entry.path)
                try:
                    if entry.skipped_large:
                        logger.warning(
                            "checkpoint 无法恢复（捕获失败或文件过大）：%s", target
                        )
                        continue
                    if entry.existed and entry.backup:
                        backup = Path(entry.backup)
                        if backup.exists():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(backup, target)
                            if entry.mode is not None:
                                os.chmod(target, entry.mode)
                            restored += 1
                    elif not entry.existed:
                        target.unlink(missing_ok=True)
                        restored += 1
                except OSError as exc:
                    logger.warning("checkpoint 恢复失败 %s：%s", target, exc)
            shutil.rmtree(self.directory, ignore_errors=True)
            self._entries.clear()
            self._cleanup_empty_parents()
            return restored

    def commit(self) -> None:
        """回合成功，删除备份。"""
        with self._lock:
            shutil.rmtree(self.directory, ignore_errors=True)
            self._entries.clear()
            self._cleanup_empty_parents()

    def _cleanup_empty_parents(self) -> None:
        parent = self.directory.parent
        try:
            parent.rmdir()
        except OSError:
            return
        try:
            self.root.rmdir()
        except OSError:
            pass

    def _write_manifest(self) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {
                "session_key": self.session_key,
                "max_file_mb": self.max_file_bytes // (1024 * 1024),
                "entries": [
                    {
                        "path": entry.path,
                        "existed": entry.existed,
                        "backup": entry.backup,
                        "mode": entry.mode,
                        "skipped_large": entry.skipped_large,
                        "capture_failed": entry.capture_failed,
                    }
                    for entry in self._entries.values()
                ],
            }
            temp = self.manifest_path.with_suffix(".tmp")
            temp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(temp, self.manifest_path)
        except OSError as exc:
            logger.warning("checkpoint manifest 写入失败：%s", exc)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class CheckpointRecord:
    """持久化的运行 checkpoint 记录（checkpoint.json）。"""

    run_id: str
    session_key: str
    status: str = "created"
    agent_state: dict[str, Any] = field(default_factory=dict)
    conversation_pointer: dict[str, Any] = field(default_factory=dict)
    pending_action: dict[str, Any] | None = None
    workspace_snapshot: dict[str, Any] | None = None
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "session_key": self.session_key,
            "status": self.status,
            "agent_state": self.agent_state,
            "conversation_pointer": self.conversation_pointer,
            "pending_action": self.pending_action,
            "workspace_snapshot": self.workspace_snapshot,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointRecord":
        return cls(
            run_id=str(data.get("run_id", "")),
            session_key=str(data.get("session_key", "")),
            status=str(data.get("status", "created")),
            agent_state=dict(data.get("agent_state") or {}),
            conversation_pointer=dict(data.get("conversation_pointer") or {}),
            pending_action=(
                dict(data["pending_action"])
                if isinstance(data.get("pending_action"), dict)
                else None
            ),
            workspace_snapshot=(
                dict(data["workspace_snapshot"])
                if isinstance(data.get("workspace_snapshot"), dict)
                else None
            ),
            created_at=str(data.get("created_at", _now_iso())),
            updated_at=str(data.get("updated_at", _now_iso())),
            version=int(data.get("version", 1)),
        )


class RunCheckpoint:
    """运行状态 + 工作区快照的统一入口。"""

    def __init__(
        self,
        record: CheckpointRecord,
        directory: str | os.PathLike[str],
        workspace: TurnCheckpoint,
    ) -> None:
        self.record = record
        self.directory = Path(directory)
        self.workspace = workspace
        self._lock = threading.RLock()

    @property
    def checkpoint_path(self) -> Path:
        return self.directory / "checkpoint.json"

    def save(self) -> None:
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            temp = self.checkpoint_path.with_suffix(".tmp")
            temp.write_text(
                json.dumps(self.record.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temp, self.checkpoint_path)

    def update(self, **fields: Any) -> None:
        with self._lock:
            for key, value in fields.items():
                if hasattr(self.record, key):
                    setattr(self.record, key, value)
            self.record.updated_at = _now_iso()
            self.record.version += 1
            self.save()

    def set_status(self, status: str) -> None:
        self.update(status=status)

    def set_conversation_pointer(self, **fields: Any) -> None:
        pointer = dict(self.record.conversation_pointer)
        pointer.update(fields)
        self.update(conversation_pointer=pointer)

    def set_agent_state(self, state: dict[str, Any]) -> None:
        self.update(agent_state=dict(state))

    def set_pending_action(
        self, action: dict[str, Any], *, status: str = "waiting_approval"
    ) -> None:
        self.update(pending_action=dict(action), status=status)

    def clear_pending_action(self, *, status: str = "running") -> None:
        self.update(pending_action=None, status=status)

    def capture(self, path: str | os.PathLike[str]) -> bool:
        captured = self.workspace.capture(path)
        self._refresh_workspace_snapshot()
        return captured

    def _refresh_workspace_snapshot(self) -> None:
        self.update(
            workspace_snapshot={
                "manifest": str(self.workspace.manifest_path),
                "file_count": self.workspace.file_count,
                "complete": False,
            }
        )

    def rollback_workspace(self) -> int:
        restored = self.workspace.rollback()
        self.update(
            status="rolled_back",
            workspace_snapshot={
                "manifest": str(self.workspace.manifest_path),
                "file_count": self.workspace.file_count,
                "cleaned": True,
            },
        )
        return restored

    def commit_workspace(self) -> None:
        self.workspace.commit()
        self.update(
            status="completed",
            workspace_snapshot={
                "manifest": str(self.workspace.manifest_path),
                "file_count": 0,
                "cleaned": True,
            },
        )


class CheckpointStore:
    """持久化 checkpoint 的目录管理。"""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root).expanduser()

    def create(
        self,
        session_key: str,
        *,
        baseline_messages: int = 0,
        max_file_mb: int = 50,
        agent_state: dict[str, Any] | None = None,
    ) -> RunCheckpoint:
        run_id = (
            "run_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:8]
        )
        run_dir = self.root / "runs" / run_id
        workspace = TurnCheckpoint(
            run_dir / "workspace", session_key, max_file_mb=max_file_mb
        )
        record = CheckpointRecord(
            run_id=run_id,
            session_key=session_key,
            status="running",
            agent_state=dict(agent_state or {}),
            conversation_pointer={
                "session_key": session_key,
                "baseline_messages": baseline_messages,
                "current_messages": baseline_messages,
            },
        )
        checkpoint = RunCheckpoint(record, run_dir, workspace)
        checkpoint.save()
        return checkpoint

    def load(self, run_id: str) -> RunCheckpoint | None:
        run_dir = self.root / "runs" / run_id
        path = run_dir / "checkpoint.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        record = CheckpointRecord.from_dict(data)
        # manifest 里保存了捕获时的条目与 max_file_mb；不回读的话
        # 崩溃后恢复会变成"空回滚 + 删除备份"。
        workspace = TurnCheckpoint.restored(run_dir / "workspace", record.session_key)
        return RunCheckpoint(record, run_dir, workspace)

    def latest_pending_approval(self, session_key: str) -> CheckpointRecord | None:
        """找到某会话最近一个卡在等待审批的 checkpoint。"""
        for record in self.list(limit=200):
            if (
                record.session_key == session_key
                and record.status == "waiting_approval"
                and record.pending_action
            ):
                return record
        return None

    def list(self, limit: int = 50) -> list[CheckpointRecord]:
        paths = sorted(
            (self.root / "runs").glob("*/checkpoint.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        records: list[CheckpointRecord] = []
        for path in paths[: max(0, limit)]:
            try:
                records.append(
                    CheckpointRecord.from_dict(
                        json.loads(path.read_text(encoding="utf-8"))
                    )
                )
            except (OSError, json.JSONDecodeError):
                continue
        return records


_CHECKPOINT: ContextVar[Any | None] = ContextVar(
    "mini_agent_checkpoint", default=None
)


def current_checkpoint() -> Any | None:
    return _CHECKPOINT.get()


def set_checkpoint(checkpoint: Any | None) -> Token:
    return _CHECKPOINT.set(checkpoint)


def reset_checkpoint(token: Token) -> None:
    _CHECKPOINT.reset(token)
