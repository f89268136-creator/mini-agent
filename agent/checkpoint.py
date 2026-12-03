"""回合级文件 checkpoint：写文件前保存原内容，失败时整体恢复。

P0 范围：
- ``write_file`` / ``edit_file`` 在修改前调用 :func:`current_checkpoint` 的
  ``capture`` 保存原文件；
- ``AgentLoop`` 每轮创建 checkpoint，回合失败时 rollback，成功时 commit；
- 只覆盖文件工具，``run_shell``、外部 API 等副作用不在 P0 范围内。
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
from dataclasses import dataclass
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

    def capture(self, path: str | os.PathLike[str]) -> None:
        """保存 path 在本次修改前的状态；同一路径只保存一次。

        文件不存在也会记录，rollback 时删除新建文件。超过大小上限的文件
        只记录但无法恢复，避免一次写入把 checkpoint 目录撑爆。
        """
        target = Path(path).expanduser()
        try:
            target = target.resolve()
        except OSError:
            target = target.absolute()
        key = str(target)
        with self._lock:
            if key in self._entries:
                return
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
            self._entries[key] = entry
            self._write_manifest()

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
                "entries": [
                    {
                        "path": entry.path,
                        "existed": entry.existed,
                        "backup": entry.backup,
                        "mode": entry.mode,
                        "skipped_large": entry.skipped_large,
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


_CHECKPOINT: ContextVar[TurnCheckpoint | None] = ContextVar(
    "mini_agent_checkpoint", default=None
)


def current_checkpoint() -> TurnCheckpoint | None:
    return _CHECKPOINT.get()


def set_checkpoint(checkpoint: TurnCheckpoint | None) -> Token:
    return _CHECKPOINT.set(checkpoint)


def reset_checkpoint(token: Token) -> None:
    _CHECKPOINT.reset(token)
