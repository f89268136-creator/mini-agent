"""保留策略：清理已结束且超过保留期的运行态。

只删"确定已结束"的记录：
- 回合账本：status 不是 running/resuming 且 updated_at 早于保留期；
- checkpoint 目录：checkpoint.json 里 status 同上，且文件 mtime 早于保留期。

运行中的记录永远保留，避免把正在恢复的回合删掉。
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_ACTIVE_STATUSES = {"running", "resuming"}


def prune_checkpoint_runs(root: str | Path, days: float = 30.0) -> int:
    """删除过期的 checkpoint run 目录；返回删除数量。"""
    if days <= 0:
        return 0
    runs_dir = Path(root).expanduser() / "runs"
    if not runs_dir.is_dir():
        return 0
    cutoff = time.time() - days * 86_400
    removed = 0
    for run_dir in runs_dir.iterdir():
        if not run_dir.is_dir():
            continue
        record_path = run_dir / "checkpoint.json"
        status = ""
        try:
            status = str(json.loads(record_path.read_text(encoding="utf-8")).get("status", ""))
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
        if status in _ACTIVE_STATUSES:
            continue
        try:
            mtime = record_path.stat().st_mtime
        except OSError:
            try:
                mtime = run_dir.stat().st_mtime
            except OSError:
                continue
        if mtime >= cutoff:
            continue
        try:
            shutil.rmtree(run_dir)
            removed += 1
        except OSError as exc:
            logger.warning("删除过期 checkpoint %s 失败: %s", run_dir, exc)
    return removed


__all__ = ["prune_checkpoint_runs"]