"""速率限制与每日 token 预算：防单个用户刷爆 LLM 配额。

- :class:`RateLimiter`：每键滑动窗口计数（线程安全，HTTP 线程与事件循环
  线程都会调用）；窗口用时间戳日志实现，容量受 ``per_minute`` 约束。
- :class:`DailyTokenBudget`：按自然日累计 token 用量；有 StateDB 时写入
  ``meta`` 表（BEGIN IMMEDIATE 事务保证读-改-写原子），跨进程重启不丢失；
  无数据库时退化为进程内计数（重启清零）。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime


class RateLimiter:
    """滑动窗口限流器；``per_minute=0`` 表示不限制。"""

    def __init__(self, per_minute: int = 0, burst: int = 0) -> None:
        if per_minute < 0:
            raise ValueError("rate_limit_per_minute 必须 >= 0")
        if burst < 0:
            raise ValueError("rate_limit_burst 必须 >= 0")
        self.per_minute = int(per_minute)
        self.burst = int(burst)
        self._window = 60.0
        self._burst_window = 5.0
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """返回 (是否放行, 拒绝时需等待的秒数)。"""
        if self.per_minute <= 0:
            return True, 0.0
        now = time.monotonic()
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = deque()
                self._hits[key] = hits
            cutoff = now - self._window
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False, max(1.0, round(hits[0] + self._window - now, 1))
            if self.burst > 0:
                burst_cutoff = now - self._burst_window
                burst_count = sum(1 for stamp in hits if stamp > burst_cutoff)
                if burst_count >= self.burst:
                    return False, max(
                        1.0, round(hits[-self.burst] + self._burst_window - now, 1)
                    )
            hits.append(now)
            # 清理长时间无活动的键，避免长跑进程内存增长
            if len(self._hits) > 4096:
                stale = [k for k, v in self._hits.items() if not v]
                for k in stale:
                    self._hits.pop(k, None)
            return True, 0.0


class DailyTokenBudget:
    """按自然日累计的 token 预算；``limit=0`` 表示不限。"""

    def __init__(self, limit: int = 0, db=None) -> None:
        if limit < 0:
            raise ValueError("daily_token_budget 必须 >= 0")
        self.limit = int(limit)
        self._db = db
        self._lock = threading.Lock()
        self._local: dict[str, int] = {}

    @staticmethod
    def _today() -> str:
        return datetime.now().astimezone().strftime("%Y-%m-%d")

    def total(self, day: str | None = None) -> int:
        day = day or self._today()
        if self._db is not None:
            try:
                value = self._db.get_meta(f"usage:daily:{day}")
                return int(value) if value else 0
            except Exception:  # noqa: BLE001 - 读失败退化为内存计数
                pass
        with self._lock:
            return self._local.get(day, 0)

    def add(self, tokens: int) -> int:
        """累计并返回当日总量；tokens<=0 时不写入。"""
        day = self._today()
        if tokens <= 0:
            return self.total(day)
        if self._db is not None:
            try:
                with self._db.transaction() as connection:
                    row = connection.execute(
                        "SELECT value FROM meta WHERE key = ?",
                        (f"usage:daily:{day}",),
                    ).fetchone()
                    current = int(row["value"]) if row is not None else 0
                    current += int(tokens)
                    connection.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                        (f"usage:daily:{day}", str(current)),
                    )
                with self._lock:
                    self._local[day] = current
                return current
            except Exception:  # noqa: BLE001 - 写失败退化为内存计数
                pass
        with self._lock:
            self._local[day] = self._local.get(day, 0) + int(tokens)
            return self._local[day]

    def remaining(self) -> int | None:
        """剩余额度；不限时返回 None。"""
        if self.limit <= 0:
            return None
        return max(0, self.limit - self.total())

    def exceeded(self) -> bool:
        return self.limit > 0 and self.total() >= self.limit
