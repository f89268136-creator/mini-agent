"""速率限制与每日 token 预算的单元测试。"""

from __future__ import annotations

import time
import unittest

from mini_agent.agent.ratelimit import DailyTokenBudget, RateLimiter


class RateLimiterTests(unittest.TestCase):
    def test_disabled_when_zero(self) -> None:
        limiter = RateLimiter(per_minute=0)
        for _ in range(100):
            allowed, _ = limiter.allow("u1")
            self.assertTrue(allowed)

    def test_window_limit_and_retry_after(self) -> None:
        limiter = RateLimiter(per_minute=2)
        self.assertTrue(limiter.allow("u1")[0])
        self.assertTrue(limiter.allow("u1")[0])
        allowed, retry_after = limiter.allow("u1")
        self.assertFalse(allowed)
        self.assertGreater(retry_after, 0)
        # 其他键不受影响
        self.assertTrue(limiter.allow("u2")[0])

    def test_burst_window(self) -> None:
        limiter = RateLimiter(per_minute=100, burst=2)
        self.assertTrue(limiter.allow("u1")[0])
        self.assertTrue(limiter.allow("u1")[0])
        self.assertFalse(limiter.allow("u1")[0])

    def test_recovers_after_window(self) -> None:
        limiter = RateLimiter(per_minute=1)
        limiter._window = 0.05  # 测试用：把窗口缩到 50ms
        self.assertTrue(limiter.allow("u1")[0])
        self.assertFalse(limiter.allow("u1")[0])
        time.sleep(0.08)
        self.assertTrue(limiter.allow("u1")[0])

    def test_invalid_params_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RateLimiter(per_minute=-1)


class DailyTokenBudgetTests(unittest.TestCase):
    def test_unlimited_by_default(self) -> None:
        budget = DailyTokenBudget(limit=0)
        budget.add(10_000)
        self.assertFalse(budget.exceeded())
        self.assertIsNone(budget.remaining())

    def test_accumulates_and_exceeds(self) -> None:
        budget = DailyTokenBudget(limit=100)
        self.assertEqual(budget.add(40), 40)
        self.assertEqual(budget.add(70), 110)
        self.assertTrue(budget.exceeded())
        self.assertEqual(budget.remaining(), 0)

    def test_nonpositive_add_is_noop(self) -> None:
        budget = DailyTokenBudget(limit=100)
        self.assertEqual(budget.add(0), 0)
        self.assertEqual(budget.total(), 0)


if __name__ == "__main__":
    unittest.main()
