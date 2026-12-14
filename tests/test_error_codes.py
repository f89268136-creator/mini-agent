"""统一错误码/HTTP 状态映射的单元测试。"""

from __future__ import annotations

import unittest

from mini_agent.utils.errors import (
    AppError,
    classify_exception,
    error_code_for_status,
    retryable_status,
)
from mini_agent.agent.tools.registry import Tool, ToolBusinessError


class ErrorCodeTests(unittest.TestCase):
    def test_status_mapping(self) -> None:
        self.assertEqual(error_code_for_status(401), "unauthorized")
        self.assertEqual(error_code_for_status(429), "rate_limited")
        self.assertEqual(error_code_for_status(504), "timeout")
        self.assertTrue(retryable_status(503))
        self.assertFalse(retryable_status(403))

    def test_classify_common_exceptions(self) -> None:
        timeout = classify_exception(TimeoutError("slow"))
        self.assertEqual((timeout.code, timeout.status, timeout.retryable), ("timeout", 504, True))
        denied = classify_exception(PermissionError("no"))
        self.assertEqual((denied.code, denied.status), ("forbidden", 403))
        invalid = classify_exception(ValueError("bad"))
        self.assertEqual((invalid.code, invalid.status), ("invalid_request_error", 400))

    def test_app_error_defaults(self) -> None:
        err = AppError("busy", code="rate_limited", status=429)
        self.assertTrue(err.retryable)


class ToolErrorBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_business_error_is_returned_to_model(self) -> None:
        def fail() -> str:
            raise ToolBusinessError("参数不合法")

        tool = Tool("demo", "", fail, {"type": "object", "properties": {}})
        ok, text = await tool.arun_with_status({})
        self.assertFalse(ok)
        self.assertIn("ToolBusinessError", text)

    async def test_internal_error_is_not_swallowed(self) -> None:
        def broken() -> str:
            raise TypeError("implementation bug")

        tool = Tool("broken", "", broken, {"type": "object", "properties": {}})
        with self.assertRaises(TypeError):
            await tool.arun_with_status({})


if __name__ == "__main__":
    unittest.main()