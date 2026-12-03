"""工具批次调度：连续的安全调用成段并发，不能并行的调用作为屏障。"""

from __future__ import annotations

import asyncio
import time
import unittest

from mini_agent.agent.request import RequestContext, request_scope
from mini_agent.agent.runner import (
    MAX_PARALLEL_TOOLS,
    AgentRunner,
    plan_tool_batches,
)
from mini_agent.agent.tools.policy import configure_policy, describe_policy
from mini_agent.agent.tools.registry import Tool
from mini_agent.providers.base import LLMResponse, Message, ToolCall


class _Recorder:
    """记录每个工具的进入/离开时刻与最大并发数。"""

    def __init__(self) -> None:
        self.started: dict[str, float] = {}
        self.finished: dict[str, float] = {}
        self.active = 0
        self.peak = 0

    def enter(self, name: str) -> None:
        self.started[name] = time.perf_counter()
        self.active += 1
        self.peak = max(self.peak, self.active)

    def leave(self, name: str) -> None:
        self.active -= 1
        self.finished[name] = time.perf_counter()


def _tool(
    name: str,
    recorder: _Recorder,
    *,
    safe: bool,
    delay: float = 0.05,
    approval: bool = False,
) -> Tool:
    """构造一个会记录并发情况的异步假工具。"""

    async def run() -> str:
        recorder.enter(name)
        try:
            await asyncio.sleep(delay)
        finally:
            recorder.leave(name)
        return f"result:{name}"

    return Tool(
        name=name,
        description="测试用工具",
        func=run,
        parameters={"type": "object", "properties": {}},
        is_async=True,
        concurrency_safe=safe,
        requires_approval=approval,
    )


def _call(name: str, index: int = 0) -> ToolCall:
    return ToolCall(id=f"call-{index}-{name}", name=name, arguments="{}")


class _ScriptedProvider:
    """按脚本依次返回响应，并记录每次请求看到的消息。"""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.seen: list[list[Message]] = []

    async def chat(self, messages, tools=None, on_delta=None) -> LLMResponse:
        self.seen.append(list(messages))
        return self.responses.pop(0)


class ToolBatchingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._approval_mode = str(describe_policy()["tool_approval"])
        # _execute_calls 不碰 provider；用 None 避免构造真实客户端。
        self.runner = AgentRunner(provider=None)  # type: ignore[arg-type]

    def tearDown(self) -> None:
        configure_policy(tool_approval=self._approval_mode)

    def test_plan_splits_runs_and_barriers(self) -> None:
        recorder = _Recorder()
        tool_map = {
            "a": _tool("a", recorder, safe=True),
            "b": _tool("b", recorder, safe=True),
            "w": _tool("w", recorder, safe=False),
        }
        batches = plan_tool_batches(
            [_call("a"), _call("b"), _call("w"), _call("a")], tool_map
        )
        self.assertEqual(batches, [[0, 1], [2], [3]])

    async def test_safe_neighbors_run_concurrently(self) -> None:
        recorder = _Recorder()
        tool_map = {
            "read_a": _tool("read_a", recorder, safe=True),
            "read_b": _tool("read_b", recorder, safe=True),
            "write": _tool("write", recorder, safe=False),
        }
        calls = [_call("read_a", 0), _call("read_b", 1), _call("write", 2)]
        results = await self.runner._execute_calls(calls, tool_map, None)

        self.assertEqual(
            results, ["result:read_a", "result:read_b", "result:write"]
        )
        self.assertEqual(recorder.peak, 2)
        self.assertGreaterEqual(
            recorder.started["write"], recorder.finished["read_a"]
        )
        self.assertGreaterEqual(
            recorder.started["write"], recorder.finished["read_b"]
        )

    async def test_unsafe_call_blocks_both_sides(self) -> None:
        recorder = _Recorder()
        tool_map = {
            "read_a": _tool("read_a", recorder, safe=True),
            "write": _tool("write", recorder, safe=False),
            "read_b": _tool("read_b", recorder, safe=True),
        }
        calls = [_call("read_a", 0), _call("write", 1), _call("read_b", 2)]
        await self.runner._execute_calls(calls, tool_map, None)

        self.assertEqual(recorder.peak, 1)
        self.assertGreaterEqual(
            recorder.started["write"], recorder.finished["read_a"]
        )
        self.assertGreaterEqual(
            recorder.started["read_b"], recorder.finished["write"]
        )

    async def test_all_unsafe_stay_serial(self) -> None:
        recorder = _Recorder()
        tool_map = {
            "w1": _tool("w1", recorder, safe=False, delay=0.02),
            "w2": _tool("w2", recorder, safe=False, delay=0.02),
        }
        await self.runner._execute_calls([_call("w1"), _call("w2")], tool_map, None)
        self.assertEqual(recorder.peak, 1)

    async def test_safe_run_is_capped(self) -> None:
        recorder = _Recorder()
        names = [f"t{index}" for index in range(MAX_PARALLEL_TOOLS + 2)]
        tool_map = {
            name: _tool(name, recorder, safe=True, delay=0.02) for name in names
        }
        results = await self.runner._execute_calls(
            [_call(name, index) for index, name in enumerate(names)], tool_map, None
        )

        self.assertEqual(results, [f"result:{name}" for name in names])
        self.assertGreater(recorder.peak, 1)
        self.assertLessEqual(recorder.peak, MAX_PARALLEL_TOOLS)

    async def test_single_safe_call_does_not_overlap(self) -> None:
        recorder = _Recorder()
        tool_map = {"read": _tool("read", recorder, safe=True, delay=0.02)}
        await self.runner._execute_calls([_call("read")], tool_map, None)
        self.assertEqual(recorder.peak, 1)

    async def test_unknown_tool_is_a_barrier_and_reports_error(self) -> None:
        recorder = _Recorder()
        tool_map = {"read": _tool("read", recorder, safe=True, delay=0.02)}
        calls = [_call("missing", 0), _call("read", 1)]
        results = await self.runner._execute_calls(calls, tool_map, None)

        self.assertIn("没有名为", results[0])
        self.assertEqual(results[1], "result:read")

    async def test_approval_tool_is_a_barrier(self) -> None:
        configure_policy(tool_approval="ask")
        recorder = _Recorder()
        tool_map = {
            "ask_write": _tool(
                "ask_write", recorder, safe=True, delay=0.02, approval=True
            ),
            "read": _tool("read", recorder, safe=True, delay=0.02),
        }

        async def approve(name: str, arguments: dict) -> bool:
            return True

        context = RequestContext(
            channel="sdk",
            sender="u",
            session_key="sdk:u",
            approval=approve,
        )
        with request_scope(context):
            await self.runner._execute_calls(
                [_call("ask_write", 0), _call("read", 1)], tool_map, None
            )

        self.assertEqual(recorder.peak, 1)
        self.assertGreaterEqual(
            recorder.started["read"], recorder.finished["ask_write"]
        )

    async def test_run_feeds_tool_results_back_in_order(self) -> None:
        recorder = _Recorder()
        tools = [
            _tool("read_a", recorder, safe=True, delay=0.02),
            _tool("read_b", recorder, safe=True, delay=0.02),
            _tool("write", recorder, safe=False, delay=0.02),
        ]
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(id="1", name="read_a", arguments="{}"),
                        ToolCall(id="2", name="read_b", arguments="{}"),
                        ToolCall(id="3", name="write", arguments="{}"),
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="最终答案",
                    tool_calls=[],
                    finish_reason="stop",
                ),
            ]
        )
        runner = AgentRunner(provider, max_iterations=3)  # type: ignore[arg-type]

        answer = await runner.run(
            [Message(role="user", content="一次做三件事")], tools=tools
        )

        self.assertEqual(answer, "最终答案")
        self.assertEqual(recorder.peak, 2)
        tool_messages = [
            message for message in provider.seen[1] if message.role == "tool"
        ]
        self.assertEqual(
            [message.content for message in tool_messages],
            ["result:read_a", "result:read_b", "result:write"],
        )
        self.assertEqual(
            [message.tool_call_id for message in tool_messages], ["1", "2", "3"]
        )


if __name__ == "__main__":
    unittest.main()