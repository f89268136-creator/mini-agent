"""续跑幂等：已执行的工具不得重放，账本结果要回灌给模型。"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_agent.agent.runner import AgentRunner
from mini_agent.agent.tools.registry import Tool
from mini_agent.providers.base import LLMProvider, LLMResponse, Message, ToolCall
from mini_agent.state.db import StateDB
from mini_agent.state.runs import RunJournal


class _ScriptedProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def chat(self, messages, tools=None, on_delta=None) -> LLMResponse:
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


def _tool_call(call_id: str = "c1", name: str = "writer") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments="{}")


class RunnerReplayTests(unittest.TestCase):
    def _tool(self, executions: list[str]) -> Tool:
        def writer(note: str = "") -> str:
            executions.append(note)
            return "写入了内容"

        return Tool(
            name="writer",
            description="write",
            func=writer,
            parameters={},
            requires_approval=False,
        )

    def test_answered_call_is_not_executed_again(self) -> None:
        executions: list[str] = []
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="",
                    tool_calls=[_tool_call()],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="done"),
            ]
        )
        messages = [
            Message(role="user", content="go"),
            Message(
                role="assistant",
                content="",
                tool_calls=[_tool_call()],
            ),
            Message(role="tool", content="账本里的结果", tool_call_id="c1"),
        ]
        answer = asyncio.run(
            AgentRunner(provider, max_iterations=3).run(
                messages, tools=[self._tool(executions)]
            )
        )
        self.assertEqual(answer, "done")
        self.assertEqual(executions, [])
        tool_messages = [m for m in messages if m.role == "tool"]
        self.assertTrue(any("账本里的结果" in (m.content or "") for m in tool_messages))

    def test_replay_dict_short_circuits_side_effect(self) -> None:
        executions: list[str] = []
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="",
                    tool_calls=[_tool_call()],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="done"),
            ]
        )
        messages = [Message(role="user", content="go")]
        answer = asyncio.run(
            AgentRunner(provider, max_iterations=3).run(
                messages,
                tools=[self._tool(executions)],
                replay={"c1": ("writer", True, "中断前的结果")},
            )
        )
        self.assertEqual(answer, "done")
        self.assertEqual(executions, [])
        self.assertTrue(
            any("中断前的结果" in (m.content or "") for m in messages)
        )

    def test_tool_end_callback_records_result(self) -> None:
        executions: list[str] = []
        recorded: list[tuple[str, bool, str]] = []
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content="",
                    tool_calls=[_tool_call()],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="done"),
            ]
        )
        messages = [Message(role="user", content="go")]
        asyncio.run(
            AgentRunner(provider, max_iterations=3).run(
                messages,
                tools=[self._tool(executions)],
                on_tool_end=lambda call, ok, result: recorded.append(
                    (call.id, ok, result)
                ),
            )
        )
        self.assertEqual(executions, [""])
        self.assertEqual(recorded, [("c1", True, "写入了内容")])


class ToolLedgerTests(unittest.TestCase):
    def test_ledger_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = StateDB(Path(directory) / "state.db")
            try:
                journal = RunJournal(db, "local")
                run_id = journal.start(
                    session_key="sdk:a",
                    channel="sdk",
                    sender="a",
                    user_text="go",
                    prompt=[Message(role="user", content="go")],
                    prompt_start=0,
                    baseline=0,
                )
                journal.tool_done(run_id, "c1", "writer", "写入了内容", ok=True)
                ledger = journal.load_tool_ledger(run_id)
                self.assertEqual(ledger["c1"], ("writer", True, "写入了内容"))
            finally:
                db.close()

    def test_ledger_records_failure_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = StateDB(Path(directory) / "state.db")
            try:
                journal = RunJournal(db, "local")
                run_id = journal.start(
                    session_key="sdk:a",
                    channel="sdk",
                    sender="a",
                    user_text="go",
                    prompt=[],
                    prompt_start=0,
                    baseline=0,
                )
                journal.tool_done(run_id, "c2", "shell", "超时", ok=False)
                ledger = journal.load_tool_ledger(run_id)
                self.assertEqual(ledger["c2"], ("shell", False, "超时"))
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()