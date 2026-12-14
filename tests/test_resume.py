"""断点续跑：回合日志与启动恢复。

覆盖 P0 的核心承诺：
- 进程被 kill 时 run 停在 running，下次启动能发现；
- 从最后一次消息快照继续，而不是把整轮重做；
- 中断在工具执行中的调用不会静默重放，结果标记为未知；
- 会话在中断后已被推进时，不自动重放，交回人工确认。
"""

from __future__ import annotations

import asyncio
import os
import shutil
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

from mini_agent.agent.loop import AgentLoop
from mini_agent.bus import MessageBus
from mini_agent.providers.base import Message, ToolCall
from mini_agent.session.sqlite_store import SQLiteSessionManager
from mini_agent.state.db import StateDB
from mini_agent.state.runs import RunJournal


@contextmanager
def temp_dir():
    root = Path(__file__).resolve().parents[2] / ".tmp-test"
    root.mkdir(exist_ok=True)
    path = root / f"resume-{uuid.uuid4().hex[:10]}"
    path.mkdir()
    try:
        yield str(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


class _StubRunner:
    """只验证消息序列，不真正调用模型。"""

    def __init__(self, answer: str = "恢复后的回答") -> None:
        self.answer = answer
        self.calls = 0
        self.seen: list[Message] = []

    async def run(
        self,
        messages,
        *,
        tools=None,
        on_delta=None,
        on_event=None,
        usage=None,
        on_step=None,
    ) -> str:
        self.calls += 1
        self.seen = list(messages)
        if on_step is not None:
            on_step(messages)
        messages.append(Message(role="assistant", content=self.answer))
        return self.answer


class RunJournalTests(unittest.TestCase):
    def test_lifecycle_and_pending_filter(self) -> None:
        with temp_dir() as tmp:
            db = StateDB(os.path.join(tmp, "state.db"))
            journal = RunJournal(db, "local")
            prompt = [Message(role="system", content="SYS"), Message(role="user", content="你好")]
            run_id = journal.start(
                session_key="web:s",
                channel="web",
                sender="u",
                user_text="你好",
                prompt=prompt,
                prompt_start=2,
                baseline=1,
            )
            pending = journal.pending()
            self.assertEqual([record.run_id for record in pending], [run_id])

            journal.step(
                run_id,
                prompt
                + [
                    Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="c1", name="write_file", arguments="{}")],
                    )
                ],
            )
            journal.tool_done(run_id, "c1", "write_file", "ok")
            record = journal.load(run_id)
            self.assertEqual(record.iterations, 1)
            self.assertEqual(record.tool_count, 0)

            journal.finish(
                run_id, "completed", answer="好的", usage={"total_tokens": 3}
            )
            self.assertEqual(journal.pending(), [])
            latest = journal.recent("web:s")[0]
            self.assertEqual(latest.status, "completed")
            self.assertEqual(latest.answer, "好的")

    def test_prune_removes_only_finished_old_runs(self) -> None:
        with temp_dir() as tmp:
            db = StateDB(os.path.join(tmp, "state.db"))
            journal = RunJournal(db, "local")
            prompt = [Message(role="system", content="SYS"), Message(role="user", content="旧")]
            old_id = journal.start(
                session_key="web:old",
                channel="web",
                sender="u",
                user_text="旧",
                prompt=prompt,
                prompt_start=2,
                baseline=1,
            )
            journal.finish(old_id, "completed", answer="旧回答")
            live_id = journal.start(
                session_key="web:live",
                channel="web",
                sender="u",
                user_text="新",
                prompt=prompt,
                prompt_start=2,
                baseline=1,
            )
            with db.transaction() as connection:
                connection.execute(
                    "UPDATE runs SET updated_at = ? WHERE run_id = ?",
                    ("2020-01-01T00:00:00+08:00", old_id),
                )

            self.assertEqual(journal.prune(days=30), 1)
            self.assertIsNone(journal.load(old_id))
            self.assertIsNotNone(journal.load(live_id))


class ResumeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temp = temp_dir()
        self.tmp = self._temp.__enter__()
        self.db = StateDB(os.path.join(self.tmp, "state.db"))
        self.journal = RunJournal(self.db, "local")
        self.sessions = SQLiteSessionManager(
            self.tmp, "SYS", db=self.db, user_id="local"
        )
        self.bus = MessageBus()
        self.runner = _StubRunner()
        self.loop = AgentLoop(
            self.bus,
            self.runner,
            self.sessions,
            run_journal=self.journal,
            resume_enabled=True,
            session_idle_timeout=0,
        )

    async def asyncTearDown(self) -> None:
        self.db.close()
        self._temp.__exit__(None, None, None)

    def _interrupt(self, *, session_key: str = "web:s1", sender: str = "u1") -> str:
        prompt = [
            Message(role="system", content="SYS"),
            Message(role="user", content="原问题"),
        ]
        run_id = self.journal.start(
            session_key=session_key,
            channel="web",
            sender=sender,
            user_text="原问题",
            prompt=prompt,
            prompt_start=2,
            baseline=1,
        )
        self.journal.step(
            run_id,
            prompt
            + [
                Message(
                    role="assistant",
                    content=None,
                    tool_calls=[ToolCall(id="c1", name="write_file", arguments="{}")],
                )
            ],
        )
        return run_id

    async def test_interrupted_turn_is_replayed_to_completion(self) -> None:
        run_id = self._interrupt()
        resumed = await self.loop.resume_interrupted()
        self.assertEqual(resumed, 1)
        self.assertEqual(self.runner.calls, 1)

        session = self.sessions.get_or_create("web:s1")
        contents = [message.content for message in session.messages]
        self.assertIn("原问题", contents)
        self.assertIn("恢复后的回答", contents)

        outbound = await self.bus.consume_outbound()
        self.assertIn("恢复后的回答", outbound.text)
        self.assertIn("继续", outbound.text)

        record = self.journal.load(run_id)
        self.assertEqual(record.status, "completed")
        self.assertEqual(record.answer, "恢复后的回答")

    async def test_unknown_tool_is_marked_not_reexecuted(self) -> None:
        self._interrupt()
        await self.loop.resume_interrupted()

        roles = [(message.role, message.tool_call_id) for message in self.runner.seen]
        self.assertIn(("tool", "c1"), roles)
        tool_message = next(message for message in self.runner.seen if message.role == "tool")
        self.assertIn("结果未知", tool_message.content)
        self.assertIn("未重复执行", tool_message.content)

        # 工具消息必须紧跟在带 tool_call 的 assistant 之后。
        assistant_index = next(
            index
            for index, message in enumerate(self.runner.seen)
            if message.role == "assistant" and message.tool_calls
        )
        self.assertEqual(self.runner.seen[assistant_index + 1].role, "tool")

    async def test_normal_turn_is_journaled_and_completed(self) -> None:
        outbound = await self.loop.handle_text(
            channel="web", sender="u9", text="你好"
        )
        self.assertEqual(outbound.text, "恢复后的回答")
        runs = self.journal.recent("web:u9")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].status, "completed")
        self.assertEqual(runs[0].session_baseline, 1)
        self.assertGreaterEqual(runs[0].iterations, 1)
        self.assertEqual(self.loop.stats()["turns_total"], 1)

    async def test_tool_end_is_written_to_audit_ledger(self) -> None:
        class _ToolRunner(_StubRunner):
            async def run(self, messages, *, on_event=None, on_step=None, **kwargs):
                if on_event is not None:
                    await on_event(
                        {
                            "type": "tool_start",
                            "id": "t1",
                            "name": "now",
                            "arguments": {},
                            "side_effect": False,
                        }
                    )
                    await on_event(
                        {
                            "type": "tool_end",
                            "id": "t1",
                            "name": "now",
                            "ok": True,
                            "denied": False,
                            "side_effect": False,
                            "result": "12:00",
                            "duration_ms": 3.0,
                        }
                    )
                if on_step is not None:
                    on_step(messages)
                messages.append(Message(role="assistant", content="现在 12:00"))
                return "现在 12:00"

        self.loop.runner = _ToolRunner()
        await self.loop.handle_text(channel="web", sender="audit", text="几点了")
        run = self.journal.recent("web:audit")[0]
        ledger = self.db.query_one(
            "SELECT tool_name, status, result FROM tool_ledger WHERE run_id = ?",
            (run.run_id,),
        )
        self.assertIsNotNone(ledger)
        self.assertEqual(ledger["tool_name"], "now")
        self.assertEqual(ledger["status"], "done")
        event = self.db.query_one(
            "SELECT kind FROM run_events WHERE run_id = ? AND kind = 'tool_end'",
            (run.run_id,),
        )
        self.assertIsNotNone(event)

    async def test_legacy_runner_without_on_step_still_completes(self) -> None:
        class _LegacyRunner:
            async def run(
                self,
                messages,
                *,
                tools=None,
                on_delta=None,
                on_event=None,
                usage=None,
            ):
                messages.append(Message(role="assistant", content="旧 runner"))
                return "旧 runner"

        self.loop.runner = _LegacyRunner()
        outbound = await self.loop.handle_text(
            channel="web", sender="legacy", text="你好"
        )
        self.assertEqual(outbound.text, "旧 runner")
        runs = self.journal.recent("web:legacy")
        self.assertEqual(runs[0].status, "completed")
        self.assertEqual(self.journal.pending(), [])

    async def test_failed_turn_is_not_left_pending(self) -> None:
        class _FailingRunner(_StubRunner):
            async def run(self, messages, **kwargs):
                raise RuntimeError("provider down")

        self.loop.runner = _FailingRunner()
        with self.assertRaises(RuntimeError):
            await self.loop.handle_text(channel="web", sender="u2", text="会失败")
        self.assertEqual(self.journal.pending(), [])
        self.assertEqual(self.journal.recent("web:u2")[0].status, "failed")
        self.assertEqual(self.loop.stats()["turns_failed"], 1)

    async def test_live_status_reports_running_turn(self) -> None:
        class _BlockingRunner(_StubRunner):
            def __init__(self) -> None:
                super().__init__()
                self.started = asyncio.Event()
                self.release = asyncio.Event()

            async def run(self, messages, **kwargs):
                self.started.set()
                await self.release.wait()
                messages.append(Message(role="assistant", content="慢回答"))
                return "慢回答"

        runner = _BlockingRunner()
        self.loop.runner = runner
        task = asyncio.create_task(
            self.loop.handle_text(channel="web", sender="u3", text="慢问题")
        )
        await asyncio.wait_for(runner.started.wait(), timeout=2)
        live = self.loop.live_status()
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0]["session"], "web:u3")
        self.assertEqual(live[0]["phase"], "thinking")
        self.assertGreaterEqual(live[0]["elapsed_seconds"], 0)

        runner.release.set()
        await asyncio.wait_for(task, timeout=2)
        self.assertEqual(self.loop.live_status(), [])

    async def test_session_advanced_after_crash_is_not_replayed(self) -> None:
        run_id = self._interrupt()
        session = self.sessions.get_or_create("web:s1")
        session.add_message(Message(role="user", content="中断后用户又说了一句"))
        await self.sessions.save(session)

        resumed = await self.loop.resume_interrupted()
        self.assertEqual(resumed, 0)
        self.assertEqual(self.runner.calls, 0)
        self.assertEqual(self.journal.load(run_id).status, "interrupted")


if __name__ == "__main__":
    unittest.main()