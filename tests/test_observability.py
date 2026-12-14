"""结构化日志：每个回合都能按 turn_id 串起来。

验收标准来自"5 分钟内知道 Agent 在做什么、为什么"：
- 日志可按 turn_id 过滤；
- 关键事件（turn.start / turn.end / turn.failed / tool.*）带结构化字段；
- 文本模式仍可读，JSON 模式可直接被日志系统消费。
"""

from __future__ import annotations

import io
import json
import logging
import unittest

from mini_agent.utils.observability import (
    JsonFormatter,
    log_event,
    reset_request_id,
    reset_turn_id,
    set_request_id,
    set_turn_id,
    text_formatter,
)


class WebStatusTests(unittest.TestCase):
    def test_status_and_runs_expose_live_state(self) -> None:
        import os
        import tempfile

        from mini_agent.bus import MessageBus
        from mini_agent.channels.web import WebChannel
        from mini_agent.providers.base import Message
        from mini_agent.state.db import StateDB
        from mini_agent.state.runs import RunJournal

        with tempfile.TemporaryDirectory() as tmp:
            db = StateDB(os.path.join(tmp, "state.db"))
            journal = RunJournal(db, "local")
            prompt = [
                Message(role="system", content="SYS"),
                Message(role="user", content="问题"),
            ]
            run_id = journal.start(
                session_key="web:s1",
                channel="web",
                sender="u1",
                user_text="问题",
                prompt=prompt,
                prompt_start=2,
                baseline=1,
            )
            journal.finish(run_id, "completed", answer="回答")

            class _Loop:
                resume_enabled = True
                run_journal = journal

                def stats(self):
                    return {"active_turns": 0, "turns_total": 1}

                def live_status(self):
                    return [{"session": "web:s1", "phase": "tool"}]

            channel = WebChannel(MessageBus(), port=0)
            channel.configure(loop=_Loop())
            status = channel.status()
            self.assertEqual(status["stats"]["turns_total"], 1)
            self.assertEqual(status["live"][0]["phase"], "tool")
            self.assertTrue(status["resume_enabled"])
            self.assertEqual(status["session_backend"], "sqlite")
            self.assertIn("state.db", status["state_db"])

            runs = channel.runs("s1", 5)
            self.assertEqual(runs[0]["status"], "completed")
            self.assertEqual(runs[0]["answer"], "回答")
            db.close()


class StructuredLoggingTests(unittest.TestCase):
    def _logger(self, formatter) -> tuple[logging.Logger, io.StringIO]:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(formatter())
        logger = logging.getLogger(f"mini_agent.tests.logging.{id(stream)}")
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False
        return logger, stream

    def test_json_line_carries_turn_id_and_fields(self) -> None:
        logger, stream = self._logger(JsonFormatter)
        token = set_turn_id("run_123")
        try:
            log_event(
                logger,
                "turn.end",
                session="web:s1",
                duration_ms=42,
                tool_calls=2,
            )
        finally:
            reset_turn_id(token)

        payload = json.loads(stream.getvalue().strip())
        self.assertEqual(payload["event"], "turn.end")
        self.assertEqual(payload["turn_id"], "run_123")
        self.assertEqual(payload["session"], "web:s1")
        self.assertEqual(payload["tool_calls"], 2)
        self.assertEqual(payload["level"], "INFO")

    def test_text_line_is_greppable(self) -> None:
        logger, stream = self._logger(text_formatter)
        log_event(logger, "turn.start", session="web:s1", channel="web")
        line = stream.getvalue().strip()
        self.assertIn("turn.start", line)
        self.assertIn("session=web:s1", line)
        self.assertIn("channel=web", line)

    def test_json_line_carries_request_id(self) -> None:
        logger, stream = self._logger(JsonFormatter)
        token = set_request_id("req_abc123")
        try:
            log_event(logger, "http.request.end", status=200)
        finally:
            reset_request_id(token)
        payload = json.loads(stream.getvalue().strip())
        self.assertEqual(payload["request_id"], "req_abc123")
        self.assertEqual(payload["status"], 200)


if __name__ == "__main__":
    unittest.main()