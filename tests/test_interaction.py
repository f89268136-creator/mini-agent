"""人工干预（结构化审批/澄清）的单元测试。"""

from __future__ import annotations

import asyncio
import unittest

from mini_agent.agent.interaction import (
    InteractionBroker,
    InteractionRequest,
    InteractionResult,
)
from mini_agent.agent.request import RequestContext, request_scope
from mini_agent.agent.secret_guard import secret_guard_match


class _FakeChannel:
    def __init__(self, result):
        self.result = result
        self.seen = None

    async def request_interaction(self, *, session_key, sender, request):
        self.seen = request
        if callable(self.result):
            return await self.result(request)
        return self.result


class InteractionBrokerTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_channel_result_and_assigns_request_id(self):
        channel = _FakeChannel(InteractionResult("", "selected", selected="A"))
        broker = InteractionBroker(channel)
        result = await broker.ask(
            channel="web",
            sender="u",
            session_key="web:u",
            request=InteractionRequest(kind="clarify_choice", title="下一步"),
        )
        self.assertEqual(result.status, "selected")
        self.assertEqual(result.selected, "A")
        self.assertTrue(channel.seen.request_id)

    async def test_denies_when_channel_missing(self):
        broker = InteractionBroker(None)
        result = await broker.ask(
            channel="missing",
            sender="u",
            session_key="k",
            request=InteractionRequest(kind="sensitive_access", title="密钥"),
        )
        self.assertEqual(result.status, "denied")

    async def test_timeout_returns_timeout_status(self):
        async def slow(_request):
            await asyncio.sleep(0.2)
            return InteractionResult("", "approved")

        broker = InteractionBroker(_FakeChannel(slow))
        result = await broker.ask(
            channel="web",
            sender="u",
            session_key="k",
            request=InteractionRequest(kind="sensitive_access", title="密钥", timeout=0.01),
        )
        self.assertEqual(result.status, "timeout")


class SecretGuardTests(unittest.TestCase):
    def test_env_file_is_flagged(self):
        self.assertIsNotNone(secret_guard_match("read_file", {"path": "/p/.env"}))

    def test_ssh_key_is_flagged(self):
        self.assertIsNotNone(secret_guard_match("read_file", {"path": "/home/u/.ssh/id_rsa"}))

    def test_normal_file_is_allowed(self):
        self.assertIsNone(secret_guard_match("read_file", {"path": "README.md"}))

    def test_shell_env_dump_is_flagged(self):
        self.assertIsNotNone(secret_guard_match("run_shell", {"command": "cat .env"}))


class HumanDecisionToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_without_context_returns_guidance(self):
        from mini_agent.agent.tools.interaction import request_human_decision

        output = await request_human_decision("怎么改？", [{"id": "A", "label": "改 A"}])
        self.assertIn("不支持", output)

    async def test_uses_context_interaction(self):
        from mini_agent.agent.tools.interaction import request_human_decision

        async def fake(_request):
            return InteractionResult("", "selected", selected="A")

        context = RequestContext(
            channel="web", sender="u", session_key="web:u", interaction=fake
        )
        with request_scope(context):
            output = await request_human_decision("怎么改？", [{"id": "A", "label": "改 A"}])
        self.assertIn("A", output)


class SensitiveConfirmationTests(unittest.IsolatedAsyncioTestCase):
    async def test_confirm_approved_when_user_allows(self):
        from mini_agent.agent.runner import AgentRunner
        from mini_agent.agent.tools.registry import Tool

        async def approve(_request):
            return InteractionResult("", "approved")

        tool = Tool(name="read_file", description="d", func=lambda **k: "", parameters={})
        context = RequestContext(
            channel="web", sender="u", session_key="web:u", interaction=approve
        )
        with request_scope(context):
            self.assertEqual(
                await AgentRunner._confirm_sensitive(tool, "命中 .env"), "approved"
            )

    async def test_confirm_denied_without_channel(self):
        from mini_agent.agent.runner import AgentRunner
        from mini_agent.agent.tools.registry import Tool

        tool = Tool(name="read_file", description="d", func=lambda **k: "", parameters={})
        context = RequestContext(channel="echo", sender="u", session_key="echo:u")
        with request_scope(context):
            self.assertEqual(
                await AgentRunner._confirm_sensitive(tool, "命中 .env"), "denied"
            )


if __name__ == "__main__":
    unittest.main()
