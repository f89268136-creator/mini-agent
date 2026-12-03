"""意图识别 P0/P1 测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mini_agent.agent.intent import (
    EmbeddingIntentMatcher,
    IntentDecision,
    IntentRouter,
    LLMIntentClassifier,
    RuleIntentMatcher,
    build_intent_router,
    load_intent_examples,
)
from mini_agent.agent.loop import AgentLoop
from mini_agent.bus import MessageBus
from mini_agent.providers.base import LLMProvider, LLMResponse
from mini_agent.providers.embeddings import HashingEmbedder
from mini_agent.session import SessionManager


class _FakeClassifierProvider(LLMProvider):
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls = 0

    async def chat(self, messages, tools=None, on_delta=None):
        self.calls += 1
        return LLMResponse(content=self.payload)


class RuleIntentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.matcher = RuleIntentMatcher(skill_names=("code-review", "write-tests"))

    async def test_file_operation(self) -> None:
        decision = await self.matcher.recognize("帮我改一下 a.py")
        self.assertIsNotNone(decision)
        self.assertEqual(decision.name, "file_operation")
        self.assertGreaterEqual(decision.confidence, 0.8)
        self.assertEqual(decision.route, "tool_hint")

    async def test_memory_write(self) -> None:
        decision = await self.matcher.recognize("记住我叫小戚，以后回答简洁一点")
        self.assertIsNotNone(decision)
        self.assertEqual(decision.name, "memory_write")
        self.assertEqual(decision.route, "memory")

    async def test_exact_skill(self) -> None:
        decision = await self.matcher.recognize("code-review")
        self.assertIsNotNone(decision)
        self.assertEqual(decision.route, "skill")
        self.assertEqual(decision.slots["skill"], "code-review")

    async def test_plain_chat_returns_none(self) -> None:
        self.assertIsNone(await self.matcher.recognize("今天天气怎么样"))

    async def test_rule_router_returns_chat_fallback(self) -> None:
        router = IntentRouter(rule_matcher=self.matcher)
        decision = await router.recognize("今天天气怎么样")
        self.assertEqual(decision.name, "chat")
        self.assertEqual(decision.route, "chat")


class EmbeddingIntentTests(unittest.IsolatedAsyncioTestCase):
    async def test_embedding_matches_example(self) -> None:
        examples = [
            {
                "name": "file_operation",
                "route": "tool_hint",
                "examples": ["帮我修改这个文件", "读取一下 a.py"],
                "prompt_hint": "优先使用文件工具。",
            },
            {
                "name": "memory_write",
                "route": "memory",
                "examples": ["记住我的偏好", "我叫小明"],
                "prompt_hint": "考虑 memory_save。",
            },
        ]
        matcher = EmbeddingIntentMatcher(
            HashingEmbedder(dims=256), examples, threshold=0.1
        )
        decision = await matcher.recognize("帮我修改这个文件")
        self.assertIsNotNone(decision)
        self.assertEqual(decision.name, "file_operation")
        self.assertEqual(decision.route, "tool_hint")
        self.assertGreaterEqual(decision.confidence, 0.1)

    def test_load_examples_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "intents.json"
            path.write_text(
                json.dumps(
                    {
                        "intents": [
                            {
                                "name": "memory_write",
                                "route": "memory",
                                "examples": ["记住"],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            examples = load_intent_examples(path)
        self.assertEqual(examples[0]["name"], "memory_write")
        self.assertEqual(examples[0]["examples"], ["记住"])


class LLMIntentTests(unittest.IsolatedAsyncioTestCase):
    async def test_llm_classifier_parses_json(self) -> None:
        provider = _FakeClassifierProvider(
            '{"intent":"file_operation","confidence":0.91,"slots":{"path":"a.py"}}'
        )
        classifier = LLMIntentClassifier(
            provider, intent_names=("file_operation", "memory_write"), threshold=0.8
        )
        decision = await classifier.recognize("帮我看看 a.py")
        self.assertIsNotNone(decision)
        self.assertEqual(decision.name, "file_operation")
        self.assertEqual(decision.slots["path"], "a.py")
        self.assertGreaterEqual(decision.confidence, 0.8)
        self.assertEqual(provider.calls, 1)

    async def test_llm_low_confidence_returns_none(self) -> None:
        provider = _FakeClassifierProvider(
            '{"intent":"file_operation","confidence":0.2,"slots":{}}'
        )
        classifier = LLMIntentClassifier(
            provider, intent_names=("file_operation",), threshold=0.8
        )
        self.assertIsNone(await classifier.recognize("随便聊聊"))


class _EchoRunner:
    async def run(self, messages, on_delta=None, on_event=None, usage=None):
        return "ok"


class _CaptureContext:
    def __init__(self) -> None:
        self.extra_system = ""

    async def abuild(self, key, history, *, summary="", extra_system=""):
        self.extra_system = extra_system
        return list(history)

    def total_tokens(self, messages):
        return 0


class AgentLoopIntentTests(unittest.IsolatedAsyncioTestCase):
    async def test_rule_hint_reaches_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _CaptureContext()
            loop = AgentLoop(
                MessageBus(),
                _EchoRunner(),
                SessionManager(tmp, "SYS"),
                context=context,
                intent_router=IntentRouter(rule_matcher=RuleIntentMatcher()),
                checkpoint_enabled=False,
            )
            await loop.handle_text(channel="sdk", sender="u", text="帮我改一下 a.py")
            self.assertIn("文件操作", context.extra_system)


if __name__ == "__main__":
    unittest.main()