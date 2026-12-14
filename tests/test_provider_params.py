"""Provider 采样温度与 reasoning 透传测试。"""

from __future__ import annotations

import asyncio
import unittest

from mini_agent.providers.base import LLMProvider, LLMResponse, Message
from mini_agent.providers.openai_compat import (
    OpenAICompatProvider,
    RetryingProvider,
)


class _RecordingProvider(LLMProvider):
    def __init__(self) -> None:
        self.calls: list[tuple[float | None, object]] = []

    async def chat(
        self,
        messages,
        tools=None,
        on_delta=None,
        on_reasoning=None,
        temperature=None,
    ) -> LLMResponse:
        self.calls.append((temperature, on_reasoning))
        return LLMResponse(content="ok", reasoning="先想一下")


class ProviderParameterTests(unittest.TestCase):
    def test_retrying_provider_passes_temperature_and_reasoning(self) -> None:
        inner = _RecordingProvider()
        provider = RetryingProvider(inner, max_attempts=1)

        async def noop(_delta: str) -> None:
            return None

        response = asyncio.run(
            provider.chat([], temperature=1.1, on_reasoning=noop)
        )
        self.assertEqual(inner.calls[0][0], 1.1)
        self.assertIs(inner.calls[0][1], noop)
        self.assertEqual(response.reasoning, "先想一下")

    def test_openai_provider_uses_default_and_override_temperature(self) -> None:
        provider = OpenAICompatProvider(
            model="test-model", api_key="x", temperature=0.3
        )
        captured: dict = {}

        async def fake_once(kwargs: dict) -> LLMResponse:
            captured.clear()
            captured.update(kwargs)
            return LLMResponse(content="ok")

        provider._chat_once = fake_once  # type: ignore[method-assign]
        asyncio.run(provider.chat([Message(role="user", content="hi")]))
        self.assertEqual(captured["temperature"], 0.3)

        asyncio.run(
            provider.chat([Message(role="user", content="hi")], temperature=1.4)
        )
        self.assertEqual(captured["temperature"], 1.4)

    def test_openai_provider_omits_temperature_when_unset(self) -> None:
        provider = OpenAICompatProvider(model="test-model", api_key="x")
        captured: dict = {}

        async def fake_once(kwargs: dict) -> LLMResponse:
            captured.clear()
            captured.update(kwargs)
            return LLMResponse(content="ok")

        provider._chat_once = fake_once  # type: ignore[method-assign]
        asyncio.run(provider.chat([Message(role="user", content="hi")]))
        self.assertNotIn("temperature", captured)


if __name__ == "__main__":
    unittest.main()