from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from mini_agent.providers.openai_compat import OpenAICompatProvider


class _Stream:
    def __init__(self, chunks) -> None:
        self._chunks = chunks
        self.closed = False

    def __aiter__(self):
        self._it = iter(self._chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration

    async def close(self) -> None:
        self.closed = True


def _chunk(*, reasoning=None, content=None, finish_reason=None):
    delta = SimpleNamespace(
        reasoning_content=reasoning, content=content, tool_calls=None
    )
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
    )


class StreamReasoningTests(unittest.TestCase):
    def test_reasoning_and_content_are_reported_separately(self) -> None:
        captured: dict = {}

        async def create(**kwargs):
            captured.update(kwargs)
            return _Stream(
                [
                    _chunk(reasoning="先想"),
                    _chunk(reasoning="一下"),
                    _chunk(content="正式"),
                    _chunk(content="回答", finish_reason="stop"),
                ]
            )

        provider = OpenAICompatProvider(model="m", api_key="x")
        provider.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        reason: list[str] = []
        content: list[str] = []

        async def on_reasoning(delta: str) -> None:
            reason.append(delta)

        async def on_delta(delta: str) -> None:
            content.append(delta)

        response = asyncio.run(
            provider.chat(
                [], on_delta=on_delta, on_reasoning=on_reasoning, temperature=0.4
            )
        )
        self.assertEqual(reason, ["先想", "一下"])
        self.assertEqual(content, ["正式", "回答"])
        self.assertEqual(response.reasoning, "先想一下")
        self.assertEqual(response.content, "正式回答")
        self.assertTrue(captured.get("stream"))
        self.assertEqual(captured.get("temperature"), 0.4)


if __name__ == "__main__":
    unittest.main()