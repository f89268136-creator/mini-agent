"""跨会话（用户级）长期记忆：路径隔离、注入、工具与命令。

用内存假后端验证行为，避免依赖文件系统（部分 Windows 沙箱对运行时新建的
目录限制较严）；真实 JSONL 后端的读写由 test_memory_recall 覆盖。
"""

from __future__ import annotations

import re
import unittest
from datetime import datetime
from pathlib import Path

from mini_agent.agent.context import ContextBuilder
from mini_agent.agent.loop import AgentLoop
from mini_agent.agent.runner import AgentRunner
from mini_agent.agent.tools.memory import (
    memory_forget,
    memory_list,
    memory_save,
    memory_search,
)
from mini_agent.agent.tools.registry import REGISTRY
from mini_agent.bus import MessageBus
from mini_agent.config import ConfigError, MiniConfig
from mini_agent.memory.hybrid import HybridMemoryBackend
from mini_agent.memory.scope import memory_scope
from mini_agent.memory.store import (
    MemoryEntry,
    configure_memory_store,
    render_entries,
)
from mini_agent.providers.base import LLMProvider, LLMResponse, Message
from mini_agent.session import SessionManager


class _NoopProvider(LLMProvider):
    async def chat(self, messages, tools=None, on_delta=None):
        return LLMResponse(content="ok")


class _FakeMemoryStore:
    """内存版 MemoryBackend：只验证作用域路由，不落盘。"""

    enabled = True

    def __init__(self) -> None:
        self.data: dict[str, list[MemoryEntry]] = {}
        self.counter = 0

    def entries(self, key: str) -> list[MemoryEntry]:
        return list(self.data.get(key, []))

    def count(self, key: str) -> int:
        return len(self.data.get(key, []))

    def search(self, key: str, query: str, limit: int = 5) -> list[MemoryEntry]:
        needle = query.strip().lower()
        hits = [
            entry
            for entry in reversed(self.entries(key))
            if needle and needle in entry.text.lower()
        ]
        return hits[: max(1, min(limit, 20))]

    def render(self, key: str, max_chars: int, query: str = "") -> str:
        return render_entries(self.entries(key), max_chars)

    def add(self, key: str, text: str) -> tuple[MemoryEntry, bool]:
        for entry in self.entries(key):
            if entry.text == text:
                return entry, True
        self.counter += 1
        entry = MemoryEntry(
            id=f"{self.counter:012x}",
            text=text,
            created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        self.data.setdefault(key, []).append(entry)
        return entry, False

    def remove(self, key: str, entry_id: str) -> bool:
        entries = self.entries(key)
        kept = [entry for entry in entries if entry.id != entry_id]
        if len(kept) == len(entries):
            return False
        self.data[key] = kept
        return True

    def clear(self, key: str) -> int:
        return len(self.data.pop(key, []))


def _extract_id(text: str) -> str:
    match = re.search(r"id=([0-9a-f]+)", text)
    assert match is not None, text
    return match.group(1)


class CrossSessionMemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.store = _FakeMemoryStore()
        configure_memory_store(self.store)  # type: ignore[arg-type]
        self.root = Path.cwd()

    def tearDown(self) -> None:
        configure_memory_store(None)

    def _loop(self, *, cross: bool = True) -> AgentLoop:
        return AgentLoop(
            MessageBus(),
            AgentRunner(_NoopProvider(), max_iterations=2),
            SessionManager(
                str(self.root / "sessions"), "SYS", history_limit=20
            ),
            session_idle_timeout=0,
            prompt_max_tokens=0,
            memory_cross_session=cross,
            memory_user_id="local",
        )

    # ------------------------------------------------------------------
    # 存储与配置
    # ------------------------------------------------------------------
    def test_hybrid_routes_user_scope_to_user_backend(self) -> None:
        session = _FakeMemoryStore()
        user = _FakeMemoryStore()
        hybrid = HybridMemoryBackend(session, user)  # type: ignore[arg-type]

        hybrid.add("sdk:a", "会话事实")
        hybrid.add("user:local", "用户偏好")
        hybrid.add("sdk:a", "会话事实二")

        self.assertEqual(
            [entry.text for entry in session.entries("sdk:a")],
            ["会话事实", "会话事实二"],
        )
        self.assertEqual(
            [entry.text for entry in user.entries("user:local")], ["用户偏好"]
        )
        self.assertIn("用户偏好", hybrid.render("user:local", 1000))
        self.assertIn("会话事实", hybrid.render("sdk:a", 1000))

    def test_cross_session_requires_user_id(self) -> None:
        self.assertTrue(MiniConfig().memory_cross_session)
        with self.assertRaises(ConfigError):
            MiniConfig(memory_user_id="")
        with self.assertRaises(ConfigError):
            MiniConfig(memory_cross_session=True, memory_user_id="   ")

    def test_tool_schema_exposes_scope_enum(self) -> None:
        parameters = REGISTRY["memory_save"].parameters
        self.assertEqual(
            parameters["properties"]["scope"]["enum"], ["session", "user"]
        )

    # ------------------------------------------------------------------
    # 注入
    # ------------------------------------------------------------------
    async def test_user_memory_is_injected_into_new_session(self) -> None:
        self.store.add("user:local", "用户偏好暗色主题")
        self.store.add("sdk:a", "A 会话的秘密")

        builder = ContextBuilder(
            "SYS",
            self.store,  # type: ignore[arg-type]
            max_chars=100_000,
            memory_inject_chars=4_000,
            memory_cross_session=True,
            memory_user_id="local",
            workspace=str(self.root),
        )
        prompt = await builder.abuild(
            "sdk:b", [Message(role="user", content="hi")]
        )
        system = prompt[0].content or ""

        self.assertIn("用户长期记忆（跨会话）", system)
        self.assertIn("暗色主题", system)
        self.assertNotIn("A 会话的秘密", system)

    async def test_cross_session_off_keeps_old_behavior(self) -> None:
        self.store.add("user:local", "用户偏好暗色主题")

        builder = ContextBuilder(
            "SYS",
            self.store,  # type: ignore[arg-type]
            max_chars=100_000,
            memory_inject_chars=4_000,
            memory_cross_session=False,
            memory_user_id="local",
            workspace=str(self.root),
        )
        prompt = await builder.abuild(
            "sdk:b", [Message(role="user", content="hi")]
        )
        system = prompt[0].content or ""

        self.assertNotIn("用户长期记忆", system)
        self.assertNotIn("暗色主题", system)

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    async def test_tools_read_user_memory_from_another_session(self) -> None:
        with memory_scope("sdk:a", user_key="local", cross_session=True):
            saved = memory_save("我的偏好是深色主题", scope="user")
        self.assertIn("用户级", saved)

        with memory_scope("sdk:b", user_key="local", cross_session=True):
            found = memory_search("深色")
            self.assertIn("深色主题", found)
            self.assertIn("[用户]", found)
            session_only = memory_search("深色", scope="session")
            self.assertIn("没有检索到", session_only)

    async def test_user_scope_rejected_when_disabled(self) -> None:
        with memory_scope("sdk:a", user_key="local", cross_session=False):
            saved = memory_save("不该写进去", scope="user")
            self.assertIn("保存失败", saved)
            self.assertIn("未启用", saved)

    async def test_list_all_and_forget_user_entry(self) -> None:
        with memory_scope("sdk:a", user_key="local", cross_session=True):
            session_saved = memory_save("会话内待办", scope="session")
            user_saved = memory_save("长期偏好：中文", scope="user")
            user_id = _extract_id(user_saved)

            listing = memory_list(scope="all")
            self.assertIn("会话内待办", listing)
            self.assertIn("长期偏好：中文", listing)
            self.assertIn("会话长期记忆", listing)
            self.assertIn("用户长期记忆", listing)

            removed = memory_forget(user_id, scope="user")
            self.assertIn("用户长期记忆删除", removed)
            self.assertIn("没有检索到", memory_search("中文", scope="user"))
            self.assertIn(
                "会话内待办", memory_search("待办", scope="session")
            )
            self.assertTrue(session_saved and _extract_id(session_saved))

    # ------------------------------------------------------------------
    # 自动固化与 /memory
    # ------------------------------------------------------------------
    async def test_auto_capture_goes_to_user_scope(self) -> None:
        loop = self._loop()
        await loop._capture_memory("sdk:a", "我叫小明")

        self.assertEqual(
            [entry.text for entry in self.store.entries("user:local")],
            ["用户的名字是小明"],
        )
        self.assertEqual(self.store.entries("sdk:a"), [])

    async def test_memory_command_shows_both_and_clears_user_only(self) -> None:
        self.store.add("sdk:a", "会话秘密")
        self.store.add("user:local", "用户偏好")
        loop = self._loop()

        shown = await loop._memory_command("sdk:a", "/memory")
        self.assertIn("会话长期记忆", shown)
        self.assertIn("用户长期记忆", shown)
        self.assertIn("会话秘密", shown)
        self.assertIn("用户偏好", shown)

        only_user = await loop._memory_command("sdk:a", "/memory user")
        self.assertIn("用户长期记忆", only_user)
        self.assertNotIn("会话秘密", only_user)

        cleared = await loop._memory_command("sdk:a", "/memory clear user")
        self.assertIn("用户级", cleared)
        self.assertEqual(self.store.entries("user:local"), [])
        self.assertEqual(
            [entry.text for entry in self.store.entries("sdk:a")], ["会话秘密"]
        )

        await loop._memory_command("sdk:a", "/memory clear")
        self.assertEqual(self.store.entries("sdk:a"), [])

    async def test_memory_command_rejects_user_scope_when_disabled(self) -> None:
        loop = self._loop(cross=False)
        out = await loop._memory_command("sdk:a", "/memory clear user")
        self.assertIn("未启用", out)


if __name__ == "__main__":
    unittest.main()