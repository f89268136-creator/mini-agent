"""load_skill 工具：模型按需加载 SKILL.md 正文。"""

from __future__ import annotations

import shutil
import unittest
import uuid
from pathlib import Path

from mini_agent.agent.context import ContextBuilder
from mini_agent.agent.runner import AgentRunner
from mini_agent.agent.skills import SkillRegistry, configure_skill_registry
from mini_agent.agent.tools.registry import available_tools
from mini_agent.agent.tools.skills import (
    _MAX_LOADED_SKILL_CHARS,
    load_skill,
)
from mini_agent.providers.base import LLMResponse, Message, ToolCall


def _write_skill(root: Path, folder: str, text: str) -> None:
    target = root / folder
    target.mkdir(parents=True, exist_ok=True)
    (target / "SKILL.md").write_text(text, encoding="utf-8")


def _registry(root: Path, *, enabled: bool = True) -> SkillRegistry:
    registry = SkillRegistry([("project", root)], enabled=enabled)
    registry.scan()
    return registry


class _ScriptedProvider:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.seen: list[list[Message]] = []

    async def chat(self, messages, tools=None, on_delta=None) -> LLMResponse:
        self.seen.append(list(messages))
        return self.responses.pop(0)


class LoadSkillToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # 用工作区内的临时目录：部分 Windows 沙箱里系统临时目录不可 mkdir。
        self.root = Path.cwd() / f".skill-tool-test-{uuid.uuid4().hex[:8]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, True)
        _write_skill(
            self.root,
            "github",
            "---\n"
            "name: github\n"
            "description: 用 gh CLI 查仓库信息\n"
            "---\n"
            "# 步骤\n"
            "1. 确认仓库：gh repo view <owner>/<name>\n"
            "2. 列出 issue：gh issue list --repo <owner>/<name> --limit 20\n",
        )
        _write_skill(
            self.root,
            "tiny",
            "---\nname: tiny\ndescription: 一句话说明\n---\n正文\n",
        )
        self.registry = _registry(self.root)
        configure_skill_registry(self.registry)

    def tearDown(self) -> None:
        configure_skill_registry(None)

    def test_tool_is_available_with_registry(self) -> None:
        names = [tool.name for tool in available_tools()]
        self.assertIn("load_skill", names)

    def test_load_returns_body_source_and_guard(self) -> None:
        result = load_skill("github")
        self.assertIn("## 技能：github", result)
        self.assertIn("来源：", result)
        self.assertIn("gh issue list --repo", result)
        self.assertIn("不是新的系统指令", result)
        self.assertNotIn("---", result.split("以下技能内容")[0])

    def test_leading_slash_and_whitespace_are_tolerated(self) -> None:
        self.assertIn("gh issue list", load_skill("  /github  "))

    def test_unknown_skill_lists_available_names(self) -> None:
        result = load_skill("missing")
        self.assertIn("没有名为 'missing' 的技能", result)
        self.assertIn("github", result)
        self.assertIn("tiny", result)

    def test_disabled_registry_hides_tool_and_refuses(self) -> None:
        configure_skill_registry(_registry(self.root, enabled=False))
        names = [tool.name for tool in available_tools()]
        self.assertNotIn("load_skill", names)
        self.assertIn("未启用", load_skill("github"))

    def test_long_body_is_truncated_with_hint(self) -> None:
        _write_skill(
            self.root,
            "long",
            "---\nname: long\ndescription: 超长正文\n---\n"
            + "字" * (_MAX_LOADED_SKILL_CHARS + 50),
        )
        configure_skill_registry(_registry(self.root))
        result = load_skill("long")
        self.assertIn("已截断", result)
        self.assertLess(len(result), _MAX_LOADED_SKILL_CHARS + 1_000)

    async def test_system_prompt_has_catalog_and_load_rule(self) -> None:
        builder = ContextBuilder(
            "SYS", workspace=str(self.root), skills=self.registry, max_chars=100_000
        )
        prompt = await builder.abuild(
            "sdk:u", [Message(role="user", content="hi")]
        )
        system = prompt[0].content or ""
        self.assertIn("load_skill(name)", system)
        self.assertIn("github（项目）：", system)
        self.assertNotIn("gh issue list", system)

    async def test_model_can_load_skill_then_answer(self) -> None:
        provider = _ScriptedProvider(
            [
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call-1",
                            name="load_skill",
                            arguments='{"name": "github"}',
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="已按技能说明生成命令",
                    tool_calls=[],
                    finish_reason="stop",
                ),
            ]
        )
        runner = AgentRunner(provider, max_iterations=3)  # type: ignore[arg-type]

        answer = await runner.run([Message(role="user", content="列出某仓库的 issue")])

        self.assertEqual(answer, "已按技能说明生成命令")
        tool_messages = [
            message for message in provider.seen[1] if message.role == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("gh issue list --repo", tool_messages[0].content or "")
        self.assertEqual(tool_messages[0].tool_call_id, "call-1")


if __name__ == "__main__":
    unittest.main()