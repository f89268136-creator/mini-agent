"""Mem0 领域类别配置与自定义抽取提示。"""

from __future__ import annotations

import unittest

from mini_agent.config import MiniConfig, _apply_env
from mini_agent.memory.mem0_store import _custom_instructions


class MemoryCategoryTests(unittest.TestCase):
    def test_default_categories_are_domain_specific(self) -> None:
        config = MiniConfig()
        self.assertTrue(config.mem0_custom_categories)
        self.assertIn("项目与技术背景", config.mem0_custom_categories)
        self.assertNotIn("旅行", config.mem0_custom_categories)

    def test_custom_instructions_override_generic_categories(self) -> None:
        text = _custom_instructions(["学习目标与计划", "项目与技术背景"])
        self.assertIn("学习目标与计划", text)
        self.assertIn("项目与技术背景", text)
        self.assertIn("不要使用美食、旅行", text)
        self.assertIn("【类别】", text)

    def test_empty_categories_fall_back_to_generic_instruction(self) -> None:
        text = _custom_instructions([])
        self.assertIn("中文", text)
        self.assertIn("长期记忆", text)

    def test_env_override(self) -> None:
        import os
        from unittest.mock import patch

        with patch.dict(
            os.environ,
            {"MINI_MEM0_CUSTOM_CATEGORIES": "项目背景,学习进度"},
            clear=False,
        ):
            config = MiniConfig()
            _apply_env(config)
            config.validate()
        self.assertEqual(config.mem0_custom_categories, ["项目背景", "学习进度"])


if __name__ == "__main__":
    unittest.main()