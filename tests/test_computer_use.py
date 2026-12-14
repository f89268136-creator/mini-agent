"""Computer use 工具：坐标校验、动作预算、截图落盘与可用性开关。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mini_agent.agent.tools import computer_use
from mini_agent.agent.tools.policy import configure_policy, workspace_root
from mini_agent.agent.tools.registry import REGISTRY


class _FakeBackend:
    def __init__(self) -> None:
        self.actions: list[tuple] = []

    def screen_size(self) -> tuple[int, int]:
        return (100, 80)

    def screenshot_png(self) -> bytes:
        return b"\x89PNG\r\n\x1a\nfake"

    def click(self, x: int, y: int, *, double: bool = False) -> None:
        self.actions.append(("click", x, y, double))

    def type_text(self, text: str) -> None:
        self.actions.append(("type", text))

    def press_key(self, key: str) -> None:
        self.actions.append(("key", key))

    def scroll(self, amount: int) -> None:
        self.actions.append(("scroll", amount))

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.actions.append(("drag", x1, y1, x2, y2))


class ComputerUseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_workspace = workspace_root()
        configure_policy(workspace=self.temp.name)
        self.backend = _FakeBackend()
        computer_use.configure_computer_use(True, self.backend)
        computer_use.reset_action_budget("default")
        self.addCleanup(configure_policy, workspace=self.old_workspace)
        self.addCleanup(computer_use.configure_computer_use, False, None)

    def test_screenshot_saves_png_and_returns_marker(self) -> None:
        text = computer_use.computer_screenshot()
        self.assertTrue(text.startswith(computer_use.SCREENSHOT_MARKER))
        path = Path(text.split("\n", 1)[0][len(computer_use.SCREENSHOT_MARKER) :])
        self.assertTrue(path.is_file())
        self.assertEqual(path.read_bytes(), b"\x89PNG\r\n\x1a\nfake")
        self.assertIn("100x80", text)

    def test_click_and_budget(self) -> None:
        computer_use.computer_click(10, 20)
        self.assertEqual(self.backend.actions[-1], ("click", 10, 20, False))
        for _ in range(computer_use.MAX_ACTIONS_PER_TURN - 1):
            computer_use.computer_click(1, 1)
        with self.assertRaises(ValueError):
            computer_use.computer_click(1, 1)

    def test_out_of_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            computer_use.computer_click(200, 10)
        with self.assertRaises(ValueError):
            computer_use.computer_drag(10, 10, 500, 10)

    def test_actions_forwarded(self) -> None:
        computer_use.computer_type("hello")
        computer_use.computer_press_key("enter")
        computer_use.computer_scroll(-3)
        computer_use.computer_drag(1, 2, 3, 4)
        self.assertEqual(
            self.backend.actions,
            [
                ("type", "hello"),
                ("key", "enter"),
                ("scroll", -3),
                ("drag", 1, 2, 3, 4),
            ],
        )

    def test_disabled_tools_are_not_available(self) -> None:
        computer_use.configure_computer_use(False, self.backend)
        self.assertFalse(REGISTRY["computer_click"].is_available())
        computer_use.configure_computer_use(True, self.backend)
        self.assertTrue(REGISTRY["computer_click"].is_available())

    def test_emergency_stop_blocks_actions_until_reenabled(self) -> None:
        computer_use.emergency_stop("test")
        with self.assertRaises(ValueError):
            computer_use.computer_click(1, 1)
        with self.assertRaises(ValueError):
            computer_use.computer_screenshot()
        # 重新装配会清除急停，但不会静默忽略：必须显式启用
        computer_use.configure_computer_use(True, self.backend)
        computer_use.computer_click(1, 1)
        self.assertEqual(self.backend.actions[-1], ("click", 1, 1, False))

    def test_non_ascii_typing_rejected_by_pil_backend(self) -> None:
        backend = computer_use.PILBackend()
        with self.assertRaises(ValueError):
            backend.type_text("中文")


class SideEffectKindTests(unittest.TestCase):
    def test_high_risk_tools_are_typed(self) -> None:
        self.assertEqual(REGISTRY["write_file"].side_effect_kind, "file")
        self.assertEqual(REGISTRY["edit_file"].side_effect_kind, "file")
        self.assertEqual(REGISTRY["run_shell"].side_effect_kind, "shell")
        self.assertEqual(REGISTRY["knowledge_delete"].side_effect_kind, "knowledge")
        self.assertEqual(REGISTRY["computer_click"].side_effect_kind, "input")


if __name__ == "__main__":
    unittest.main()