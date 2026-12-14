"""回合状态账本测试。"""

from __future__ import annotations

import unittest

from mini_agent.agent.turn_state import TurnState


class TurnStateTests(unittest.TestCase):
    def test_records_side_effect_with_kind_and_deduplicates(self) -> None:
        state = TurnState("web:s1", run_id="run-1")
        event = {
            "type": "tool_end",
            "id": "call-1",
            "name": "edit_file",
            "ok": True,
            "side_effect": True,
            "side_effect_kind": "file",
            "side_effect_unknown": False,
        }
        state.record_event(event)
        state.record_event(event)
        self.assertEqual(state.failed_names(), ["edit_file"])
        self.assertEqual(len(state.failed_details()), 1)
        self.assertEqual(state.failed_details()[0]["kind"], "file")

    def test_ignores_non_side_effect_tool(self) -> None:
        state = TurnState("web:s1")
        state.record_event(
            {
                "type": "tool_end",
                "id": "call-2",
                "name": "read_file",
                "ok": True,
                "side_effect": False,
            }
        )
        self.assertEqual(state.failed_names(), [])


if __name__ == "__main__":
    unittest.main()