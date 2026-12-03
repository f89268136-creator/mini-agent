"""回合级 checkpoint 的 P0 测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mini_agent.agent.checkpoint import (
    TurnCheckpoint,
    reset_checkpoint,
    set_checkpoint,
)
from mini_agent.agent.loop import AgentLoop
from mini_agent.agent.tools.builtin import edit_file, write_file
from mini_agent.agent.tools.policy import configure_policy, workspace_root
from mini_agent.bus import MessageBus
from mini_agent.session import SessionManager


class TurnCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="checkpoint-test-"))
        self.checkpoints = self.root / "checkpoints"
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self._old_workspace = workspace_root()
        configure_policy(workspace=self.workspace)

    def tearDown(self) -> None:
        configure_policy(workspace=self._old_workspace)

    def test_existing_file_is_restored(self) -> None:
        target = self.workspace / "a.txt"
        target.write_text("old", encoding="utf-8")
        checkpoint = TurnCheckpoint(self.checkpoints, "sdk:a")
        checkpoint.capture(target)
        target.write_text("new", encoding="utf-8")

        checkpoint.rollback()

        self.assertEqual(target.read_text(encoding="utf-8"), "old")
        self.assertFalse(checkpoint.directory.exists())

    def test_new_file_is_removed(self) -> None:
        target = self.workspace / "new.txt"
        checkpoint = TurnCheckpoint(self.checkpoints, "sdk:a")
        checkpoint.capture(target)
        target.write_text("created", encoding="utf-8")

        checkpoint.rollback()

        self.assertFalse(target.exists())

    def test_commit_keeps_changes_and_cleans_backup(self) -> None:
        target = self.workspace / "a.txt"
        target.write_text("old", encoding="utf-8")
        checkpoint = TurnCheckpoint(self.checkpoints, "sdk:a")
        checkpoint.capture(target)
        target.write_text("new", encoding="utf-8")

        checkpoint.commit()

        self.assertEqual(target.read_text(encoding="utf-8"), "new")
        self.assertFalse(checkpoint.directory.exists())

    def test_write_file_uses_current_checkpoint(self) -> None:
        target = self.workspace / "a.txt"
        target.write_text("before", encoding="utf-8")
        checkpoint = TurnCheckpoint(self.checkpoints, "sdk:a")
        token = set_checkpoint(checkpoint)
        try:
            write_file("a.txt", "after")
        finally:
            reset_checkpoint(token)
        self.assertEqual(target.read_text(encoding="utf-8"), "after")

        checkpoint.rollback()
        self.assertEqual(target.read_text(encoding="utf-8"), "before")

    def test_edit_file_uses_current_checkpoint(self) -> None:
        target = self.workspace / "a.txt"
        target.write_text("hello old world", encoding="utf-8")
        checkpoint = TurnCheckpoint(self.checkpoints, "sdk:a")
        token = set_checkpoint(checkpoint)
        try:
            edit_file("a.txt", "old", "new")
        finally:
            reset_checkpoint(token)
        self.assertIn("new", target.read_text(encoding="utf-8"))

        checkpoint.rollback()
        self.assertEqual(target.read_text(encoding="utf-8"), "hello old world")


class _WritingRunner:
    def __init__(self, *, fail: bool) -> None:
        self.fail = fail

    async def run(self, messages, on_delta=None, on_event=None, usage=None):
        write_file("a.txt", "from-runner")
        if self.fail:
            raise RuntimeError("model failed after writing")
        return "done"


class AgentLoopCheckpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_turn_restores_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            target = workspace / "a.txt"
            target.write_text("original", encoding="utf-8")
            old_workspace = workspace_root()
            configure_policy(workspace=workspace)
            try:
                loop = AgentLoop(
                    MessageBus(),
                    _WritingRunner(fail=True),
                    SessionManager(str(root / "sessions"), "SYS"),
                    session_idle_timeout=0,
                    checkpoint_dir=str(root / "checkpoints"),
                )
                with self.assertRaises(RuntimeError):
                    await loop.handle_text(channel="sdk", sender="u", text="写文件")
                self.assertEqual(target.read_text(encoding="utf-8"), "original")
            finally:
                configure_policy(workspace=old_workspace)

    async def test_successful_turn_keeps_file_and_cleans_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            target = workspace / "a.txt"
            target.write_text("original", encoding="utf-8")
            old_workspace = workspace_root()
            configure_policy(workspace=workspace)
            try:
                checkpoints = root / "checkpoints"
                loop = AgentLoop(
                    MessageBus(),
                    _WritingRunner(fail=False),
                    SessionManager(str(root / "sessions"), "SYS"),
                    session_idle_timeout=0,
                    checkpoint_dir=str(checkpoints),
                )
                await loop.handle_text(channel="sdk", sender="u", text="写文件")
                self.assertEqual(target.read_text(encoding="utf-8"), "from-runner")
                self.assertFalse(checkpoints.exists())
            finally:
                configure_policy(workspace=old_workspace)


if __name__ == "__main__":
    unittest.main()