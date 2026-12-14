"""回合级 checkpoint 的 P0 测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mini_agent.agent.checkpoint import (
    CheckpointStore,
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

    def test_latest_pending_approval(self) -> None:
        store = CheckpointStore(self.checkpoints)
        checkpoint = store.create("sdk:a")
        checkpoint.set_pending_action(
            {
                "tool_call": {
                    "name": "write_file",
                    "arguments": {"path": "a.txt"},
                    "side_effect_kind": "file",
                },
                "approval": "pending",
            }
        )
        found = store.latest_pending_approval("sdk:a")
        self.assertIsNotNone(found)
        self.assertEqual(found.pending_action["tool_call"]["name"], "write_file")

        checkpoint.clear_pending_action()
        self.assertIsNone(store.latest_pending_approval("sdk:a"))

    def test_manifest_restored_after_reload(self) -> None:
        """跨进程恢复：load 之后 rollback 必须基于 manifest 真正恢复文件。"""
        target = self.workspace / "a.txt"
        target.write_text("old", encoding="utf-8")
        store = CheckpointStore(self.checkpoints)
        checkpoint = store.create("sdk:a")
        checkpoint.capture(target)
        target.write_text("new", encoding="utf-8")
        run_id = checkpoint.record.run_id

        # 模拟进程重启：从磁盘重新加载，而不是复用内存中的 checkpoint。
        reloaded = store.load(run_id)
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded.workspace.file_count, 1)

        restored = reloaded.rollback_workspace()
        self.assertEqual(restored, 1)
        self.assertEqual(target.read_text(encoding="utf-8"), "old")

    def test_manifest_restores_new_file_removal(self) -> None:
        """新建文件的恢复条目也要跨进程保留：rollback 应删除它。"""
        target = self.workspace / "created.txt"
        store = CheckpointStore(self.checkpoints)
        checkpoint = store.create("sdk:a")
        checkpoint.capture(target)
        target.write_text("created", encoding="utf-8")

        reloaded = store.load(checkpoint.record.run_id)
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded.rollback_workspace(), 1)
        self.assertFalse(target.exists())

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

    def test_write_file_refuses_when_backup_fails(self) -> None:
        target = self.workspace / "a.txt"
        target.write_text("before", encoding="utf-8")

        class _FailingCheckpoint:
            def capture(self, _path) -> bool:
                return False

        token = set_checkpoint(_FailingCheckpoint())
        try:
            with self.assertRaises(RuntimeError):
                write_file("a.txt", "after")
        finally:
            reset_checkpoint(token)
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


class _PendingActionRunner:
    async def run(self, messages, on_delta=None, on_event=None, usage=None):
        if on_event is not None:
            await on_event(
                {
                    "type": "tool_start",
                    "id": "call-1",
                    "name": "write_file",
                    "arguments": {"path": "a.txt"},
                    "side_effect": True,
                }
            )
        raise RuntimeError("crash while waiting for approval")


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
                records = CheckpointStore(str(root / "checkpoints")).list()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0].status, "rolled_back")
                self.assertEqual(
                    records[0].conversation_pointer["baseline_messages"], 1
                )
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
                records = CheckpointStore(str(checkpoints)).list()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0].status, "completed")
                self.assertTrue(
                    records[0].workspace_snapshot.get("cleaned", False)
                )
            finally:
                configure_policy(workspace=old_workspace)

    async def test_pending_action_is_persisted_on_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            old_workspace = workspace_root()
            configure_policy(workspace=workspace)
            try:
                checkpoints = root / "checkpoints"
                loop = AgentLoop(
                    MessageBus(),
                    _PendingActionRunner(),
                    SessionManager(str(root / "sessions"), "SYS"),
                    session_idle_timeout=0,
                    checkpoint_dir=str(checkpoints),
                )
                with self.assertRaises(RuntimeError):
                    await loop.handle_text(channel="sdk", sender="u", text="写文件")
                records = CheckpointStore(str(checkpoints)).list()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0].status, "rolled_back")
                self.assertEqual(
                    records[0].pending_action["tool_call"]["name"], "write_file"
                )
            finally:
                configure_policy(workspace=old_workspace)


class CheckpointStoreTests(unittest.TestCase):
    def test_record_schema_and_versioning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(tmp)
            checkpoint = store.create("sdk:a", baseline_messages=3)
            self.assertTrue(checkpoint.record.run_id.startswith("run_"))
            self.assertEqual(checkpoint.record.status, "running")
            self.assertEqual(checkpoint.record.version, 1)
            self.assertEqual(
                checkpoint.record.conversation_pointer["baseline_messages"], 3
            )

            checkpoint.set_status("waiting_approval")
            checkpoint.set_pending_action(
                {"tool_call": {"id": "c1", "name": "write_file"}, "approval": "pending"},
                status="waiting_approval",
            )
            loaded = store.load(checkpoint.record.run_id)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.record.status, "waiting_approval")
            self.assertGreaterEqual(loaded.record.version, 3)
            self.assertEqual(loaded.record.pending_action["approval"], "pending")

    def test_workspace_snapshot_is_referenced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            target = workspace / "a.txt"
            target.write_text("old", encoding="utf-8")
            store = CheckpointStore(root / "checkpoints")
            checkpoint = store.create("sdk:a", baseline_messages=0)
            checkpoint.capture(target)
            self.assertEqual(
                checkpoint.record.workspace_snapshot["file_count"], 1
            )
            self.assertIn(
                "workspace", checkpoint.record.workspace_snapshot["manifest"]
            )

            target.write_text("new", encoding="utf-8")
            checkpoint.rollback_workspace()
            self.assertEqual(target.read_text(encoding="utf-8"), "old")
            self.assertEqual(checkpoint.record.status, "rolled_back")


if __name__ == "__main__":
    unittest.main()