"""工作区持久化：JSONL 与 SQLite 两个后端。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mini_agent.providers.base import Message
from mini_agent.session.manager import SessionManager
from mini_agent.session.sqlite_store import SQLiteSessionManager
from mini_agent.state.db import SCHEMA_VERSION, StateDB


class JSONLWorkspaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.manager = SessionManager(self.tmp.name, "SYS")

    async def asyncTearDown(self) -> None:
        self.tmp.cleanup()

    async def test_create_move_list_and_delete(self) -> None:
        session = self.manager.get_or_create("web:a")
        session.add_message(Message(role="user", content="hi"))
        await self.manager.save(session)

        workspaces = self.manager.list_workspaces()
        self.assertEqual(workspaces[0]["id"], "default")
        self.assertEqual(workspaces[0]["sessions"], 1)

        created = self.manager.create_workspace("研究")
        self.manager.move_session("web:a", created["id"])
        listed = self.manager.list_sessions(prefix="web:")
        self.assertEqual(listed[0]["workspace"], created["id"])
        self.assertEqual(self.manager.session_workspace("web:a"), created["id"])

        self.manager.rename_workspace(created["id"], "研究组")
        names = {item["id"]: item["name"] for item in self.manager.list_workspaces()}
        self.assertEqual(names[created["id"]], "研究组")

        removed = self.manager.delete_workspace(created["id"])
        self.assertEqual(removed, 1)
        self.assertFalse(self.manager.exists("web:a"))
        self.assertNotIn(created["id"], [item["id"] for item in self.manager.list_workspaces()])

    async def test_default_workspace_cannot_be_deleted(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.delete_workspace("default")


class SQLiteWorkspaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = StateDB(Path(self.tmp.name) / "state.db")
        self.manager = SQLiteSessionManager(
            self.tmp.name, "SYS", db=self.db, user_id="u1"
        )

    async def asyncTearDown(self) -> None:
        self.db.close()
        self.tmp.cleanup()

    async def test_schema_version_and_default(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 5)
        workspaces = self.manager.list_workspaces()
        self.assertEqual(workspaces[0]["id"], "default")

    async def test_workspace_lifecycle_cascades_sessions(self) -> None:
        session = self.manager.get_or_create("web:a")
        session.add_message(Message(role="user", content="hello"))
        await self.manager.save(session)
        self.assertEqual(self.manager.list_workspaces()[0]["sessions"], 1)

        created = self.manager.create_workspace("研究")
        self.manager.move_session("web:a", created["id"])
        items = self.manager.list_sessions(prefix="web:")
        self.assertEqual(items[0]["workspace"], created["id"])
        counts = {item["id"]: item["sessions"] for item in self.manager.list_workspaces()}
        self.assertEqual(counts[created["id"]], 1)

        self.manager.rename_workspace(created["id"], "研究组")
        names = {item["id"]: item["name"] for item in self.manager.list_workspaces()}
        self.assertEqual(names[created["id"]], "研究组")

        removed = self.manager.delete_workspace(created["id"])
        self.assertEqual(removed, 1)
        self.assertFalse(self.manager.exists("web:a"))
        self.assertFalse(
            any(item["id"] == created["id"] for item in self.manager.list_workspaces())
        )

    async def test_move_to_missing_workspace_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.move_session("web:a", "ws_missing")

    async def test_default_workspace_cannot_be_deleted(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.delete_workspace("default")


if __name__ == "__main__":
    unittest.main()