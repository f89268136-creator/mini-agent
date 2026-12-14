"""状态库里的长期记忆与任务清单。

覆盖：
- 记忆/清单的增删改查与容量上限；
- 旧 JSONL / JSON 文件一次性迁移（含无 meta 的旧文件名）；
- MiniBot 装配时自动选择 SQLite 后端；
- `session_backend=jsonl` 仍可退回旧文件后端。
"""

from __future__ import annotations

import json
import os
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

from mini_agent.config import MiniConfig
from mini_agent.session.todo import SQLiteTodoStore
from mini_agent.state.db import StateDB
from mini_agent.state.memory_store import SQLiteMemoryStore


@contextmanager
def temp_dir():
    root = Path(__file__).resolve().parents[2] / ".tmp-test"
    root.mkdir(exist_ok=True)
    path = root / f"state-store-{uuid.uuid4().hex[:10]}"
    path.mkdir()
    try:
        yield str(path)
    finally:
        import shutil

        shutil.rmtree(path, ignore_errors=True)


class SQLiteMemoryStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = temp_dir()
        self.tmp = self._temp.__enter__()
        self.db = StateDB(os.path.join(self.tmp, "state.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._temp.__exit__(None, None, None)

    def test_add_dedupe_search_remove_and_cap(self) -> None:
        store = SQLiteMemoryStore(self.db, user_id="u1", max_entries=3)
        entry, duplicate = store.add("web:s1", "用户喜欢蓝色")
        self.assertFalse(duplicate)
        self.assertEqual(store.count("web:s1"), 1)

        same, duplicate = store.add("web:s1", "用户喜欢蓝色")
        self.assertTrue(duplicate)
        self.assertEqual(same.id, entry.id)
        self.assertEqual(store.count("web:s1"), 1)

        store.add("web:s1", "项目截止日期是周五")
        hits = store.search("web:s1", "蓝色")
        self.assertEqual([hit.text for hit in hits], ["用户喜欢蓝色"])

        store.add("web:s1", "第三条")
        store.add("web:s1", "第四条")
        self.assertEqual(store.count("web:s1"), 3)
        self.assertNotIn("用户喜欢蓝色", [item.text for item in store.entries("web:s1")])

        self.assertTrue(store.remove("web:s1", store.entries("web:s1")[0].id))
        self.assertEqual(store.clear("web:s1"), 2)
        self.assertEqual(store.count("web:s1"), 0)

    def test_migrates_legacy_jsonl_without_meta(self) -> None:
        memory_dir = os.path.join(self.tmp, "memory")
        os.makedirs(memory_dir)
        with open(
            os.path.join(memory_dir, "web_s_abc.jsonl"), "w", encoding="utf-8"
        ) as handle:
            handle.write(
                json.dumps(
                    {"id": "m1", "text": "旧记忆", "created_at": "2026-01-01T00:00:00+08:00"}
                )
                + "\n"
            )

        store = SQLiteMemoryStore(self.db, directory=memory_dir)
        self.assertEqual([item.text for item in store.entries("web:s_abc")], ["旧记忆"])

        # 再次构造不能重复导入。
        again = SQLiteMemoryStore(self.db, directory=memory_dir)
        self.assertEqual(again.count("web:s_abc"), 1)


class SQLiteTodoStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = temp_dir()
        self.tmp = self._temp.__enter__()
        self.db = StateDB(os.path.join(self.tmp, "state.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._temp.__exit__(None, None, None)

    def test_write_read_render_and_clear(self) -> None:
        store = SQLiteTodoStore(self.db, user_id="u1", max_items=5)
        items = store.write(
            "web:s1",
            [
                {"content": "第一步", "status": "completed"},
                {"content": "第二步", "status": "in_progress"},
            ],
        )
        self.assertEqual([item.content for item in items], ["第一步", "第二步"])
        self.assertEqual(
            [item.content for item in store.items("web:s1")], ["第一步", "第二步"]
        )
        self.assertIn("进度 1/2 已完成", store.render("web:s1"))
        self.assertEqual(store.clear("web:s1"), 2)
        self.assertEqual(store.items("web:s1"), [])

    def test_rejects_two_in_progress(self) -> None:
        store = SQLiteTodoStore(self.db)
        with self.assertRaises(ValueError):
            store.write(
                "web:s1",
                [
                    {"content": "a", "status": "in_progress"},
                    {"content": "b", "status": "in_progress"},
                ],
            )

    def test_migrates_legacy_json(self) -> None:
        todo_dir = os.path.join(self.tmp, "todos")
        os.makedirs(todo_dir)
        with open(
            os.path.join(todo_dir, "web_s_abc.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(
                {
                    "version": 1,
                    "items": [
                        {
                            "content": "旧任务",
                            "status": "pending",
                            "updated_at": "2026-01-01T00:00:00+08:00",
                        }
                    ],
                },
                handle,
                ensure_ascii=False,
            )

        store = SQLiteTodoStore(self.db, directory=todo_dir)
        self.assertEqual([item.content for item in store.items("web:s_abc")], ["旧任务"])


class MiniBotStoreWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_sqlite_backend_wires_memory_and_todos(self) -> None:
        from mini_agent.sdk import MiniBot

        with temp_dir() as tmp:
            config = MiniConfig(
                api_key="sk-test",
                channels=["cli"],
                sessions_dir=os.path.join(tmp, "sessions"),
                state_db=os.path.join(tmp, "state.db"),
                memory_backend="local",
                memory_dir=os.path.join(tmp, "memory"),
                todos_dir=os.path.join(tmp, "todos"),
                knowledge_dir=os.path.join(tmp, "knowledge"),
                checkpoint_dir=os.path.join(tmp, "checkpoints"),
            )
            bot = MiniBot(config, allow_setup=True)
            try:
                self.assertIsInstance(bot.memory, SQLiteMemoryStore)
                self.assertIsInstance(bot.todo, SQLiteTodoStore)
                entry, _ = bot.memory.add("cli:local", "装配测试")
                bot.todo.write("cli:local", [{"content": "写测试"}])
                self.assertEqual(bot.memory.count("cli:local"), 1)
                self.assertEqual(bot.todo.items("cli:local")[0].content, "写测试")
                self.assertIn(entry.text, [item.text for item in bot.memory.entries("cli:local")])
            finally:
                await bot.stop(graceful_timeout=0.1)

    async def test_jsonl_backend_still_uses_file_stores(self) -> None:
        from mini_agent.memory.store import MemoryStore
        from mini_agent.sdk import MiniBot
        from mini_agent.session.todo import TodoStore

        with temp_dir() as tmp:
            config = MiniConfig(
                api_key="sk-test",
                channels=["cli"],
                session_backend="jsonl",
                sessions_dir=os.path.join(tmp, "sessions"),
                memory_backend="local",
                memory_dir=os.path.join(tmp, "memory"),
                todos_dir=os.path.join(tmp, "todos"),
                knowledge_dir=os.path.join(tmp, "knowledge"),
                checkpoint_dir=os.path.join(tmp, "checkpoints"),
            )
            bot = MiniBot(config, allow_setup=True)
            try:
                self.assertIsInstance(bot.memory, MemoryStore)
                self.assertIsInstance(bot.todo, TodoStore)
            finally:
                await bot.stop(graceful_timeout=0.1)


if __name__ == "__main__":
    unittest.main()