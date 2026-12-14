"""用户级 SQLite 状态库：会话、消息、回合日志、断点恢复。

这些测试覆盖 P0 的第一块：
- 会话与消息按 user_id + session_key 隔离，跨进程重启可读；
- 既有 JSONL 会话在首次切换后端时自动迁移；
- 列表与删除语义与旧版 SessionManager 一致。
"""

from __future__ import annotations

import os
import shutil
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

from mini_agent.providers.base import Message
from mini_agent.session.manager import SessionManager


@contextmanager
def temp_dir():
    """在仓库内创建临时目录。

    Windows + 受限令牌下，``tempfile`` 用 mode=0700 建目录会写出当前进程
    无法访问的 ACL；测试统一改用默认权限建目录，避免把环境问题当成代码失败。
    """
    root = Path(__file__).resolve().parents[2] / ".tmp-test"
    root.mkdir(exist_ok=True)
    path = root / f"state-{uuid.uuid4().hex[:10]}"
    path.mkdir()
    try:
        yield str(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


class LegacyNamingMigrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_jsonl_without_meta_is_recovered_from_filename(self) -> None:
        from mini_agent.session.sqlite_store import SQLiteSessionManager

        with temp_dir() as tmp:
            legacy = SessionManager(tmp, "SYS")
            session = legacy.get_or_create("cli:local")
            session.add_message(Message(role="user", content="老对话"))
            session.add_message(Message(role="assistant", content="老回答"))
            await legacy.save(session)

            # 还原早期命名：<sanitized>.jsonl，没有 meta.json。
            os.replace(
                legacy._path("cli:local"),
                os.path.join(tmp, "cli_local.jsonl"),
            )
            for name in os.listdir(tmp):
                if name.endswith(".meta.json"):
                    os.remove(os.path.join(tmp, name))

            migrated = SQLiteSessionManager(
                tmp, "SYS", db_path=os.path.join(tmp, "state.db")
            )
            self.addCleanup(migrated.db.close)
            got = migrated.get_or_create("cli:local")
            self.assertIn("老对话", [message.content for message in got.messages])
            self.assertIn("老回答", [message.content for message in got.messages])


class StateConfigTests(unittest.TestCase):
    def test_default_is_user_level_sqlite(self) -> None:
        from mini_agent.config import ConfigError, MiniConfig

        config = MiniConfig()
        self.assertEqual(config.session_backend, "sqlite")
        self.assertTrue(config.state_db_path.endswith(".mini_agent_sessions.db"))
        self.assertEqual(config.user_id, "local")

        with self.assertRaises(ConfigError):
            MiniConfig(session_backend="bogus")
        with self.assertRaises(ConfigError):
            MiniConfig(user_id="   ")

    def test_config_accepts_utf8_bom(self) -> None:
        from mini_agent.config import load_config

        with temp_dir() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "wb") as handle:
                handle.write(b"\xef\xbb\xbf")
                handle.write(
                    b'{"sessions_dir": "sessions", "state_db": "state.db",'
                    b' "allow_no_api_key": true}'
                )
            config = load_config(path)
            self.assertEqual(config.sessions_dir, "sessions")
            self.assertEqual(config.state_db, "state.db")

    def test_maintenance_refuses_broken_config(self) -> None:
        import io
        from contextlib import redirect_stderr

        from mini_agent.__main__ import main

        with temp_dir() as tmp:
            bad = os.path.join(tmp, "broken.json")
            with open(bad, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            target = os.path.join(tmp, "backup.db")
            with redirect_stderr(io.StringIO()):
                code = main(["--backup", target, "-c", bad])
            self.assertEqual(code, 2)
            self.assertFalse(os.path.exists(target))

    def test_env_overrides_have_correct_types(self) -> None:
        import os
        from unittest import mock

        from mini_agent.config import MiniConfig, _apply_env

        config = MiniConfig()
        with mock.patch.dict(
            os.environ,
            {
                "MINI_SESSION_BACKEND": "jsonl",
                "MINI_RESUME_ENABLED": "false",
                "MINI_RUN_RETENTION_DAYS": "7",
                "MINI_LOG_FORMAT": "json",
            },
            clear=False,
        ):
            _apply_env(config)
            config.validate()
        self.assertEqual(config.session_backend, "jsonl")
        self.assertFalse(config.resume_enabled)
        self.assertEqual(config.run_retention_days, 7)
        self.assertEqual(config.log_format, "json")


class SQLiteSessionManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_roundtrip_and_list(self) -> None:
        from mini_agent.session.sqlite_store import SQLiteSessionManager

        with temp_dir() as tmp:
            db_path = os.path.join(tmp, "state.db")
            manager = SQLiteSessionManager(tmp, "SYS", db_path=db_path, user_id="u1")
            self.addCleanup(manager.db.close)
            session = manager.get_or_create("web:a")
            session.add_message(Message(role="user", content="你好"))
            session.add_message(Message(role="assistant", content="在的"))
            await manager.save(session)

            reloaded = SQLiteSessionManager(tmp, "SYS", db_path=db_path, user_id="u1")
            self.addCleanup(reloaded.db.close)
            got = reloaded.get_or_create("web:a")
            self.assertEqual(
                [message.content for message in got.messages],
                ["SYS", "你好", "在的"],
            )
            items = reloaded.list_sessions(prefix="web:")
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["key"], "web:a")
            self.assertEqual(int(items[0]["messages"]), 3)

    async def test_same_key_is_isolated_per_user(self) -> None:
        from mini_agent.session.sqlite_store import SQLiteSessionManager

        with temp_dir() as tmp:
            db_path = os.path.join(tmp, "state.db")
            alice = SQLiteSessionManager(tmp, "SYS", db_path=db_path, user_id="alice")
            bob = SQLiteSessionManager(tmp, "SYS", db_path=db_path, user_id="bob")
            self.addCleanup(alice.db.close)
            self.addCleanup(bob.db.close)

            first = alice.get_or_create("web:shared")
            first.add_message(Message(role="user", content="alice 的消息"))
            await alice.save(first)

            second = bob.get_or_create("web:shared")
            self.assertEqual([m.role for m in second.messages], ["system"])

    async def test_delete_removes_messages(self) -> None:
        from mini_agent.session.sqlite_store import SQLiteSessionManager

        with temp_dir() as tmp:
            db_path = os.path.join(tmp, "state.db")
            manager = SQLiteSessionManager(tmp, "SYS", db_path=db_path)
            self.addCleanup(manager.db.close)
            session = manager.get_or_create("cli:local")
            session.add_message(Message(role="user", content="待删除"))
            await manager.save(session)
            manager.delete("cli:local")

            reloaded = SQLiteSessionManager(tmp, "SYS", db_path=db_path)
            self.addCleanup(reloaded.db.close)
            got = reloaded.get_or_create("cli:local")
            self.assertEqual([m.role for m in got.messages], ["system"])


class JSONLMigrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_existing_jsonl_is_imported_once(self) -> None:
        from mini_agent.session.sqlite_store import SQLiteSessionManager

        with temp_dir() as tmp:
            legacy = SessionManager(tmp, "SYS")
            session = legacy.get_or_create("cli:local")
            session.add_message(Message(role="user", content="迁移前的消息"))
            session.add_message(Message(role="assistant", content="迁移前的回答"))
            await legacy.save(session)

            db_path = os.path.join(tmp, "state.db")
            migrated = SQLiteSessionManager(tmp, "SYS", db_path=db_path)
            self.addCleanup(migrated.db.close)
            got = migrated.get_or_create("cli:local")
            self.assertIn(
                "迁移前的消息",
                [message.content for message in got.messages],
            )

            # 再次打开不能重复导入。
            second = SQLiteSessionManager(tmp, "SYS", db_path=db_path)
            self.addCleanup(second.db.close)
            messages = second.get_or_create("cli:local").messages
            self.assertEqual(
                sum(1 for m in messages if m.content == "迁移前的消息"), 1
            )


def _close_all(*managers) -> None:
    for manager in managers:
        manager.db.close()


class RunJournalTraceTests(unittest.TestCase):
    def test_request_id_and_tool_side_effect_are_persisted(self) -> None:
        from mini_agent.state.db import StateDB
        from mini_agent.state.runs import RunJournal

        with temp_dir() as tmp:
            db = StateDB(os.path.join(tmp, "state.db"))
            journal = RunJournal(db, "local")
            run_id = journal.start(
                session_key="web:s1",
                channel="web",
                sender="s1",
                user_text="改文件",
                prompt=[Message(role="system", content="SYS")],
                prompt_start=1,
                baseline=0,
                request_id="req-test-1",
            )
            journal.tool_done(
                run_id,
                "call-1",
                "edit_file",
                "done",
                ok=True,
                side_effect_kind="file",
                request_id="req-test-1",
            )
            record = journal.load(run_id)
            self.assertIsNotNone(record)
            self.assertEqual(record.request_id, "req-test-1")
            ledger = db.query_one(
                "SELECT side_effect_kind, request_id FROM tool_ledger"
                " WHERE run_id = ? AND tool_call_id = ?",
                (run_id, "call-1"),
            )
            self.assertIsNotNone(ledger)
            self.assertEqual(ledger["side_effect_kind"], "file")
            self.assertEqual(ledger["request_id"], "req-test-1")
            db.close()


if __name__ == "__main__":
    unittest.main()