"""保留策略与一致性备份的回归测试。"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

from mini_agent.state.db import SCHEMA_VERSION, StateDB
from mini_agent.state.retention import prune_checkpoint_runs


@contextmanager
def temp_dir():
    root = Path(__file__).resolve().parents[2] / ".tmp-test"
    root.mkdir(exist_ok=True)
    path = root / f"retention-{uuid.uuid4().hex[:10]}"
    path.mkdir()
    try:
        yield str(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


class CheckpointRetentionTests(unittest.TestCase):
    def test_only_finished_old_runs_are_removed(self) -> None:
        with temp_dir() as tmp:
            runs = Path(tmp) / "runs"
            runs.mkdir()
            old = time.time() - 40 * 86_400

            def make(name: str, status: str, mtime: float) -> Path:
                path = runs / name
                path.mkdir()
                record = path / "checkpoint.json"
                record.write_text(json.dumps({"status": status}), encoding="utf-8")
                os.utime(record, (mtime, mtime))
                return path

            finished = make("finished_old", "completed", old)
            running = make("running_old", "running", old)
            recent = make("finished_new", "completed", time.time())

            self.assertEqual(prune_checkpoint_runs(tmp, days=30), 1)
            self.assertFalse(finished.exists())
            self.assertTrue(running.exists())
            self.assertTrue(recent.exists())


class BackupTests(unittest.TestCase):
    def test_backup_is_a_queryable_database(self) -> None:
        with temp_dir() as tmp:
            source = StateDB(os.path.join(tmp, "state.db"))
            source.set_meta("marker", "ok")
            target = source.backup(os.path.join(tmp, "backup.db"))
            source.close()

            connection = sqlite3.connect(target)
            try:
                value = connection.execute(
                    "SELECT value FROM meta WHERE key = 'marker'"
                ).fetchone()
                version = connection.execute(
                    "SELECT value FROM meta WHERE key = 'schema_version'"
                ).fetchone()
            finally:
                connection.close()
            self.assertEqual(value[0], "ok")
            self.assertEqual(int(version[0]), SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()