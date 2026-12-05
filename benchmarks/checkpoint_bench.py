"""文件 checkpoint 基准：故障场景覆盖、回滚一致性、备份开销。

用法：``python mini_agent/benchmarks/checkpoint_bench.py``
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
# 无条件前置：venv 的 .pth 已把仓库根目录加到 sys.path 末尾，旧版 mini_agent
# 会从 site-packages 抢先导入，必须把工作区提到最前面。
for _path in (str(BENCH_DIR), str(ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import common  # noqa: E402
from mini_agent.agent.checkpoint import TurnCheckpoint  # noqa: E402

BIG = 2 * 1024 * 1024


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _backup_bytes(checkpoint: TurnCheckpoint) -> int:
    total = 0
    for item in checkpoint.directory.rglob("*") if checkpoint.directory.exists() else []:
        if item.is_file():
            total += item.stat().st_size
    return total


def case_restore_existing(base: Path) -> dict:
    target = base / "a.txt"
    target.write_text("原始内容", encoding="utf-8")
    original = sha256(target)
    checkpoint = TurnCheckpoint(base / "cp", "bench:restore", max_file_mb=50)
    checkpoint.capture(target)
    target.write_text("被修改后的内容", encoding="utf-8")
    started = time.perf_counter()
    restored = checkpoint.rollback()
    elapsed = (time.perf_counter() - started) * 1000
    ok = sha256(target) == original and restored == 1
    return {"scenario": "修改已存在文件后回滚", "ok": ok, "rollback_ms": round(elapsed, 2)}


def case_remove_new_file(base: Path) -> dict:
    target = base / "new.txt"
    checkpoint = TurnCheckpoint(base / "cp", "bench:new", max_file_mb=50)
    checkpoint.capture(target)
    target.write_text("新建文件", encoding="utf-8")
    started = time.perf_counter()
    restored = checkpoint.rollback()
    elapsed = (time.perf_counter() - started) * 1000
    ok = not target.exists() and restored == 1
    return {"scenario": "新建文件后回滚", "ok": ok, "rollback_ms": round(elapsed, 2)}


def case_untouched_file(base: Path) -> dict:
    target = base / "keep.txt"
    target.write_text("未改动", encoding="utf-8")
    original = sha256(target)
    checkpoint = TurnCheckpoint(base / "cp", "bench:keep", max_file_mb=50)
    checkpoint.capture(target)
    started = time.perf_counter()
    checkpoint.rollback()
    elapsed = (time.perf_counter() - started) * 1000
    return {"scenario": "未修改文件保持原样", "ok": sha256(target) == original, "rollback_ms": round(elapsed, 2)}


def case_multiple_files(base: Path) -> dict:
    first = base / "one.txt"
    second = base / "two.txt"
    created = base / "three.txt"
    first.write_text("一", encoding="utf-8")
    second.write_text("二", encoding="utf-8")
    originals = (sha256(first), sha256(second))
    checkpoint = TurnCheckpoint(base / "cp", "bench:multi", max_file_mb=50)
    for path in (first, second, created):
        checkpoint.capture(path)
    first.write_text("一一", encoding="utf-8")
    second.write_text("二二", encoding="utf-8")
    created.write_text("三", encoding="utf-8")
    started = time.perf_counter()
    restored = checkpoint.rollback()
    elapsed = (time.perf_counter() - started) * 1000
    ok = (sha256(first), sha256(second)) == originals and not created.exists() and restored == 3
    return {"scenario": "多文件混合（改 2 + 新 1）", "ok": ok, "rollback_ms": round(elapsed, 2)}


def case_large_file_skipped(base: Path) -> dict:
    target = base / "big.bin"
    target.write_bytes(b"x" * BIG)
    checkpoint = TurnCheckpoint(base / "cp", "bench:big", max_file_mb=1)
    checkpoint.capture(target)
    target.write_bytes(b"y" * BIG)
    after = sha256(target)
    started = time.perf_counter()
    restored = checkpoint.rollback()
    elapsed = (time.perf_counter() - started) * 1000
    ok = restored == 0 and sha256(target) == after
    return {"scenario": "超大文件按设计跳过（不恢复）", "ok": ok, "rollback_ms": round(elapsed, 2)}


def case_commit(base: Path) -> dict:
    target = base / "c.txt"
    target.write_text("原始", encoding="utf-8")
    checkpoint = TurnCheckpoint(base / "cp", "bench:commit", max_file_mb=50)
    checkpoint.capture(target)
    target.write_text("新内容", encoding="utf-8")
    checkpoint.commit()
    ok = target.read_text(encoding="utf-8") == "新内容" and not checkpoint.directory.exists()
    return {"scenario": "成功回合提交并清理备份", "ok": ok, "rollback_ms": 0.0}


def measure_overhead(base: Path) -> dict:
    base.mkdir(parents=True, exist_ok=True)
    target = base / "overhead.bin"
    target.write_bytes(b"z" * (1024 * 1024))
    checkpoint = TurnCheckpoint(base / "cp", "bench:overhead", max_file_mb=50)
    started = time.perf_counter()
    checkpoint.capture(target)
    capture_ms = (time.perf_counter() - started) * 1000
    backup_bytes = _backup_bytes(checkpoint)
    plain = base / "plain.bin"
    started = time.perf_counter()
    plain.write_bytes(b"z" * (1024 * 1024))
    write_ms = (time.perf_counter() - started) * 1000
    checkpoint.commit()
    return {
        "capture_ms": round(capture_ms, 2),
        "plain_write_ms": round(write_ms, 2),
        "extra_ms": round(capture_ms - write_ms, 2),
        "backup_bytes": backup_bytes,
        "file_bytes": 1024 * 1024,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args(argv)
    common.prepare_dirs()
    root = common.WORK_DIR / "checkpoint"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)

    cases = [
        case_restore_existing,
        case_remove_new_file,
        case_untouched_file,
        case_multiple_files,
        case_large_file_skipped,
        case_commit,
    ]
    results = []
    for index, case in enumerate(cases, start=1):
        base = root / f"case-{index}"
        base.mkdir(parents=True, exist_ok=True)
        results.append(case(base))
    overhead = measure_overhead(root / "overhead")

    passed = sum(1 for item in results if item["ok"])
    total = len(results)
    rows = [[item["scenario"], "通过" if item["ok"] else "失败", f"{item['rollback_ms']:.1f}ms"] for item in results]
    common.print_table(["场景", "结果", "回滚耗时"], rows)
    print()
    print(f"场景通过：{passed}/{total}；1MB 文件 capture 额外开销 {overhead['extra_ms']:.1f}ms；备份放大 1:1（{overhead['backup_bytes']} bytes）")

    markdown = [
        "# 文件 checkpoint 基准",
        "",
        f"场景通过率：**{passed}/{total}**",
        "",
        "| 场景 | 结果 | 回滚耗时 |",
        "| --- | --- | --- |",
    ]
    markdown.extend(f"| {row[0]} | {row[1]} | {row[2]} |" for row in rows)
    markdown.extend(
        [
            "",
            "## 备份开销",
            "",
            f"- 1MB 文件 capture：{overhead['capture_ms']:.1f}ms（普通写入 {overhead['plain_write_ms']:.1f}ms，额外 {overhead['extra_ms']:.1f}ms）",
            f"- 备份体积：{overhead['backup_bytes']} bytes（与源文件 1:1）",
        ]
    )
    json_path, md_path = common.save_report(
        "checkpoint",
        {"passed": passed, "total": total, "scenarios": results, "overhead": overhead},
        "\n".join(markdown) + "\n",
    )
    print(f"报告：{json_path} / {md_path}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
