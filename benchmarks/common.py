"""基准测试公共工具：路径引导、耗时统计与报告输出。

所有基准脚本都以"独立进程可运行"为目标：直接 ``python mini_agent/benchmarks/xxx.py``
即可，不依赖 pytest、不写临时目录（DSH 沙箱下 tempfile 可能被拒绝）。
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
WORK_DIR = BENCH_DIR / ".work"
REPORT_DIR = BENCH_DIR / "reports"

# 无条件前置：venv 的 .pth 可能已把仓库根目录加到 sys.path 末尾，
# 只做 `if not in sys.path` 会让旧的 site-packages 版本抢先被导入。
for _path in (str(BENCH_DIR), str(ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)


def prepare_dirs() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * ratio))))
    return ordered[index]


def summarize_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0}
    return {
        "count": len(values),
        "p50": round(statistics.median(values), 3),
        "p95": round(percentile(values, 0.95), 3),
        "mean": round(statistics.mean(values), 3),
    }


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def save_report(stem: str, payload: dict, markdown: str) -> tuple[Path, Path]:
    prepare_dirs()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = REPORT_DIR / f"{stem}-{stamp}.json"
    md_path = REPORT_DIR / f"{stem}-{stamp}.md"
    payload = dict(payload)
    payload.setdefault("generated_at", datetime.now().astimezone().isoformat(timespec="seconds"))
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    return json_path, md_path


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(item) for item in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    line = "  ".join("─" * width for width in widths)
    print("  ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print(line)
    for row in rows:
        print("  ".join(row[index].ljust(widths[index]) for index in range(len(headers))))


class Stopwatch:
    """毫秒计时上下文。"""

    def __enter__(self) -> "Stopwatch":
        self.started = time.perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self.started) * 1000
