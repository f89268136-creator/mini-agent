"""一次跑完全部基准，并在 benchmarks/reports/ 下生成 JSON + Markdown。

    python mini_agent/benchmarks/run_all.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _path in (str(ROOT), str(BENCH_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

MODULES = (
    "rag_bench",
    "context_bench",
    "subagent_bench",
    "checkpoint_bench",
    "feishu_bench",
    "recovery_bench",
)


def load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH_DIR / f"{name}.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    failed = []
    for name in MODULES:
        print("=" * 72)
        print(f"运行 {name}")
        print("=" * 72)
        module = load_module(name)
        result = module.main([])
        if inspect.isawaitable(result):
            result = asyncio.run(result)
        if result:
            failed.append(name)
        print()
    if failed:
        print(f"失败的基准：{', '.join(failed)}")
        return 1
    print("全部基准完成，报告在 benchmarks/reports/ 下。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())