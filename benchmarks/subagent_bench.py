"""子代理基准：并发加速比、并发上限与取消延迟（不调用真实模型）。

用固定延迟的假 Provider 模拟 LLM 调用，测的是编排层本身的开销：
    python mini_agent/benchmarks/subagent_bench.py
"""

from __future__ import annotations

import argparse
import asyncio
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
from mini_agent.agent.subagent import SubagentManager  # noqa: E402
from mini_agent.agent.tools.policy import configure_policy  # noqa: E402
from mini_agent.providers.base import LLMProvider, LLMResponse, Message, Usage  # noqa: E402


class FakeProvider(LLMProvider):
    """固定延迟返回，用来隔离编排层与真实模型。"""

    def __init__(self, delay: float):
        self.delay = delay
        self.calls = 0

    async def chat(self, messages: list[Message], tools: list[dict] | None = None, on_delta=None) -> LLMResponse:
        self.calls += 1
        await asyncio.sleep(self.delay)
        return LLMResponse(
            content="子任务完成：已按任务描述处理完毕。",
            finish_reason="stop",
            usage=Usage(prompt_tokens=32, completion_tokens=16, total_tokens=48),
        )


async def measure_serial(manager: SubagentManager, tasks: list[str]) -> float:
    started = time.perf_counter()
    for task in tasks:
        await manager.delegate(task, session_key="bench:serial")
    return time.perf_counter() - started


async def measure_parallel(manager: SubagentManager, tasks: list[str]) -> float:
    started = time.perf_counter()
    await asyncio.gather(*(manager.delegate(task, session_key="bench:parallel") for task in tasks))
    return time.perf_counter() - started


async def measure_cancellation(delay: float) -> dict:
    manager = SubagentManager(FakeProvider(delay), max_concurrent=4, max_iterations=2, timeout=60)
    await manager.spawn("后台任务", session_key="bench:cancel")
    await asyncio.sleep(0.3)
    started = time.perf_counter()
    cancelled = await manager.cancel_session("bench:cancel")
    latency_ms = (time.perf_counter() - started) * 1000
    await asyncio.sleep(0)
    remaining = manager.running_count()
    await manager.close()
    return {"cancelled": cancelled, "latency_ms": round(latency_ms, 2), "remaining": remaining}


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=float, default=0.5, help="每个子任务模拟耗时（秒）")
    parser.add_argument("--tasks", type=int, default=4)
    args = parser.parse_args(argv)
    common.prepare_dirs()

    workspace = common.WORK_DIR / "subagent-ws"
    workspace.mkdir(parents=True, exist_ok=True)
    configure_policy(workspace=str(workspace))

    tasks = [f"任务 {index + 1}：整理一份简短说明。" for index in range(args.tasks)]

    serial_manager = SubagentManager(FakeProvider(args.delay), max_concurrent=args.tasks, max_iterations=2, timeout=60)
    serial_seconds = await measure_serial(serial_manager, tasks)
    await serial_manager.close()

    parallel_manager = SubagentManager(FakeProvider(args.delay), max_concurrent=args.tasks, max_iterations=2, timeout=60)
    parallel_seconds = await measure_parallel(parallel_manager, tasks)
    await parallel_manager.close()

    capped_manager = SubagentManager(FakeProvider(args.delay), max_concurrent=2, max_iterations=2, timeout=60)
    capped_seconds = await measure_parallel(capped_manager, tasks)
    await capped_manager.close()

    cancellation = await measure_cancellation(delay=5.0)

    rows = [
        ["串行（逐个等待）", f"{serial_seconds:.2f}s", "1.00×"],
        [f"并行（并发上限 {args.tasks}）", f"{parallel_seconds:.2f}s", f"{serial_seconds / parallel_seconds:.2f}×"],
        ["并行（并发上限 2）", f"{capped_seconds:.2f}s", f"{serial_seconds / capped_seconds:.2f}×"],
    ]
    common.print_table(["场景", "耗时", "相对串行"], rows)
    print()
    print(
        f"取消延迟：{cancellation['latency_ms']:.1f}ms（取消 {cancellation['cancelled']} 个后台任务，"
        f"剩余 {cancellation['remaining']} 个）"
    )

    markdown = [
        "# 子代理编排基准",
        "",
        f"- 任务数：{args.tasks}，单任务模拟耗时：{args.delay:.2f}s，模型：固定延迟假 Provider",
        "",
        "| 场景 | 耗时 | 相对串行 |",
        "| --- | --- | --- |",
    ]
    markdown.extend(f"| {row[0]} | {row[1]} | {row[2]} |" for row in rows)
    markdown.extend(
        [
            "",
            f"- 取消延迟：{cancellation['latency_ms']:.1f}ms",
            f"- 取消后剩余任务：{cancellation['remaining']}",
        ]
    )
    json_path, md_path = common.save_report(
        "subagent",
        {
            "tasks": args.tasks,
            "delay_seconds": args.delay,
            "serial_seconds": round(serial_seconds, 3),
            "parallel_seconds": round(parallel_seconds, 3),
            "parallel_speedup": round(serial_seconds / parallel_seconds, 2),
            "capped_seconds": round(capped_seconds, 3),
            "capped_speedup": round(serial_seconds / capped_seconds, 2),
            "cancellation": cancellation,
        },
        "\n".join(markdown) + "\n",
    )
    print(f"报告：{json_path} / {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
