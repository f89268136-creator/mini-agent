"""工具/回合故障恢复基准：故障注入、恢复率与恢复耗时。

用法：``python mini_agent/benchmarks/recovery_bench.py``

口径：这是**编排层故障注入**，用确定性 fake provider/tool 与真实 AgentLoop /
ToolRegistry / checkpoint 代码，不访问真实模型；每个场景重复多次，统计：
- 恢复率：故障后完成预期动作（继续完成或明确失败）的比例
- 文件恢复：失败回合写文件后是否回到 baseline
- 副作用提示：失败回合是否把已执行/可能执行的副作用带回上层
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _path in (str(BENCH_DIR), str(ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import common  # noqa: E402
from mini_agent.agent.checkpoint import set_checkpoint, reset_checkpoint  # noqa: E402
from mini_agent.agent.loop import AgentLoop  # noqa: E402
from mini_agent.agent.runner import AgentRunner  # noqa: E402
from mini_agent.agent.tools.builtin import write_file  # noqa: E402
from mini_agent.agent.tools.policy import configure_policy, workspace_root  # noqa: E402
from mini_agent.agent.tools.registry import (  # noqa: E402
    Tool,
    configure_tool_timeout,
    tool_timed_out,
)
from mini_agent.bus import MessageBus  # noqa: E402
from mini_agent.providers.base import LLMProvider, LLMResponse, Message, ToolCall  # noqa: E402
from mini_agent.providers.openai_compat import RetryingProvider  # noqa: E402
from mini_agent.session import SessionManager  # noqa: E402

REPEAT = 20


class _FlakyProvider(LLMProvider):
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    async def chat(self, messages, tools=None, on_delta=None):
        self.calls += 1
        if self.calls == 1:
            raise self.error
        return LLMResponse(content="ok")


class _WriteThenFailRunner:
    def __init__(self, *, cancel: bool = False) -> None:
        self.cancel = cancel

    async def run(self, messages, on_delta=None, on_event=None, usage=None):
        write_file("a.txt", "changed")
        if on_event is not None:
            await on_event(
                {
                    "type": "tool_start",
                    "id": "c1",
                    "name": "write_file",
                    "arguments": {"path": "a.txt"},
                    "side_effect": True,
                }
            )
            await on_event(
                {
                    "type": "tool_end",
                    "id": "c1",
                    "name": "write_file",
                    "ok": True,
                    "side_effect": True,
                    "result": "changed",
                }
            )
        if self.cancel:
            raise asyncio.CancelledError()
        raise RuntimeError("model failed after write")


async def _provider_retry(kind: str) -> tuple[bool, str]:
    error = TimeoutError("timeout") if kind == "timeout" else RuntimeError("HTTP 429 too many requests")
    inner = _FlakyProvider(error)
    provider = RetryingProvider(inner, max_attempts=3, base_delay=0)
    response = await provider.chat([Message(role="user", content="hi")])
    return response.content == "ok" and inner.calls == 2, f"calls={inner.calls}"


async def _tool_exception() -> tuple[bool, str]:
    def boom() -> str:
        raise RuntimeError("tool boom")

    tool = Tool(name="boom", description="boom", func=boom, parameters={})
    ok, rendered = await tool.arun_with_status({})
    return (not ok and "RuntimeError" in rendered and "tool boom" in rendered), rendered[:80]


async def _tool_timeout() -> tuple[bool, str]:
    def slow() -> str:
        time.sleep(0.05)
        return "side effect may continue"

    tool = Tool(name="slow", description="slow", func=slow, parameters={}, requires_approval=True)
    configure_tool_timeout(0.01)
    try:
        ok, rendered = await tool.arun_with_status({})
    finally:
        configure_tool_timeout(0.0)
    return (not ok and tool_timed_out() and "超时" in rendered), rendered[:80]


async def _turn_failure(base: Path, *, cancel: bool) -> tuple[bool, str]:
    workspace = base / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    target = workspace / "a.txt"
    target.write_text("original", encoding="utf-8")
    old_workspace = workspace_root()
    configure_policy(workspace=workspace)
    try:
        loop = AgentLoop(
            MessageBus(),
            _WriteThenFailRunner(cancel=cancel),
            SessionManager(str(base / "s"), "SYS"),
            session_idle_timeout=0,
            checkpoint_dir=str(base / "c"),
        )
        failed = False
        try:
            await loop.handle_text(channel="sdk", sender="u", text="write")
        except (RuntimeError, asyncio.CancelledError):
            failed = True
        restored = target.read_text(encoding="utf-8") == "original"
        side_effects = loop.take_failed_side_effects("sdk:u") or []
        session = loop.sessions.get_or_create("sdk:u")
        messages_ok = len(session.messages) == 1  # 只有 system
        ok = failed and restored and messages_ok and "write_file" in side_effects
        return ok, f"restored={restored}, messages={len(session.messages)}, side_effects={side_effects}"
    finally:
        configure_policy(workspace=str(old_workspace))


async def _checkpoint_capture_failure(base: Path) -> tuple[bool, str]:
    workspace = base / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    target = workspace / "a.txt"
    target.write_text("original", encoding="utf-8")
    old_workspace = workspace_root()
    configure_policy(workspace=workspace)

    class _FailingCheckpoint:
        def capture(self, _path) -> bool:
            return False

    token = set_checkpoint(_FailingCheckpoint())
    try:
        failed = False
        try:
            write_file("a.txt", "changed")
        except RuntimeError:
            failed = True
        unchanged = target.read_text(encoding="utf-8") == "original"
        return failed and unchanged, f"refused={failed}, unchanged={unchanged}"
    finally:
        reset_checkpoint(token)
        configure_policy(workspace=str(old_workspace))


async def _invalid_tool_json() -> tuple[bool, str]:
    tool = Tool(name="dummy", description="dummy", func=lambda **_: "x", parameters={})
    runner = AgentRunner(provider=None)  # type: ignore[arg-type]
    rendered = await runner._execute(  # noqa: SLF001 - 故障注入基准
        ToolCall(id="c", name="dummy", arguments="{bad json"),
        {"dummy": tool},
        None,
    )
    return ("不是合法 JSON" in rendered), rendered[:80]


async def _run_once(scenario: str, index: int, root: Path) -> tuple[bool, str]:
    if scenario == "provider_timeout":
        return await _provider_retry("timeout")
    if scenario == "provider_429":
        return await _provider_retry("429")
    if scenario == "tool_exception":
        return await _tool_exception()
    if scenario == "tool_timeout":
        return await _tool_timeout()
    if scenario == "turn_failure":
        return await _turn_failure(root / str(index), cancel=False)
    if scenario == "turn_cancel":
        return await _turn_failure(root / str(index), cancel=True)
    if scenario == "checkpoint_capture_failure":
        return await _checkpoint_capture_failure(root / str(index))
    if scenario == "invalid_tool_json":
        return await _invalid_tool_json()
    raise ValueError(scenario)


async def _run_scenario(name: str, root: Path) -> dict:
    rows = []
    scenario_root = root / name[:2]
    for index in range(REPEAT):
        started = time.perf_counter()
        try:
            ok, detail = await _run_once(name, index, scenario_root)
        except Exception as exc:  # noqa: BLE001 - 基准要记录失败而不是中断
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        elapsed = (time.perf_counter() - started) * 1000
        rows.append({"ok": bool(ok), "ms": round(elapsed, 3), "detail": detail})
    recovered = sum(1 for row in rows if row["ok"])
    latencies = [float(row["ms"]) for row in rows]
    return {
        "scenario": name,
        "runs": REPEAT,
        "recovered": recovered,
        "rate": round(recovered / REPEAT, 4),
        "p50_ms": round(common.percentile(latencies, 0.50), 2),
        "p95_ms": round(common.percentile(latencies, 0.95), 2),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    common.prepare_dirs()
    root = common.WORK_DIR / "recovery"
    if root.exists():
        import shutil

        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)

    scenarios = [
        "provider_timeout",
        "provider_429",
        "tool_exception",
        "tool_timeout",
        "turn_failure",
        "turn_cancel",
        "checkpoint_capture_failure",
        "invalid_tool_json",
    ]
    results = [asyncio.run(_run_scenario(name, root)) for name in scenarios]
    total = sum(item["runs"] for item in results)
    recovered = sum(item["recovered"] for item in results)
    rows = [
        [
            item["scenario"],
            str(item["recovered"]),
            str(item["runs"]),
            f"{item['rate'] * 100:.1f}%",
            f"{item['p50_ms']:.1f}ms",
            f"{item['p95_ms']:.1f}ms",
        ]
        for item in results
    ]
    common.print_table(["场景", "恢复", "运行", "恢复率", "P50", "P95"], rows)

    report = {
        "mode": "fault_injection",
        "total": total,
        "recovered": recovered,
        "recovery_rate": round(recovered / total, 4),
        "scenarios": results,
    }
    markdown = [
        "# 工具/回合故障恢复基准",
        "",
        f"- 总故障注入：**{total}** 次（{len(scenarios)} 类 × {REPEAT}）",
        f"- 恢复率：**{recovered}/{total} = {recovered / total * 100:.1f}%**",
        "- 口径：确定性 fake provider/tool + 真实 AgentLoop/ToolRegistry/checkpoint；不访问真实模型。",
        "",
        "| 场景 | 恢复 | 运行 | 恢复率 | P50 | P95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    markdown.extend(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} |" for row in rows)
    markdown.extend(
        [
            "",
            "> “恢复”定义为：故障后完成预期动作（继续完成/明确失败），且文件、会话或副作用提示符合断言。",
            "> 不包含进程 kill -9、真实网络抖动、真实飞书租户；这些需要单独的端到端测试。",
        ]
    )
    json_path, md_path = common.save_report("recovery", report, "\n".join(markdown) + "\n")
    print(f"报告：{json_path} / {md_path}")
    return 0 if recovered == total else 1


if __name__ == "__main__":
    raise SystemExit(main())