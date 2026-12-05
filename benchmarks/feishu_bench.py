"""飞书 CardKit 流式输出基准：节流/去重/重试/尾部补发。

用法：``python mini_agent/benchmarks/feishu_bench.py``

说明：这是**编排层模拟基准**，用 fake CardKit/IM 注入固定延迟与 429/400，
不访问真实飞书；用于验证代码路径和对比优化前后，不代表线上租户延迟。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _path in (str(BENCH_DIR), str(ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import common  # noqa: E402
from mini_agent.bus import OutboundMessage  # noqa: E402
from mini_agent.channels.feishu import FeishuChannel  # noqa: E402


class _Bus:
    async def publish_inbound(self, message) -> None:
        return None


class _Response:
    def __init__(self, *, success: bool, code: int = 0, msg: str = "", data=None):
        self._success = success
        self.code = code
        self.msg = msg
        self.data = data

    def success(self) -> bool:
        return self._success


def _card_text(request) -> str:
    body = getattr(request, "body", None)
    content = getattr(body, "content", None)
    return content if isinstance(content, str) else ""


def _created_text(request) -> str:
    body = getattr(request, "body", None)
    raw = getattr(body, "data", None)
    if not isinstance(raw, str):
        return ""
    try:
        data = json.loads(raw)
        elements = data.get("body", {}).get("elements", [])
        if elements:
            content = elements[0].get("content", "")
            return content if isinstance(content, str) else ""
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    return ""


class _FakeCardKit:
    """可注入延迟、429 与 400 的 CardKit 替身。"""

    def __init__(
        self,
        *,
        latency_ms: float = 0.5,
        transient_fail_first: bool = False,
        hard_fail_first: bool = False,
        transient_rate: float = 0.0,
        seed: int = 7,
    ) -> None:
        self.latency = latency_ms / 1000
        self.transient_fail_first = transient_fail_first
        self.hard_fail_first = hard_fail_first
        self.transient_rate = transient_rate
        self.random = random.Random(seed)
        self.created = 0
        self.content_updates: list[str] = []
        self.settings_calls = 0
        self.content_calls = 0
        self.card_text = ""
        self._first_content_chat: set[str] = set()
        self.card = SimpleNamespace(create=self._create, settings=self._settings)
        self.card_element = SimpleNamespace(content=self._content)

    def _sleep(self) -> None:
        if self.latency > 0:
            time.sleep(self.latency)

    def _chat_id(self, request) -> str:
        body = getattr(request, "body", None)
        return str(getattr(body, "receive_id", "") or getattr(request, "card_id", "") or "")

    def _create(self, request):
        self._sleep()
        self.created += 1
        self.card_text = _created_text(request)
        return _Response(
            success=True,
            data=SimpleNamespace(card_id=f"card_{self.created}"),
        )

    def _content(self, request):
        self._sleep()
        self.content_calls += 1
        chat_id = str(getattr(request, "card_id", ""))
        first = chat_id not in self._first_content_chat
        if first:
            self._first_content_chat.add(chat_id)
        if first and self.hard_fail_first:
            return _Response(success=False, code=400, msg="bad request")
        if first and self.transient_fail_first:
            return _Response(success=False, code=429, msg="rate limited")
        if self.transient_rate and self.random.random() < self.transient_rate:
            return _Response(success=False, code=429, msg="rate limited")
        text = _card_text(request)
        self.content_updates.append(text)
        self.card_text = text
        return _Response(success=True)

    def _settings(self, request):
        self._sleep()
        self.settings_calls += 1
        return _Response(success=True)


class _FakeIM:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.create = self._create
        self.message = SimpleNamespace(create=self._create)

    def _create(self, request):
        body = getattr(request, "body", None)
        raw = getattr(body, "content", None)
        if isinstance(raw, str):
            try:
                payload = json.loads(raw)
                text = payload.get("text", "")
                if isinstance(text, str):
                    self.texts.append(text)
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        return _Response(success=True)


class _BenchChannel(FeishuChannel):
    def __init__(self, *, stream_interval: float, stream_min_new_chars: int):
        super().__init__(
            _Bus(),
            app_id="cli_bench",
            app_secret="bench",
            stream_enabled=True,
            stream_interval=stream_interval,
            stream_min_chars=0,
            stream_min_new_chars=stream_min_new_chars,
            max_message_chars=3_500,
            max_chunks=5,
        )
        self._running = True
        self.cardkit = _FakeCardKit()
        self.im = _FakeIM()
        self._client = SimpleNamespace(
            cardkit=SimpleNamespace(v1=self.cardkit),
            im=SimpleNamespace(v1=SimpleNamespace(message=self.im.message)),
        )

    async def close_bench(self) -> None:
        states = list(self._streams.values())
        for state in states:
            if state.worker is not None:
                state.worker.cancel()
        if states:
            await asyncio.gather(
                *(s.worker for s in states if s.worker is not None),
                return_exceptions=True,
            )
        self._streams.clear()
        self._running = False


class _NaiveChannel(_BenchChannel):
    """优化前的模拟行为：最终帧也更新，失败回退全文。"""

    async def _finish_stream_state(self, chat_id: str, state) -> None:
        self._streams.pop(chat_id, None)
        text = state.text.strip()
        updated = False
        if state.card_id and not state.failed and text:
            state.sequence += 1
            updated = await asyncio.to_thread(
                self._update_stream_text_sync,
                state.card_id,
                text,
                state.sequence,
            )
        if state.card_id:
            state.sequence += 1
            await asyncio.to_thread(
                self._close_stream_card_sync, state.card_id, state.sequence
            )
        if updated or not text:
            return
        await self._send_text_chunks(chat_id, text)


def _deltas(total: int = 60, chars: int = 10) -> list[str]:
    return [("字" * chars) for _ in range(total)]


async def _run_one(
    channel: _BenchChannel,
    chat_id: str,
    deltas: list[str],
    final_text: str,
) -> dict:
    started = time.perf_counter()
    for delta in deltas:
        await channel.send(
            OutboundMessage(channel="feishu", to=chat_id, text=delta, partial=True)
        )
        await asyncio.sleep(0.002)
    await channel.send(
        OutboundMessage(channel="feishu", to=chat_id, text=final_text)
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    calls = (
        channel.cardkit.created
        + len(channel.cardkit.content_updates)
        + channel.cardkit.settings_calls
    )
    sent_text = "".join(channel.im.texts)
    card_chars = len(channel.cardkit.card_text)
    duplicate_chars = max(0, len(sent_text) - max(0, len(final_text) - card_chars))
    await channel.close_bench()
    return {
        "final_ms": elapsed_ms,
        "card_calls": calls,
        "card_updates": len(channel.cardkit.content_updates),
        "text_messages": len(channel.im.texts),
        "duplicate_chars": duplicate_chars,
        "metrics": channel.stream_metrics(),
    }


async def _run_scenario(
    name: str,
    channel_cls,
    *,
    replies: int,
    stream_interval: float,
    stream_min_new_chars: int,
    transient_fail_first: bool = False,
    hard_fail_first: bool = False,
) -> dict:
    rows = []
    for index in range(replies):
        channel = channel_cls(
            stream_interval=stream_interval,
            stream_min_new_chars=stream_min_new_chars,
        )
        channel.cardkit = _FakeCardKit(
            latency_ms=10,
            transient_fail_first=transient_fail_first,
            hard_fail_first=hard_fail_first,
            seed=index,
        )
        channel._client = SimpleNamespace(
            cardkit=SimpleNamespace(v1=channel.cardkit),
            im=SimpleNamespace(v1=SimpleNamespace(message=channel.im.message)),
        )
        deltas = _deltas()
        final_text = "".join(deltas)
        rows.append(await _run_one(channel, f"oc_{name}_{index}", deltas, final_text))

    def _avg(field: str) -> float:
        return sum(float(row[field]) for row in rows) / len(rows)

    def _sum_metric(field: str) -> int:
        return sum(int(row["metrics"][field]) for row in rows)

    latencies = [row["final_ms"] for row in rows]
    return {
        "name": name,
        "replies": replies,
        "avg_card_calls": round(_avg("card_calls"), 2),
        "avg_card_updates": round(_avg("card_updates"), 2),
        "avg_duplicate_chars": round(_avg("duplicate_chars"), 2),
        "p50_ms": round(common.percentile(latencies, 0.50), 2),
        "p95_ms": round(common.percentile(latencies, 0.95), 2),
        "card_retry": _sum_metric("card_retry"),
        "card_retry_success": _sum_metric("card_retry_success"),
        "final_skip": _sum_metric("final_skip"),
        "tail_fallback": _sum_metric("tail_fallback"),
        "text_fallback": _sum_metric("text_fallback"),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    common.prepare_dirs()
    replies = 20
    scenarios = [
        asyncio.run(
            _run_scenario(
                "naive-normal",
                _NaiveChannel,
                replies=replies,
                stream_interval=0.0,
                stream_min_new_chars=1,
            )
        ),
        asyncio.run(
            _run_scenario(
                "optimized-normal",
                _BenchChannel,
                replies=replies,
                stream_interval=0.005,
                stream_min_new_chars=20,
            )
        ),
        asyncio.run(
            _run_scenario(
                "optimized-final-skip",
                _BenchChannel,
                replies=replies,
                stream_interval=0.005,
                stream_min_new_chars=20,
            )
        ),
        asyncio.run(
            _run_scenario(
                "optimized-transient-retry",
                _BenchChannel,
                replies=replies,
                stream_interval=0.005,
                stream_min_new_chars=20,
                transient_fail_first=True,
            )
        ),
        asyncio.run(
            _run_scenario(
                "optimized-hard-fallback",
                _BenchChannel,
                replies=replies,
                stream_interval=0.005,
                stream_min_new_chars=20,
                hard_fail_first=True,
            )
        ),
        asyncio.run(
            _run_scenario(
                "naive-hard-fallback",
                _NaiveChannel,
                replies=replies,
                stream_interval=0.0,
                stream_min_new_chars=1,
                hard_fail_first=True,
            )
        ),
    ]

    rows = [
        [
            item["name"],
            str(item["replies"]),
            f"{item['avg_card_calls']:.1f}",
            f"{item['avg_card_updates']:.1f}",
            f"{item['p50_ms']:.1f}ms",
            f"{item['p95_ms']:.1f}ms",
            f"{item['avg_duplicate_chars']:.1f}",
            str(item["card_retry"]),
            str(item["card_retry_success"]),
            str(item["final_skip"]),
            str(item["tail_fallback"]),
        ]
        for item in scenarios
    ]
    headers = ["场景", "回复数", "CardKit调用/条", "更新/条", "P50", "P95", "重复字符/条", "重试", "重试成功", "最终跳过", "尾部补发"]
    common.print_table(headers, rows)

    report = {
        "mode": "simulated",
        "note": "fake CardKit/IM, 10ms latency; not real Feishu tenant",
        "deltas_per_reply": 60,
        "chars_per_delta": 10,
        "scenarios": scenarios,
    }
    markdown = [
        "# 飞书 CardKit 流式输出基准",
        "",
        "- 模式：**模拟**（fake CardKit/IM，固定 10ms 延迟；不访问真实飞书）",
        "- 每条回复：60 个 delta × 10 字符 = 600 字符；20 条回复",
        "- 指标：CardKit 调用/条、更新/条、P50/P95 完成耗时、失败回退重复字符、重试/尾部补发次数",
        "",
        "| 场景 | 回复数 | CardKit调用/条 | 更新/条 | P50 | P95 | 重复字符/条 | 重试 | 重试成功 | 最终跳过 | 尾部补发 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    markdown.extend(
        f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} | {row[8]} | {row[9]} | {row[10]} |"
        for row in rows
    )
    markdown.extend(
        [
            "",
            "> 说明：optimized-final-skip 与 optimized-normal 使用同一路径；前者用于观察 final_skip 计数。",
            "> 429/400 为注入故障；不代表真实飞书错误率。",
        ]
    )
    json_path, md_path = common.save_report("feishu", report, "\n".join(markdown) + "\n")
    print(f"报告：{json_path} / {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())