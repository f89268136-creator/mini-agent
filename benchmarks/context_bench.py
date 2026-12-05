"""上下文压缩基准：长历史在"截断兜底 / 摘要压缩 / 两者叠加"下的输入 token 变化。

用法：``python mini_agent/benchmarks/context_bench.py``
口径：token 全部用项目内置估算器（``agent/token_budget.py``），与运行时预算同源。
"""

from __future__ import annotations

import argparse
import sys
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
from mini_agent.agent.context import (  # noqa: E402
    split_user_turns,
    trim_history_to_budget,
    trim_history_to_token_budget,
)
from mini_agent.agent.token_budget import estimate_messages_tokens  # noqa: E402
from mini_agent.providers.base import Message  # noqa: E402

FILLER = "这一轮讨论的是部署窗口、回滚步骤与责任人分工，结论以最新发布说明为准。"


def build_history(turns: int, chars: int) -> list[Message]:
    messages: list[Message] = []
    body_text = (FILLER * (chars // len(FILLER) + 1))[:chars]
    for index in range(turns):
        messages.append(Message(role="user", content=f"第 {index + 1} 轮：{body_text}"))
        messages.append(Message(role="assistant", content=f"收到并确认第 {index + 1} 轮内容。"))
    return messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-budget", type=int, default=8000)
    parser.add_argument("--char-budget", type=int, default=32000)
    parser.add_argument("--summary-chars", type=int, default=800)
    parser.add_argument("--keep-turns", type=int, default=4)
    args = parser.parse_args(argv)
    common.prepare_dirs()

    scenarios = [(50, 300), (100, 300), (200, 300), (100, 600)]
    print(
        f"预算：token {args.token_budget} / 字符 {args.char_budget}；"
        f"摘要 {args.summary_chars} 字 + 保留最近 {args.keep_turns} 轮"
    )
    print()

    rows = []
    payload = []
    for turns, chars in scenarios:
        history = build_history(turns, chars)
        raw_tokens = estimate_messages_tokens(history)
        total_chars = sum(len(message.content or "") for message in history)

        token_trimmed = trim_history_to_token_budget(history, args.token_budget)
        char_trimmed = trim_history_to_budget(history, args.char_budget)
        trimmed_tokens = estimate_messages_tokens(token_trimmed)

        # 摘要压缩：更早的消息折成固定长度摘要，只保留最近 keep_turns 轮
        summary = "更早对话的摘要：" + ("要点" * (args.summary_chars // 2))[: args.summary_chars]
        keep = history[-(args.keep_turns * 2) :]
        compacted = [Message(role="system", content=summary), *keep]
        compacted_tokens = estimate_messages_tokens(compacted)

        # 摘要 + 截断兜底（预算很低时，最近轮次仍可能超限）
        compacted_trimmed = trim_history_to_token_budget(compacted, args.token_budget)
        compacted_trimmed_tokens = estimate_messages_tokens(compacted_trimmed)

        rows.append(
            [
                f"{turns} 轮×{chars} 字",
                str(total_chars),
                str(raw_tokens),
                f"{raw_tokens}→{trimmed_tokens}",
                common.percent(1 - trimmed_tokens / raw_tokens),
                f"{raw_tokens}→{compacted_tokens}",
                common.percent(1 - compacted_tokens / raw_tokens),
                f"{compacted_trimmed_tokens}",
                common.percent(1 - compacted_trimmed_tokens / raw_tokens),
            ]
        )
        payload.append(
            {
                "turns": turns,
                "chars_per_turn": chars,
                "history_chars": total_chars,
                "raw_tokens": raw_tokens,
                "token_trim": {
                    "tokens": trimmed_tokens,
                    "reduction": round(1 - trimmed_tokens / raw_tokens, 4),
                    "groups": len(split_user_turns(token_trimmed)),
                },
                "char_trim_tokens": estimate_messages_tokens(char_trimmed),
                "summary_compact": {
                    "tokens": compacted_tokens,
                    "reduction": round(1 - compacted_tokens / raw_tokens, 4),
                },
                "summary_plus_trim": {"tokens": compacted_trimmed_tokens},
            }
        )

    headers = ["场景", "原始字符", "原始 token", "token 截断后", "降幅", "摘要压缩后", "降幅", "摘要+截断", "降幅"]
    common.print_table(headers, rows)

    markdown = [
        "# 上下文压缩基准",
        "",
        f"- 预算：token {args.token_budget} / 字符 {args.char_budget}",
        f"- 摘要 {args.summary_chars} 字 + 保留最近 {args.keep_turns} 轮",
        "",
        "| 场景 | 原始字符 | 原始 token | token 截断后 | 降幅 | 摘要压缩后 | 降幅 | 摘要+截断 | 降幅 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        markdown.append("| " + " | ".join(row) + " |")
    json_path, md_path = common.save_report(
        "context",
        {
            "budgets": {
                "token": args.token_budget,
                "char": args.char_budget,
                "summary_chars": args.summary_chars,
                "keep_turns": args.keep_turns,
            },
            "scenarios": payload,
        },
        "\n".join(markdown) + "\n",
    )
    print()
    print(f"报告：{json_path} / {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
