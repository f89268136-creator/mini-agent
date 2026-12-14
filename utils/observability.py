"""结构化日志：让"这一刻在做什么、为什么"能用一条命令查出来。

文本模式保持人读友好（``event key=value``），JSON 模式把同一份字段交给
日志系统。每个回合用 ``turn_id`` 串起来；turn_id 放在 ContextVar 里，
异步任务与工具线程都能读到，不必层层传参。
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys

LOGGER_NAME = "mini_agent"
_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_VALID_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}

_turn_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "mini_agent_turn_id", default=""
)
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "mini_agent_request_id", default=""
)


def set_request_id(value: str) -> contextvars.Token:
    return _request_id.set(str(value or ""))


def reset_request_id(token: contextvars.Token) -> None:
    _request_id.reset(token)


def current_request_id() -> str:
    return _request_id.get()


def set_turn_id(value: str) -> contextvars.Token:
    return _turn_id.set(str(value or ""))


def reset_turn_id(token: contextvars.Token) -> None:
    _turn_id.reset(token)


def current_turn_id() -> str:
    return _turn_id.get()


class JsonFormatter(logging.Formatter):
    """一行一个 JSON 对象；字段来自 ``log_event(..., **fields)``。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", "") or record.getMessage(),
            "turn_id": getattr(record, "turn_id", None) or _turn_id.get(),
            "request_id": getattr(record, "request_id", None) or _request_id.get(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def text_formatter() -> logging.Formatter:
    return logging.Formatter(_LOG_FORMAT, _DATE_FORMAT)


def log_event(
    logger: logging.Logger,
    event: str,
    level: int = logging.INFO,
    **fields: object,
) -> None:
    """记录一个结构化事件；文本消息本身也带 key=value，便于 grep。"""
    fields = dict(fields)
    if _request_id.get() and "request_id" not in fields:
        fields["request_id"] = _request_id.get()
    parts = [event]
    for key, value in fields.items():
        if value is None:
            continue
        rendered = (
            json.dumps(value, ensure_ascii=False, default=str)
            if isinstance(value, (dict, list, tuple))
            else str(value)
        )
        parts.append(f"{key}={rendered}")
    logger.log(
        level,
        " ".join(parts),
        extra={
            "event": event,
            "fields": fields,
            "turn_id": _turn_id.get(),
            "request_id": _request_id.get(),
        },
    )


def setup_logging(
    level: str = "INFO", *, force: bool = False, json_output: bool = False
) -> None:
    """配置 ``mini_agent`` 命名空间的日志输出（stderr）。

    ``force=True`` 会移除已有处理器后重新挂载；``json_output=True`` 切换为
    单行 JSON（等价于 config 的 ``log_format="json"``）。
    """
    normalized = str(level).upper()
    if normalized not in _VALID_LEVELS:
        raise ValueError(f"非法日志级别: {level!r}（可选: {', '.join(sorted(_VALID_LEVELS))}）")

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, normalized))
    logger.propagate = False

    formatter = JsonFormatter() if json_output else text_formatter()
    stream_handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler)]
    # 切换格式时重建处理器，否则 json_output 会被旧 formatter 悄悄忽略。
    if stream_handlers and type(stream_handlers[0].formatter) is not type(formatter):
        force = True
    if force:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        stream_handlers = []

    if not stream_handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(formatter)
        logger.addHandler(handler)