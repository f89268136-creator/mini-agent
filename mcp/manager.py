"""MCP（Model Context Protocol）桥接：把 stdio MCP server 的工具接进注册表。

第一版只支持 stdio 传输；所有 mcp SDK 导入都在 ``start`` 内惰性完成，
依赖不可用时只记告警、不影响主程序启动（Windows 上 mcp 依赖 pywin32）。
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass
class MCPServerConfig:
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0
    enabled: bool = True


def sanitize_name(value: str, fallback: str = "tool") -> str:
    """把 server/tool 名收敛成合法工具名片段。"""
    cleaned = _NAME_RE.sub("_", (value or "").strip()).strip("_")
    return cleaned or fallback


def tool_name(server: str, remote: str, *, limit: int = 64) -> str:
    """生成 ``server__tool`` 形式的本地工具名，并限制长度。"""
    raw = f"{sanitize_name(server, 'mcp')}__{sanitize_name(remote)}"
    if len(raw) <= limit:
        return raw
    return raw[:limit]


def flatten_call_result(result: Any) -> str:
    """把 MCP ``CallToolResult.content`` 展平成文本；图片/资源给占位说明。"""
    parts: list[str] = []
    for block in getattr(result, "content", None) or []:
        kind = getattr(block, "type", "")
        if kind == "text":
            text = getattr(block, "text", "")
            if text:
                parts.append(str(text))
        elif kind == "image":
            parts.append("[MCP 返回了图片内容，当前版本不展示]")
        elif kind == "resource":
            parts.append(f"[MCP 资源: {getattr(block, 'uri', '')}]")
        else:
            parts.append(f"[MCP {kind or '未知'} 内容]")
    text = "\n".join(parts).strip()
    if getattr(result, "isError", False):
        text = "MCP 工具返回错误：" + (text or "（无错误详情）")
    return text or "（MCP 工具没有返回文本内容）"


def parse_servers(raw: dict[str, Any] | None) -> dict[str, MCPServerConfig]:
    """把配置里的 ``mcp_servers`` 解析成强类型配置；坏条目跳过并告警。"""
    servers: dict[str, MCPServerConfig] = {}
    for name, value in (raw or {}).items():
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(value, dict):
            logger.warning("MCP 配置 %r 不是对象，已跳过", name)
            continue
        command = value.get("command")
        if not isinstance(command, str) or not command.strip():
            logger.warning("MCP 服务器 %r 缺少 command，已跳过", name)
            continue
        args = value.get("args") or []
        env = value.get("env") or {}
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            logger.warning("MCP 服务器 %r 的 args 必须是字符串数组，已跳过", name)
            continue
        if not isinstance(env, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in env.items()
        ):
            logger.warning("MCP 服务器 %r 的 env 必须是字符串映射，已忽略", name)
            env = {}
        timeout = value.get("timeout", 30.0)
        try:
            timeout = max(1.0, float(timeout))
        except (TypeError, ValueError):
            timeout = 30.0
        servers[name.strip()] = MCPServerConfig(
            command=command.strip(),
            args=list(args),
            env=dict(env),
            timeout=timeout,
            enabled=bool(value.get("enabled", True)),
        )
    return servers


class MCPManager:
    """连接 stdio MCP server、注册工具并转发调用。"""

    def __init__(self, servers: dict[str, Any] | None = None) -> None:
        self.servers = parse_servers(servers)
        self._sessions: dict[str, Any] = {}
        self._stacks: dict[str, Any] = {}
        self.registered = 0

    async def start(self) -> int:
        """连接所有启用的 server 并注册工具；返回注册数量。"""
        if not self.servers:
            return 0
        try:
            import mcp  # noqa: F401 - 只探测依赖可用性

            from mcp import ClientSession
            from mcp.client.stdio import StdioServerParameters, stdio_client
        except Exception as exc:  # noqa: BLE001 - 依赖问题不能让主程序起不来
            logger.warning("MCP 依赖不可用，跳过全部 MCP 服务器：%s", exc)
            return 0
        self._ClientSession = ClientSession
        self._stdio_client = stdio_client
        self._StdioServerParameters = StdioServerParameters
        for name, config in self.servers.items():
            if not config.enabled:
                continue
            try:
                await self._connect(name, config)
            except Exception as exc:  # noqa: BLE001
                logger.warning("MCP 服务器 %r 连接失败：%s", name, exc)
        return self.registered

    async def _connect(self, name: str, config: MCPServerConfig) -> None:
        from contextlib import AsyncExitStack

        stack = AsyncExitStack()
        params = self._StdioServerParameters(
            command=config.command, args=config.args, env=config.env or None
        )
        read, write = await stack.enter_async_context(self._stdio_client(params))
        session = await stack.enter_async_context(self._ClientSession(read, write))
        await session.initialize()
        self._sessions[name] = session
        self._stacks[name] = stack
        tools = await session.list_tools()
        for tool in getattr(tools, "tools", None) or []:
            self._register(name, tool)

    def _register(self, server: str, remote: Any) -> None:
        from ..agent.tools.registry import REGISTRY, Tool

        remote_name = str(getattr(remote, "name", "") or "")
        if not remote_name:
            return
        local = tool_name(server, remote_name)
        if local in REGISTRY:
            logger.warning("MCP 工具名冲突，已跳过：%s", local)
            return
        schema = getattr(remote, "inputSchema", None)
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}
        schema.setdefault("type", "object")
        description = str(getattr(remote, "description", "") or remote_name)

        async def call(**arguments: Any) -> str:
            return await self.call_tool(server, remote_name, arguments)

        REGISTRY[local] = Tool(
            name=local,
            description=description,
            func=call,
            parameters=schema,
            is_async=True,
            concurrency_safe=False,
            requires_approval=True,
        )
        self.registered += 1
        logger.info("已注册 MCP 工具 %s（server=%s）", local, server)

    async def call_tool(self, server: str, remote: str, arguments: dict) -> str:
        session = self._sessions.get(server)
        if session is None:
            return f"MCP 服务器 {server!r} 未连接；请检查启动日志与 mcp_servers 配置。"
        config = self.servers.get(server)
        timeout = config.timeout if config else 30.0
        try:
            result = await asyncio.wait_for(
                session.call_tool(remote, arguments), timeout=timeout
            )
        except asyncio.TimeoutError:
            return f"MCP 工具调用超时（超过 {timeout:g} 秒）"
        except Exception as exc:  # noqa: BLE001
            logger.exception("MCP 工具调用失败 server=%s tool=%s", server, remote)
            await self._drop(server)
            return f"MCP 工具调用失败：{type(exc).__name__}: {exc}"
        return flatten_call_result(result)

    async def _drop(self, server: str) -> None:
        stack = self._stacks.pop(server, None)
        self._sessions.pop(server, None)
        if stack is not None:
            try:
                await stack.aclose()
            except Exception:
                logger.debug("关闭 MCP 连接失败", exc_info=True)

    async def aclose(self) -> None:
        for server in list(self._stacks):
            await self._drop(server)
        self._sessions.clear()
        self._stacks.clear()