"""MCP（Model Context Protocol）桥接。"""

from .manager import MCPManager, MCPServerConfig, flatten_call_result, parse_servers, tool_name

__all__ = [
    "MCPManager",
    "MCPServerConfig",
    "flatten_call_result",
    "parse_servers",
    "tool_name",
]