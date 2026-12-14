"""敏感数据访问守卫：判断一次工具调用是否触碰密钥/凭据。

只返回“命中原因”，绝不读取或返回内容本身；命中后由 runner 触发人工确认，
确认通过前不执行工具，也不把任何密钥明文送进模型上下文或日志。
"""

from __future__ import annotations

import re
from typing import Any

# 文件路径里出现这些片段，视为敏感数据。
_SENSITIVE_PATH = [
    re.compile(r"(^|/)\.env(\.[^/]*)?$", re.IGNORECASE),
    re.compile(r"(^|/)\.ssh(/|$)", re.IGNORECASE),
    re.compile(r"(^|/)id_(rsa|dsa|ecdsa|ed25519)(\.pub)?$", re.IGNORECASE),
    re.compile(r"(^|/)(credentials?|secrets?)(\.[A-Za-z0-9]+)?$", re.IGNORECASE),
    re.compile(r"(^|/)\.aws(/|$)", re.IGNORECASE),
    re.compile(r"(^|/)\.config/gcloud(/|$)", re.IGNORECASE),
    re.compile(r"(^|/)keyring", re.IGNORECASE),
]

# shell 命令里出现这些，视为在读取/打印敏感数据。
_SENSITIVE_COMMAND = [
    re.compile(r"\bcat\b.*\.env", re.IGNORECASE),
    re.compile(r"(^|\s)env(\s|$)", re.IGNORECASE),
    re.compile(r"printenv", re.IGNORECASE),
    re.compile(r"AWS_(SECRET|ACCESS)", re.IGNORECASE),
    re.compile(r"(OPENAI|ANTHROPIC|DASHSCOPE)_API_KEY", re.IGNORECASE),
    re.compile(r"\.ssh/", re.IGNORECASE),
    re.compile(r"security\s+find-generic-password", re.IGNORECASE),
]

_PATH_KEYS = ("path", "file", "filename", "target", "source")
_COMMAND_KEYS = ("command", "cmd", "script")


def _first(mapping: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def secret_guard_match(tool_name: str, arguments: dict[str, Any] | None) -> str | None:
    """返回命中原因；未命中返回 ``None``。

    只做规则判断，不访问文件系统、不读取内容。
    """
    if not isinstance(arguments, dict):
        return None

    path = _first(arguments, _PATH_KEYS)
    if path:
        for pattern in _SENSITIVE_PATH:
            if pattern.search(path):
                return f"目标路径疑似敏感凭据：{path}"

    command = _first(arguments, _COMMAND_KEYS)
    if command:
        for pattern in _SENSITIVE_COMMAND:
            if pattern.search(command):
                return "命令疑似读取敏感凭据"

    return None
