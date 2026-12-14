"""把 session_key 转成安全且互不碰撞的文件名。

会话历史、长期记忆与任务清单共用同一套命名规则，保证同一个 key 总能映射到
同一组文件。文件名由“可读前缀 + 原始键的短哈希”组成，不同 key 不会共享文件。
"""

from __future__ import annotations

import hashlib
import re

_SAFE_KEY_RE = re.compile(r"[^0-9A-Za-z]")
_MAX_PREFIX_CHARS = 48
_HASH_SUFFIX_RE = re.compile(r"-[0-9a-f]{10}$")
# 旧文件没有 meta 时，用这些前缀把 `web_s_x` 还原成 `web:s_x`。
_KNOWN_PREFIXES = {
    "cli",
    "web",
    "feishu",
    "echo",
    "sdk",
    "telegram",
    "discord",
    "slack",
    "matrix",
    "wechat",
    "qq",
    "dingtalk",
    "email",
    "msteams",
    "mochat",
    "whatsapp",
    "mattermost",
    "user",
}


def safe_key(key: str) -> str:
    """可读前缀 + 短哈希（`cli:local` -> `cli_local-9f2c1b0a44`）。"""
    prefix = _SAFE_KEY_RE.sub("_", key).strip("_")[:_MAX_PREFIX_CHARS] or "key"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{digest}"


def recover_key_from_filename(stem: str) -> str | None:
    """从旧状态文件名反推 session_key / memory scope key。

    早期版本只写 ``<sanitized>.jsonl``（无哈希、无 meta），后来才变成
    ``<sanitized>-<sha1前10>.jsonl``。用 :func:`safe_key` 的哈希反向校验
    候选键，避免把不同租户猜成同一个；无法唯一确定时返回 None。
    """
    match = _HASH_SUFFIX_RE.search(stem)
    hashed = match is not None
    base = stem[: match.start()] if match is not None else stem

    head, separator, rest = base.partition("_")
    known_prefix = bool(separator) and head.lower() in _KNOWN_PREFIXES
    candidates: list[str] = []
    if known_prefix:
        candidates.append(f"{head}:{rest}")
    parts = base.split("_")
    if 2 <= len(parts) <= 7:
        for mask in range(1, 1 << (len(parts) - 1)):
            key = parts[0]
            for index, part in enumerate(parts[1:]):
                key += (":" if mask & (1 << index) else "_") + part
            candidates.append(key)

    exact: list[str] = []
    prefix: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        generated = safe_key(candidate)
        if hashed:
            if generated == stem:
                exact.append(candidate)
        elif generated.split("-", 1)[0] == base:
            prefix.append(candidate)

    if exact:
        return exact[0]
    if known_prefix and prefix and prefix[0] == candidates[0]:
        return prefix[0]
    if len(prefix) == 1:
        return prefix[0]
    return None
