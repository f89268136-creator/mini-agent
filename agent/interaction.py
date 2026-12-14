"""人工干预原语：结构化的审批 / 澄清请求与结果。

现有的工具审批（``Channel.request_approval``）只能回答“允许/拒绝”。这里把它
一般化为 :class:`InteractionRequest` / :class:`InteractionResult`，支持：

- ``tool_permission``：副作用工具执行前的允许/拒绝；
- ``sensitive_access``：访问密钥、凭据等敏感数据前的确认；
- ``clarify_choice``：需求模糊时让用户在若干方案中选择或补充文字；
- ``plan_confirm``：执行高风险改动前确认计划。

:class:`InteractionBroker` 负责把请求转给当前渠道并施加超时；真正的等待由渠道
实现（Web 走 SSE + HTTP，CLI 走终端）。没有交互能力的渠道默认拒绝（fail-closed）。
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

KINDS = ("tool_permission", "sensitive_access", "clarify_choice", "plan_confirm")
STATUSES = ("approved", "denied", "timeout", "selected", "cancelled")


@dataclass
class InteractionRequest:
    """一次需要人参与的决策请求。"""

    kind: str
    title: str
    detail: str = ""
    # 选项形如 [{"id": "A", "label": "方案 A", "description": "..."}]
    options: list[dict] = field(default_factory=list)
    allow_free_text: bool = False
    risk: str = "medium"
    default_option: str = "deny"
    timeout: float = 120.0
    request_id: str = ""
    # 仅敏感数据场景使用：["once", "session"]，不提供永久放行。
    scope_options: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"未知的交互类型: {self.kind!r}")
        if self.risk not in ("low", "medium", "high"):
            raise ValueError(f"非法的 risk: {self.risk!r}")
        if self.timeout <= 0:
            raise ValueError("timeout 必须 > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InteractionResult:
    """用户的回应。"""

    request_id: str = ""
    status: str = "denied"
    selected: str | None = None
    text: str | None = None
    remember: str = "once"

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"非法的交互状态: {self.status!r}")


InteractionCallback = Callable[[InteractionRequest], "Any"]


class InteractionBroker:
    """把请求转给渠道并施加超时；``channel`` 可以是单渠道对象或查找函数。"""

    def __init__(self, channel_lookup: Any, default_timeout: float = 120.0) -> None:
        self._lookup = channel_lookup
        self.default_timeout = max(1.0, float(default_timeout))

    def _resolve(self, channel: str) -> Any:
        if self._lookup is None:
            return None
        if callable(self._lookup):
            return self._lookup(channel)
        return self._lookup

    async def ask(
        self,
        *,
        channel: str,
        sender: str,
        session_key: str,
        request: InteractionRequest,
    ) -> InteractionResult:
        if not request.request_id:
            request.request_id = secrets.token_urlsafe(12)
        target = self._resolve(channel)
        if target is None or not hasattr(target, "request_interaction"):
            return InteractionResult(
                request.request_id,
                "denied",
                text="当前渠道不支持人工确认，已按拒绝处理。",
            )
        timeout = request.timeout or self.default_timeout
        try:
            result = await asyncio.wait_for(
                target.request_interaction(
                    session_key=session_key, sender=sender, request=request
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            return InteractionResult(
                request.request_id, "timeout", text="等待用户确认超时。"
            )
        if not isinstance(result, InteractionResult):
            return InteractionResult(
                request.request_id, "denied", text="交互返回格式非法，已按拒绝处理。"
            )
        return result
