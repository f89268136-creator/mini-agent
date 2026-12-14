"""人工决策工具：让模型在需求模糊时主动向用户征询下一步。"""

from __future__ import annotations

from ..interaction import InteractionRequest
from ..request import current_request_context
from .registry import register_tool

_PARAMETERS = {
    "type": "object",
    "properties": {
        "question": {
            "type": "string",
            "description": "要向用户确认的问题，说明为什么需要确认以及各方案的差异",
        },
        "options": {
            "type": "array",
            "description": "可选方案；没有明确方案时留空并允许自由文本",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "方案标识，如 A/B/C"},
                    "label": {"type": "string", "description": "一句话方案名"},
                    "description": {"type": "string", "description": "方案说明与影响"},
                },
                "required": ["id", "label"],
            },
        },
        "allow_free_text": {
            "type": "boolean",
            "description": "是否允许用户补充文字说明，默认 true",
        },
    },
    "required": ["question"],
}


@register_tool(parameters=_PARAMETERS)
async def request_human_decision(
    question: str, options: list[dict] | None = None, allow_free_text: bool = True
) -> str:
    """当代码/项目修改需求模糊、或存在多种合理方案且无法从上下文判断时，向用户征询下一步。

    不要在已有明确指令时调用；也不要用它替代普通提问。把方案差异写清楚，
    让用户选一个或补充说明，再按用户的选择继续。
    """
    normalized = (question or "").strip()
    if not normalized:
        return "request_human_decision 失败：question 不能为空。"
    clean_options: list[dict] = []
    for item in options or []:
        if not isinstance(item, dict):
            continue
        option_id = str(item.get("id") or "").strip()
        label = str(item.get("label") or "").strip()
        if not option_id or not label:
            continue
        clean_options.append(
            {
                "id": option_id,
                "label": label,
                "description": str(item.get("description") or "").strip(),
            }
        )

    context = current_request_context()
    ask = context.interaction if context is not None else None
    if ask is None:
        return (
            "当前环境不支持人工确认；请先给出最小可行方案并说明假设，"
            "不要擅自做不可逆改动。"
        )

    result = await ask(
        InteractionRequest(
            kind="clarify_choice",
            title="需要你确认下一步",
            detail=normalized,
            options=clean_options,
            allow_free_text=bool(allow_free_text),
            risk="medium",
            default_option="deny",
        )
    )
    if result.selected:
        label = next(
            (opt["label"] for opt in clean_options if opt["id"] == result.selected),
            result.selected,
        )
        return f"用户选择：{result.selected}（{label}）"
    if result.text:
        return f"用户补充：{result.text}"
    return "用户未在超时内回应；请先给出最小可行方案并说明假设，不要擅自改动。"
