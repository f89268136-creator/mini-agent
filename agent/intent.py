"""轻量意图识别：规则优先，可选向量召回和 LLM 兜底。

设计目标不是替代模型工具调用，而是给 AgentLoop 一个**低成本的预路由**：

- 规则命中：技能名、文件操作、记忆陈述等；
- 向量命中：用示例句与当前输入做相似度；
- LLM 兜底：只处理规则/向量都不确定、且显式开启的输入；
- 所有不确定情况回退到 ``chat``，不阻断原有 Agent 循环。
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..providers.base import LLMProvider, Message

logger = logging.getLogger(__name__)

_FILE_SUFFIX_RE = re.compile(
    r"\.(?:py|js|jsx|ts|tsx|json|md|txt|yaml|yml|toml|ini|cfg|go|rs|java|kt|"
    r"c|cc|cpp|h|hpp|cs|rb|php|sh|ps1|sql|html|css|scss|xml)$",
    re.IGNORECASE,
)
_MEMORY_RE = re.compile(
    r"(记住|请记住|我叫|我的名字|我的偏好|我喜欢|我不喜欢|以后(?:请|回答|用|都))"
)
_CODE_DEBUG_RE = re.compile(
    r"(报错|错误|异常|traceback|exception|bug|为什么.*(?:失败|报错)|调试|debug)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IntentDecision:
    """一次意图识别的结果。"""

    name: str
    confidence: float
    route: str = "chat"
    slots: dict[str, str] = field(default_factory=dict)
    prompt_hint: str = ""
    reason: str = ""
    source: str = "rules"


class RuleIntentMatcher:
    """确定性规则；高精度、零网络、零延迟。"""

    def __init__(self, skill_names: Iterable[str] = ()) -> None:
        self.skill_names = {name.strip() for name in skill_names if name.strip()}

    async def recognize(self, text: str) -> IntentDecision | None:
        value = text.strip()
        if not value:
            return None

        # 非斜杠命令下，技能名精确命中时直接路由。
        first = value.split()[0] if value.split() else value
        if first in self.skill_names:
            return IntentDecision(
                name="skill",
                confidence=0.99,
                route="skill",
                slots={"skill": first},
                prompt_hint=f"用户希望使用技能「{first}」。",
            )

        if _MEMORY_RE.search(value):
            return IntentDecision(
                name="memory_write",
                confidence=0.95,
                route="memory",
                prompt_hint=(
                    "用户在陈述长期身份/偏好或明确要求记住；"
                    "如确实值得长期保留，调用 memory_save，并优先 scope=user。"
                ),
            )

        if _FILE_SUFFIX_RE.search(value) or (
            any(word in value for word in ("文件", "目录", "代码"))
            and any(word in value for word in ("改", "写", "读", "看", "删", "创建", "重命名"))
        ):
            return IntentDecision(
                name="file_operation",
                confidence=0.9,
                route="tool_hint",
                prompt_hint=(
                    "用户意图涉及文件操作；优先使用 read_file / write_file / edit_file / "
                    "list_files 等文件工具，并在修改前确认路径。"
                ),
            )

        if _CODE_DEBUG_RE.search(value):
            return IntentDecision(
                name="code_debug",
                confidence=0.85,
                route="tool_hint",
                prompt_hint=(
                    "用户在做代码排错；优先查看相关文件、错误信息和运行结果，"
                    "不要凭空猜测。"
                ),
            )
        return None


def load_intent_examples(path: str | Path) -> list[dict[str, Any]]:
    """读取 ``{"intents": [...]}`` 格式的示例文件。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("读取意图示例文件失败 %s：%s", path, exc)
        return []
    items = data.get("intents") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    result: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        examples = item.get("examples")
        if not name or not isinstance(examples, list):
            continue
        cleaned = [str(example).strip() for example in examples if str(example).strip()]
        if not cleaned:
            continue
        result.append(
            {
                "name": name,
                "route": str(item.get("route", "chat")),
                "examples": cleaned,
                "prompt_hint": str(item.get("prompt_hint", "")),
            }
        )
    return result


class EmbeddingIntentMatcher:
    """用示例句的向量相似度做意图匹配。"""

    def __init__(
        self,
        embedder: Any,
        examples: list[dict[str, Any]],
        *,
        threshold: float = 0.8,
    ) -> None:
        self.embedder = embedder
        self.examples = examples
        self.threshold = threshold
        self._vectors: list[tuple[dict[str, Any], list[list[float]]]] | None = None

    async def _prepare(self) -> None:
        if self._vectors is not None:
            return
        prepared: list[tuple[dict[str, Any], list[list[float]]]] = []
        for item in self.examples:
            vectors = await self.embedder.embed(item["examples"])
            prepared.append((item, vectors))
        self._vectors = prepared

    async def recognize(self, text: str) -> IntentDecision | None:
        if not text.strip() or not self.examples:
            return None
        await self._prepare()
        query = (await self.embedder.embed([text]))[0]
        best: tuple[float, dict[str, Any]] | None = None
        for item, vectors in self._vectors or []:
            for vector in vectors:
                score = _cosine(query, vector)
                if best is None or score > best[0]:
                    best = (score, item)
        if best is None or best[0] < self.threshold:
            return None
        score, item = best
        return IntentDecision(
            name=item["name"],
            confidence=max(0.0, min(1.0, score)),
            route=item.get("route", "chat"),
            prompt_hint=item.get("prompt_hint", ""),
            reason=f"embedding score={score:.3f}",
            source="embedding",
        )


class LLMIntentClassifier:
    """只在规则/向量都无法决定时调用的 JSON 分类器。"""

    _DEFAULT_ROUTES = {
        "file_operation": "tool_hint",
        "code_debug": "tool_hint",
        "memory_write": "memory",
        "memory_query": "memory",
        "skill": "skill",
    }

    def __init__(
        self,
        provider: LLMProvider,
        *,
        intent_names: Iterable[str],
        threshold: float = 0.8,
        routes: dict[str, str] | None = None,
    ) -> None:
        self.provider = provider
        self.intent_names = tuple(dict.fromkeys(intent_names))
        self.threshold = threshold
        self.routes = dict(self._DEFAULT_ROUTES)
        if routes:
            self.routes.update(routes)

    async def recognize(self, text: str) -> IntentDecision | None:
        if not text.strip() or not self.intent_names:
            return None
        prompt = (
            "你是意图分类器。只输出 JSON，不要解释。\n"
            "格式：{\"intent\": \"...\", \"confidence\": 0.0, "
            "\"slots\": {}, \"need_clarify\": false}\n"
            f"允许的 intent：{', '.join(self.intent_names)}\n"
            "confidence 取 0~1；无法判断时 intent=chat, confidence=0。\n"
            f"用户输入：{text}"
        )
        try:
            response = await self.provider.chat(
                [
                    Message(role="system", content="你是一个严格的 JSON 意图分类器。"),
                    Message(role="user", content=prompt),
                ],
                tools=None,
                on_delta=None,
            )
        except Exception as exc:  # noqa: BLE001 - 分类失败不能影响主流程
            logger.warning("LLM 意图分类失败：%s", exc)
            return None
        content = getattr(response, "content", "") or ""
        data = _extract_json(content)
        if not isinstance(data, dict):
            return None
        name = str(data.get("intent", "")).strip()
        if name not in self.intent_names:
            return None
        try:
            confidence = float(data.get("confidence", 0))
        except (TypeError, ValueError):
            return None
        if confidence < self.threshold:
            return None
        slots = data.get("slots")
        if not isinstance(slots, dict):
            slots = {}
        return IntentDecision(
            name=name,
            confidence=max(0.0, min(1.0, confidence)),
            route=self.routes.get(name, "chat"),
            slots={str(k): str(v) for k, v in slots.items()},
            reason="llm",
            source="llm",
        )


class IntentRouter:
    """规则 → 向量 → LLM → chat 兜底。"""

    def __init__(
        self,
        *,
        rule_matcher: RuleIntentMatcher | None = None,
        embedding_matcher: EmbeddingIntentMatcher | None = None,
        llm_classifier: LLMIntentClassifier | None = None,
        threshold: float = 0.8,
        mode: str = "hybrid",
    ) -> None:
        self.rule_matcher = rule_matcher
        self.embedding_matcher = embedding_matcher
        self.llm_classifier = llm_classifier
        self.threshold = threshold
        self.mode = mode

    async def recognize(self, text: str) -> IntentDecision:
        if self.rule_matcher is not None:
            decision = await self.rule_matcher.recognize(text)
            if decision is not None and decision.confidence >= self.threshold:
                return decision

        if self.mode in ("embedding", "hybrid") and self.embedding_matcher is not None:
            decision = await self.embedding_matcher.recognize(text)
            if decision is not None and decision.confidence >= self.threshold:
                return decision

        if self.mode in ("llm", "hybrid") and self.llm_classifier is not None:
            decision = await self.llm_classifier.recognize(text)
            if decision is not None and decision.confidence >= self.threshold:
                return decision

        return IntentDecision(name="chat", confidence=0.0, route="chat", reason="fallback")


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def _extract_json(content: str) -> Any:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def build_intent_router(
    config: Any,
    provider: LLMProvider | None = None,
    skills: Any | None = None,
) -> IntentRouter | None:
    """按配置装配路由；``intent_enabled=false`` 时返回 None。"""
    if not bool(getattr(config, "intent_enabled", False)):
        return None
    skill_names = [skill.name for skill in skills.all()] if skills is not None else []
    rule_matcher = RuleIntentMatcher(skill_names)

    path = str(getattr(config, "intent_examples_path", "") or "").strip()
    if path:
        examples_path = Path(path)
        if not examples_path.is_absolute():
            examples_path = Path(getattr(config, "workspace", ".") or ".") / path
        examples = load_intent_examples(examples_path)
    else:
        examples = []

    mode = str(getattr(config, "intent_mode", "hybrid") or "hybrid").lower()
    threshold = float(getattr(config, "intent_confidence_threshold", 0.8) or 0.8)

    embedding_matcher = None
    if mode in ("embedding", "hybrid") and examples:
        from ..providers.embeddings import HashingEmbedder

        embedding_matcher = EmbeddingIntentMatcher(
            HashingEmbedder(dims=512), examples, threshold=threshold
        )

    llm_classifier = None
    if (
        mode in ("llm", "hybrid")
        and bool(getattr(config, "intent_llm_enabled", False))
        and provider is not None
    ):
        intent_names = [item["name"] for item in examples]
        if not intent_names:
            intent_names = [
                "chat",
                "file_operation",
                "code_debug",
                "memory_write",
                "memory_query",
            ]
        llm_classifier = LLMIntentClassifier(
            provider, intent_names=intent_names, threshold=threshold
        )

    return IntentRouter(
        rule_matcher=rule_matcher,
        embedding_matcher=embedding_matcher,
        llm_classifier=llm_classifier,
        threshold=threshold,
        mode=mode,
    )