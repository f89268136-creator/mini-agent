"""回合级状态账本：把同一回合的副作用、checkpoint 与失败信息收拢。

这不是分布式事务，而是单进程里的“回合上下文”：工具执行后统一记录一次，
失败时由 AgentLoop 按同一份账本决定要回滚什么、要提醒用户什么。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SideEffectRecord:
    name: str
    kind: str
    call_id: str
    ok: bool
    unknown: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "call_id": self.call_id,
            "ok": self.ok,
            "unknown": self.unknown,
        }


@dataclass
class TurnState:
    session_key: str
    run_id: str = ""
    side_effects: list[SideEffectRecord] = field(default_factory=list)

    def record_event(self, event: dict) -> None:
        if event.get("type") != "tool_end":
            return
        kind = str(event.get("side_effect_kind") or "unknown")
        if not (
            event.get("side_effect")
            or event.get("side_effect_unknown")
            or kind not in {"none", "", "unknown"}
        ):
            return
        record = SideEffectRecord(
            name=str(event.get("name") or ""),
            kind=str(event.get("side_effect_kind") or "unknown"),
            call_id=str(event.get("id") or ""),
            ok=bool(event.get("ok")),
            unknown=bool(event.get("side_effect_unknown")),
        )
        if record not in self.side_effects:
            self.side_effects.append(record)

    def failed_names(self) -> list[str]:
        return sorted({item.name for item in self.side_effects if item.name})

    def failed_details(self) -> list[dict[str, object]]:
        return [item.as_dict() for item in self.side_effects]