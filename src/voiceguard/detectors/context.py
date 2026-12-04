"""Per-call precomputation shared by every detector, so each turn is normalised only once."""

from __future__ import annotations

from datetime import datetime

from voiceguard.config import PolicyPack
from voiceguard.models import CallRecord, Violation, get_zone
from voiceguard.pii import redact
from voiceguard.text import clauses, normalize, normalize_lexical


class CallContext:
    __slots__ = ("call", "pack", "norm", "lex", "lex_clauses", "local_start", "local_end")

    def __init__(self, call: CallRecord, pack: PolicyPack) -> None:
        self.call = call
        self.pack = pack
        self.norm = [normalize(t.text) for t in call.turns]
        self.lex = [normalize_lexical(t.text) for t in call.turns]
        self.lex_clauses = [clauses(x) for x in self.lex]
        tz = get_zone(call.borrower_timezone)
        self.local_start: datetime = call.started_at.astimezone(tz)
        self.local_end: datetime = call.ended_at.astimezone(tz)

    def agent_turns(self) -> list[int]:
        return [i for i, t in enumerate(self.call.turns) if t.speaker == "agent"]

    def violation(self, policy_id: str, turn_index: int, tier: str, evidence: str,
                  score: float = 1.0, detail: str = "", severity: str | None = None) -> Violation:
        low = False
        if turn_index >= 0:
            low = self.call.turns[turn_index].asr_confidence < self.pack.low_asr_confidence
        return Violation(
            policy_id=policy_id,
            severity=severity or self.pack.severity(policy_id),
            turn_index=turn_index,
            tier=tier,
            evidence=redact(evidence)[:300],
            score=round(float(score), 4),
            detail=detail,
            low_confidence=low,
        )
