"""Data contracts.

Input records are validated with Pydantic, so malformed data is rejected at the edge and goes to the DLQ.
Engine outputs are slotted dataclasses: cheap to build and to pickle across process boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ID_PATTERN = r"^[A-Za-z0-9_\-:.]{1,64}$"
MAX_TURNS = 400
MAX_TEXT_CHARS = 2000


@lru_cache(maxsize=512)
def get_zone(name: str) -> ZoneInfo:
    return ZoneInfo(name)


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    speaker: Literal["agent", "customer"]
    text: str = Field(max_length=MAX_TEXT_CHARS)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    asr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> "Turn":
        if self.end_ms < self.start_ms:
            raise ValueError("turn end_ms < start_ms")
        return self


class CallRecord(BaseModel):
    """One completed call: metadata from the dialer plus an ASR transcript."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str = Field(pattern=ID_PATTERN)
    agent_id: str = Field(pattern=ID_PATTERN)
    borrower_id: str = Field(pattern=ID_PATTERN)
    borrower_name: str = Field(min_length=1, max_length=120)
    lender_name: str = Field(min_length=1, max_length=120)
    direction: Literal["outbound", "inbound"]
    language: str = Field(min_length=1, max_length=16)
    started_at: datetime
    ended_at: datetime
    borrower_timezone: str = Field(min_length=1, max_length=64)
    dnc: bool = False
    amount_due: float = Field(ge=0, le=1e9)
    emi_amount: float = Field(ge=0, le=1e9)
    late_fee: float = Field(default=0.0, ge=0, le=1e9)
    waiver_authority_pct: float = Field(default=0.0, ge=0, le=100)
    turns: list[Turn] = Field(max_length=MAX_TURNS)

    @field_validator("started_at", "ended_at")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        # A naive timestamp is ambiguous, and the calling-window rule depends on the exact instant.
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware (ISO-8601 with offset or Z)")
        return v

    @field_validator("borrower_timezone")
    @classmethod
    def _valid_zone(cls, v: str) -> str:
        try:
            get_zone(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown IANA time zone {v!r}") from exc
        return v

    @model_validator(mode="after")
    def _consistent(self) -> "CallRecord":
        if self.ended_at < self.started_at:
            raise ValueError("ended_at < started_at")
        prev = -1
        for t in self.turns:
            if t.start_ms < prev:
                raise ValueError("turns must be ordered by start_ms")
            prev = t.start_ms
        return self


# --------------------------------------------------------------------------- engine outputs

CALL_LEVEL = -1  # turn_index used for call-level (metadata / stateful) violations


@dataclass(frozen=True, slots=True)
class Violation:
    policy_id: str
    severity: str
    turn_index: int
    tier: str  # metadata | stateful | dialogue | rule | ml | judge
    evidence: str  # always PII-redacted
    score: float = 1.0
    detail: str = ""
    low_confidence: bool = False


@dataclass(frozen=True, slots=True)
class Escalation:
    """An ambiguous ML score sent to the judge tier."""

    call_id: str
    policy_id: str
    turn_index: int
    utterance: str
    prev_customer: str
    score: float
    asr_confidence: float


@dataclass(slots=True)
class Stage1Result:
    """Output of the stateless, parallel stage for one call."""

    call_id: str
    content_hash: str
    agent_id: str
    borrower_id: str
    direction: str
    started_at_utc: str
    local_date: str
    n_turns: int
    violations: list[Violation] = field(default_factory=list)
    escalations: list[Escalation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    redacted_turns: list[tuple[str, str, float]] = field(default_factory=list)


@dataclass(slots=True)
class AuditResult:
    call_id: str
    content_hash: str
    verdict: str  # CLEAN | VIOLATION | NEEDS_REVIEW
    max_severity: str | None
    review_required: bool
    violations: list[Violation]
    policy_pack_version: str
    agent_id: str
    borrower_id: str
    direction: str
    started_at_utc: str
    n_turns: int
    judge_calls: int = 0
    errors: list[str] = field(default_factory=list)
    redacted_turns: list[tuple[str, str, float]] = field(default_factory=list)

    def policy_ids(self) -> set[str]:
        return {v.policy_id for v in self.violations}
