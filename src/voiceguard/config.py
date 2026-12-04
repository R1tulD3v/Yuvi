"""Policy-pack loading. The pack is versioned by content hash so every verdict is traceable."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

import yaml

DEFAULT_PACK = Path(__file__).resolve().parents[2] / "config" / "policy_pack.yaml"

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


@dataclass(frozen=True)
class Policy:
    id: str
    name: str
    severity: str
    scope: str  # "all" | "outbound"
    tier: str
    basis: str


@dataclass(frozen=True)
class Band:
    lo: float
    hi: float


@dataclass(frozen=True)
class JudgeConfig:
    provider: str = "offline"
    max_escalations_per_run: int = 25000
    claude_model: str = "claude-opus-5-5"
    timeout_s: float = 20.0


@dataclass(frozen=True)
class PolicyPack:
    label: str
    version: str
    window_start: time
    window_end: time
    max_attempts_per_day: int
    low_asr_confidence: float
    amount_tolerance_inr: float
    off_script_coverage: float
    ml_thresholds: dict[str, Band]
    judge: JudgeConfig
    policies: dict[str, Policy] = field(default_factory=dict)

    def severity(self, policy_id: str) -> str:
        return self.policies[policy_id].severity


def _parse_hhmm(value: str) -> time:
    hh, mm = value.split(":")
    return time(int(hh), int(mm))


def load_pack(path: str | Path | None = None) -> PolicyPack:
    p = Path(path) if path else DEFAULT_PACK
    raw_bytes = p.read_bytes()
    raw = yaml.safe_load(raw_bytes)  # safe_load: a policy file must never be able to run code
    version = hashlib.sha256(raw_bytes).hexdigest()[:12]

    policies: dict[str, Policy] = {}
    for item in raw["policies"]:
        pol = Policy(**item)
        if pol.severity not in SEVERITY_RANK:
            raise ValueError(f"{pol.id}: unknown severity {pol.severity!r}")
        if pol.id in policies:
            raise ValueError(f"duplicate policy id {pol.id}")
        policies[pol.id] = pol

    bands = {}
    for pid, b in raw["ml_thresholds"].items():
        band = Band(float(b["lo"]), float(b["hi"]))
        if not 0.0 <= band.lo <= band.hi <= 1.0:
            raise ValueError(f"{pid}: thresholds must satisfy 0 <= lo <= hi <= 1")
        bands[pid] = band

    start, end = _parse_hhmm(raw["call_window"]["start"]), _parse_hhmm(raw["call_window"]["end"])
    if not start < end:
        raise ValueError("call_window.start must be before call_window.end")

    return PolicyPack(
        label=raw["label"],
        version=version,
        window_start=start,
        window_end=end,
        max_attempts_per_day=int(raw["max_attempts_per_day"]),
        low_asr_confidence=float(raw["low_asr_confidence"]),
        amount_tolerance_inr=float(raw["amount_tolerance_inr"]),
        off_script_coverage=float(raw.get("off_script_coverage", 0.0)),
        ml_thresholds=bands,
        judge=JudgeConfig(**raw.get("judge", {})),
        policies=policies,
    )
