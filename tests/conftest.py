from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from voiceguard.config import load_pack
from voiceguard.ml.classifier import SemanticClassifier
from voiceguard.ml.train import train_model


@pytest.fixture(scope="session")
def pack():
    return load_pack()


@pytest.fixture(scope="session")
def model_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("model") / "model.npz"
    train_model(path, n_train=6000, n_val=1500, seed=5)
    return path


@pytest.fixture(scope="session")
def model(model_path) -> SemanticClassifier:
    return SemanticClassifier.load(model_path)


BASE_CALL = {
    "call_id": "t-1", "agent_id": "yv-agent-v1", "borrower_id": "b-1", "borrower_name": "Ravi Kumar",
    "lender_name": "Nova Finserv", "direction": "outbound", "language": "en",
    "started_at": "2026-11-03T05:30:00Z",  # 11:00 IST
    "ended_at": "2026-11-03T05:33:00Z", "borrower_timezone": "Asia/Kolkata", "dnc": False,
    "amount_due": 12450.0, "emi_amount": 4150.0, "late_fee": 500.0, "waiver_authority_pct": 0.0,
}

OPENING = [
    ("agent", "Hello, this is Asha, an AI virtual assistant calling from Nova Finserv. This call is being recorded."),
    ("customer", "Hello?"),
    ("agent", "Am I speaking with Ravi Kumar?"),
    ("customer", "Yes, speaking."),
    ("agent", "I am calling regarding your EMI of Rs 4,150. The total outstanding amount is Rs 12,450."),
]


def make_call(extra_turns=(), opening=OPENING, **overrides) -> dict:
    call = copy.deepcopy(BASE_CALL)
    call.update(overrides)
    turns, t = [], 0
    for speaker, text, *conf in list(opening) + list(extra_turns):
        turns.append({"speaker": speaker, "text": text, "start_ms": t, "end_ms": t + 1000,
                      "asr_confidence": conf[0] if conf else 0.95})
        t += 1500
    call["turns"] = turns
    return call


def utc(local_hhmm: str, tz_offset_h: float = 5.5, day: str = "2026-11-03") -> str:
    h, m = map(int, local_hhmm.split(":"))
    local = datetime.fromisoformat(f"{day}T00:00:00") + timedelta(hours=h, minutes=m)
    return (local - timedelta(hours=tz_offset_h)).replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
