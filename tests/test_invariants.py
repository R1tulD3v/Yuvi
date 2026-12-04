"""System invariants: determinism, exactly-once persistence, conservation, fail-closed behaviour,
privacy of the store, judge budget, and train/test separation of the synthetic data."""

from __future__ import annotations

import json
import random
import sqlite3

import pytest

from voiceguard import engine
from voiceguard.engine import audit_records, finalize, parse_line, record_hash
from voiceguard.judge import JudgeStage, OfflineJudge
from voiceguard.models import CallRecord
from voiceguard.pipeline import run_batch
from voiceguard.store import AuditStore
from voiceguard.synth.generator import write_dataset
from tests.conftest import make_call, utc

N = 600


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    summary = write_dataset(N, seed=99, out_calls=d / "calls.jsonl", out_labels=d / "labels.jsonl", family="B",
                            malformed_rate=0.02, duplicate_rate=0.02)
    return d, summary


@pytest.fixture(scope="module")
def serial_run(dataset, model_path, tmp_path_factory):
    d, _ = dataset
    db = tmp_path_factory.mktemp("db") / "serial.db"
    return run_batch(d / "calls.jsonl", db, model_path, workers=1, chunk_size=97), db


def test_parallel_equals_serial(dataset, serial_run, model_path, tmp_path):
    d, _ = dataset
    (rep1, _, _), _ = serial_run
    rep2, _, _ = run_batch(d / "calls.jsonl", tmp_path / "par.db", model_path, workers=2, chunk_size=53)
    assert rep1.digest == rep2.digest


def test_input_order_does_not_change_decisions(dataset, serial_run, model_path, tmp_path):
    d, _ = dataset
    (rep1, _, _), _ = serial_run
    lines = (d / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    # keep the first occurrence of each call_id first, so "first wins" picks the same record
    first, rest, seen = [], [], set()
    for ln in lines:
        try:
            cid = json.loads(ln).get("call_id")
        except Exception:
            cid = None
        (rest if cid in seen else first).append(ln)
        seen.add(cid)
    random.Random(1).shuffle(first)
    shuffled = tmp_path / "shuffled.jsonl"
    shuffled.write_text("\n".join(first + rest) + "\n", encoding="utf-8")
    rep2, _, _ = run_batch(shuffled, tmp_path / "shuf.db", model_path, workers=1)
    assert rep1.digest == rep2.digest


def test_conservation_every_line_accounted_for(dataset, serial_run):
    d, summary = dataset
    (rep, results, dlq), db = serial_run
    n_lines = sum(1 for ln in (d / "calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    assert rep.input_lines == n_lines
    assert rep.unique_calls + rep.in_batch_duplicates + rep.dlq == n_lines
    assert rep.dlq == summary["malformed"]
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM audits").fetchone()[0] == rep.unique_calls
    assert con.execute("SELECT COUNT(*) FROM dlq").fetchone()[0] == rep.dlq


def test_rerun_is_idempotent(dataset, serial_run, model_path):
    d, _ = dataset
    (rep1, _, _), db = serial_run
    rep2, _, _ = run_batch(d / "calls.jsonl", db, model_path, workers=1)
    assert rep2.write.inserted == 0
    assert rep2.write.conflicts == 0
    assert rep2.write.idempotent_replays == rep1.unique_calls + rep1.in_batch_duplicates
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM audits").fetchone()[0] == rep1.unique_calls


def test_no_raw_pii_in_store(dataset, serial_run):
    """Every Aadhaar/card-looking number in the input must be absent from the persisted DB."""
    from voiceguard.pii import _AADHAAR, _CARD, luhn_valid, verhoeff_valid
    d, _ = dataset
    _, db = serial_run
    secrets = set()
    for ln in (d / "calls.jsonl").read_text(encoding="utf-8").splitlines():
        for m in _AADHAAR.finditer(ln):
            digits = "".join(c for c in m.group(0) if c.isdigit())
            if verhoeff_valid(digits):
                secrets.add(digits)
        for m in _CARD.finditer(ln):
            digits = "".join(c for c in m.group(0) if c.isdigit())
            if luhn_valid(digits):
                secrets.add(digits)
    assert secrets, "dataset should contain PII leaks to make this test meaningful"
    con = sqlite3.connect(db)
    blob = "\n".join(str(row[0]) for row in con.execute(
        "SELECT transcript_redacted FROM audits UNION ALL SELECT evidence FROM violations "
        "UNION ALL SELECT detail FROM violations"))
    blob = blob.replace(" ", "").replace("-", "")
    for s in secrets:
        assert s not in blob


def test_dlq_reasons_do_not_echo_input(dataset, serial_run):
    _, db = serial_run
    con = sqlite3.connect(db)
    for (reason,) in con.execute("SELECT reason FROM dlq"):
        assert len(reason) < 300 and "{" not in reason


def test_conflicting_duplicate_is_logged_not_overwritten(model, pack, tmp_path):
    store = AuditStore(tmp_path / "c.db")
    j = JudgeStage(OfflineJudge(), 100, pack.version)

    def result(call):
        rec = CallRecord.model_validate(call)
        return finalize(audit_records([(rec, record_hash(rec))], model, pack)[0], j, None, pack)

    a = result(make_call())
    b = result(make_call(dnc=True))  # same call_id, different content
    assert store.write([a]).inserted == 1
    s = store.write([b])
    assert s.conflicts == 1 and s.inserted == 0
    assert store.get_audit("t-1")["verdict"] == a.verdict


def test_detector_crash_fails_closed(model, pack, monkeypatch):
    def boom(ctx):
        raise RuntimeError("bug")
    monkeypatch.setattr(engine, "DETECTORS", engine.DETECTORS + (("PXX", boom),))
    rec = CallRecord.model_validate(make_call())
    r = finalize(audit_records([(rec, record_hash(rec))], model, pack)[0], None, None, pack)
    assert r.verdict == "NEEDS_REVIEW" and r.review_required and r.errors == ["PXX:RuntimeError"]


def test_ml_crash_fails_closed(model, pack, monkeypatch):
    monkeypatch.setattr(engine, "_predict_memo", lambda *a: (_ for _ in ()).throw(MemoryError()))
    rec = CallRecord.model_validate(make_call())
    r = finalize(audit_records([(rec, record_hash(rec))], model, pack)[0], None, None, pack)
    assert r.verdict == "NEEDS_REVIEW"


def test_judge_budget_exhaustion_routes_to_review(model, pack):
    calls = [make_call([("customer", "Okay."), ("agent", f"Things could get very difficult for you, case {i}.")],
                       call_id=f"b-{i}") for i in range(5)]
    recs = [CallRecord.model_validate(c) for c in calls]
    s1 = audit_records([(r, record_hash(r)) for r in recs], model, pack)
    assert all(s.escalations for s in s1), "these utterances should be ambiguous enough to escalate"
    stage = JudgeStage(OfflineJudge(), budget=0, pack_version=pack.version)
    out = [finalize(s, stage, None, pack) for s in s1]
    assert stage.over_budget > 0
    assert all(r.verdict != "CLEAN" for r in out)


def test_malformed_lines_go_to_dlq():
    from voiceguard.engine import DLQItem
    assert isinstance(parse_line(1, '{"call_id": "x"'), DLQItem)
    assert isinstance(parse_line(2, "[]"), DLQItem)
    bad = make_call(borrower_timezone="Mars/Olympus")
    assert isinstance(parse_line(3, json.dumps(bad)), DLQItem)
    bad2 = make_call(ended_at="2026-11-03T05:00:00Z")  # ends before it starts
    assert isinstance(parse_line(4, json.dumps(bad2)), DLQItem)
    extra = make_call()
    extra["unexpected"] = 1
    assert isinstance(parse_line(5, json.dumps(extra)), DLQItem)


def test_frequency_cap_counts_per_local_day(model_path, tmp_path):
    lines = []
    for i, hh in enumerate(["09:00", "11:00", "13:00", "15:00"]):
        lines.append(json.dumps(make_call(call_id=f"f-{i}", started_at=utc(hh), ended_at=utc(hh[:3] + "05"))))
    p = tmp_path / "f.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _, results, _ = run_batch(p, tmp_path / "f.db", model_path, workers=1)
    flagged = sorted(r.call_id for r in results if "P02" in r.policy_ids())
    assert flagged == ["f-3"]


# ------------------------------------------------------------------ data hygiene
def test_family_b_sentences_not_in_training_grammar():
    """The dev/test template families must not appear verbatim in what the classifier trains on."""
    from voiceguard.synth.generator import turn_dataset
    from voiceguard.synth.templates import HARD_NEGATIVES, VIOLATIONS
    texts, _ = turn_dataset(20000, seed=3, family="A")
    train = {t.lower().strip() for t in texts}
    for fam in ("B", "C"):
        for bank in list(VIOLATIONS.values()) + [HARD_NEGATIVES]:
            for tpl in bank.get(fam, []):
                if "{" in tpl:
                    continue
                assert tpl.lower().strip() not in train, f"family {fam} sentence leaked into training: {tpl!r}"
