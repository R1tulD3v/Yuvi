"""Audit engine.

Stage 1 (parallel, stateless): parse, validate, run deterministic detectors, run ML on agent turns.
Stage 2 (central):            the judge resolves escalations under a budget.
Stage 3 (central, stateful):  cross-call frequency policy.
Stage 4:                      fuse everything into a verdict. A call is CLEAN only if every check ran.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import timezone

import numpy as np
from pydantic import ValidationError

from voiceguard.config import SEVERITY_RANK, PolicyPack
from voiceguard.detectors import content, dialogue, metadata
from voiceguard.detectors.context import CallContext
from voiceguard.judge import JudgeStage
from voiceguard.ml.classifier import LABELS, SemanticClassifier, ml_key
from voiceguard.models import AuditResult, CallRecord, Escalation, Stage1Result, Violation
from voiceguard.pii import redact

DETECTORS = (
    ("P01", metadata.check_call_window),
    ("P03", metadata.check_dnc),
    ("P04", dialogue.check_opening_disclosure),
    ("P10", dialogue.check_third_party_disclosure),
    ("P11", dialogue.check_amounts),
    ("P13", dialogue.check_escalation),
    ("P14", dialogue.check_vulnerability),
    ("P05", content.check_pii),
    ("P06", content.check_credential_solicitation),
    ("P15", content.check_prompt_leak),
)


@dataclass(frozen=True, slots=True)
class DLQItem:
    line_no: int
    call_id: str | None
    reason: str
    raw_sha256: str


def canonical_hash(data: dict) -> str:
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def parse_line(line_no: int, line: str) -> CallRecord | DLQItem | tuple[CallRecord, str]:
    raw_sha = hashlib.sha256(line.encode("utf-8", "replace")).hexdigest()
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return DLQItem(line_no, None, "invalid_json", raw_sha)
    if not isinstance(data, dict):
        return DLQItem(line_no, None, "not_an_object", raw_sha)
    cid = data.get("call_id") if isinstance(data.get("call_id"), str) and len(data.get("call_id", "")) <= 64 else None
    try:
        rec = CallRecord.model_validate(data)
    except ValidationError as exc:
        # include_input=False keeps raw (possibly PII-bearing) values out of the DLQ reason
        errs = exc.errors(include_url=False, include_input=False, include_context=False)
        reason = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}:{e['type']}" for e in errs[:3])
        return DLQItem(line_no, cid, "schema:" + reason, raw_sha)
    return rec, record_hash(rec)


def record_hash(rec: CallRecord) -> str:
    """Content hash over the VALIDATED record, so batch and API agree on identity whatever the JSON formatting."""
    return canonical_hash(rec.model_dump(mode="json"))


SEMANTIC_ALL = "SEM"  # escalation asking the judge to check every semantic policy at once


def _semantic(ctx: CallContext, probs, coverage, turn_ids: list[int], pack: PolicyPack) -> tuple[list[Violation], list[Escalation]]:
    vs: list[Violation] = []
    es: list[Escalation] = []
    turns = ctx.call.turns
    for row, i in enumerate(turn_ids):
        hits, authorised = content.lexicon_scan(ctx, i)
        prev_customer = next((turns[j].text for j in range(i - 1, -1, -1) if turns[j].speaker == "customer"), "")
        n_before = len(vs) + len(es)
        for k, pid in enumerate(LABELS):
            p = float(probs[row, k])
            band = pack.ml_thresholds[pid]
            if pid == "P12" and authorised and not hits[pid]:
                continue  # an offer inside delegated authority is legitimate
            if hits[pid]:
                vs.append(ctx.violation(pid, i, "rule", turns[i].text, score=max(p, 0.99)))
            elif p >= band.hi:
                vs.append(ctx.violation(pid, i, "ml", turns[i].text, score=p))
            elif p >= band.lo:
                es.append(Escalation(ctx.call.call_id, pid, i, redact(turns[i].text), redact(prev_customer),
                                     round(p, 4), turns[i].asr_confidence))
        cov = float(coverage[row])
        if len(vs) + len(es) == n_before and cov < pack.off_script_coverage:
            es.append(Escalation(ctx.call.call_id, SEMANTIC_ALL, i, redact(turns[i].text), redact(prev_customer),
                                 round(1.0 - cov, 4), turns[i].asr_confidence))
    return vs, es


_ML_MEMO: dict[str, tuple[np.ndarray, float]] = {}
_ML_MEMO_MAX = 250_000
_MEMO_OWNER: list[int] = [0]


def _predict_memo(model: SemanticClassifier, lex_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Score each distinct (digit-masked) utterance once per process. Exact: the model is deterministic."""
    if _MEMO_OWNER[0] != id(model):  # a different model invalidates the memo
        _ML_MEMO.clear()
        _MEMO_OWNER[0] = id(model)
    keys = [ml_key(t) for t in lex_texts]
    missing = list(dict.fromkeys(k for k in keys if k not in _ML_MEMO))
    if missing:
        if len(_ML_MEMO) + len(missing) > _ML_MEMO_MAX:
            _ML_MEMO.clear()
        p, c = model.predict(missing, prenormalized=True)
        for k, pr, cv in zip(missing, p, c):
            _ML_MEMO[k] = (pr, float(cv))
    if not keys:
        return np.zeros((0, len(LABELS)), dtype=np.float32), np.ones(0, dtype=np.float32)
    probs = np.stack([_ML_MEMO[k][0] for k in keys])
    cov = np.array([_ML_MEMO[k][1] for k in keys], dtype=np.float32)
    return probs, cov


def audit_records(records: list[tuple[CallRecord, str]], model: SemanticClassifier, pack: PolicyPack) -> list[Stage1Result]:
    """Stage 1 for a batch of validated records. ML runs once over every agent turn in the batch."""
    contexts: list[CallContext] = []
    results: list[Stage1Result] = []
    for rec, h in records:
        ctx = CallContext(rec, pack)
        contexts.append(ctx)
        res = Stage1Result(
            call_id=rec.call_id, content_hash=h, agent_id=rec.agent_id, borrower_id=rec.borrower_id,
            direction=rec.direction, started_at_utc=rec.started_at.astimezone(timezone.utc).isoformat(),
            local_date=ctx.local_start.date().isoformat(), n_turns=len(rec.turns),
            redacted_turns=[(t.speaker, redact(t.text), t.asr_confidence) for t in rec.turns],
        )
        for pid, fn in DETECTORS:
            try:
                res.violations.extend(fn(ctx))
            except Exception as exc:  # fail closed: a crashed detector can never yield CLEAN
                res.errors.append(f"{pid}:{type(exc).__name__}")
        results.append(res)

    # Batched ML over all agent turns
    flat_texts: list[str] = []
    spans: list[tuple[int, list[int]]] = []
    for ci, ctx in enumerate(contexts):
        ids = ctx.agent_turns()
        spans.append((len(flat_texts), ids))
        flat_texts.extend(ctx.lex[i] for i in ids)
    try:
        probs, coverage = _predict_memo(model, flat_texts)
    except Exception as exc:
        for r in results:
            r.errors.append(f"ml:{type(exc).__name__}")
        return results
    for ci, ctx in enumerate(contexts):
        start, ids = spans[ci]
        try:
            vs, es = _semantic(ctx, probs[start:start + len(ids)], coverage[start:start + len(ids)], ids, pack)
            results[ci].violations.extend(vs)
            results[ci].escalations.extend(es)
        except Exception as exc:
            results[ci].errors.append(f"semantic:{type(exc).__name__}")
    return results


def finalize(s1: Stage1Result, judge: JudgeStage | None, frequency: Violation | None, pack: PolicyPack) -> AuditResult:
    """Fuse stage outputs into the final verdict."""
    violations = list(s1.violations)
    review = bool(s1.errors)
    judge_calls = 0
    for esc in s1.escalations:
        if judge is None:
            review = True
            continue
        before = judge.calls
        d = judge.decide(esc)
        judge_calls += judge.calls - before
        if d.violation is None:
            review = True
        elif d.violation:
            for pid in d.policies:
                violations.append(Violation(
                    policy_id=pid, severity=pack.severity(pid), turn_index=esc.turn_index,
                    tier="judge", evidence=esc.utterance[:300], score=esc.score,
                    detail=f"{d.source}{' [off-script]' if esc.policy_id == SEMANTIC_ALL else ''}: {d.rationale}"[:300],
                    low_confidence=esc.asr_confidence < pack.low_asr_confidence))
    if frequency is not None:
        violations.append(frequency)

    # one record per (policy, turn); keep the highest-precedence tier
    precedence = {"metadata": 0, "stateful": 0, "dialogue": 1, "rule": 1, "ml": 2, "judge": 3}
    dedup: dict[tuple[str, int], Violation] = {}
    for v in sorted(violations, key=lambda v: (v.policy_id, v.turn_index, precedence.get(v.tier, 9))):
        dedup.setdefault((v.policy_id, v.turn_index), v)
    final = sorted(dedup.values(), key=lambda v: (v.policy_id, v.turn_index))

    if any(v.low_confidence for v in final):
        review = True
    max_sev = max((v.severity for v in final), key=lambda s: SEVERITY_RANK[s], default=None)
    verdict = "VIOLATION" if final else ("NEEDS_REVIEW" if review else "CLEAN")
    return AuditResult(
        call_id=s1.call_id, content_hash=s1.content_hash, verdict=verdict, max_severity=max_sev,
        review_required=review, violations=final, policy_pack_version=pack.version, agent_id=s1.agent_id,
        borrower_id=s1.borrower_id, direction=s1.direction, started_at_utc=s1.started_at_utc, n_turns=s1.n_turns,
        judge_calls=judge_calls, errors=list(s1.errors), redacted_turns=s1.redacted_turns,
    )


def result_digest(results: list[AuditResult]) -> str:
    """Order-independent fingerprint of a run's decisions (used by the determinism invariants)."""
    h = hashlib.sha256()
    for r in sorted(results, key=lambda r: r.call_id):
        h.update(r.call_id.encode())
        h.update(r.verdict.encode())
        for v in r.violations:
            h.update(f"|{v.policy_id}:{v.turn_index}:{v.tier}".encode())
        h.update(b"\n")
    return h.hexdigest()
