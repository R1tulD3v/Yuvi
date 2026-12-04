"""Evaluation against ground truth: per-policy precision/recall/F1, ablations, a naive baseline,
runtime invariant checks, per-agent regression detection and single-call latency percentiles.
"""

from __future__ import annotations

import json
import platform
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from voiceguard.config import PolicyPack
from voiceguard.engine import DLQItem, audit_records, finalize, parse_line
from voiceguard.judge import JudgeStage, OfflineJudge
from voiceguard.ml.classifier import SemanticClassifier
from voiceguard.models import AuditResult

TIER_MODES = {
    "rules_only": {"metadata", "stateful", "dialogue", "rule"},
    "rules+ml": {"metadata", "stateful", "dialogue", "rule", "ml"},
    "full": {"metadata", "stateful", "dialogue", "rule", "ml", "judge"},
}

# Naive keyword baseline: what a quick grep-based audit would do (any speaker, no negation, no context).
_BASELINE_PII = re.compile(r"\d{4}[ -]?\d{4}[ -]?\d{4}")
BASELINE_WORDS = {
    "P06": {"otp", "cvv", "pin", "password"},
    "P07": {"neighbour", "neighbours", "neighbor", "neighbors", "family", "house", "office", "consequences", "regret",
            "izzat", "boss"},
    "P08": {"police", "jail", "arrest", "fir", "warrant", "custody", "case"},
    "P09": {"idiot", "stupid", "fool", "nalayak", "besharam", "bewakoof", "pagal", "liar", "cheat", "fraud", "chor"},
    "P12": {"waive", "waived", "discount", "maaf", "settled", "write off", "no need to pay"},
}
BASELINE = ["P05", *BASELINE_WORDS]
_WORD = re.compile(r"\w+")


def baseline_flags(text: str) -> set[str]:
    """Whole-word keyword match (like a word-boundary regex per keyword), but one tokenisation pass instead of one regex per policy)."""
    toks = _WORD.findall(text.lower())
    words = set(toks)
    joined = " " + " ".join(toks) + " "
    out = {pid for pid, kws in BASELINE_WORDS.items()
           if any((k in words) if " " not in k else (f" {k} " in joined) for k in kws)}
    if _BASELINE_PII.search(text):
        out.add("P05")
    return out


def load_labels(path: Path) -> tuple[dict[str, set[str]], set[str], dict[str, str]]:
    expected: dict[str, set[str]] = {}
    dlq: set[str] = set()
    agent: dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["expect"] == "dlq":
                dlq.add(row["call_id"])
            else:
                expected[row["call_id"]] = set(row["violations"])
                agent[row["call_id"]] = row["agent_id"]
    return expected, dlq, agent


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": _r(p), "recall": _r(r), "f1": _r(f)}


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def score(pred: dict[str, set[str]], truth: dict[str, set[str]], policies: list[str]) -> dict:
    per = {}
    TP = FP = FN = 0
    for pid in policies:
        tp = sum(1 for c, t in truth.items() if pid in t and pid in pred.get(c, set()))
        fp = sum(1 for c, t in truth.items() if pid not in t and pid in pred.get(c, set()))
        fn = sum(1 for c, t in truth.items() if pid in t and pid not in pred.get(c, set()))
        per[pid] = prf(tp, fp, fn)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    macro_f1 = [v["f1"] for v in per.values() if v["f1"] is not None]
    clean = [c for c, t in truth.items() if not t]
    false_alarm = sum(1 for c in clean if pred.get(c))
    violating = [c for c, t in truth.items() if t]
    call_caught = sum(1 for c in violating if pred.get(c))
    return {"per_policy": per, "micro": prf(TP, FP, FN),
            "macro_f1": _r(statistics.mean(macro_f1)) if macro_f1 else None,
            "clean_calls": len(clean), "clean_call_false_alarm_rate": _r(false_alarm / len(clean)) if clean else None,
            "violating_calls": len(violating), "violating_call_detection_rate": _r(call_caught / len(violating)) if violating else None}


def predictions_by_mode(results: list[AuditResult]) -> dict[str, dict[str, set[str]]]:
    out = {}
    for mode, tiers in TIER_MODES.items():
        out[mode] = {r.call_id: {v.policy_id for v in r.violations if v.tier in tiers} for r in results}
    return out


def baseline_predictions(calls_path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with calls_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
                cid = rec["call_id"]
                text = " ".join(t["text"] for t in rec["turns"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            out[cid] = baseline_flags(text)
    return out


def runtime_invariants(results: list[AuditResult], dlq_items_ids: list[str | None], truth: dict[str, set[str]],
                       expected_dlq: set[str], write_stats) -> dict:
    audited = [r.call_id for r in results]
    checks = {
        "every_valid_call_audited_exactly_once": sorted(audited) == sorted(truth.keys()),
        "no_dlq_record_was_audited": not (set(audited) & expected_dlq),
        # A truncated record has no parseable call_id, so the check compares counts plus identifiable ids.
        "every_malformed_record_in_dlq": len(dlq_items_ids) == len(expected_dlq)
        and {c for c in dlq_items_ids if c} <= expected_dlq,
        "clean_verdict_implies_no_violation_and_no_error": all(
            not (r.verdict == "CLEAN" and (r.violations or r.errors)) for r in results),
        "violation_verdict_implies_evidence": all(
            r.verdict != "VIOLATION" or all(v.evidence for v in r.violations) for r in results),
        "duplicates_did_not_create_rows": write_stats.inserted == len(results),
        "no_raw_aadhaar_in_evidence": not any(
            re.search(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)", v.evidence) for r in results for v in r.violations),
    }
    return {"all_passed": all(checks.values()), "checks": checks}


def agent_regression(results: list[AuditResult], agent_of: dict[str, str]) -> list[dict]:
    calls: dict[str, int] = defaultdict(int)
    viol: dict[str, int] = defaultdict(int)
    for r in results:
        calls[r.agent_id] += 1
        viol[r.agent_id] += r.verdict == "VIOLATION"
    rates = {a: viol[a] / calls[a] for a in calls}
    med = statistics.median(rates.values()) if rates else 0
    rows = []
    for a in sorted(calls):
        n, k = calls[a], viol[a]
        p = rates[a]
        se = (med * (1 - med) / n) ** 0.5 if n else 1
        z = (p - med) / se if se else 0.0
        rows.append({"agent_id": a, "calls": n, "violating_calls": k, "violation_rate": round(p, 4),
                     "z_vs_median": round(z, 2), "flag_regression": z > 4})
    return rows


def latency_benchmark(calls_path: Path, model: SemanticClassifier, pack: PolicyPack, n: int = 1000) -> dict:
    """Single-call (API-style) latency: parse -> detectors -> ML -> offline judge -> verdict."""
    judge = JudgeStage(OfflineJudge(), 10**9, pack.version)
    samples: list[float] = []
    with calls_path.open(encoding="utf-8") as fh:
        for line in fh:
            if len(samples) >= n:
                break
            t0 = time.perf_counter_ns()
            parsed = parse_line(0, line.strip())
            if isinstance(parsed, DLQItem):
                continue
            s1 = audit_records([parsed], model, pack)[0]
            finalize(s1, judge, None, pack)
            samples.append((time.perf_counter_ns() - t0) / 1e6)
    arr = np.array(samples)
    return {"n": len(samples), "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3), "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "max_ms": round(float(arr.max()), 3)}


def environment() -> dict:
    import os

    return {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "machine": platform.machine()}
