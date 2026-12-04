"""Batch orchestration: JSONL in, audit store out.

    reader -> [process pool: parse + validate + detectors + ML]  (CPU-bound, embarrassingly parallel)
           -> dedupe by call_id (first occurrence wins)
           -> judge stage (central: global budget, cache)
           -> frequency stage (needs every attempt per borrower per local day)
           -> fusion -> one SQLite transaction

executor.map returns chunks in input order, so the run is deterministic whatever the worker count.
A test checks this (tests/test_invariants.py::test_parallel_equals_serial).
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from voiceguard.config import PolicyPack, load_pack
from voiceguard.detectors.stateful import frequency_violations
from voiceguard.engine import DLQItem, audit_records, finalize, parse_line, result_digest
from voiceguard.judge import JudgeStage, make_judge
from voiceguard.ml.classifier import SemanticClassifier
from voiceguard.models import AuditResult, CallRecord, Stage1Result
from voiceguard.store import AuditStore, WriteStats

_W_MODEL: SemanticClassifier | None = None
_W_PACK: PolicyPack | None = None


def _init_worker(model_path: str, pack_path: str | None) -> None:
    global _W_MODEL, _W_PACK
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _W_MODEL = SemanticClassifier.load(model_path)
    _W_PACK = load_pack(pack_path)


def _process_chunk(chunk: list[tuple[int, str]]) -> tuple[list[Stage1Result], list[DLQItem]]:
    assert _W_MODEL is not None and _W_PACK is not None
    return process_chunk(chunk, _W_MODEL, _W_PACK)


def process_chunk(chunk: list[tuple[int, str]], model: SemanticClassifier, pack: PolicyPack) -> tuple[list[Stage1Result], list[DLQItem]]:
    valid: list[tuple[CallRecord, str]] = []
    dlq: list[DLQItem] = []
    for line_no, line in chunk:
        parsed = parse_line(line_no, line)
        if isinstance(parsed, DLQItem):
            dlq.append(parsed)
        else:
            valid.append(parsed)
    return audit_records(valid, model, pack), dlq


def _chunks(path: Path, size: int) -> Iterator[list[tuple[int, str]]]:
    buf: list[tuple[int, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            buf.append((n, line))
            if len(buf) >= size:
                yield buf
                buf = []
    if buf:
        yield buf


@dataclass
class RunReport:
    input_lines: int = 0
    unique_calls: int = 0
    in_batch_duplicates: int = 0
    dlq: int = 0
    judge_provider: str = ""
    judge_calls: int = 0
    judge_cache_hits: int = 0
    judge_over_budget: int = 0
    escalations: int = 0
    write: WriteStats = field(default_factory=WriteStats)
    timings_s: dict[str, float] = field(default_factory=dict)
    digest: str = ""
    workers: int = 1

    @property
    def calls_per_second(self) -> float:
        total = sum(self.timings_s.values()) or 1e-9
        return self.unique_calls / total


def run_batch(input_path: str | Path, db_path: str | Path, model_path: str | Path, pack_path: str | None = None,
              workers: int | None = None, chunk_size: int = 1000, judge_provider: str | None = None
              ) -> tuple[RunReport, list[AuditResult], list[DLQItem]]:
    pack = load_pack(pack_path)
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    report = RunReport(workers=workers)
    path = Path(input_path)

    # ---------------- stage 1
    t0 = time.perf_counter()
    stage1: list[Stage1Result] = []
    dlq: list[DLQItem] = []
    if workers == 1:
        model = SemanticClassifier.load(model_path)
        for chunk in _chunks(path, chunk_size):
            report.input_lines += len(chunk)
            r, d = process_chunk(chunk, model, pack)
            stage1 += r
            dlq += d
    else:
        chunks = list(_chunks(path, chunk_size))
        report.input_lines = sum(len(c) for c in chunks)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(str(model_path), pack_path)) as ex:
            for r, d in ex.map(_process_chunk, chunks):
                stage1 += r
                dlq += d
    report.timings_s["stage1_parallel"] = time.perf_counter() - t0

    # ---------------- dedupe (first occurrence wins; later copies still go to the store, which logs replay/conflict)
    seen: set[str] = set()
    unique: list[Stage1Result] = []
    dupes: list[Stage1Result] = []
    for s in stage1:
        (dupes if s.call_id in seen else unique).append(s)
        seen.add(s.call_id)
    report.unique_calls = len(unique)
    report.in_batch_duplicates = len(dupes)
    report.dlq = len(dlq)

    # ---------------- judge + frequency + fusion
    t1 = time.perf_counter()
    if judge_provider:
        from dataclasses import replace
        jcfg = replace(pack.judge, provider=judge_provider)
    else:
        jcfg = pack.judge
    judge = JudgeStage(make_judge(jcfg), jcfg.max_escalations_per_run, pack.version)
    report.judge_provider = judge.judge.name
    freq = frequency_violations(unique, pack)
    results = [finalize(s, judge, freq.get(s.call_id), pack) for s in unique]
    dup_results = [finalize(s, judge, freq.get(s.call_id), pack) for s in dupes]
    report.escalations = sum(len(s.escalations) for s in unique)
    report.judge_calls = judge.calls
    report.judge_cache_hits = judge.cache_hits
    report.judge_over_budget = judge.over_budget
    report.timings_s["judge_fusion"] = time.perf_counter() - t1

    # ---------------- persist
    t2 = time.perf_counter()
    store = AuditStore(db_path)
    try:
        report.write = store.write(results + dup_results, dlq)
    finally:
        store.close()
    report.timings_s["persist"] = time.perf_counter() - t2
    report.digest = result_digest(results)
    return report, results, dlq
