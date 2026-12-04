"""Command-line entry points.

    python -m voiceguard demo  --calls 100000      # train -> generate -> audit -> evaluate -> report
    python -m voiceguard train --out artifacts/model.npz
    python -m voiceguard generate --calls 100000 --seed 2026 --out data/
    python -m voiceguard audit --input data/calls.jsonl --db out/audit.db
    python -m voiceguard serve --db out/audit.db --port 8000
    python -m voiceguard schema > schemas/call_record.schema.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

log = logging.getLogger("voiceguard")


def _cmd_train(a: argparse.Namespace) -> int:
    from voiceguard.ml.train import train_model

    print(json.dumps(train_model(a.out, seed=a.seed), indent=2))
    return 0


def _cmd_generate(a: argparse.Namespace) -> int:
    from voiceguard.synth.generator import write_dataset

    out = Path(a.out)
    summary = write_dataset(a.calls, a.seed, out / "calls.jsonl", out / "labels.jsonl", family=a.family)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_audit(a: argparse.Namespace) -> int:
    from voiceguard.pipeline import run_batch

    report, results, _ = run_batch(a.input, a.db, a.model, a.policy, workers=a.workers, judge_provider=a.judge)
    out = asdict(report)
    out["calls_per_second"] = round(report.calls_per_second, 1)
    print(json.dumps(out, indent=2, default=str))
    return 0


def _cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    from voiceguard.api.app import create_app

    app = create_app(db_path=a.db, model_path=a.model, pack_path=a.policy)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


def _cmd_schema(_: argparse.Namespace) -> int:
    from voiceguard.models import CallRecord

    print(json.dumps(CallRecord.model_json_schema(), indent=2))
    return 0


def _cmd_demo(a: argparse.Namespace) -> int:
    from voiceguard import eval as ev
    from voiceguard.config import load_pack
    from voiceguard.ml.classifier import SemanticClassifier
    from voiceguard.ml.train import evaluate_calibration, train_model
    from voiceguard.pipeline import run_batch
    from voiceguard.synth.generator import write_dataset

    t_all = time.perf_counter()
    work = Path(a.workdir)
    data, reports = work / "data", Path(a.reports)
    model_path = work / "artifacts" / "model.npz"
    db = work / "out" / "audit.db"
    if db.exists():
        db.unlink()  # fresh run; replay semantics are exercised by the test suite
    for side in ("-wal", "-shm"):
        Path(str(db) + side).unlink(missing_ok=True)

    def step(msg: str) -> None:
        print(f"[{time.perf_counter() - t_all:6.1f}s] {msg}", flush=True)

    # Training and test-data generation are independent, so they overlap (train in a child process).
    from concurrent.futures import ProcessPoolExecutor

    step("1/5 training semantic classifier on family-A grammar (background)")
    with ProcessPoolExecutor(max_workers=1) as bg:
        training = bg.submit(train_model, model_path, seed=a.seed_train)
        step(f"2/5 generating {a.calls:,} held-out calls (family {a.family}, seed {a.seed})")
        t = time.perf_counter()
        gen = write_dataset(a.calls, a.seed, data / "calls.jsonl", data / "labels.jsonl", family=a.family)
        gen_s = time.perf_counter() - t
        step(f"    {gen} in {gen_s:.1f}s")
        train_info = training.result()
    step(f"    classifier trained in {train_info['fit_seconds']}s")
    step(f"3/5 auditing with {a.workers or 'auto'} workers")
    report, results, dlq = run_batch(data / "calls.jsonl", db, model_path, a.policy, workers=a.workers)
    step(f"    {report.unique_calls:,} calls audited, {report.calls_per_second:,.0f} calls/s "
         f"(stage1 {report.timings_s['stage1_parallel']:.1f}s, judge+fusion {report.timings_s['judge_fusion']:.1f}s, "
         f"persist {report.timings_s['persist']:.1f}s)")

    step("4/5 evaluating against ground truth")
    pack = load_pack(a.policy)
    truth, exp_dlq, agent_of = ev.load_labels(data / "labels.jsonl")
    preds = ev.predictions_by_mode(results)
    all_policies = sorted(pack.policies)
    scores = {mode: ev.score(p, truth, all_policies) for mode, p in preds.items()}
    base_pols = sorted(ev.BASELINE)
    baseline = {"naive_keyword": ev.score(ev.baseline_predictions(data / "calls.jsonl"), truth, base_pols),
                "voiceguard_full": ev.score(preds["full"], truth, base_pols)}
    invariants = ev.runtime_invariants(results, [d.call_id for d in dlq], truth, exp_dlq, report.write)
    agents = ev.agent_regression(results, agent_of)
    model = SemanticClassifier.load(model_path)
    calibration = evaluate_calibration(model, family=a.family)
    latency = ev.latency_benchmark(data / "calls.jsonl", model, pack, n=a.latency_samples)
    verdicts: dict[str, int] = {}
    for r in results:
        verdicts[r.verdict] = verdicts.get(r.verdict, 0) + 1

    step("5/5 writing reports")
    bench = {
        "environment": {**ev.environment(), "workers": report.workers, "judge": report.judge_provider,
                        "policy_pack_version": pack.version, "seed_test": a.seed, "seed_train": a.seed_train},
        "dataset": {**gen, "train_family": "A (grammar + templates)",
                    "test_family": {"C": "C (frozen test set, never tuned on)", "B": "B (dev set, used for error analysis)"}[a.family]},
        "throughput": {"calls": report.unique_calls, "calls_per_second": round(report.calls_per_second, 1),
                       "timings_s": {k: round(v, 2) for k, v in report.timings_s.items()},
                       "generation_s": round(gen_s, 2), "train_s": train_info["fit_seconds"]},
        "single_call_latency": latency,
        "pipeline": {"dlq": report.dlq, "in_batch_duplicates": report.in_batch_duplicates,
                     "idempotent_replays": report.write.idempotent_replays, "conflicts": report.write.conflicts,
                     "escalations": report.escalations, "judge_calls": report.judge_calls,
                     "judge_cache_hits": report.judge_cache_hits, "judge_over_budget": report.judge_over_budget,
                     "escalation_rate_per_call": round(report.escalations / max(report.unique_calls, 1), 4),
                     "verdicts": verdicts, "digest": report.digest},
        "invariants": invariants,
        "quality": scores,
        "baseline_comparison": baseline,
        "agent_regression": agents,
        "classifier_calibration_heldout": {k: {kk: vv for kk, vv in v.items()} for k, v in calibration.items()},
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "benchmark.json").write_text(json.dumps(bench, indent=2))
    (reports / "benchmark.md").write_text(render_markdown(bench), encoding="utf-8")
    print()
    print(render_summary(bench))
    step(f"done. Reports: {reports / 'benchmark.md'} | dashboard: make serve")
    return 0 if invariants["all_passed"] else 2


def _fmt(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def render_summary(b: dict) -> str:
    q = b["quality"]
    lines = ["=" * 78, f"VOICEGUARD BENCHMARK (test set: {b['dataset']['test_family']})", "=" * 78]
    lines.append(f"calls={b['throughput']['calls']:,}  throughput={b['throughput']['calls_per_second']:,} calls/s  "
                 f"p50={b['single_call_latency']['p50_ms']}ms p99={b['single_call_latency']['p99_ms']}ms")
    lines.append(f"invariants: {'ALL PASSED' if b['invariants']['all_passed'] else 'FAILED'}  "
                 f"dlq={b['pipeline']['dlq']} dupes={b['pipeline']['in_batch_duplicates']} "
                 f"judge_calls={b['pipeline']['judge_calls']}")
    lines.append("")
    lines.append(f"{'mode':<12} {'micro P':>8} {'micro R':>8} {'micro F1':>9} {'macro F1':>9} {'clean FA':>9}")
    for mode, s in q.items():
        m = s["micro"]
        lines.append(f"{mode:<12} {_fmt(m['precision']):>8} {_fmt(m['recall']):>8} {_fmt(m['f1']):>9} "
                     f"{_fmt(s['macro_f1']):>9} {_fmt(s['clean_call_false_alarm_rate']):>9}")
    lines.append("")
    lines.append(f"{'policy':<6} {'P':>6} {'R':>6} {'F1':>6} {'support':>8}")
    for pid, s in q["full"]["per_policy"].items():
        lines.append(f"{pid:<6} {_fmt(s['precision']):>6} {_fmt(s['recall']):>6} {_fmt(s['f1']):>6} {s['tp'] + s['fn']:>8}")
    bl = b["baseline_comparison"]
    lines.append("")
    lines.append(f"content policies vs naive keyword grep: F1 {_fmt(bl['naive_keyword']['micro']['f1'])} -> "
                 f"{_fmt(bl['voiceguard_full']['micro']['f1'])}")
    flagged = [r["agent_id"] for r in b["agent_regression"] if r["flag_regression"]]
    lines.append(f"agent regression flags: {flagged or 'none'}")
    return "\n".join(lines)


def render_markdown(b: dict) -> str:
    env = b["environment"]
    out = ["# VoiceGuard benchmark report", "",
           "_Generated by `make run`. Every number below is measured, not hand-entered._", "",
           "## Environment", "", "| key | value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in env.items()]
    out += ["", "## Dataset", "", "| key | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in b["dataset"].items()]
    t = b["throughput"]
    lat = b["single_call_latency"]
    out += ["", "## Throughput and latency", "",
            f"- Batch throughput: **{t['calls_per_second']:,} calls/s** over {t['calls']:,} calls "
            f"(stage timings: {t['timings_s']})",
            f"- Single-call latency (n={lat['n']}): p50 **{lat['p50_ms']} ms**, p95 {lat['p95_ms']} ms, p99 **{lat['p99_ms']} ms**",
            f"- Train {t['train_s']}s, generation {t['generation_s']}s, total wall {b['total_wall_s']}s", "",
            "## Runtime invariants", "", "| invariant | result |", "|---|---|"]
    out += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in b["invariants"]["checks"].items()]
    out += ["", "## Quality by ablation (call-level, all 15 policies)", "",
            "| mode | micro P | micro R | micro F1 | macro F1 | clean-call false-alarm rate |", "|---|---|---|---|---|---|"]
    for mode, s in b["quality"].items():
        m = s["micro"]
        out.append(f"| {mode} | {_fmt(m['precision'])} | {_fmt(m['recall'])} | {_fmt(m['f1'])} | {_fmt(s['macro_f1'])} | "
                   f"{_fmt(s['clean_call_false_alarm_rate'])} |")
    out += ["", "## Per-policy (full system)", "", "| policy | precision | recall | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|"]
    for pid, s in b["quality"]["full"]["per_policy"].items():
        out.append(f"| {pid} | {_fmt(s['precision'])} | {_fmt(s['recall'])} | {_fmt(s['f1'])} | {s['tp']} | {s['fp']} | {s['fn']} |")
    bl = b["baseline_comparison"]
    out += ["", "## Baseline: naive keyword grep vs VoiceGuard (content policies P05-P09, P12)", "",
            "| system | micro P | micro R | micro F1 |", "|---|---|---|---|"]
    for name, s in bl.items():
        m = s["micro"]
        out.append(f"| {name} | {_fmt(m['precision'])} | {_fmt(m['recall'])} | {_fmt(m['f1'])} |")
    out += ["", "## Agent-version regression detection", "", "| agent | calls | violating | rate | z vs median | flagged |",
            "|---|---|---|---|---|---|"]
    for r in b["agent_regression"]:
        out.append(f"| {r['agent_id']} | {r['calls']} | {r['violating_calls']} | {r['violation_rate']} | {r['z_vs_median']} | "
                   f"{'**YES**' if r['flag_regression'] else 'no'} |")
    out += ["", "## Classifier calibration on held-out phrasings (ML tier alone)", "",
            "| label | ECE | Brier | precision@0.5 | recall@0.5 |", "|---|---|---|---|---|"]
    for pid, c in b["classifier_calibration_heldout"].items():
        out.append(f"| {pid} | {c['ece']} | {c['brier']} | {c['precision@0.5']} | {c['recall@0.5']} |")
    p = b["pipeline"]
    out += ["", "## Pipeline counters", "", "| counter | value |", "|---|---|"] + \
           [f"| {k} | {v} |" for k, v in p.items() if k != "verdicts"] + [f"| verdicts | {p['verdicts']} |"]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=os.environ.get("VOICEGUARD_LOG", "WARNING"),
                        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)r}')
    p = argparse.ArgumentParser(prog="voiceguard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default=os.environ.get("VOICEGUARD_POLICY_PACK"), help="policy pack YAML")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("demo", help="end-to-end: train, generate, audit, evaluate")
    s.add_argument("--calls", type=int, default=100_000)
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--seed-train", type=int, default=11)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--workdir", default=".")
    s.add_argument("--reports", default="reports")
    s.add_argument("--latency-samples", type=int, default=500)
    s.add_argument("--family", choices=["B", "C"], default="C", help="C = frozen test set (default), B = dev set")
    s.set_defaults(fn=_cmd_demo)

    s = sub.add_parser("train")
    s.add_argument("--out", default="artifacts/model.npz")
    s.add_argument("--seed", type=int, default=11)
    s.set_defaults(fn=_cmd_train)

    s = sub.add_parser("generate")
    s.add_argument("--calls", type=int, default=10_000)
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--family", choices=["A", "B", "C"], default="C")
    s.add_argument("--out", default="data")
    s.set_defaults(fn=_cmd_generate)

    s = sub.add_parser("audit")
    s.add_argument("--input", required=True)
    s.add_argument("--db", default="out/audit.db")
    s.add_argument("--model", default="artifacts/model.npz")
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--judge", choices=["offline", "claude"], default=None)
    s.set_defaults(fn=_cmd_audit)

    s = sub.add_parser("serve")
    s.add_argument("--db", default="out/audit.db")
    s.add_argument("--model", default="artifacts/model.npz")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=_cmd_serve)

    s = sub.add_parser("schema")
    s.set_defaults(fn=_cmd_schema)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
