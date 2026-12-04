"""Train and calibrate the semantic classifier on family-A templates only.

The held-out family-B phrasings are never seen here. evaluate_calibration() reports how well the
calibrated probabilities hold up on family B, the out-of-distribution check.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from voiceguard.ml.classifier import LABELS, SemanticClassifier
from voiceguard.synth.generator import compliant_agent_corpus, turn_dataset


def train_model(out_path: str | Path, n_train: int = 24000, n_val: int = 6000, seed: int = 11) -> dict:
    t0 = time.perf_counter()
    X, Y = turn_dataset(n_train, seed=seed, family="A")
    Xv, Yv = turn_dataset(n_val, seed=seed + 1, family="A")
    model = SemanticClassifier.fit(X, np.array(Y), Xv, np.array(Yv), seed=seed)
    model.fit_script_coverage(compliant_agent_corpus(seed=seed + 2))
    fit_s = time.perf_counter() - t0
    model.save(out_path, extra_meta={"train_family": "A", "n_train": n_train, "n_val": n_val, "seed": seed})
    return {"fit_seconds": round(fit_s, 2), "n_train": n_train, "n_val": n_val, "path": str(out_path)}


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if not mask.any():
            continue
        conf, acc = float(p[mask].mean()), float(y[mask].mean())
        ece += mask.mean() * abs(conf - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()), "mean_p": round(conf, 3), "frac_pos": round(acc, 3)})
    return float(ece), table


def evaluate_calibration(model: SemanticClassifier, n: int = 6000, seed: int = 99, family: str = "B") -> dict:
    X, Y = turn_dataset(n, seed=seed, family=family)
    Y = np.array(Y)
    P = model.predict_proba(X)
    out = {}
    for k, pid in enumerate(LABELS):
        p, y = P[:, k], Y[:, k]
        ece, table = expected_calibration_error(p, y)
        pred = p >= 0.5
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        brier = float(np.mean((p - y) ** 2))
        out[pid] = {"ece": round(ece, 4), "brier": round(brier, 4),
                    "precision@0.5": round(tp / (tp + fp), 4) if tp + fp else None,
                    "recall@0.5": round(tp / (tp + fn), 4) if tp + fn else None,
                    "reliability": table}
    return out
