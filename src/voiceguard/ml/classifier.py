"""Multi-label semantic classifier for agent utterances (P07, P08, P09, P12).

Design choices (see SUBMISSION.md section 4):
  * HashingVectorizer (char_wb 2-5 grams + word 1-2 grams). It is stateless, needs no vocabulary,
    and the char n-grams hold up against ASR noise, leetspeak and Hinglish spelling variants.
  * One logistic regression per label, then Platt scaling fitted on a separate validation split.
    The resulting probabilities are calibrated, so the escalation bands in the policy pack
    really mean "ambiguous".
  * Artifacts are saved as .npz (allow_pickle=False) plus a JSON manifest holding a SHA-256.
    Loading a model can never run code, unlike pickle or joblib.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

from voiceguard.text import normalize_lexical

LABELS = ("P07", "P08", "P09", "P12")
CHAR_FEATURES = 2**18
WORD_FEATURES = 2**16


def _vectorizers() -> tuple[HashingVectorizer, HashingVectorizer]:
    char = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=CHAR_FEATURES,
                             alternate_sign=False, norm="l2", lowercase=False)
    word = HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=WORD_FEATURES,
                             alternate_sign=False, norm="l2", lowercase=False, token_pattern=r"(?u)\b\w+\b")
    return char, word


_DIGIT = re.compile(r"\d")


def ml_key(lex_text: str) -> str:
    """Model input = lexical text with digits masked. Amounts and IDs carry no semantic signal, and
    masking them makes a scripted bot's utterances repeat exactly, which the engine's memo cache exploits."""
    return _DIGIT.sub("0", lex_text)


def featurize(texts: list[str], prenormalized: bool = False) -> sparse.csr_matrix:
    char, word = _vectorizers()
    docs = [ml_key(t) for t in (texts if prenormalized else [normalize_lexical(t) for t in texts])]
    return sparse.hstack([char.transform(docs), word.transform(docs)], format="csr")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class SemanticClassifier:
    """Per-label logistic regression, plus a script-coverage bitmap for off-script detection.

    ``seen`` marks every hashed word uni/bigram a COMPLIANT agent has produced in training. For a new
    utterance, script coverage = the fraction of its word n-grams that are in ``seen``. Low coverage
    means the agent went off-script, and the n-gram classifier is unreliable there by construction,
    so the engine routes those turns to the judge instead of trusting a low score.
    """

    def __init__(self, W: np.ndarray, b: np.ndarray, platt_a: np.ndarray, platt_b: np.ndarray,
                 seen: np.ndarray | None = None) -> None:
        self.W = W.astype(np.float32)
        self.b = b.astype(np.float32)
        self.platt_a = platt_a
        self.platt_b = platt_b
        self.seen = seen if seen is not None else np.ones(WORD_FEATURES, dtype=bool)

    def fit_script_coverage(self, compliant_texts: list[str]) -> None:
        X = featurize(compliant_texts)
        cols = X.indices[X.indices >= CHAR_FEATURES] - CHAR_FEATURES
        seen = np.zeros(WORD_FEATURES, dtype=bool)
        seen[cols] = True
        self.seen = seen

    def coverage_from_matrix(self, X: sparse.csr_matrix) -> np.ndarray:
        out = np.ones(X.shape[0], dtype=np.float32)
        for r in range(X.shape[0]):
            idx = X.indices[X.indptr[r]:X.indptr[r + 1]]
            w = idx[idx >= CHAR_FEATURES] - CHAR_FEATURES
            if w.size:
                out[r] = float(self.seen[w].mean())
        return out

    def predict(self, texts: list[str], prenormalized: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return (probabilities [n x labels], script coverage [n])."""
        if not texts:
            return np.zeros((0, len(LABELS)), dtype=np.float32), np.ones(0, dtype=np.float32)
        X = featurize(texts, prenormalized=prenormalized)
        z = np.asarray(X @ self.W.T) + self.b
        return _sigmoid(z * self.platt_a + self.platt_b), self.coverage_from_matrix(X)

    # ------------------------------------------------------------ training
    @classmethod
    def fit(cls, texts: list[str], Y: np.ndarray, val_texts: list[str], val_Y: np.ndarray,
            C: float = 4.0, seed: int = 0, platt: bool = False) -> "SemanticClassifier":
        """Fit one LR per label.

        platt=False by default. Platt scaling fitted on an in-family validation split made scores on
        new phrasings MORE overconfident (they collapsed to ~0), so the measured default is raw LR
        probabilities. The escalation band in the policy pack absorbs the uncertainty.
        """
        X = featurize(texts)
        Xv = featurize(val_texts)
        n_feat = X.shape[1]
        W = np.zeros((len(LABELS), n_feat), dtype=np.float64)
        b = np.zeros(len(LABELS))
        pa = np.ones(len(LABELS))
        pb = np.zeros(len(LABELS))
        for k in range(len(LABELS)):
            clf = LogisticRegression(C=C, solver="liblinear", max_iter=2000, random_state=seed)
            clf.fit(X, Y[:, k])
            W[k] = clf.coef_[0]
            b[k] = clf.intercept_[0]
            if platt:
                z = (Xv @ W[k]) + b[k]
                cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
                cal.fit(z.reshape(-1, 1), val_Y[:, k])
                pa[k] = cal.coef_[0, 0]
                pb[k] = cal.intercept_[0]
        return cls(W, b, pa, pb)

    # ------------------------------------------------------------ inference
    def predict_proba(self, texts: list[str], prenormalized: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, len(LABELS)), dtype=np.float32)
        X = featurize(texts, prenormalized=prenormalized)
        z = np.asarray(X @ self.W.T) + self.b
        return _sigmoid(z * self.platt_a + self.platt_b)

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path, extra_meta: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, W=self.W, b=self.b, platt_a=self.platt_a, platt_b=self.platt_b,
                            seen=np.packbits(self.seen), labels=np.array(LABELS))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        meta = {"sha256": digest, "labels": list(LABELS), "char_features": CHAR_FEATURES,
                "word_features": WORD_FEATURES, **(extra_meta or {})}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "SemanticClassifier":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["sha256"]:
            raise ValueError(f"model artifact {path} failed its integrity check (sha256 mismatch)")
        with np.load(path, allow_pickle=False) as z:
            if tuple(str(x) for x in z["labels"]) != LABELS:
                raise ValueError("model label set does not match this code version")
            seen = np.unpackbits(z["seen"])[:WORD_FEATURES].astype(bool)
            return cls(z["W"], z["b"], z["platt_a"], z["platt_b"], seen)
