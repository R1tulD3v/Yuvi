# Project Upgrade Strategy: VoiceGuard (Yubi Campus Challenge, Problem 4)

**One line: why this project becomes stronger.** VoiceGuard already proves *correct, fail-closed, reproducible*
auditing at 100k calls in under 2 minutes. The upgrades below make its weakest component, semantic detection
on unseen phrasing (F1 0.25–0.40 on three policies), measurably better and defensible under live questioning,
without trading away any invariant.

Labels used throughout:

- **FACT** is verified from the code, tests or a measured run in this repo.
- **INFERENCE** is my reasoning from those facts.
- **RECOMMENDATION** is proposed work.

---

## 0. Compact version (read this if nothing else)

| # | Upgrade | Fixes | Effort | Grading pillar hit | Do before deadline? |
|---|---|---|---|---|---|
| 1 | Build and run the Docker image on a real Docker host | Untested one-command path (FACT: Docker not installed on the build laptop) | 30 min | Mandate #1 & #2 (instant-fail risk) | **Yes, first** |
| 2 | Commit, push, freeze SHA; fill SUBMISSION header | No commit exists yet | 15 min | Mandate #5 | **Yes** |
| 3 | Paid Claude-judge evaluation on a 1–2k sample of C escalations | Semantic F1 0.25–0.40 with the offline judge | 1–2 h, about $10–20 | Performance & quant depth (20%) | Yes, if the user approves spend |
| 4 | Fresh test family D (never looked at) + bootstrap CIs on every F1 | C has been scored 3 times (contaminated); no error bars | 2–3 h | Quant depth, defense | Yes |
| 5 | Defense rehearsal pack: 10 likely questions with code pointers | Defense is 20% | 1–2 h | Defense | Yes |
| 6 | Streaming ingestion (bounded memory) instead of `list(chunks)` | Whole input held in memory | 2 h | Scalability answer at 10× | Optional |
| 7 | Postgres store + Redis rate limit behind interfaces | Single-writer SQLite, in-process limiter | 1 day | 10× story | After deadline |
| 8 | Real ASR-noise model + speech-level features (barge-in, tone) | Text-only view of a voice product | Days | Product depth | After deadline |

---

## 1. Current project DNA analysis (by layer, with maturity)

Maturity scale:

| Level | Meaning |
|---|---|
| L1 | Prototype |
| L2 | Works, with tests |
| L3 | Hardened: invariants, adversarial tests, measured |
| L4 | Production-grade: observability, scale-out, operational runbooks |

| Layer | What exists | Maturity | Evidence |
|---|---|---|---|
| Input contract | Strict Pydantic `CallRecord` (extra=forbid, tz-aware timestamps, valid IANA zone, ordered turns, size caps); JSON Schema exported | **L3** | FACT: `models.py`, `schemas/call_record.schema.json`, `test_malformed_lines_go_to_dlq`, API 422 tests |
| Text normalisation | NFKC, leetspeak and in-word separator folding, repeat collapse, number-safe clause split, memoised | **L3** | FACT: `text.py`, `test_lexical_folds_evasions`, amount-format tests |
| Negation | Clause-scoped window (4 before / 2 after), Hindi verb-final tail rule, conditional exception, negative-subject rule | **L2–L3** | FACT: unit tests. INFERENCE: still a heuristic; sarcasm and double negation are not handled |
| Deterministic detectors (P01, P03–P06, P10, P11, P13–P15) | Metadata, state machines, checksum PII, amount-vs-ledger | **L3** | FACT: F1 1.00 on frozen test C (100k). INFERENCE: partly because generator and detectors share a mental model (see §2) |
| Stateful policy (P02) | Per-borrower, per-local-day count in batch and via store in API | **L3** | FACT: `test_frequency_cap_counts_per_local_day`, API equivalent |
| Semantic ML (P07, P08, P09, P12) | Hashed char+word n-gram LR, trained on a compositional grammar, script-coverage off-script detector | **L2** | FACT: test-C F1 of P07 0.40, P08 0.40, P09 0.25, P12 0.89; ECE reported; recall at p≥0.5 low for P07/P08 |
| Judge | Budgeted, cached, fail-closed; offline heuristic or Claude (structured output) | **L2** | FACT: the offline judge produced all reported numbers. The Claude path has **never been run against real API traffic** in this repo (no spend approved) |
| Fusion & verdict | Precedence dedup, NEEDS_REVIEW on errors, unresolved escalations, low ASR | **L3** | FACT: fail-closed invariant tests |
| Persistence | SQLite WAL, single transaction per batch, exactly-once by (call_id, hash), conflicts table, DLQ | **L3** for a single node | FACT: idempotent re-run test. INFERENCE: L1 for multi-node |
| Batch pipeline | Process pool, ordered map, deterministic digest | **L3** | FACT: parallel==serial and order-invariance tests; 2,750 calls/s at 8 workers |
| API | API-key RBAC (hashed keys, constant-time compare), token bucket, body limit, CSP and security headers, Prometheus metrics, idempotent POST | **L3** | FACT: 15 API tests |
| Dashboard | Vanilla JS, textContent only, CSP-compatible | **L2** | FACT: test asserts no innerHTML. INFERENCE: never exercised in a browser in this session |
| Evaluation | P/R/F1 per policy, ablations, naive baseline, runtime invariants, agent regression z-score, latency, calibration | **L3** | FACT: `reports/benchmark.json`. Gap: no confidence intervals |
| Data | Synthetic families A (train) / B (dev) / C (frozen test); malformed, duplicates, DST, Hinglish, ASR noise | **L2** | FACT: leakage test. INFERENCE: synthetic-only is the largest validity threat |
| Packaging | Pinned closure lockfiles, Dockerfile (non-root), Makefile | **L2** | FACT: lock closure computed from installed metadata. **FACT: Docker image never built** (no Docker on this machine) |
| Docs | README, SUBMISSION (788 words), test-set history | **L3** | FACT: files present |

**INFERENCE (overall):** this is an L3 single-node system with an L2 semantic core. The engineering is ahead of
the ML. That ordering is right for a compliance product, because a wrong CLEAN is worse than a slow one. But
reviewers will probe the semantic numbers.

---

## 2. Missing pieces (brutally honest)

1. **The one-command path is unverified.**
   - FACT: Docker is not installed on the build machine, so `docker build` has never run.
   - INFERENCE: the most likely failures are `pip check` complaining about something the closure missed, or a
     wheel missing for `python:3.11.9-slim` on the grader's architecture (arm64 Macs). Both are instant-fail
     under mandate #2.
2. **No git commit exists.**
   - FACT: `git status` shows everything untracked except one staged file. No SHA means no submission.
3. **The semantic numbers rest on a heuristic judge.**
   - FACT: the "full" mode uses `OfflineJudge`, a regex heuristic.
   - INFERENCE: the architecture's central claim ("escalate ambiguity to an LLM") is not empirically backed in
     this repo yet.
4. **Test set C is contaminated.**
   - FACT: scored 3 times (see `reports/TEST_SET_HISTORY.md`).
   - INFERENCE: the gap from 0.868 to 0.884 is partly selection, not just generic improvement.
5. **No uncertainty on any metric.**
   - FACT: point estimates only.
   - INFERENCE: with 2.7k positives per semantic policy, the 95% CI on F1 is about ±0.02. That matters when
     comparing ablations whose difference is 0.001 (rules+ml 0.883 vs full 0.884).
6. **Deterministic F1 = 1.00 is partly circular.**
   - INFERENCE: the same author wrote the generator and the detectors. Perfect scores show internal consistency,
     not real-world recall.
   - Real transcripts will contain disclosure phrasings and amount formats the generator never produces.
7. **Text-only modelling of a voice product.** No timing signals (barge-in, talk-over, silence), no prosody, and
   ASR noise is synthetic substitution rather than a learned confusion model.
8. **Single-node state.** SQLite single writer, in-process rate limiter, an in-memory judge cache that is lost on
   restart, and an API audit lock that serialises requests per process.
9. **Batch input is fully materialised.**
   - FACT: `pipeline.run_batch` does `chunks = list(_chunks(...))` for the parallel path.
   - INFERENCE: at 10× (1M calls, about 2–3 GB of JSONL) this risks memory pressure.
10. **No policy-pack migration story.**
    - FACT: the pack version is stamped on each verdict.
    - Missing: re-audit tooling when the pack changes, and a diff report of verdict changes between versions.
11. **Dashboard never browser-tested.** FACT: covered only by static assertions.

---

## 3. Best upgrade ideas (detailed)

Each idea lists: problem, change, files, effort, risk, measurable success criterion, and interview value.

### U1. Verify the one-command build on a real Docker host
- **Problem (FACT):** unbuilt Dockerfile. Mandate #2 says environment failure means instant failure.
- **Change (RECOMMENDATION):**
  - Run `docker build -t voiceguard . && docker run --rm voiceguard` on any machine with Docker: a friend's
    laptop, a cloud VM, or GitHub Actions.
  - Also build with `--platform linux/arm64` if possible.
  - Add a minimal CI workflow (`.github/workflows/ci.yml`) that runs `pytest` and the Docker build. This makes
    the badge itself evidence.
- **Files:** `Dockerfile`, new CI YAML.
- **Effort:** 30–60 min. **Risk:** low. The only risk is discovering a breakage, which is the point.
- **Success:** a green CI run on the frozen SHA, and a wall time under 3 min logged in CI.
- **Interview value:** very high. "It's verified in CI on a clean machine" ends a whole line of questioning.

### U2. Freeze the submission
- **Change (RECOMMENDATION):**
  - `git add` everything except `.venv`, data and artifacts (already in `.gitignore`).
  - Commit, push to a public repo, and copy the SHA into the SUBMISSION header with name and roll number.
  - Make no pushes after 5 PM IST Sunday.
- **Effort:** 15 min. **Interview value:** none, but it is mandatory.

### U3. Real LLM-judge evaluation (the most valuable quantitative upgrade)
- **Problem (FACT):** the semantic F1s were produced with a heuristic judge.
- **Change (RECOMMENDATION):**
  - Run `--judge claude` on a stratified sample of family-C escalations: about 1,500 escalations, balanced
    across P07, P08, P09 and P12 positives and hard negatives.
  - Report P/R/F1 for offline vs Claude judge on the same sample, the cost per 1k calls, and judge latency
    p50/p95.
  - Keep `fallbacks="default"` and fail-closed behaviour; record any `None` (judge failure) rate.
- **Files:** a small `voiceguard judge-eval` CLI subcommand reusing `JudgeStage`; output to
  `reports/judge_eval.json`.
- **Effort:** 1–2 h.
- **Cost:** rough estimate of $10–20 at Opus pricing for about 1.5k short prompts. **Needs the user's explicit
  approval.**
- **Risk:**
  - Claude may disagree with synthetic labels when labels are debatable. Report that agreement honestly, because
    it is itself a finding about label quality.
  - Never send real borrower data. This data is synthetic.
- **Success:** a semantic macro-F1 lift with a CI that excludes zero, and a cost per 1k calls that is acceptable
  at about 0.11 judge calls per call.
- **Interview value:** very high. It turns the architecture's main claim into evidence.

### U4. Fresh untouched test family D and confidence intervals
- **Problem (FACT):** C was looked at 3 times, and there are no CIs.
- **Change (RECOMMENDATION):**
  1. Write about 8 new templates per semantic policy plus hard negatives, ideally having someone else write them.
     Freeze and commit them **before** the first run; the commit timestamp is the provenance.
  2. Score once.
  3. Add a bootstrap CI (1,000 resamples by call) to `eval.score`.
  4. Add a McNemar or paired-bootstrap test for "full vs rules+ml".
- **Files:** `synth/templates.py` (family D), `eval.py` (`bootstrap_ci`), `cli.py` (`--family D`), and a
  `TEST_SET_HISTORY.md` row.
- **Effort:** 2–3 h. **Risk:** low.
- **Success:** headline numbers reported as F1 ± CI on D. The ablation claim is stated as significant or not.
- **Interview value:** high. It shows statistical maturity, which a quant-heavy company like Yubi will value.

### U5. Semantic model upgrade path (measured, not assumed)
- **Problem (FACT):** n-gram LR recall on novel phrasing is low (P07 0.39, P09 0.17 recall on C).
- **Options (RECOMMENDATION, in order of cost):**
  - (a) Expand the grammar with paraphrase operators: passive voice, indirect threats ("it would be a shame
    if..."), honorific Hindi forms.
  - (b) A small multilingual sentence-embedding model (e.g. a MiniLM-class encoder) as an extra feature, run in
    stage 1. This costs about 5–15 ms per turn on CPU, which reduces throughput by about 5×.
  - (c) Distil judge decisions from U3 back into the classifier (active learning loop).
- **Success:** C/D recall on P07–P09 ≥ 0.6 at precision ≥ 0.8, with no loss of throughput beyond a stated budget.
- **Trade-off to state in the defense:** (b) buys recall with latency. The cascade means only uncertain turns
  need it, so it could also run only on escalations.
- **Effort:** (a) 2 h; (b) 1 day; (c) 1 day.

### U6. Streaming batch ingestion
- **Problem (FACT):** `list(_chunks(...))` materialises all input.
- **Change:** feed `executor.map` from a generator with a bounded in-flight window (for example `imap` with a
  semaphore). Write results to the store per chunk inside the transaction boundary. This needs care to keep
  exactly-once and digest determinism, and P02 must still see all attempts. Either do a two-pass frequency
  computation, or key frequency on a sorted (borrower, local day) index in the store.
- **Effort:** 2–4 h. **Risk:** medium, because it touches the invariants. The existing invariant tests are the
  safety net.
- **Success:** flat RSS while processing 1M lines; the same digest as the non-streaming path.

### U7. Scale-out persistence and limits
- **Change:**
  - Move `AuditStore` behind a protocol, with a Postgres implementation: tables partitioned by audit day,
    `INSERT ... ON CONFLICT DO NOTHING` plus hash compare for exactly-once.
  - Rate-limit with Redis token buckets.
  - Back the judge cache with Redis using a TTL plus the pack version in the key (already in `cache_key`).
- **Effort:** 1 day. **Interview value:** medium-high; it answers the "10×" question with code, not slides.

### U8. Policy-pack versioning tooling
- **Change:** a `voiceguard reaudit --since <date> --pack new.yaml` command that writes a verdict-diff report
  (which calls flip and why).
- **Effort:** 3 h. **Interview value:** medium. It shows product thinking, because compliance teams change rules.

### U9. Voice-native signals
- **Change:** extend `Turn` with optional `overlap_ms`, `interrupted_by`, and silence gaps. Add a P16 rule:
  "agent talks over the customer more than N times", a known harassment pattern. Model ASR confusions from a
  real Hindi/English confusion matrix instead of random substitution.
- **Effort:** days. **Interview value:** high for YuVerse specifically. INFERENCE: it is their product surface.

### U10. Browser smoke test of the dashboard
- **Change:** a Playwright test that loads `/`, enters a reviewer key, sees KPIs, opens a call drill-down, and
  checks that no console errors appear under the CSP.
- **Effort:** 1 h. **Success:** a CSP violation fails the test.

---

## 4. Priority ranking with scoring model

**Score = 0.35·Correctness + 0.25·Rigor + 0.20·Quant + 0.20·Defense** (matching the grading weights). Each axis is
rated 0–5, and the result is divided by effort in hours (log-damped): `priority = score / log2(1 + hours)`.

| Rank | Upgrade | Corr | Rigor | Quant | Def | Score | Hours | Priority |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | U1 Docker/CI verify | 5 | 5 | 1 | 3 | 3.80 | 0.75 | **4.71** |
| 2 | U2 Freeze SHA | 5 | 3 | 0 | 1 | 2.70 | 0.25 | **8.39** (mandatory, so always first in time) |
| 3 | U4 Family D + CIs | 3 | 4 | 5 | 4 | 3.85 | 2.5 | 2.13 |
| 4 | U3 Claude-judge eval | 2 | 3 | 5 | 5 | 3.45 | 1.5 | 2.61 |
| 5 | Defense pack (§8) | 0 | 1 | 1 | 5 | 1.45 | 1.5 | 1.10 |
| 6 | U10 Dashboard browser test | 2 | 4 | 0 | 2 | 2.10 | 1 | 2.10 |
| 7 | U6 Streaming ingestion | 3 | 4 | 3 | 3 | 3.25 | 3 | 1.63 |
| 8 | U5a Grammar paraphrases | 2 | 2 | 4 | 3 | 2.6 | 2 | 1.64 |
| 9 | U8 Re-audit tooling | 2 | 3 | 1 | 3 | 2.25 | 3 | 1.13 |
| 10 | U7 Postgres/Redis | 2 | 4 | 2 | 4 | 2.9 | 8 | 0.92 |
| 11 | U5b Embeddings | 2 | 2 | 4 | 3 | 2.6 | 8 | 0.82 |
| 12 | U9 Voice-native signals | 2 | 2 | 3 | 4 | 2.6 | 16 | 0.64 |

INFERENCE: U3 ranks above U4 per hour, but it depends on spend approval. If approval is not given, U4 is the
top quantitative upgrade.

---

## 5. Feature bundles

| Bundle | Contents | Story it tells |
|---|---|---|
| **A. "Ship-safe"** (today) | U1 + U2 + U10 | Nothing can fail at the gate |
| **B. "Numbers you can trust"** | U4 + U3 | Every metric has provenance, an untouched test set, CIs, and the LLM tier is measured |
| **C. "10× ready"** | U6 + U7 + U8 | The scalability section of SUBMISSION is backed by code |
| **D. "Voice-native"** | U9 + U5b | Built for YuVoice specifically, not generic text moderation |

---

## 6. Phase-wise roadmap

| Phase | When | Work | Exit criterion |
|---|---|---|---|
| 0 | Fri night (now) | U2 commit (draft), U1 on any Docker host | Green build + run under 3 min |
| 1 | Sat | U4 (family D + CIs); U3 if spend approved; U10 | Updated SUBMISSION §6 with CIs; TEST_SET_HISTORY row for D |
| 2 | Sun before 3 PM IST | Defense rehearsal; final full test + demo run; freeze SHA | SHA sent to coordinator with a 2 h buffer |
| 3 | Post-deadline (do not push to the submitted branch) | Bundles C and D on a separate branch | For the defense: "here is what I'd do next", shown live |

---

## 7. Security, testing and code-quality recommendations

**Security**
- FACT (already in place):
  - API keys stored as SHA-256 digests and compared in constant time.
  - No default credentials; RBAC; token bucket; body limit (now also rejects non-numeric Content-Length with
    400); CSP without `unsafe-inline`.
  - Redaction before storage; DLQ never echoes input; non-pickle model artifact with a hash check.
  - The LLM prompt treats the transcript as untrusted and uses a constrained output schema.
- RECOMMENDATIONS:
  - Add an `X-Request-ID` and audit log of who read which call (DPDP accountability).
  - Add key rotation (multiple active keys per role, already structurally supported).
  - Run `pip-audit` in CI.
  - Pin the base image by digest (`python:3.11.9-slim-bookworm@sha256:...`). The tag alone can move.
  - Rate-limit unauthenticated endpoints (`/metrics` is open; fine in-cluster, risky if exposed).
  - Add an encryption-at-rest note: SQLite has none, while Postgres plus disk encryption covers it in the U7 path.

**Testing**
- FACT: 83 tests covering unit, per-policy, Hypothesis property tests, pipeline invariants and API security.
- RECOMMENDATIONS:
  - **Metamorphic tests.** Paraphrase-invariance (a violation remains a violation under name, amount or lender
    substitution) and negation-flip (inserting "not" should flip a P08 verdict).
  - **A mutation-testing pass** (`mutmut`) on `text.py` and `detectors/` to prove the tests kill mutants,
    especially the negation-window bug class from the AI audit log.
  - **A load test of the API** (`locust`, about 200 rps) with the p99 recorded.
  - **A test that the Claude judge's failure path** (timeout or malformed output) yields NEEDS_REVIEW, using a
    stub client so no spend is needed.

**Code quality**
- RECOMMENDATIONS:
  - `ruff` + `mypy --strict` on `src/` in CI.
  - Split `cli.py`'s `_cmd_demo` (about 100 lines) into an orchestration function plus reporting.
  - Move magic numbers (negation window 4/2, the 45-char amount window, 2-turn escalation ack) into the policy
    pack, so they are versioned with the policies. Today they are code constants.

---

## 8. Interview value summary (defense prep)

The likely questions, each with the answer and its evidence:

1. **"Why not just send every call to an LLM?"**
   - Cost and latency.
   - FACT: escalations are 0.56 per call; the cache cuts them to 0.11 judge calls per call.
   - Determinism: rule verdicts are reproducible and auditable, which regulators need.
2. **"Your F1 is 1.00 on 10 policies. Isn't that suspicious?"**
   - Yes. It shows consistency between generator and detector, not real-world recall (§2.6).
   - Name the plan: an independent template author and real transcripts.
3. **"How do you know you didn't overfit to the test set?"**
   - `TEST_SET_HISTORY.md`, the leakage test, and first-contact F1 0.868.
   - The upgrade is family D (U4).
4. **"What happens if the judge is down?"**
   - `None` decision, then NEEDS_REVIEW. Tested by budget exhaustion; the judge cache never stores failures
     (`judge.py`, `JudgeStage.decide`).
5. **"Exactly-once with a retrying client?"**
   - The content hash decides: the same hash is a replay (200 + header); a different hash returns 409 plus a
     conflict row; the original is kept.
   - Code: `store.write` and `api/app.py`.
6. **"Walk me through the parallelism."**
   - A process pool (CPU-bound, GIL) with `executor.map` preserving order. Stateful stages run after a central
     barrier.
   - Determinism is proven by digest tests.
7. **"10×?"** The §7 SUBMISSION bottlenecks, plus U6 and U7.
8. **"How does negation work in Hinglish?"**
   - Verb-final "nahi" within the last 3 tokens, unless the clause is conditional ("agar ... nahi kiya").
   - Show the unit test.
9. **"Why hashing instead of TF-IDF?"** No vocabulary state (train and serve can't drift), fixed memory, and the
   artifact is pure arrays (no pickle RCE risk).
10. **"Show me an AI mistake you caught."** The negation off-by-one: show the test that caught it.

---

## 9. Final recommended next 5 upgrades

1. **U2, Commit and push** (15 min, mandatory). Placeholders in the SUBMISSION header need your name, roll number,
   URL and SHA.
2. **U1, Verify the Docker build and run on a real Docker host or CI** (≤1 h). This is the only remaining
   instant-fail risk.
3. **U4, Family D + bootstrap CIs** (2–3 h). This is the most credible quantitative improvement and needs no
   spend.
4. **U3, Claude-judge evaluation on about 1.5k escalations** (1–2 h, roughly $10–20, only with your approval).
5. **Defense rehearsal using §8** (1–2 h), out loud, with the code open.
