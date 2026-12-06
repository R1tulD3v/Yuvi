**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Ritul Kumar Dev
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BRS1370 | S4N0O2V7
**GitHub Repository Link:** https://github.com/R1tulD3v/Yuvi
**Target Commit Hash:** see submission form (final `main` commit)

## 1. Problem Definition
An AI collections agent places ~100k calls/day; each must comply with RBI recovery-agent rules, DPDP and the Aadhaar Act. Rules need metadata, dialogue state, cross-call state or semantic judgement. The auditor must be cheap, explain every verdict, and **never silently pass a call it could not check**.

## 2. Solution Approach with usecase
1. Transcripts arrive as batch JSONL or via `POST /v1/audits`.
2. Each call gets `CLEAN`, `VIOLATION` (policy, turn, evidence) or `NEEDS_REVIEW`.
3. Reviewers triage in the dashboard. A regressed agent version (yv-agent-v4, z=40) is flagged automatically.

Trade-offs:
- **Cascade, not LLM-per-call:** 10 of 15 policies are deterministic; a classifier settles confident semantic cases; only ambiguous or off-script turns escalate, and a cache cuts those to 0.11 judge calls per call (~9× cheaper than judging every call).
- **Fail closed:** a crash, judge outage, exhausted budget or low ASR confidence yields `NEEDS_REVIEW`, never `CLEAN`.

## 3. User Interface Design
Dashboard (vanilla JS, strict CSP): KPIs, policy/agent breakdowns, filterable violations, and call drill-down with redacted transcript and flagged turns. `textContent` only, so transcripts cannot inject script.

## 4. System Architecture & Technical Approach
Each policy is a predicate over a call: metadata (local time in the borrower's IANA zone, DST-correct), dialogue state machine (verify identity before disclosing debt), cross-call state (≤3 attempts per borrower per local day), or semantic intent (threats, false legal threats, abuse, unauthorised waivers).

1. **Stage 1** (pure, process pool): Pydantic validation → DLQ; one-pass normalisation with leetspeak folding; clause-scoped negation incl. Hinglish verb-final "nahi"; Verhoeff/Luhn-validated PII; hashed n-gram logistic regression (fixed memory, SHA-256-checked non-pickle artifact).
2. **Stage 2:** budgeted, cached judge: offline heuristic, or Claude with schema-constrained output and untrusted-transcript framing.
3. **Stage 3:** frequency cap. **Stage 4:** fusion to one record per (policy, turn) in SQLite WAL.

## 5. Invariants, Concurrency & Edge Conditions
These invariants are tested in `tests/test_invariants.py` and re-checked on every run:
- **Exactly-once:** a same-hash replay is idempotent; a different hash is logged as a conflict and the original is kept.
- **Conservation:** lines = audited + duplicates + DLQ.
- **Determinism:** parallel equals serial, and shuffled input gives the same decision digest.
- **Fail closed:** injected crashes and an exhausted budget never yield CLEAN.
- **Privacy:** no valid Aadhaar or card number is persisted.
- **No leakage:** dev and test sentences are absent from training data.

Adversarial cases: obfuscated insults ("1d10t"), negated threats, customer-side abuse, prompt injection, DST boundaries, third-party pickup, over-authority waivers, self-harm disclosures, truncated JSON, API auth/RBAC/rate limits/oversized bodies.

## 6. Empirical Benchmarks & Performance Metrics
Setup: frozen test family C, 99,800 calls, seed 2026; 16-core laptop, Python 3.11.9, offline judge.

| Mode | Micro P / R / F1 | Macro F1 | Clean false alarms |
|---|---|---|---|
| Rules only | 0.951 / 0.811 / 0.875 | 0.822 | 2.2% |
| Full | 0.915 / 0.855 / 0.884 | 0.853 | 3.1% |

- **Deterministic policies:** F1 1.00.
- **Semantic policies:** the weak spot. P07 scores 0.40, P08 0.40, P09 0.25 and P12 0.89. Novel phrasing needs the LLM judge.
- **Baseline:** naive keyword grep gets F1 0.44 on content policies, against our 0.68.
- **Speed:** 1,500 calls/s (2 workers), 2,750 (8); single-call p50 10.6 ms, p99 16 ms; 100k end-to-end in 1m45s.
- **Generalisation gap:** dev set B scores F1 0.996 vs 0.884 on test C; first contact with C gave 0.868 (`reports/TEST_SET_HISTORY.md`).

## 7. Trade-Off Analysis & Scalability Limits
- Feature hashing: constant memory, but collisions. Rules: auditable, ~1 ms/call, brittle on paraphrase (hence escalation). SQLite: zero-ops, single writer.

Bottlenecks at 10× scale and their fixes:
- **SQLite writer and in-process rate limiter:** move to day-partitioned Postgres, Redis token buckets and stateless replicas.
- **About 110k judge calls a day:** add a semantic cache, use the batch API, use tiered models.
- **P02 frequency cap:** needs a shared (borrower, local-day) counter.

## 8. AI Assistance Audit Log
Claude Code (Claude Opus 5.5) for design, code and tests; every change reviewed and re-tested.

- **Negation window off by one.** The AI wrote `post[1:4]` for "2 tokens after", so "jail **if you don't** pay" counted as negated. A unit test caught it, and the fix is `post[1:1+after]`.
- **PII false positives.** The Aadhaar regex matched 12 digits inside 16-digit references, and about 10% of those pass Verhoeff by chance. Fixed with digit-boundary lookarounds and a regression test.
- **Overfit classifier.** It was trained on 7 templates per label and had near-zero recall on new phrasing. Fixed with a compositional grammar and a frozen test family.
