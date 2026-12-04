"""HTTP API and reviewer dashboard.

POST /v1/audits            (ingest)    audit one call synchronously; idempotent on (call_id, content hash)
GET  /v1/audits/{call_id}  (reviewer)  stored verdict + redacted transcript + evidence
GET  /v1/violations        (reviewer)  filterable, paginated
GET  /v1/stats             (reviewer)  aggregates for the dashboard
GET  /v1/policies          (reviewer)  the active policy pack
GET  /healthz /readyz      (open)      liveness / readiness
GET  /metrics              (open)      Prometheus text format; counters only, no PII
GET  /                     (open)      dashboard shell; it fetches data with the reviewer key
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from voiceguard import __version__
from voiceguard.api.security import SECURITY_HEADERS, Principal, TokenBucket, keyring_from_env, require
from voiceguard.config import load_pack
from voiceguard.detectors.stateful import make_frequency_violation
from voiceguard.engine import audit_records, finalize, record_hash
from voiceguard.judge import JudgeStage, make_judge
from voiceguard.ml.classifier import SemanticClassifier
from voiceguard.models import CallRecord, get_zone
from voiceguard.store import AuditStore

log = logging.getLogger("voiceguard.api")
STATIC = Path(__file__).parent / "static"
MAX_BODY_BYTES = 1_000_000
LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0)


class Metrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.verdicts: Counter[str] = Counter()
        self.violations: Counter[str] = Counter()
        self.http: Counter[tuple[str, int]] = Counter()
        self.latency_buckets = [0] * (len(LATENCY_BUCKETS) + 1)
        self.latency_sum = 0.0
        self.latency_count = 0
        self.replays = 0
        self.conflicts = 0

    def observe(self, seconds: float) -> None:
        with self.lock:
            self.latency_sum += seconds
            self.latency_count += 1
            for i, b in enumerate(LATENCY_BUCKETS):
                if seconds <= b:
                    self.latency_buckets[i] += 1
            self.latency_buckets[-1] += 1

    def render(self, judge: JudgeStage) -> str:
        lines = ["# TYPE voiceguard_audits_total counter"]
        lines += [f'voiceguard_audits_total{{verdict="{k}"}} {v}' for k, v in sorted(self.verdicts.items())]
        lines += ["# TYPE voiceguard_violations_total counter"]
        lines += [f'voiceguard_violations_total{{policy="{k}"}} {v}' for k, v in sorted(self.violations.items())]
        lines += ["# TYPE voiceguard_http_requests_total counter"]
        lines += [f'voiceguard_http_requests_total{{route="{r}",status="{s}"}} {v}' for (r, s), v in sorted(self.http.items())]
        lines += ["# TYPE voiceguard_audit_latency_seconds histogram"]
        for b, c in zip(LATENCY_BUCKETS, self.latency_buckets):
            lines.append(f'voiceguard_audit_latency_seconds_bucket{{le="{b}"}} {c}')
        lines.append(f'voiceguard_audit_latency_seconds_bucket{{le="+Inf"}} {self.latency_buckets[-1]}')
        lines.append(f"voiceguard_audit_latency_seconds_sum {self.latency_sum:.6f}")
        lines.append(f"voiceguard_audit_latency_seconds_count {self.latency_count}")
        lines += ["# TYPE voiceguard_judge_calls_total counter", f"voiceguard_judge_calls_total {judge.calls}",
                  "# TYPE voiceguard_judge_cache_hits_total counter", f"voiceguard_judge_cache_hits_total {judge.cache_hits}",
                  "# TYPE voiceguard_judge_over_budget_total counter", f"voiceguard_judge_over_budget_total {judge.over_budget}",
                  "# TYPE voiceguard_idempotent_replays_total counter", f"voiceguard_idempotent_replays_total {self.replays}",
                  "# TYPE voiceguard_conflicts_total counter", f"voiceguard_conflicts_total {self.conflicts}"]
        return "\n".join(lines) + "\n"


def create_app(db_path: str = "out/audit.db", model_path: str = "artifacts/model.npz",
               pack_path: str | None = None, rate_per_s: float = 50.0, burst: int = 100) -> FastAPI:
    pack = load_pack(pack_path)
    model = SemanticClassifier.load(model_path)
    store = AuditStore(db_path)
    judge = JudgeStage(make_judge(pack.judge), pack.judge.max_escalations_per_run, pack.version)
    metrics = Metrics()
    audit_lock = threading.Lock()  # one audit at a time per process; scale out with more processes

    app = FastAPI(title="VoiceGuard", version=__version__, docs_url="/docs", redoc_url=None)
    app.state.keyring = keyring_from_env()
    app.state.limiter = TokenBucket(rate_per_s, burst)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method in ("POST", "PUT", "PATCH"):
            cl = request.headers.get("content-length")
            if cl is None:
                return JSONResponse({"detail": "Content-Length required"}, status_code=411)
            if not cl.isdigit():
                return JSONResponse({"detail": "invalid Content-Length"}, status_code=400)
            if int(cl) > MAX_BODY_BYTES:
                return JSONResponse({"detail": "payload too large"}, status_code=413)
        response: Response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        route = request.scope.get("route")
        with metrics.lock:
            metrics.http[(getattr(route, "path", "unmatched"), response.status_code)] += 1
        return response

    # ------------------------------------------------------------------ write path
    @app.post("/v1/audits")
    def create_audit(call: CallRecord, response: Response, who: Principal = Depends(require("ingest"))) -> dict:
        t0 = time.perf_counter()
        h = record_hash(call)
        with audit_lock:
            existing = store.existing_hash(call.call_id)
            if existing is not None:
                if existing != h:
                    with metrics.lock:
                        metrics.conflicts += 1
                    store.record_conflict(call.call_id, existing, h)
                    raise HTTPException(409, "call_id already audited with different content")
                with metrics.lock:
                    metrics.replays += 1
                response.headers["Idempotent-Replay"] = "true"
                return store.get_audit(call.call_id)  # type: ignore[return-value]

            s1 = audit_records([(call, h)], model, pack)[0]
            freq = None
            if call.direction == "outbound" and not s1.errors:
                tz = get_zone(call.borrower_timezone)
                local_date = call.started_at.astimezone(tz).date().isoformat()
                prior = store.count_prior_attempts(call.borrower_id, local_date, s1.started_at_utc, call.call_id,
                                                   call.borrower_timezone)
                if prior + 1 > pack.max_attempts_per_day:
                    freq = make_frequency_violation(pack, call.borrower_id, local_date, prior + 1)
            result = finalize(s1, judge, freq, pack)
            store.write([result])
        elapsed = time.perf_counter() - t0
        metrics.observe(elapsed)
        with metrics.lock:
            metrics.verdicts[result.verdict] += 1
            for v in result.violations:
                metrics.violations[v.policy_id] += 1
        log.info("audit call_id=%s verdict=%s policies=%s key=%s ms=%.2f", call.call_id, result.verdict,
                 sorted(result.policy_ids()), who.key_id, elapsed * 1000)
        response.status_code = 201
        return store.get_audit(call.call_id)  # type: ignore[return-value]

    # ------------------------------------------------------------------ read path
    @app.get("/v1/audits/{call_id}")
    def get_audit(call_id: str, _: Principal = Depends(require("reviewer"))) -> dict:
        row = store.get_audit(call_id)
        if row is None:
            raise HTTPException(404, "not found")
        return row

    @app.get("/v1/violations")
    def list_violations(policy_id: str | None = Query(None, pattern=r"^P\d{2}$"),
                        severity: str | None = Query(None, pattern=r"^(low|medium|high|critical)$"),
                        agent_id: str | None = Query(None, pattern=r"^[A-Za-z0-9_\-:.]{1,64}$"),
                        limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0, le=10_000_000),
                        _: Principal = Depends(require("reviewer"))) -> dict:
        return {"items": store.list_violations(policy_id, severity, agent_id, limit, offset), "limit": limit, "offset": offset}

    @app.get("/v1/stats")
    def stats(_: Principal = Depends(require("reviewer"))) -> dict:
        out = store.stats()
        out["policy_names"] = {p.id: p.name for p in pack.policies.values()}
        out["policy_pack_version"] = pack.version
        return out

    @app.get("/v1/policies")
    def policies(_: Principal = Depends(require("reviewer"))) -> dict:
        return {"version": pack.version, "label": pack.label,
                "policies": [p.__dict__ for p in pack.policies.values()]}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz() -> dict:
        store.stats()  # touches the DB
        return {"status": "ready", "policy_pack_version": pack.version, "judge": judge.judge.name}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prom() -> str:
        return metrics.render(judge)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
