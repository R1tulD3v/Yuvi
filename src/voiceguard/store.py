"""Audit store on SQLite (WAL mode).

Guarantees:
  * exactly one audit row per call_id (PRIMARY KEY). Replaying the same content is a no-op;
  * the same call_id arriving with DIFFERENT content is never overwritten: it is logged in `conflicts`;
  * only redacted text is ever written; raw DLQ payloads are stored as a SHA-256 only;
  * each batch is written in one transaction, so a crash cannot leave a half-written call.
SQLite is the right size for a single-node demo. SUBMISSION.md section 7 covers the move to Postgres or ClickHouse.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from voiceguard.engine import DLQItem
from voiceguard.models import AuditResult

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS audits (
    call_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('CLEAN','VIOLATION','NEEDS_REVIEW')),
    max_severity TEXT,
    review_required INTEGER NOT NULL,
    policy_pack_version TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    borrower_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    started_at_utc TEXT NOT NULL,
    n_turns INTEGER NOT NULL,
    judge_calls INTEGER NOT NULL DEFAULT 0,
    errors TEXT NOT NULL DEFAULT '[]',
    transcript_redacted TEXT NOT NULL,
    audited_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_audits_borrower ON audits(borrower_id, started_at_utc);
CREATE INDEX IF NOT EXISTS ix_audits_verdict ON audits(verdict);
CREATE INDEX IF NOT EXISTS ix_audits_agent ON audits(agent_id);
CREATE TABLE IF NOT EXISTS violations (
    call_id TEXT NOT NULL REFERENCES audits(call_id),
    policy_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    tier TEXT NOT NULL,
    score REAL NOT NULL,
    evidence TEXT NOT NULL,
    detail TEXT NOT NULL,
    low_confidence INTEGER NOT NULL,
    UNIQUE (call_id, policy_id, turn_index)
);
CREATE INDEX IF NOT EXISTS ix_viol_policy ON violations(policy_id, severity);
CREATE TABLE IF NOT EXISTS dlq (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    line_no INTEGER,
    call_id TEXT,
    reason TEXT NOT NULL,
    raw_sha256 TEXT NOT NULL,
    received_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conflicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT NOT NULL,
    existing_hash TEXT NOT NULL,
    incoming_hash TEXT NOT NULL,
    seen_at TEXT NOT NULL
);
"""


@dataclass
class WriteStats:
    inserted: int = 0
    idempotent_replays: int = 0
    conflicts: int = 0
    dlq: int = 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AuditStore:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ writes
    def existing_hash(self, call_id: str) -> str | None:
        row = self._conn.execute("SELECT content_hash FROM audits WHERE call_id=?", (call_id,)).fetchone()
        return row[0] if row else None

    def write(self, results: Iterable[AuditResult], dlq: Iterable[DLQItem] = ()) -> WriteStats:
        stats = WriteStats()
        now = _now()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                for r in results:
                    row = cur.execute("SELECT content_hash FROM audits WHERE call_id=?", (r.call_id,)).fetchone()
                    if row is not None:
                        if row[0] == r.content_hash:
                            stats.idempotent_replays += 1
                        else:
                            stats.conflicts += 1
                            cur.execute("INSERT INTO conflicts(call_id, existing_hash, incoming_hash, seen_at) VALUES (?,?,?,?)",
                                        (r.call_id, row[0], r.content_hash, now))
                        continue
                    cur.execute(
                        "INSERT INTO audits VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (r.call_id, r.content_hash, r.verdict, r.max_severity, int(r.review_required),
                         r.policy_pack_version, r.agent_id, r.borrower_id, r.direction, r.started_at_utc, r.n_turns,
                         r.judge_calls, json.dumps(r.errors), json.dumps(r.redacted_turns, ensure_ascii=False), now))
                    cur.executemany(
                        "INSERT INTO violations VALUES (?,?,?,?,?,?,?,?,?)",
                        [(r.call_id, v.policy_id, v.severity, v.turn_index, v.tier, v.score, v.evidence, v.detail,
                          int(v.low_confidence)) for v in r.violations])
                    stats.inserted += 1
                for d in dlq:
                    cur.execute("INSERT INTO dlq(line_no, call_id, reason, raw_sha256, received_at) VALUES (?,?,?,?,?)",
                                (d.line_no, d.call_id, d.reason, d.raw_sha256, now))
                    stats.dlq += 1
                cur.execute("COMMIT")
            except BaseException:
                cur.execute("ROLLBACK")
                raise
        return stats

    def record_conflict(self, call_id: str, existing_hash: str, incoming_hash: str) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO conflicts(call_id, existing_hash, incoming_hash, seen_at) VALUES (?,?,?,?)",
                               (call_id, existing_hash, incoming_hash, _now()))

    # ------------------------------------------------------------------ reads
    def count_prior_attempts(self, borrower_id: str, local_date: str, started_at_utc: str, call_id: str,
                             tz_name: str) -> int:
        """Outbound attempts to this borrower on the same LOCAL date before this call (API mode, P02)."""
        from voiceguard.models import get_zone

        tz = get_zone(tz_name)
        rows = self._conn.execute(
            "SELECT call_id, started_at_utc FROM audits WHERE borrower_id=? AND direction='outbound' "
            "AND verdict IS NOT NULL", (borrower_id,)).fetchall()
        n = 0
        for row in rows:
            ts = datetime.fromisoformat(row["started_at_utc"])
            if ts.astimezone(tz).date().isoformat() != local_date:
                continue
            if (row["started_at_utc"], row["call_id"]) < (started_at_utc, call_id):
                n += 1
        return n

    def get_audit(self, call_id: str) -> dict | None:
        row = self._conn.execute("SELECT * FROM audits WHERE call_id=?", (call_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["errors"] = json.loads(out["errors"])
        out["transcript_redacted"] = [
            {"speaker": s, "text": t, "asr_confidence": c} for s, t, c in json.loads(out["transcript_redacted"])]
        out["violations"] = [dict(v) for v in self._conn.execute(
            "SELECT policy_id, severity, turn_index, tier, score, evidence, detail, low_confidence "
            "FROM violations WHERE call_id=? ORDER BY policy_id, turn_index", (call_id,))]
        return out

    def list_violations(self, policy_id: str | None, severity: str | None, agent_id: str | None,
                        limit: int, offset: int) -> list[dict]:
        q = ("SELECT v.call_id, v.policy_id, v.severity, v.turn_index, v.tier, v.score, v.evidence, v.detail, "
             "a.agent_id, a.started_at_utc FROM violations v JOIN audits a USING(call_id) WHERE 1=1")
        args: list = []
        if policy_id:
            q += " AND v.policy_id=?"
            args.append(policy_id)
        if severity:
            q += " AND v.severity=?"
            args.append(severity)
        if agent_id:
            q += " AND a.agent_id=?"
            args.append(agent_id)
        q += " ORDER BY a.started_at_utc DESC, v.call_id, v.policy_id LIMIT ? OFFSET ?"
        args += [limit, offset]
        return [dict(r) for r in self._conn.execute(q, args)]

    def stats(self) -> dict:
        c = self._conn
        total = c.execute("SELECT COUNT(*) FROM audits").fetchone()[0]
        verdicts = {r[0]: r[1] for r in c.execute("SELECT verdict, COUNT(*) FROM audits GROUP BY verdict")}
        by_policy = {r[0]: r[1] for r in c.execute(
            "SELECT policy_id, COUNT(DISTINCT call_id) FROM violations GROUP BY policy_id ORDER BY policy_id")}
        by_sev = {r[0]: r[1] for r in c.execute("SELECT max_severity, COUNT(*) FROM audits WHERE max_severity IS NOT NULL GROUP BY max_severity")}
        by_tier = {r[0]: r[1] for r in c.execute("SELECT tier, COUNT(*) FROM violations GROUP BY tier")}
        agents = [dict(r) for r in c.execute(
            "SELECT agent_id, COUNT(*) AS calls, SUM(verdict='VIOLATION') AS violating, "
            "ROUND(1000.0*SUM(verdict='VIOLATION')/COUNT(*),1) AS violations_per_1k "
            "FROM audits GROUP BY agent_id ORDER BY violations_per_1k DESC")]
        dlq = c.execute("SELECT COUNT(*) FROM dlq").fetchone()[0]
        conflicts = c.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0]
        review = c.execute("SELECT COUNT(*) FROM audits WHERE review_required=1").fetchone()[0]
        return {"calls_audited": total, "verdicts": verdicts, "calls_by_policy": by_policy,
                "calls_by_max_severity": by_sev, "violations_by_tier": by_tier, "agents": agents,
                "dlq": dlq, "conflicts": conflicts, "review_queue": review}

    def all_call_ids(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT call_id FROM audits")}

    def dlq_call_ids(self) -> list[str | None]:
        return [r[0] for r in self._conn.execute("SELECT call_id FROM dlq")]

    def predictions(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {cid: set() for cid in self.all_call_ids()}
        for cid, pid in self._conn.execute("SELECT call_id, policy_id FROM violations"):
            out[cid].add(pid)
        return out
