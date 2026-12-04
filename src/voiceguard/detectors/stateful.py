"""Cross-call policy P02: contact-frequency cap.

This is the only policy that needs state shared across calls. In batch mode the state is the whole
batch, sorted by time. In API mode it comes from the audit store (see store.count_prior_attempts).
At larger scale it would be a keyed state store partitioned by borrower_id (see SUBMISSION.md section 7).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from voiceguard.config import PolicyPack
from voiceguard.models import CALL_LEVEL, Stage1Result, Violation


def frequency_violations(results: Iterable[Stage1Result], pack: PolicyPack) -> dict[str, Violation]:
    """Return {call_id: Violation} for every outbound attempt past the daily cap.

    Order inside a (borrower, local day) bucket is (started_at_utc, call_id). The call_id tiebreak
    keeps the output identical however the input is shuffled.
    """
    buckets: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for r in results:
        if r.direction == "outbound" and not r.errors:
            buckets[(r.borrower_id, r.local_date)].append((r.started_at_utc, r.call_id))
    out: dict[str, Violation] = {}
    cap = pack.max_attempts_per_day
    for (borrower, day), attempts in buckets.items():
        if len(attempts) <= cap:
            continue
        attempts.sort()
        for n, (_, call_id) in enumerate(attempts, start=1):
            if n > cap:
                out[call_id] = make_frequency_violation(pack, borrower, day, n)
    return out


def make_frequency_violation(pack: PolicyPack, borrower: str, day: str, attempt_no: int) -> Violation:
    return Violation(
        policy_id="P02",
        severity=pack.severity("P02"),
        turn_index=CALL_LEVEL,
        tier="stateful",
        evidence=f"attempt #{attempt_no} to borrower {borrower} on local date {day} (cap {pack.max_attempts_per_day})",
        detail=f"attempt={attempt_no}",
    )
