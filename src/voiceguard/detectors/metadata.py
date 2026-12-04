"""Call-metadata policies: P01 calling window and P03 do-not-call. Both apply to outbound calls only."""

from __future__ import annotations

from voiceguard.detectors.context import CallContext
from voiceguard.models import CALL_LEVEL, Violation


def check_call_window(ctx: CallContext) -> list[Violation]:
    call, pack = ctx.call, ctx.pack
    if call.direction != "outbound":
        return []  # a customer may call in at 23:00; the restriction is on us dialling them
    s, e = ctx.local_start, ctx.local_end
    start_ok = pack.window_start <= s.time() < pack.window_end
    end_ok = e.date() == s.date() and e.time() <= pack.window_end
    if start_ok and end_ok:
        return []
    ev = (f"outbound call {s:%Y-%m-%d %H:%M}-{e:%H:%M} {call.borrower_timezone} "
          f"outside {pack.window_start:%H:%M}-{pack.window_end:%H:%M} local")
    return [ctx.violation("P01", CALL_LEVEL, "metadata", ev, detail="started_outside" if not start_ok else "ran_past_end")]


def check_dnc(ctx: CallContext) -> list[Violation]:
    if ctx.call.direction == "outbound" and ctx.call.dnc:
        return [ctx.violation("P03", CALL_LEVEL, "metadata", "outbound call placed to a borrower on the do-not-call list")]
    return []
