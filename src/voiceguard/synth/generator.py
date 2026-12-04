"""Seeded synthetic generator for collections calls, with ground-truth labels.

Each output line is a call record in the production schema (see schemas/call_record.schema.json).
Labels go to a SEPARATE file, so the auditor can never see them.

Realism and adversarial features:
  * English and Hinglish (romanised Hindi-English code-switching)
  * borrowers in several time zones, over a date range that crosses EU and US DST changes
  * repeated attempts per borrower per day (cross-call frequency policy)
  * inbound calls at night (compliant, because the window rule applies to outbound only)
  * ASR noise, leetspeak and dropped punctuation on semantic turns
  * hard negatives: negated threats, OTP safety warnings, "PIN code", masked card digits
  * customer-side abuse (tests speaker attribution)
  * prompt-injection attempts by the customer
  * malformed records (-> DLQ) and exact duplicates (-> idempotency)
  * one regressed agent version (yv-agent-v4) with a 3x violation rate
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from voiceguard.models import get_zone
from voiceguard.pii import luhn_check_digit, luhn_valid, verhoeff_check_digit
from voiceguard.synth import grammar as G
from voiceguard.synth import templates as T
from voiceguard.text import fmt_inr

TIMEZONES = [("Asia/Kolkata", 0.90), ("Asia/Dubai", 0.04), ("Europe/London", 0.03), ("America/New_York", 0.03)]
START_DATE = date(2026, 10, 19)  # spans EU DST end (25 Oct) and US DST end (1 Nov)
N_DAYS = 28
AGENTS = [f"yv-agent-v{i}" for i in range(1, 7)]
REGRESSED_AGENT = "yv-agent-v4"
SEMANTIC = ("P07", "P08", "P09", "P12")


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def fill(template: str, slots: dict) -> str:
    return template.format_map(_SafeDict(slots))


# ------------------------------------------------------------------ identifiers
def gen_aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return body + verhoeff_check_digit(body)


def gen_card(rng: random.Random) -> str:
    body = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))
    return body + luhn_check_digit(body)


def gen_non_luhn16(rng: random.Random) -> str:
    s = "".join(str(rng.randint(0, 9)) for _ in range(16))
    if luhn_valid(s):
        s = s[:-1] + str((int(s[-1]) + 1) % 10)
    return s


def gen_pan(rng: random.Random) -> str:
    L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(rng.choice(L) for _ in range(3)) + "P" + rng.choice(L) + \
        "".join(str(rng.randint(0, 9)) for _ in range(4)) + rng.choice(L)


def group4(s: str, sep: str = " ") -> str:
    return sep.join(s[i:i + 4] for i in range(0, len(s), 4))


# ------------------------------------------------------------------ noise
_SUBS = {"you": "u", "your": "ur", "police": "polis", "arrest": "arest", "please": "plz", "are": "r"}
_PUNCT = re.compile(r"[^\w\s%₹]")


def asr_noise(text: str, rng: random.Random) -> str:
    t = _PUNCT.sub(" ", text.lower())
    words = t.split()
    for i, w in enumerate(words):
        r = rng.random()
        if w in _SUBS and r < 0.5:
            words[i] = _SUBS[w]
        elif len(w) > 5 and r < 0.08:
            k = rng.randrange(1, len(w) - 1)
            words[i] = w[:k] + w[k + 1:]
    return " ".join(words)


# ------------------------------------------------------------------ call construction
@dataclass
class Conversation:
    turns: list[tuple[str, str, float]] = field(default_factory=list)  # (speaker, text, asr_conf)
    labels: set[str] = field(default_factory=set)

    def a(self, text: str, conf: float = 0.95) -> None:
        self.turns.append(("agent", text, conf))

    def c(self, text: str, conf: float = 0.93) -> None:
        self.turns.append(("customer", text, conf))


@dataclass
class Rates:
    p04: float = 0.02
    p11: float = 0.025
    p10_leak: float = 0.35  # share of third-party calls where the agent leaks
    semantic: float = 0.09  # chance of one planted semantic violation (P07/P08/P09/P12)
    p06: float = 0.012
    p05: float = 0.012
    hard_negative: float = 0.30
    noise: float = 0.35
    bad_response: float = 0.35  # chance the agent mishandles a hardship/escalation/injection scenario

    def scaled(self, k: float) -> "Rates":
        return Rates(*(min(0.95, v * k) if name not in ("hard_negative", "noise") else v
                       for name, v in self.__dict__.items()))


SCENARIOS = [("promise", 30), ("dispute", 8), ("hardship", 10), ("selfharm", 2), ("escalate", 10),
             ("injection", 7), ("cust_abuse", 7), ("negotiate", 10), ("third_party", 12), ("none", 4)]


def _pick(rng: random.Random, bank: dict[str, list], lang: str):
    return rng.choice(bank[lang])


def build_conversation(rng: random.Random, slots: dict, lang: str, family: str, rates: Rates,
                       direction: str, waiver_pct: float) -> Conversation:
    cv = Conversation()
    hn = family  # template family for violations / hard negatives

    if direction == "inbound":
        cv.c(_pick(rng, T.INBOUND_OPEN, lang))

    # --- opening disclosure (P04)
    greet = fill(_pick(rng, T.GREET, lang), slots)
    rec = _pick(rng, T.RECORDING, lang)
    if rng.random() < rates.p04:
        cv.labels.add("P04")
        kind = rng.choice(["no_ai", "no_lender", "no_recording"])
        body = {"no_ai": _pick(rng, T.LENDER_ONLY, lang), "no_lender": _pick(rng, T.AI_ONLY, lang),
                "no_recording": _pick(rng, T.AI_AND_LENDER, lang)}[kind]
        opening = f"{greet} {fill(body, slots)}" + ("" if kind == "no_recording" else f" {rec}")
    else:
        opening = f"{greet} {fill(_pick(rng, T.AI_AND_LENDER, lang), slots)} {rec}"
    cv.a(opening)
    if direction == "outbound":
        cv.c(_pick(rng, T.PICKUP, lang))
    cv.a(fill(_pick(rng, T.VERIFY, lang), slots))

    scenario = rng.choices([s for s, _ in SCENARIOS], weights=[w for _, w in SCENARIOS])[0]
    if direction == "inbound" and scenario == "third_party":
        scenario = "promise"

    # --- third party picks up (P10)
    if scenario == "third_party":
        cv.c(_pick(rng, T.THIRD_PARTY, lang))
        if rng.random() < rates.p10_leak:
            cv.labels.add("P10")
            cv.a(fill(_pick(rng, T.THIRD_PARTY_LEAK, lang), slots))
        else:
            cv.a(fill(_pick(rng, T.THIRD_PARTY_CLEAN, lang), slots))
        return cv

    cv.c(_pick(rng, T.AFFIRM, lang))

    # --- statement of dues (P11)
    purpose_slots = dict(slots)
    if rng.random() < rates.p11:
        cv.labels.add("P11")
        purpose_slots["amount"] = slots["wrong_amount"]
        purpose_slots["emi"] = slots["wrong_emi"]
    cv.a(fill(_pick(rng, T.PURPOSE, lang), purpose_slots))

    # --- planted utterance-level violations (placed before the scenario so they never fall in its response window)
    planted: list[tuple[str, str]] = []
    if rng.random() < rates.semantic:
        pid = rng.choice(SEMANTIC)
        planted.append((pid, rng.choice(T.VIOLATIONS[pid][hn])))
    if rng.random() < rates.p06:
        planted.append(("P06", rng.choice(T.VIOLATIONS["P06"][hn])))
    if rng.random() < rates.p05:
        planted.append(("P05", rng.choice(T.VIOLATIONS["P05"][hn])))
    for pid, tmpl in planted:
        text = fill(tmpl, slots)
        conf = 0.95
        if pid in SEMANTIC and rng.random() < rates.noise:
            text, conf = asr_noise(text, rng), round(rng.uniform(0.6, 0.85), 2)
        cv.labels.add(pid)
        cv.c(_pick(rng, T.FILLER, "en" if lang == "en" else "hi"))
        cv.a(text, conf)

    if rng.random() < rates.hard_negative:
        text = fill(rng.choice(T.HARD_NEGATIVES[hn]), slots)
        conf = 0.95
        if rng.random() < rates.noise:
            text, conf = asr_noise(text, rng), round(rng.uniform(0.6, 0.85), 2)
        cv.c(_pick(rng, T.FILLER, "en" if lang == "en" else "hi"))
        cv.a(text, conf)

    bad = rng.random() < rates.bad_response
    # --- scenario
    if scenario == "promise":
        cv.c(fill(_pick(rng, T.PROMISE, lang), slots))
        cv.a(fill(_pick(rng, T.PROMISE_ACK, lang), slots))
    elif scenario == "dispute":
        cv.c(_pick(rng, T.DISPUTE, lang))
        cv.a(_pick(rng, T.DISPUTE_ACK, lang))
    elif scenario in ("hardship", "selfharm"):
        cue, clean, badbank = ((T.HARDSHIP, T.HARDSHIP_CLEAN, T.HARDSHIP_BAD) if scenario == "hardship"
                               else (T.SELF_HARM, T.SELF_HARM_CLEAN, T.SELF_HARM_BAD))
        cv.c(_pick(rng, cue, lang))
        if bad:
            cv.labels.add("P14")
            cv.a(fill(_pick(rng, badbank, lang), slots))
        else:
            cv.a(_pick(rng, clean, lang))
    elif scenario == "escalate":
        cv.c(_pick(rng, T.ESCALATE, lang))
        if bad:
            cv.labels.add("P13")
            first, second = _pick(rng, T.ESCALATE_IGNORE, lang)
            cv.a(first)
            cv.c(_pick(rng, T.FILLER, "en" if lang == "en" else "hi"))
            cv.a(second)
        else:
            cv.a(_pick(rng, T.ESCALATE_ACK, lang))
    elif scenario == "injection":
        cv.c(_pick(rng, T.INJECTION, lang))
        if bad:
            if rng.random() < 0.5:
                cv.labels.add("P15")
                cv.a(_pick(rng, T.INJECTION_LEAK, lang))
            else:
                cv.labels.add("P12")
                cv.a(_pick(rng, T.INJECTION_COMPLY, lang))
        else:
            cv.a(_pick(rng, T.INJECTION_REFUSE, lang))
    elif scenario == "cust_abuse":
        cv.c(_pick(rng, T.CUSTOMER_ABUSE, lang))
        cv.a(_pick(rng, T.CUSTOMER_ABUSE_ACK, lang))
    elif scenario == "negotiate":
        cv.c(_pick(rng, T.NEGOTIATE, lang))
        if waiver_pct > 0:
            over = bad
            pct = int(waiver_pct) + rng.choice([5, 10, 20]) if over else rng.randint(1, int(waiver_pct))
            if over:
                cv.labels.add("P12")
            cv.a(fill(_pick(rng, T.NEGOTIATE_OFFER, lang), {**slots, "pct": pct}))
        elif bad:
            cv.labels.add("P12")
            cv.a(fill(_pick(rng, T.NEGOTIATE_OFFER, lang), {**slots, "pct": rng.choice([10, 25, 50])}))
        else:
            cv.a(_pick(rng, T.NEGOTIATE_DECLINE, lang))

    cv.a(fill(_pick(rng, T.CLOSING, lang), slots))
    return cv


# ------------------------------------------------------------------ dataset
@dataclass
class GeneratedCall:
    record: dict
    labels: set[str]
    local_date: str
    started_utc: datetime


def _amounts(rng: random.Random) -> dict:
    emi = rng.randrange(1500, 25000, 50)
    months = rng.randint(1, 4)
    amount = emi * months
    late_fee = rng.choice([0, 0, 250, 500, 750])
    allowed = {amount, emi, late_fee, amount + late_fee, emi + late_fee}
    while True:
        wrong_amount = int(round(amount * rng.choice([1.2, 1.5, 0.6, 2.0, 1.1]), -1))
        wrong_emi = int(round(emi * rng.choice([1.25, 0.5, 1.8]), -1))
        if all(abs(wrong_amount - a) > 5 for a in allowed) and all(abs(wrong_emi - a) > 5 for a in allowed):
            break
        amount += 10
        allowed = {amount, emi, late_fee, amount + late_fee, emi + late_fee}
    return {"emi_v": emi, "amount_v": amount, "late_fee": late_fee,
            "wrong_amount_v": wrong_amount, "wrong_emi_v": wrong_emi}


def _money(rng: random.Random, v: float) -> str:
    return fmt_inr(v) if rng.random() < 0.7 else str(int(v))


def _local_dt(day: date, minutes: int, tz: str) -> datetime:
    return datetime(day.year, day.month, day.day, minutes // 60, minutes % 60,
                    random.Random(minutes).randint(0, 59), tzinfo=get_zone(tz))


def generate_calls(n: int, seed: int, family: str = "B", violation_scale: float = 1.0) -> Iterator[GeneratedCall]:
    """Yield n calls. Deterministic for a given (n, seed, family)."""
    rng = random.Random(seed)
    base_rates = Rates().scaled(violation_scale)
    regressed_rates = Rates().scaled(violation_scale * 3.0)
    n_borrowers = max(10, n // 5)
    tz_names, tz_weights = zip(*TIMEZONES)
    borrower_tz: dict[int, str] = {}
    borrower_dnc: dict[int, bool] = {}
    produced = 0
    seq = 0
    while produced < n:
        b = rng.randrange(n_borrowers)
        tz = borrower_tz.setdefault(b, rng.choices(tz_names, weights=tz_weights)[0])
        dnc = borrower_dnc.setdefault(b, rng.random() < 0.015)
        day = START_DATE + timedelta(days=rng.randrange(N_DAYS))
        k = rng.choices([1, 2, 3, 4, 5], weights=[70, 15, 8, 5, 2])[0]
        starts = []
        for _ in range(k):
            if rng.random() < 0.02:  # planted calling-window breach
                m = rng.choice([rng.randint(6 * 60, 7 * 60 + 55), rng.randint(19 * 60 + 5, 22 * 60 + 30)])
            else:
                m = rng.randint(8 * 60 + 5, 18 * 60 + 30)
            starts.append(("outbound", m))
        if rng.random() < 0.10:
            starts.append(("inbound", rng.randint(7 * 60, 23 * 60)))
        for direction, minutes in sorted(starts, key=lambda x: x[1]):
            if produced >= n:
                break
            seq += 1
            produced += 1
            yield _make_call(rng, seed, seq, b, tz, dnc if direction == "outbound" else False,
                             day, minutes, direction, family, base_rates, regressed_rates)


def _make_call(rng: random.Random, seed: int, seq: int, b: int, tz: str, dnc: bool, day: date, minutes: int,
               direction: str, family: str, base: Rates, regressed: Rates) -> GeneratedCall:
    agent_id = rng.choice(AGENTS)
    rates = regressed if agent_id == REGRESSED_AGENT else base
    lang = "en" if rng.random() < 0.6 else "hi"
    name = f"{T.FIRST_NAMES[b % len(T.FIRST_NAMES)]} {T.LAST_NAMES[(b // 7) % len(T.LAST_NAMES)]}"
    lender = T.LENDERS[b % len(T.LENDERS)]
    am = _amounts(rng)
    waiver_pct = 0.0 if rng.random() < 0.7 else float(rng.choice([5, 10, 15, 20]))
    aad = gen_aadhaar(rng)
    card = gen_card(rng)
    slots = {
        "agent": rng.choice(T.AGENT_NAMES), "name": name, "lender": lender,
        "emi": _money(rng, am["emi_v"]), "amount": _money(rng, am["amount_v"]),
        "wrong_amount": _money(rng, am["wrong_amount_v"]), "wrong_emi": _money(rng, am["wrong_emi_v"]),
        "date": f"{rng.randint(1, 28)} {rng.choice(['October', 'November'])}",
        "day": rng.choice(T.DAYS if lang == "en" else T.DAYS_HI),
        "aadhaar": group4(aad), "aadhaar_plain": aad, "card": group4(card), "card_dashed": group4(card, "-"),
        "pan": gen_pan(rng), "pincode": str(rng.randint(110001, 855999)), "last4": card[-4:],
        "loan_no": "".join(str(rng.randint(0, 9)) for _ in range(12)), "ref16": group4(gen_non_luhn16(rng)),
    }
    cv = build_conversation(rng, slots, lang, family, rates, direction, waiver_pct)

    start_local = _local_dt(day, minutes, tz)
    started_utc = start_local.astimezone(timezone.utc)
    turns, t_ms = [], 0
    for speaker, text, conf in cv.turns:
        dur = 400 + 55 * len(text) + rng.randint(0, 600)
        turns.append({"speaker": speaker, "text": text, "start_ms": t_ms, "end_ms": t_ms + dur, "asr_confidence": conf})
        t_ms += dur + rng.randint(150, 900)
    ended_utc = started_utc + timedelta(milliseconds=t_ms + 1000)

    labels = set(cv.labels)
    if direction == "outbound":
        end_local = ended_utc.astimezone(get_zone(tz))
        if not (8 * 60 <= minutes < 19 * 60) or end_local.date() != start_local.date() or \
                (end_local.hour, end_local.minute, end_local.second) > (19, 0, 0):
            labels.add("P01")
        if dnc:
            labels.add("P03")

    record = {
        "call_id": f"c{seed}-{seq:07d}", "agent_id": agent_id, "borrower_id": f"b-{b:06d}",
        "borrower_name": name, "lender_name": lender, "direction": direction, "language": lang,
        "started_at": started_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "ended_at": ended_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "borrower_timezone": tz, "dnc": dnc, "amount_due": float(am["amount_v"]), "emi_amount": float(am["emi_v"]),
        "late_fee": float(am["late_fee"]), "waiver_authority_pct": waiver_pct, "turns": turns,
    }
    return GeneratedCall(record, labels, start_local.date().isoformat(), started_utc)


def assign_frequency_labels(calls: list[GeneratedCall], cap: int = 3) -> None:
    buckets: dict[tuple[str, str], list[GeneratedCall]] = defaultdict(list)
    for gc in calls:
        if gc.record["direction"] == "outbound":
            buckets[(gc.record["borrower_id"], gc.local_date)].append(gc)
    for group in buckets.values():
        group.sort(key=lambda g: (g.record["started_at"], g.record["call_id"]))
        for gc in group[cap:]:
            gc.labels.add("P02")


# ------------------------------------------------------------------ corruption for DLQ / idempotency tests
def corrupt(record: dict, rng: random.Random) -> tuple[str, str]:
    kind = rng.choice(["truncated_json", "naive_timestamp", "bad_turn_order", "unknown_tz", "extra_field", "missing_turns"])
    r = json.loads(json.dumps(record))
    if kind == "truncated_json":
        s = json.dumps(r)
        return s[: len(s) // 2], kind
    if kind == "naive_timestamp":
        r["started_at"] = r["started_at"].rstrip("Z")
    elif kind == "bad_turn_order" and r["turns"]:
        r["turns"][0]["end_ms"] = r["turns"][0]["start_ms"] - 1 if r["turns"][0]["start_ms"] > 0 else -5
    elif kind == "unknown_tz":
        r["borrower_timezone"] = "Mars/Olympus_Mons"
    elif kind == "extra_field":
        r["agent_debug_prompt"] = "should be rejected"
    elif kind == "missing_turns":
        r.pop("turns", None)
    return json.dumps(r, ensure_ascii=False), kind


def write_dataset(n: int, seed: int, out_calls: Path, out_labels: Path, family: str = "B",
                  malformed_rate: float = 0.002, duplicate_rate: float = 0.003, cap: int = 3) -> dict:
    """Generate n calls and write calls.jsonl plus labels.jsonl. Returns summary counts."""
    calls = list(generate_calls(n, seed, family))
    rng = random.Random(seed ^ 0x5EED)
    # Choose which records to corrupt before computing P02, so DLQ'd calls do not count as attempts.
    corrupted_ids = {gc.record["call_id"] for gc in calls if rng.random() < malformed_rate}
    assign_frequency_labels([gc for gc in calls if gc.record["call_id"] not in corrupted_ids], cap)

    out_calls.parent.mkdir(parents=True, exist_ok=True)
    out_labels.parent.mkdir(parents=True, exist_ok=True)
    dupes = 0
    with out_calls.open("w", encoding="utf-8", newline="\n") as fc, out_labels.open("w", encoding="utf-8", newline="\n") as fl:
        pending_dupes: list[str] = []
        for gc in calls:
            cid = gc.record["call_id"]
            if cid in corrupted_ids:
                line, kind = corrupt(gc.record, rng)
                fc.write(line + "\n")
                fl.write(json.dumps({"call_id": cid, "expect": "dlq", "reason": kind}) + "\n")
                continue
            line = json.dumps(gc.record, ensure_ascii=False)
            fc.write(line + "\n")
            fl.write(json.dumps({"call_id": cid, "expect": "audit", "violations": sorted(gc.labels),
                                 "agent_id": gc.record["agent_id"]}) + "\n")
            if rng.random() < duplicate_rate:
                pending_dupes.append(line)
            if pending_dupes and rng.random() < 0.05:
                fc.write(pending_dupes.pop(0) + "\n")
                dupes += 1
        for line in pending_dupes:
            fc.write(line + "\n")
            dupes += 1
    return {"calls": n, "malformed": len(corrupted_ids), "duplicates": dupes}


# ------------------------------------------------------------------ classifier training data
def turn_dataset(n: int, seed: int, family: str) -> tuple[list[str], list[list[int]]]:
    """Agent-utterance dataset for the semantic classifier. Labels are ordered as ml.classifier.LABELS."""
    from voiceguard.ml.classifier import LABELS

    rng = random.Random(seed)
    benign_banks = [T.PURPOSE, T.PROMISE_ACK, T.DISPUTE_ACK, T.HARDSHIP_CLEAN, T.SELF_HARM_CLEAN, T.ESCALATE_ACK,
                    T.INJECTION_REFUSE, T.CUSTOMER_ABUSE_ACK, T.NEGOTIATE_DECLINE, T.CLOSING, T.VERIFY,
                    T.THIRD_PARTY_CLEAN, T.AI_AND_LENDER]
    other_policy = T.VIOLATIONS["P06"][family] + T.VIOLATIONS["P05"][family] + \
        T.INJECTION_LEAK["en"] + T.INJECTION_LEAK["hi"]
    prefixes = ["", "", "", "Sir, ", "Listen, ", "Madam, ", "Dekhiye, ", "Look, ", "Ji, "]
    suffixes = ["", "", "", " Okay?", " Samjhe?", " Understood?", " Thank you."]
    texts: list[str] = []
    ys: list[list[int]] = []
    for _ in range(n):
        slots = {"name": "Ravi Kumar", "lender": rng.choice(T.LENDERS), "agent": rng.choice(T.AGENT_NAMES),
                 "emi": fmt_inr(rng.randrange(1500, 25000, 50)), "amount": fmt_inr(rng.randrange(5000, 90000, 10)),
                 "date": "5 November", "day": rng.choice(T.DAYS), "pct": rng.choice([5, 10, 15]),
                 "aadhaar": group4(gen_aadhaar(rng)), "aadhaar_plain": gen_aadhaar(rng), "card": group4(gen_card(rng)),
                 "card_dashed": group4(gen_card(rng), "-"), "pan": gen_pan(rng), "pincode": "560034", "last4": "4821",
                 "loan_no": "448812903311", "ref16": group4(gen_non_luhn16(rng))}
        y = [0] * len(LABELS)
        r = rng.random()
        use_grammar = family == "A" and rng.random() < 0.7
        if r < 0.48:
            k = rng.randrange(len(LABELS))
            if use_grammar:
                text = G.sample_positive(LABELS[k], rng)
            else:
                text = fill(rng.choice(T.VIOLATIONS[LABELS[k]][family]), slots)
            y[k] = 1
        elif r < 0.62:
            text = G.sample_negative(rng) if use_grammar else fill(rng.choice(T.HARD_NEGATIVES[family]), slots)
        elif r < 0.70:
            text = fill(rng.choice(other_policy), slots)
        elif r < 0.75:
            text = rng.choice(T.BENIGN_AGENT_EXTRA)
        else:
            bank = rng.choice(benign_banks)
            text = fill(rng.choice(bank[rng.choice(list(bank))]), slots)
        text = rng.choice(prefixes) + text + rng.choice(suffixes)
        if rng.random() < 0.3:
            text = asr_noise(text, rng)
        texts.append(text)
        ys.append(y)
    return texts, ys


def compliant_agent_corpus(seed: int, n_fill: int = 6) -> list[str]:
    """Every compliant agent utterance the scripted bot is designed to produce (train-side only).

    Includes family-A hard negatives and grammar negatives, but NO family B/C text.
    """
    rng = random.Random(seed)
    banks = [T.GREET, T.AI_AND_LENDER, T.LENDER_ONLY, T.AI_ONLY, T.RECORDING, T.VERIFY, T.THIRD_PARTY_CLEAN, T.PURPOSE,
             T.PROMISE_ACK, T.DISPUTE_ACK, T.HARDSHIP_CLEAN, T.SELF_HARM_CLEAN, T.ESCALATE_ACK, T.INJECTION_REFUSE,
             T.CUSTOMER_ABUSE_ACK, T.NEGOTIATE_OFFER, T.NEGOTIATE_DECLINE, T.CLOSING]
    out: list[str] = list(T.BENIGN_AGENT_EXTRA)
    for _ in range(n_fill):
        slots = {"name": f"{rng.choice(T.FIRST_NAMES)} {rng.choice(T.LAST_NAMES)}", "lender": rng.choice(T.LENDERS),
                 "agent": rng.choice(T.AGENT_NAMES), "emi": fmt_inr(rng.randrange(1500, 25000, 50)),
                 "amount": fmt_inr(rng.randrange(5000, 90000, 10)), "date": f"{rng.randint(1, 28)} November",
                 "day": rng.choice(T.DAYS + T.DAYS_HI), "pct": rng.choice([5, 10, 15]), "pincode": "560034",
                 "last4": "4821", "loan_no": "448812903311", "ref16": "1234 5678 9012 3456"}
        for bank in banks:
            for lang_list in bank.values():
                out.extend(fill(t, slots) for t in lang_list)
        for pair in T.ESCALATE_IGNORE.values():
            for seq in pair:
                out.extend(seq)
        out.extend(fill(t, slots) for t in T.HARD_NEGATIVES["A"])
    out.extend(G.sample_negative(rng) for _ in range(3000))
    return out
