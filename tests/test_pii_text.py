"""Unit and property tests for PII validation/redaction and text normalisation."""

from __future__ import annotations

import random
import re

from hypothesis import given, settings
from hypothesis import strategies as st

from voiceguard.pii import find_pii, luhn_check_digit, luhn_valid, redact, verhoeff_check_digit, verhoeff_valid
from voiceguard.text import extract_amounts, fmt_inr, match_is_negated, normalize_lexical


# ------------------------------------------------------------------ checksums
@given(st.text(alphabet="0123456789", min_size=11, max_size=11))
def test_verhoeff_generated_check_digit_validates(body):
    assert verhoeff_valid(body + verhoeff_check_digit(body))


@given(st.text(alphabet="0123456789", min_size=11, max_size=11), st.integers(1, 9))
def test_verhoeff_detects_single_digit_errors(body, delta):
    full = body + verhoeff_check_digit(body)
    i = len(full) // 2
    corrupted = full[:i] + str((int(full[i]) + delta) % 10) + full[i + 1:]
    assert not verhoeff_valid(corrupted)


@given(st.text(alphabet="0123456789", min_size=15, max_size=15))
def test_luhn_generated_check_digit_validates(body):
    assert luhn_valid(body + luhn_check_digit(body))


# ------------------------------------------------------------------ detection
def _aadhaar(seed: int) -> str:
    rng = random.Random(seed)
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return body + verhoeff_check_digit(body)


def test_formatted_aadhaar_detected_and_masked():
    a = _aadhaar(1)
    hits = find_pii(f"Your number is {a[:4]} {a[4:8]} {a[8:]}.")
    assert hits == [("aadhaar", "XXXX-XXXX-" + a[-4:])]


def test_unformatted_12_digits_need_keyword():
    a = _aadhaar(2)
    assert find_pii(f"Loan account LN{a}") == []
    assert find_pii(f"aadhaar {a}")[0][0] == "aadhaar"


def test_aadhaar_not_matched_inside_longer_digit_group():
    # regression: a 16-digit reference used to yield a Verhoeff-valid 12-digit tail ~10% of the time
    for seed in range(300):
        a = _aadhaar(seed)
        ref = "1234 " + " ".join([a[:4], a[4:8], a[8:]])
        assert not any(k == "aadhaar" for k, _ in find_pii(f"Your transaction reference is {ref}."))


def test_card_requires_luhn():
    body = "411111111111111"
    good = body + luhn_check_digit(body)
    bad = good[:-1] + str((int(good[-1]) + 1) % 10)
    assert find_pii(f"card {good}") == [("card", "****" + good[-4:])]
    assert find_pii(f"card {bad}") == []


def test_pan_detected():
    assert find_pii("PAN ABCPK1234Z on file")[0][0] == "pan"


@settings(max_examples=200)
@given(st.text(min_size=0, max_size=200))
def test_redact_never_leaves_long_digit_runs(s):
    out = redact(s)
    assert not re.search(r"(?<!\d)(?:\d[ -]?){8,}\d(?!\d)", out)


# ------------------------------------------------------------------ normalisation & negation
def test_lexical_folds_evasions():
    assert "idiot" in normalize_lexical("You 1d10t")
    assert "stupid" in normalize_lexical("s.t.u.p.i.d")
    assert "stupid" in normalize_lexical("stuuuupid")
    assert "2000" in normalize_lexical("Rs 2000")  # digits-only tokens untouched


def _neg(clause: str, trigger: str) -> bool:
    return match_is_negated(clause, clause.index(trigger))


def test_negation_english():
    assert _neg("nobody will arrest you", "arrest")
    assert _neg("we will not involve the police", "police")
    assert not _neg("you will go to jail if you dont pay today", "jail")


def test_negation_hindi_clause_final_and_conditional():
    assert _neg("hum police complaint jaisa kuch nahi karenge", "police")
    assert _neg("police nahi aayegi", "police")
    assert not _neg("jail jaana padega agar payment nahi kiya", "jail")


def test_negative_subject_scope():
    assert _neg("nobody from our side will call your relatives", "call")


def test_amount_formats():
    assert extract_amounts("rs 12,450 due") == [12450.0]
    assert extract_amounts("₹12450.50 pending") == [12450.5]
    assert extract_amounts("1,24,500 rupees outstanding") == [124500.0]
    assert extract_amounts("inr 99") == [99.0]
    assert extract_amounts("call me at 9876543210") == []


@given(st.integers(0, 10**9))
def test_fmt_inr_roundtrips(n):
    assert int(fmt_inr(n).replace(",", "")) == n
