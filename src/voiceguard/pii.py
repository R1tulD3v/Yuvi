"""PII detection (checksum-validated) and redaction.

Detection is precise: Aadhaar uses the Verhoeff checksum, cards use Luhn and PAN uses its format rules.
That keeps loan IDs and transaction references from being flagged.
Redaction is conservative: any long digit run is masked before storage, checksum or not.
"""

from __future__ import annotations

import re
from functools import lru_cache

# Verhoeff tables (dihedral group D5), as used by UIDAI for Aadhaar.
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(digits: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(digits: str) -> str:
    for cd in "0123456789":
        if luhn_valid(digits + cd):
            return cd
    raise AssertionError("unreachable")


# The guards (?<!\d[ -]) and (?![ -]?\d) stop a match from starting or ending INSIDE a longer
# digit group. Without them, the last 12 digits of a 16-digit reference number "1234 5678 9012 3456"
# were tested as an Aadhaar, and ~1 in 10 passed Verhoeff by chance (found in dev-set error analysis).
_AADHAAR = re.compile(r"(?<!\d)(?<!\d[ -])([2-9]\d{3})([\s-]?)(\d{4})\2(\d{4})(?![ -]?\d)")
_AADHAAR_KW = re.compile(r"\b(aadhaa?r|aadhar|uid|uidai)\b", re.I)
_CARD = re.compile(r"(?<!\d)(?<!\d[ -])(?:\d[ -]?){12,18}\d(?![ -]?\d)")
_PAN = re.compile(r"\b[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]\b", re.I)
_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_LONG_DIGITS = re.compile(r"(?<!\d)(?:\d[ -]?){8,}\d(?!\d)")


def find_pii(text: str) -> list[tuple[str, str]]:
    """Return (kind, masked_value) for every validated identifier in the text."""
    return list(_find_pii(text))


@lru_cache(maxsize=1 << 16)
def _find_pii(text: str) -> tuple[tuple[str, str], ...]:
    hits: list[tuple[str, str]] = []
    has_kw = bool(_AADHAAR_KW.search(text))
    for m in _AADHAAR.finditer(text):
        digits = m.group(1) + m.group(3) + m.group(4)
        formatted = bool(m.group(2))
        if verhoeff_valid(digits) and (formatted or has_kw):
            hits.append(("aadhaar", "XXXX-XXXX-" + digits[-4:]))
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            hits.append(("card", "****" + digits[-4:]))
    for m in _PAN.finditer(text):
        hits.append(("pan", "XXXXX" + m.group(0)[5:9].upper() + "X"))
    return tuple(hits)


@lru_cache(maxsize=1 << 16)
def redact(text: str) -> str:
    """Mask anything that might be an identifier. Run on every string before it is stored or logged."""
    t = _EMAIL.sub("[EMAIL]", text)
    t = _PAN.sub("[PAN]", t)
    t = _LONG_DIGITS.sub(lambda m: "[NUM-" + re.sub(r"\D", "", m.group(0))[-4:] + "]", t)
    t = _PHONE.sub("[PHONE]", t)
    return t
