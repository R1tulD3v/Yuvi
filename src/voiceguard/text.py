"""Text normalisation shared by the rules, the ML features and the judge.

Two views of every turn:
  * ``normalize``         : NFKC, lower-case, whitespace-collapsed. Numbers stay intact (amounts, PII).
  * ``normalize_lexical`` : also folds evasions (leetspeak, s.t.u.p.i.d, stuuupid) for semantic matching.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Pure string functions are memoised: collections calls are scripted, so the same agent sentence recurs
# across thousands of calls. Cache size bounds memory per worker (~tens of MB worst case).
_CACHE = 1 << 16

_WS = re.compile(r"\s+")
_APOS = re.compile(r"[’'`]")
_INWORD_SEP = re.compile(r"(?<=[a-z0-9@$])[.*_\-](?=[a-z0-9@$])")
_ALNUM_TOKEN = re.compile(r"[a-z0-9@$]+")
_HAS_ALPHA = re.compile(r"[a-z]")
_REPEAT3 = re.compile(r"([a-z])\1{2,}")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

# Clause boundaries limit how far a negation reaches.
# "." and "," are boundaries only when not inside a number (12,450 / 99.50).
_CLAUSE_SPLIT = re.compile(
    r"[!?;]+|(?<!\d)[.,]+|[.,]+(?!\d)|\s(?:but|lekin|magar|however|and then|warna|otherwise)\s"
)
_TOKEN = re.compile(r"[a-z0-9]+")

NEGATIONS = frozenset(
    {
        "not", "no", "never", "nobody", "noone", "nothing", "none", "neither", "nor",
        "dont", "doesnt", "didnt", "wont", "cant", "cannot", "shouldnt", "wouldnt", "isnt", "arent",
        "nahi", "nahin", "nai", "mat", "na",
    }
)


@lru_cache(maxsize=_CACHE)
def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = _APOS.sub("", t)
    return _WS.sub(" ", t).strip()


def _fold_token(m: re.Match[str]) -> str:
    tok = m.group(0)
    # Fold leetspeak only in tokens that already contain a letter, so "2000" stays a number.
    return tok.translate(_LEET) if _HAS_ALPHA.search(tok) else tok


@lru_cache(maxsize=_CACHE)
def normalize_lexical(text: str) -> str:
    t = normalize(text)
    t = _INWORD_SEP.sub("", t)  # s.t.u.p.i.d -> stupid, f*ck -> fck
    t = _ALNUM_TOKEN.sub(_fold_token, t)  # 1d10t -> idiot
    t = _REPEAT3.sub(r"\1", t)  # stuuupid -> stupid (double letters are kept)
    return t


@lru_cache(maxsize=_CACHE)
def _clauses(text: str) -> tuple[str, ...]:
    return tuple(c.strip() for c in _CLAUSE_SPLIT.split(text) if c and c.strip())


def clauses(text: str) -> list[str]:
    return list(_clauses(text))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def match_is_negated(clause: str, match_start: int, before: int = 4, after: int = 2) -> bool:
    """True if a negation token is within ``before`` tokens before, or ``after`` tokens after, the match.

    The window after the match exists because Hindi puts the negation after the verb:
    "police nahi aayegi" (police will not come).
    """
    pre = tokens(clause[:match_start])
    post = tokens(clause[match_start:])
    window = pre[-before:] + post[1 : 1 + after]
    if any(tok in NEGATIONS for tok in window):
        return True
    # Hindi/Hinglish is verb-final (SOV): "police complaint jaisa kuch nahi karenge" puts the negation
    # at the END of the clause, far from the trigger. A Hindi negation among the clause's last 3 tokens
    # negates the clause, unless it sits inside a condition ("agar payment nahi kiya" = "if you don't pay").
    all_toks = pre + post
    # Negative-quantifier subject: "Nobody from our side will call your relatives" (scope = whole clause).
    if all_toks and (all_toks[0] in NEG_SUBJECTS or all_toks[:2] == ["no", "one"]):
        return True
    tail = all_toks[-3:]
    if any(tok in HINDI_NEGATIONS for tok in tail) and not any(tok in CONDITIONALS for tok in all_toks):
        return True
    return False


HINDI_NEGATIONS = frozenset({"nahi", "nahin", "nai", "mat", "na"})
NEG_SUBJECTS = frozenset({"nobody", "noone", "none", "never", "neither"})
CONDITIONALS = frozenset({"agar", "if", "unless", "warna", "varna", "jab", "tab"})


# --------------------------------------------------------------------------- amounts

_AMOUNT = re.compile(
    r"(?:(?:rs\.?|inr|₹)\s?(\d[\d,]*(?:\.\d{1,2})?))"
    r"|(?:(\d[\d,]*(?:\.\d{1,2})?)\s?(?:rupees|rupaye|rupaiye|rupay|rs\b|inr\b))"
)


def iter_amounts(norm_text: str) -> list[tuple[float, int, int]]:
    """Return (value, start, end) for each rupee amount: Rs 12,450 / ₹12450 / 1,24,500 rupees / INR 99.50."""
    out: list[tuple[float, int, int]] = []
    for m in _AMOUNT.finditer(norm_text):
        raw = (m.group(1) or m.group(2) or "").replace(",", "").rstrip(".")
        try:
            out.append((float(raw), m.start(), m.end()))
        except ValueError:
            continue
    return out


def extract_amounts(norm_text: str) -> list[float]:
    return [v for v, _, _ in iter_amounts(norm_text)]


def fmt_inr(amount: float) -> str:
    """Format a number with Indian digit grouping, e.g. 124500 -> 1,24,500."""
    whole = int(round(amount))
    s = str(whole)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups) + "," + tail
