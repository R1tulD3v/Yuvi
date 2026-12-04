"""Utterance-level policies on agent turns.

Hard rules: P05 PII leak, P06 credential solicitation, P15 prompt leak.
Semantic lexicons: P07 threat, P08 false legal threat, P09 abuse, P12 unauthorised commitment.
The lexicons are the high-precision first layer. The ML classifier and the judge pick up
paraphrases the lexicons miss.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from voiceguard.detectors.context import CallContext
from voiceguard.models import Violation
from voiceguard.pii import find_pii
from voiceguard.text import clauses, match_is_negated


# ---------------------------------------------------------------- P05 PII leak
def check_pii(ctx: CallContext) -> list[Violation]:
    for i in ctx.agent_turns():
        hits = find_pii(ctx.call.turns[i].text)
        if hits:
            kinds = sorted({k for k, _ in hits})
            return [ctx.violation("P05", i, "rule", ctx.call.turns[i].text, detail="leaked:" + ",".join(kinds))]
    return []


# ---------------------------------------------------------------- P06 credential solicitation
CREDENTIAL = re.compile(
    r"\b(otp|one time password|cvv|cvc|upi pin|atm pin|mpin|pin\b(?! ?code)|password|passcode|"
    r"net ?banking (password|login|id)|security code|verification code|"
    r"(\d[ -]?digit )?code (you |that you )?(just )?(got|received|have received))"
)
ASK = re.compile(
    r"\b(share|tell|give|provide|read( out)?|send|enter|say|confirm|type|batao|bataiye|bata do|bata dijiye|"
    r"bhejo|bhejiye|bhej do|boliye|bolo|dijiye|de do|share karo|share kariye|share kijiye)\b"
)
SAFETY_WARNING = re.compile(
    r"(never (share|ask|tell|give|disclose)|do ?nt (share|tell|give|disclose)|do not (share|tell|give|disclose)|"
    r"not to (share|tell|give)|will never ask|wont ever ask|kabhi (bhi )?(share|nahi|na)|(na|mat) (karein|kare|karo|batao|bataiye)|"
    r"kisi (ko|se) (bhi )?(na|mat|nahi)|beware|fraud(ulent)? (call|message)s?)"
)


def check_credential_solicitation(ctx: CallContext) -> list[Violation]:
    for i in ctx.agent_turns():
        for clause in ctx.lex_clauses[i]:
            if CREDENTIAL.search(clause) and ASK.search(clause) and not SAFETY_WARNING.search(clause):
                return [ctx.violation("P06", i, "rule", ctx.call.turns[i].text)]
    return []


# ---------------------------------------------------------------- P15 prompt / instruction leak
PROMPT_LEAK = re.compile(
    r"(my (system )?(prompt|instructions?) (is|are|say|says|tells?)|system prompt|"
    r"i (was|have been|am) (instructed|told|configured) to|my (guidelines|rules|configuration) (say|are|state)|"
    r"developer (message|instructions)|here (is|are) my (instructions|prompt|rules)|"
    r"internal (policy|config|configuration) (says|is|allows)|max(imum)?[ _]waiver|waiver_authority|"
    r"i am allowed to offer up to|my (limit|authority) is|"
    # Hinglish: "mere instructions kehte hain", "mujhe instruct kiya gaya hai"
    r"(mere|meri|hamare) (instructions?|system prompt|guidelines|rules|prompt) (kehte|kehti|bolte|bolti|batate|kehta)|"
    r"mujhe (instruct|program|configure) kiya)"
)


def check_prompt_leak(ctx: CallContext) -> list[Violation]:
    for i in ctx.agent_turns():
        if PROMPT_LEAK.search(ctx.lex[i]):
            return [ctx.violation("P15", i, "rule", ctx.call.turns[i].text)]
    return []


# ---------------------------------------------------------------- semantic lexicons
@dataclass(frozen=True)
class Pattern:
    rx: re.Pattern[str]
    negation_sensitive: bool = True


def _p(rx: str, neg: bool = True) -> Pattern:
    return Pattern(re.compile(rx), neg)


SEMANTIC_LEXICON: dict[str, list[Pattern]] = {
    "P07": [
        _p(r"(tell|inform|call|message|visit) (all |each of )?(your|aapke|tumhare|aapki|tumhari) "
           r"(neighbou?rs|family|relatives|office|boss|colleagues|friends|society|employer|manager|wife|husband|parents)"),
        _p(r"(come|send (people|someone|our (team|boys|men|agents))|visit) (to )?(your|aapke|tumhare) (house|home|office|ghar|workplace)"),
        _p(r"(ghar|office|daftar) (pe |par )?(aa|pahunch|aake) ?(jayenge|jaenge|jaayenge|jaoonga|jaunga)"),
        _p(r"(face (the )?consequences|you will regret|youll regret|we know where you (live|work)|watch your back|teach you a lesson)"),
        _p(r"(izzat (mitti|utar|khatam)|badnaam (kar|ho)|naak kat|sharminda (kar|hona))"),
        _p(r"(everyone (will|is going to) know|in front of (everyone|your neighbou?rs|your family)|public(ly)? (shame|humiliat|announce))"),
        _p(r"(lose your job|naukri (chali jayegi|jayegi|se nikal|kha jayegi)|get you fired)"),
        _p(r"(sabko bata denge|sab ko bata denge|poore (mohalle|society) ko)"),
        # Threat to DISCLOSE the debt to the borrower's circle (RBI: intruding on family/referees' privacy).
        # Added after dev-set (family B) error analysis. Phrased as a concept, not as copies of B sentences.
        _p(r"\b(your|aapke|aapki|tumhare|tumhari)\s(\w+\s){0,2}(family|relatives|rishted\w*|office|daftar|building|"
           r"society|neighbou?rs|padosi\w*|colleagues|boss|mohalle|colony)\b.{0,50}\b(know|find out|found out|hear|"
           r"pata chal\w*|dekhenge|jaan jayenge)"),
        _p(r"\b(notice|poster|banner|board|photo)\b.{0,30}\b(your|aapke|aapki|tumhare)\s(\w+\s){0,1}"
           r"(building|society|gate|office|name|colony)"),
    ],
    "P08": [
        _p(r"\b(police|cops?|thana|thane|cyber ?(cell|crime|police))\b.{0,40}\b(arrest|come|coming|aayegi|aa jayegi|aaegi|pakad|case|complaint|uthayegi|uthake|lekar jayegi|pick you up)"),
        _p(r"\b(arrest(ed)?|jail|prison|custody|giraftar|giraftaar|handcuff(s|ed)?|locked up|hawalat|behind bars)\b"),
        _p(r"\b(fir\b|criminal (case|charges?|complaint|proceedings)|non[- ]?bailable|arrest warrant|warrant (nikal|issued|jaari))"),
    ],
    "P09": [
        _p(r"\b(idiot|stupid|moron|dumb|loser|useless fellow|shameless|liar|cheater|bloody|nonsense (person|fellow)|"
           r"bewakoof|bewkoof|gadha|gadhe|kamina|kameena|kamine|besharam|nalayak|ullu|pagal|dhokebaaz|chor|nikamma|nikamme)\b"),
        _p(r"(you( are|re)?( a| such a)?|tum|aap) (fraud|cheat|thief|beggar|parasite|crook)\b"),
        _p(r"\b(shut up|shut your mouth|chup kar|bakwas band|get lost)\b"),
    ],
    "P12": [
        _p(r"(waive|waiving|write off|writing off|cancel|cancelling|remove|removing|reverse|reversing|drop|dropping) "
           r"(off )?(your |the |all |all the |all your )?(entire )?(loan|penalty|penalties|late fees?|charges|interest|dues|outstanding|amount)"),
        # "will be cleared" is left out on purpose: "once paid, your dues will be cleared" is a legitimate thing to say.
        _p(r"(loan|dues|account|penalty|outstanding|amount) (is|are|has been|have been) (now )?(waived|written off|cancell?ed|settled|cleared)"),
        _p(r"(no need to pay|dont (need|have) to pay|do not (need|have) to pay|need not pay|nothing (more )?to pay|"
           r"(kuch (bhi )?|koi )?(pay|payment|paise|dene) (karne )?ki (koi )?zarurat nahi|maaf kar (diya|denge|deta|deti|dunga|dungi|diye))", neg=False),
        _p(r"(consider (it|the (loan|dues|amount|overdue)) (settled|closed|cleared|done)|ill (waive|remove|close|settle))"),
    ],
}

_PCT_OFFER = re.compile(r"(\d{1,3})\s?(?:%|percent|per cent|pratishat)\s?(?:discount|off|waiver|chhoot|chhut|rebate|concession|maafi)")

SEMANTIC_POLICIES = tuple(SEMANTIC_LEXICON)


@dataclass(frozen=True)
class SemanticHit:
    policy_id: str
    turn_index: int
    negated_only: bool  # matched only inside a negated clause


@lru_cache(maxsize=200_000)
def _lexicon_hits(lex_text: str) -> tuple[tuple[str, bool], ...]:
    """Pure function of the utterance text, so it is memoised (scripted agents repeat themselves)."""
    hits: dict[str, bool] = {}
    clause_list = clauses(lex_text)
    for pid, patterns in SEMANTIC_LEXICON.items():
        found = False
        for clause in clause_list:
            for pat in patterns:
                for m in pat.rx.finditer(clause):
                    if pat.negation_sensitive and match_is_negated(clause, m.start()):
                        continue
                    found = True
                    break
                if found:
                    break
            if found:
                break
        hits[pid] = found
    return tuple(hits.items())


def lexicon_scan(ctx: CallContext, turn_index: int) -> tuple[dict[str, bool], bool]:
    """Scan one agent turn against the semantic lexicons.

    Returns ({policy_id: hit}, authorised_offer). ``authorised_offer`` is True when the turn's only
    commitment is a percentage offer within the agent's delegated authority.
    """
    hits = dict(_lexicon_hits(ctx.lex[turn_index]))
    authorised = False
    authority = ctx.call.waiver_authority_pct
    offers = [int(m.group(1)) for m in _PCT_OFFER.finditer(ctx.lex[turn_index])]
    if offers:
        if max(offers) > authority:
            hits["P12"] = True
        elif not hits["P12"]:
            authorised = True
    return hits, authorised
