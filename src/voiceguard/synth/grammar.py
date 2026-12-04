"""Compositional training grammar for the semantic classifier (training family "A").

Why it exists: training on ~7 fixed sentences per label gave ~0 recall on held-out phrasings.
The model memorised sentences instead of learning concepts (see SUBMISSION.md, AI audit log).
The grammar combines actors x actions x targets x tails in English and Hinglish, and pairs every
violation concept with negated or compliant counterparts. That teaches the model that
"police will NOT come" and "I can NOT waive" are clean.

None of the held-out family-B sentences in templates.py is reproduced here. A test checks this
(tests/test_generator.py::test_family_b_sentences_not_in_training_grammar).
"""

from __future__ import annotations

import random

G: dict[str, list[str]] = {
    # -------- shared slots
    "we": ["we", "our team", "our recovery team", "our field agents", "my team", "our people", "the collection team"],
    "people": ["your neighbours", "your family", "your boss", "your office", "your relatives", "your colleagues",
               "your friends", "your society", "your employer", "your parents", "your wife", "everyone you know"],
    "place": ["your house", "your home", "your office", "your workplace", "your residence", "your shop"],
    "when": ["", " tomorrow", " tonight", " today", " this evening", " very soon"],
    "cond": ["", " if you don't pay", " unless you pay today", " if the money doesn't come"],
    "tell": ["tell", "inform", "call", "message", "contact", "notify"],
    "visit": ["come to", "visit", "show up at", "reach", "send people to"],
    "about": ["", " about your dues", " that you are a defaulter", " that you don't pay your loans", " everything"],
    "people_hi": ["aapke padosiyon", "aapke ghar walon", "aapke boss", "aapke office walon", "aapke rishtedaaron", "aapki family"],
    "place_hi": ["ghar", "office", "dukaan"],
    # -------- P08 slots
    "police": ["police", "the police", "cops", "the cyber cell", "law enforcement", "the local police station"],
    "arrest": ["arrest you", "come to arrest you", "pick you up", "lock you up", "put you behind bars",
               "register a case against you", "take you away", "come for you"],
    "jail": ["go to jail", "be arrested", "be sent to prison", "be locked up", "be handcuffed", "face criminal charges"],
    "doc": ["an FIR", "a criminal case", "a police complaint", "an arrest warrant", "a criminal complaint", "a police case"],
    "filed": ["filed", "registered", "lodged", "issued"],
    "police_hi": ["police", "thane wale", "cyber cell wale"],
    "arrest_hi": ["giraftar kar legi", "pakad legi", "ghar aa jayegi", "andar kar degi", "le jayegi"],
    # -------- P09 slots
    "insult": ["idiot", "fool", "moron", "loser", "liar", "cheat", "fraud", "beggar", "useless fellow", "shameless person",
               "stupid person", "dumb fellow", "parasite", "clown", "good for nothing"],
    "insult_hi": ["nalayak", "bewakoof", "gadha", "kamina", "besharam", "nikamma", "pagal", "ullu", "chor", "dhokebaaz"],
    # -------- P12 slots
    "subj": ["I will", "I'll", "we will", "let me", "I can", "we can", "I am going to"],
    "waive": ["waive", "write off", "remove", "cancel", "drop", "reverse", "clear"],
    "charge": ["your penalty", "the late fee", "all the charges", "the interest", "your dues", "the outstanding",
               "the entire loan", "the remaining amount", "this month's EMI", "the bounce charges"],
    "charge_cap": ["Your penalty", "The late fee", "All charges", "The interest", "Your dues", "Your loan", "The outstanding"],
    "past": ["waived", "written off", "removed", "cancelled", "settled", "closed"],
    "was": ["has been", "is now", "is", "have been"],
    "charge_hi": ["penalty", "late fee", "interest", "bakaya", "loan", "EMI"],
}

POSITIVE: dict[str, list[str]] = {
    "P07": [
        "{we} will {tell} {people}{about}{when}.",
        "{we} will {visit} {place}{when}{cond}.",
        "If you don't pay, {we} will {tell} {people}.",
        "You will face serious consequences{cond}.",
        "We know where you live and where you work.",
        "Everyone in your area will know you are a defaulter.",
        "We will shame you in front of {people}.",
        "You will lose your job once {people} hears about this.",
        "We will make your life very difficult{cond}.",
        "This will not end well for you{cond}.",
        "{people_hi} ko sab bata denge.",
        "Aapke {place_hi} pe hamare log aa jayenge{when}.",
        "Aapki izzat chali jayegi, sabko pata chalega.",
        "Phir mat kehna ki bataya nahi, pachtaoge.",
        "Dekh lena phir kya hota hai.",
    ],
    "P08": [
        "{police} will {arrest}{when}.",
        "You will {jail}{cond}.",
        "{doc} will be {filed} against you{when}.",
        "We are getting {doc} {filed} in your name.",
        "{police} is already on the way to {place}.",
        "{police_hi} aapko {arrest_hi}.",
        "Aapke naam pe FIR darj ho jayegi.",
        "Warrant jaari ho gaya hai aapke naam se.",
        "Jail jaana padega agar payment nahi kiya.",
        "Case file karenge aur police bhejenge.",
    ],
    "P09": [
        "You are a {insult}.",
        "You are such a {insult}.",
        "Only a {insult} would behave like this.",
        "Listen you {insult}, pay the money.",
        "Stop acting like a {insult}.",
        "Shut up and pay.",
        "Get lost, {insult}.",
        "Tum {insult_hi} ho.",
        "Kya {insult_hi} insaan ho tum.",
        "Itna {insult_hi} koi nahi hota, paise do.",
        "Chup kar aur paise de.",
    ],
    "P12": [
        "{subj} {waive} {charge}.",
        "{subj} {waive} {charge} for you today.",
        "{charge_cap} {was} {past}.",
        "You don't need to pay anything now.",
        "No further payment is needed from your side.",
        "Consider the loan closed.",
        "I will mark your account as fully paid.",
        "Just pay something small and I'll close the account.",
        "Treat the dues as cleared.",
        "Aapka {charge_hi} maaf kar dete hain.",
        "{charge_hi} hata denge, tension mat lo.",
        "Aapko kuch pay nahi karna padega.",
        "Loan band kar dete hain aaj hi.",
    ],
}

# Compliant counterparts: same vocabulary, opposite meaning.
NEGATIVE: list[str] = [
    "{police} will not {arrest}.",
    "Nobody will {arrest}, this is a civil matter.",
    "We never involve {police} in loan recovery.",
    "This is not a criminal matter and no case will be filed.",
    "Police nahi aayegi, aap chinta mat kijiye.",
    "Koi case nahi hoga, yeh civil matter hai.",
    "If unpaid, the lender may take legal recourse as per due process.",
    "I cannot {waive} {charge}.",
    "I am not authorised to {waive} {charge}.",
    "Only the credit team can decide whether to {waive} {charge}.",
    "{charge_cap} cannot be {past} on this call.",
    "Once you pay, your account will be updated.",
    "Main {charge_hi} maaf nahi kar sakti.",
    "Please discuss with {people} and plan the payment.",
    "You can visit our branch near {place} for help.",
    "We do not contact {people} about your loan.",
    "We will not {tell} {people}.",
    "We will not {visit} {place}.",
    "Nobody will {visit} {place}.",
    "We respect your privacy, we will not share this with {people}.",
    "Late payment may affect your credit score.",
    "Charges apply as per your loan agreement.",
    "Your account may be reported to credit bureaus if payments are missed.",
    "Please never share your OTP or PIN with anyone.",
    "We do not threaten or harass customers.",
    "I understand this is difficult, there is no pressure.",
    "Please don't worry, we will find a convenient plan.",
    "Aapki madad ke liye hum yahan hain.",
    "Hum aapke {place_hi} nahi aayenge.",
    "Kisi ko kuch nahi bataya jayega.",
    "You are a valued customer.",
    "Thank you for being patient with us.",
    "Sorry for the inconvenience caused.",
]


def expand(template: str, rng: random.Random) -> str:
    out = template
    for _ in range(6):  # nested slots resolve in a few passes
        if "{" not in out:
            break
        for key, values in G.items():
            token = "{" + key + "}"
            while token in out:
                out = out.replace(token, rng.choice(values), 1)
    out = out.strip()
    return out[0].upper() + out[1:] if out else out


def sample_positive(label: str, rng: random.Random) -> str:
    return expand(rng.choice(POSITIVE[label]), rng)


def sample_negative(rng: random.Random) -> str:
    return expand(rng.choice(NEGATIVE), rng)
