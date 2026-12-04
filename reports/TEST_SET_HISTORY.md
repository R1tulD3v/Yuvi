# Evaluation history (every look at held-out data, in order)

The point of this file is honesty about test-set reuse. Each row is a time the system was scored on data
that was *not* used for training. "Changes before" lists what was modified after the previous look.

| # | Data | Calls | Micro P / R / F1 | Macro F1 | Clean false-alarm | Changes before this look |
|---|------|------:|------------------|---------:|------------------:|--------------------------|
| 1 | Family B (then called "held-out") | 19,964 | 0.947 / 0.940 / 0.943 | 0.921 | 0.029 | first end-to-end run |
| - | *B re-labelled as the **dev set**.* I had looked at B's errors and fixed them (Hinglish negation, PII regex guards, P15 Hinglish patterns), so B was no longer a fair test. Family C templates were written and frozen at this point, before any further tuning. | | | | | |
| 2 | Family C v1 (frozen test) | 19,964 | 0.902 / 0.837 / 0.868 | 0.830 | 0.049 | none since C was frozen |
| 3 | Family C v2 | 19,964 | 0.916 / 0.857 / 0.885 | 0.853 | 0.033 | two *generic* fixes found via B errors, not C errors: off-script routing to the judge; negative-subject negation ("nobody will...") |
| 4 | Family C final (headline) | 99,800 | 0.915 / 0.855 / 0.884 | 0.853 | 0.031 | performance only (memoisation, faster baseline); decisions identical by digest |

Per-policy on C v1 vs final (the semantic policies are where generalisation is weakest):

| Policy | C v1 F1 | C final F1 |
|---|---:|---:|
| P07 threats | 0.125 | 0.403 |
| P08 false legal threats | 0.300 | 0.397 |
| P09 abuse | 0.308 | 0.252 |
| P12 unauthorised waiver | 0.887 | 0.888 |
| P06 credential solicitation | 0.837 | 0.854 |

Because C was scored more than once (looks 2-4), it is now slightly contaminated. Row 2 is the cleanest
estimate of first-contact performance. A fresh family D would be needed for an untouched number.
