"""Obfuscation: separators inside words (n.h.a.n), random spacing, digit-for-letter swaps (5-15%).

Owner: Kiên | Task: E02
`obfuscate(text, rng)` picks ONE of the three operations at random. Mask tags and URLs are never
touched. Deterministic given the rng state: training uses Random(seed + epoch), test sets a fixed
seed (schema.TESTSET_SEED).
"""

from __future__ import annotations

import random
import re

from .spans import split_protected

OPS = ("separators", "spacing", "leet")
SEPARATORS = (".", "-", "_", "*", " ")
LEET = {"o": "0", "O": "0", "i": "1", "I": "1", "l": "1", "a": "4", "A": "4",
        "e": "3", "E": "3", "s": "5", "S": "5", "t": "7", "T": "7", "g": "9", "b": "8"}
WORD_FRAC = 0.3  # share of eligible words hit by separators / spacing
LEET_RATE = (0.05, 0.15)

_WORD = re.compile(r"[^\W\d_]{3,}")  # letters only (Vietnamese included), >= 3 chars


def _word_op(pieces, rng: random.Random, change) -> list[str]:
    words = [(i, m) for i, (p, prot) in enumerate(pieces) if not prot for m in _WORD.finditer(p)]
    if not words:
        return [p for p, _ in pieces]
    k = max(1, round(WORD_FRAC * len(words)))
    hit = {(i, m.start()) for i, m in rng.sample(words, k)}
    out = []
    for i, (p, prot) in enumerate(pieces):
        if prot:
            out.append(p)
            continue
        out.append(_WORD.sub(lambda m, i=i: change(m.group(0)) if (i, m.start()) in hit
                             else m.group(0), p))
    return out


def separators(text: str, rng: random.Random) -> str:
    """'nhận thưởng' -> 'n.h.ậ.n thưởng' (a random share of words, one separator per word)."""
    def change(w):
        return rng.choice(SEPARATORS).join(w)
    return "".join(_word_op(split_protected(text), rng, change))


def spacing(text: str, rng: random.Random) -> str:
    """'tài khoản' -> 'tà i khoả n' (one or two random spaces inside chosen words)."""
    def change(w):
        cuts = sorted(rng.sample(range(1, len(w)), min(len(w) - 1, rng.choice((1, 2)))))
        parts, prev = [], 0
        for c in cuts:
            parts.append(w[prev:c])
            prev = c
        return " ".join([*parts, w[prev:]])
    return "".join(_word_op(split_protected(text), rng, change))


def leet(text: str, rng: random.Random) -> str:
    """Swap 5-15% of the swappable letters for look-alike digits (o->0, i->1, a->4, ...)."""
    pieces = split_protected(text)
    slots = [(i, j) for i, (p, prot) in enumerate(pieces) if not prot
             for j, c in enumerate(p) if c in LEET]
    if not slots:
        return text
    k = max(1, round(rng.uniform(*LEET_RATE) * len(slots)))
    chosen = set(rng.sample(slots, k))
    out = []
    for i, (p, prot) in enumerate(pieces):
        if prot:
            out.append(p)
        else:
            out.append("".join(LEET[c] if (i, j) in chosen else c for j, c in enumerate(p)))
    return "".join(out)


_FNS = {"separators": separators, "spacing": spacing, "leet": leet}


def obfuscate(text: str, rng: random.Random, op: str | None = None) -> str:
    return _FNS[op or rng.choice(OPS)](text, rng)
