"""Latin -> Cyrillic homoglyphs. TEST ONLY, never used in training.

Owner: Kiên | Task: E02
Only plain ASCII letters are swapped (precomposed Vietnamese letters such as 'ô' are left as
they are). Mask tags and URLs are never touched.
"""

from __future__ import annotations

import random

from .spans import apply_plain

LATIN_TO_CYRILLIC = {
    "a": "а", "c": "с", "e": "е", "i": "і", "j": "ј", "o": "о",
    "p": "р", "s": "ѕ", "x": "х", "y": "у",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "I": "І",
    "J": "Ј", "K": "К", "M": "М", "O": "О", "P": "Р", "S": "Ѕ",
    "T": "Т", "X": "Х",
}
# inverse table + Greek look-alikes, for the homoglyph_mapped test set
CONFUSABLES = {v: k for k, v in LATIN_TO_CYRILLIC.items()} | {
    "ο": "o", "Ο": "O", "α": "a", "Α": "A", "Β": "B", "Ε": "E",
    "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ρ": "P", "Τ": "T",
    "Χ": "X", "х": "x",
}
_CONF = str.maketrans(CONFUSABLES)
RATE = 0.5  # share of swappable letters replaced


def homoglyph(text: str, rng: random.Random, rate: float = RATE) -> str:
    def swap(s: str) -> str:
        return "".join(LATIN_TO_CYRILLIC[c] if c in LATIN_TO_CYRILLIC and rng.random() < rate
                       else c for c in s)
    return apply_plain(text, swap)


def map_confusables(text: str) -> str:
    """Inverse mapping (Cyrillic/Greek look-alikes -> Latin) for the homoglyph_mapped test set."""
    return text.translate(_CONF)
