"""Latin -> Cyrillic homoglyphs. TEST ONLY, never used in training.

Owner: Kiên | Task: E02 | Due: 02/12
"""

from __future__ import annotations

import random


def homoglyph(text: str, rng: random.Random) -> str:
    raise NotImplementedError("E02")


def map_confusables(text: str) -> str:
    """Inverse mapping (Cyrillic look-alikes -> Latin) for the homoglyph_mapped test set."""
    raise NotImplementedError("E02")
