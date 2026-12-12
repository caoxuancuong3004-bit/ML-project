"""Split a message into protected parts (mask tags, URLs) and plain text, so perturbations
only ever touch the plain parts (D4 §6.2 step 2)."""

from __future__ import annotations

import re
from collections.abc import Callable

from src.common.schema import MASK_TAGS

# Any bracketed upper-case tag ([PHONE], [NUMBER], [BANK_ACC], [QC], ...), plus the listed ones
_TAG_RE = re.compile(
    r"\[[A-Z][A-Z0-9_]*\]" + "".join("|" + re.escape(t) for t in MASK_TAGS)
)


def protected_spans(text: str) -> list[tuple[int, int]]:
    """Sorted, non-overlapping (start, end) spans of mask tags and URLs."""
    from src.features.url_features import url_spans

    spans = [(m.start(), m.end()) for m in _TAG_RE.finditer(text)] + url_spans(text)
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def split_protected(text: str) -> list[tuple[str, bool]]:
    """[(piece, is_protected), ...] whose pieces concatenate back to `text`."""
    out, pos = [], 0
    for s, e in protected_spans(text):
        if s > pos:
            out.append((text[pos:s], False))
        out.append((text[s:e], True))
        pos = e
    if pos < len(text):
        out.append((text[pos:], False))
    return out


def apply_plain(text: str, fn: Callable[[str], str]) -> str:
    """Apply `fn` to every unprotected piece of `text` and rejoin."""
    return "".join(p if prot else fn(p) for p, prot in split_protected(text))
