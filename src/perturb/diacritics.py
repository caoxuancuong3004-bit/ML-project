"""Diacritic stripping (including đ -> d).

Owner: Kiên | Task: E02
Only Vietnamese/Latin combining marks (U+0300-U+036F) are removed, so emoji variation
selectors survive. Mask tags and URLs are never touched.
"""

from __future__ import annotations

import unicodedata

from .spans import apply_plain

_D = str.maketrans({"đ": "d", "Đ": "D"})


def _strip(s: str) -> str:
    s = unicodedata.normalize("NFD", s.translate(_D))
    s = "".join(c for c in s if not "̀" <= c <= "ͯ")
    return unicodedata.normalize("NFC", s)


def strip_diacritics(text: str) -> str:
    """'Đường dẫn [PHONE]' -> 'Duong dan [PHONE]'."""
    return apply_plain(text, _strip)


def has_diacritics(text: str) -> bool:
    return _strip(text) != unicodedata.normalize("NFC", text)
