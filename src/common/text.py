"""Text helpers shared by the data pipeline (no dependency on src.perturb)."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")
_SPACES = re.compile(r"[^\S\n]+")  # whitespace except newline
_BLANK_LINES = re.compile(r"\n{2,}")


def normalize_text(text: str) -> str:
    """NFC, drop zero-width chars, unify newlines, collapse spaces, strip each line."""
    text = unicodedata.normalize("NFC", str(text))
    text = _ZERO_WIDTH.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n", text).strip()


def fold_text(text: str) -> str:
    """NFKC, lowercase, đ -> d, combining marks dropped: 'Đơn HÀNG' -> 'don hang'.
    For keyword matching only (thuế and thuê both become 'thue'); never feed it to a model."""
    text = unicodedata.normalize("NFKC", str(text))  # 𝙉𝙝 -> Nh, ｆｕｌｌ-width -> ascii
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def has_diacritics(text: str) -> bool:
    """True if the text has any Vietnamese/Latin diacritic (combining mark U+0300-U+036F) or đ/Đ.
    Variation selectors and emoji modifiers do not count."""
    if "đ" in text or "Đ" in text:
        return True
    return any("̀" <= c <= "ͯ" for c in unicodedata.normalize("NFD", text))
