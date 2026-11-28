"""PhoBERT preprocessing: protect mask tags, VnCoreNLP word segmentation, cache.

Owner: Cường | Task: M02 | Due: 02/12
- [PHONE] -> PHONETAG etc. before segmentation so brackets are not split.
- Cache segmented text per test set (VnCoreNLP needs Java; pre-segment off Colab if needed).
- Truncate to 256 subwords (vinai/phobert-base).
"""

from __future__ import annotations

MAX_SUBWORDS = 256


def protect_tags(text: str) -> str:
    raise NotImplementedError("M02")


def segment(texts: list[str]) -> list[str]:
    raise NotImplementedError("M02")
