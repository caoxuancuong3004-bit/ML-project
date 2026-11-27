"""Mask PII with the shared tag set (src.common.schema.MASK_TAGS). Keep URLs.

Owner: Phúc | Task: D05 | Due: 03/12
Regex pass first, then a manual check of every message.
"""

from __future__ import annotations


def mask_pii(text: str) -> str:
    raise NotImplementedError("D05")
