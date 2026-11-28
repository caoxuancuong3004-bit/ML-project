"""Rules baseline: flag if a URL domain is not allow-listed OR text has a scam keyword.

Owner: Kiên | Task: E03 | Due: 04/12 | Depends on: M01 (url_features)
Resources: data/resources/official_domains.txt, data/resources/scam_keywords.txt (frozen)
"""

from __future__ import annotations


def rule_score(text: str) -> float:
    raise NotImplementedError("E03")
