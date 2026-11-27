"""Near-duplicate removal: character 5-gram Jaccard >= 0.85 (Tran et al. 2026).

Owner: Phúc | Task: D06 | Due: 04/12
In:  data/interim/merged.jsonl
Out: same records + `dup_cluster`; one representative kept per cluster.
Label conflicts inside a cluster -> send to Cường for adjudication.
"""

from __future__ import annotations

JACCARD_THRESHOLD = 0.85
SHINGLE_N = 5


def shingles(text: str, n: int = SHINGLE_N) -> set[str]:
    raise NotImplementedError("D06")


def jaccard(a: set[str], b: set[str]) -> float:
    raise NotImplementedError("D06")


def cluster_near_duplicates(records: list[dict]) -> list[int]:
    """Return a dup_cluster id per record (MinHash LSH candidates + exact check + union-find)."""
    raise NotImplementedError("D06")
