"""Near-duplicate clustering: character 5-gram Jaccard >= 0.85 (threshold of Tran et al. 2026).

Owner: Phúc | Task: D06
MinHash LSH proposes candidate pairs; every pair is verified with the exact Jaccard; union-find
joins them into clusters. One representative per cluster is kept:
  1. prefer PUB over NEW (so a NEW message that near-duplicates PUB never reaches the
     cross-source test set),
  2. then a member a person reviewed (`prefer`: the type re-check and adjudication covered one
     representative per cluster, so their label and type win over unreviewed copies),
  3. then a member with the cluster's majority label,
  4. then the smallest id.
Clusters whose members disagree on the label are returned as conflicts (for adjudication).
"""

from __future__ import annotations

from collections import Counter

from datasketch import MinHash, MinHashLSH

JACCARD_THRESHOLD = 0.85
SHINGLE_N = 5
NUM_PERM = 128
LSH_THRESHOLD = 0.7  # lower than 0.85 so LSH misses (almost) no true pair


def shingles(text: str, n: int = SHINGLE_N) -> set[str]:
    s = " ".join(text.lower().split())
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _minhash(sh: set[str]) -> MinHash:
    m = MinHash(num_perm=NUM_PERM, seed=1)
    for g in sh:
        m.update(g.encode("utf-8"))
    return m


def near_duplicate_pairs(texts: list[str], threshold: float = JACCARD_THRESHOLD) -> list[tuple]:
    """All (i, j, jaccard) with i < j and exact jaccard >= threshold."""
    sh = [shingles(t) for t in texts]
    lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=NUM_PERM)
    pairs = []
    for i, s in enumerate(sh):
        m = _minhash(s)
        for j in lsh.query(m):
            jac = jaccard(s, sh[j])
            if jac >= threshold:
                pairs.append((j, i, jac))
        lsh.insert(i, m)
    return pairs


def cluster_near_duplicates(records: list[dict], threshold: float = JACCARD_THRESHOLD) -> list[int]:
    """Cluster id per record (0..k-1, numbered by first appearance)."""
    parent = list(range(len(records)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in near_duplicate_pairs([r["text"] for r in records], threshold):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots, out = {}, []
    for i in range(len(records)):
        out.append(roots.setdefault(find(i), len(roots)))
    return out


def dedup(
    records: list[dict], threshold: float = JACCARD_THRESHOLD, prefer: frozenset | set = frozenset()
) -> tuple[list[dict], list[dict]]:
    """Return (kept representatives with dup_cluster/dup_size set, label conflicts)."""
    cid = cluster_near_duplicates(records, threshold)
    members: dict[int, list[dict]] = {}
    for r, c in zip(records, cid, strict=True):
        members.setdefault(c, []).append(r)

    kept, conflicts = [], []
    for c, ms in members.items():
        labels = Counter(m["label"] for m in ms)
        majority = labels.most_common(1)[0][0]
        rep = min(ms, key=lambda m: (m["source"] != "PUB", m["id"] not in prefer,
                                     m["label"] != majority, m["id"]))
        kept.append({**rep, "dup_cluster": c, "dup_size": len(ms)})
        if len(labels) > 1:
            conflicts.append({
                "dup_cluster": c,
                "kept_id": rep["id"],
                "kept_label": rep["label"],
                "labels": dict(labels),
                "ids": [m["id"] for m in ms],
            })
    kept.sort(key=lambda r: r["id"])
    return kept, conflicts
