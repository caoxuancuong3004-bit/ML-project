"""Frozen splits.

Owner: Phúc | Task: D06/D07
Out: data/splits/cv5.json          {"meta": {...},
                                    "fold_0": {"train": [...], "val": [...], "test": [...]}, ...}
     data/splits/cross_source.json {"meta": {...}, "train": PUB, "val": PUB, "test": NEW}

- Test folds: StratifiedGroupKFold(5, shuffle, seed 42), stratified on `label|scam_type`,
  grouped on `dup_cluster` (no near-duplicate cluster crosses train/test).
- `val` (~10%) is carved from each fold's training part the same way (1 of 10 folds); it is
  used only for early stopping and for choosing θ.
- cross_source: train/val = PUB, test = every NEW record (dedup keeps PUB representatives, so
  no NEW test message has a near-duplicate in PUB; `check_no_leak` verifies it).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .dedup import JACCARD_THRESHOLD, near_duplicate_pairs

SEED = 42
N_FOLDS = 5
VAL_SPLITS = 10  # val = 1/10 of the training part


def strat_key(r: dict) -> str:
    return f"{r['label']}|{r.get('scam_type') or '-'}"


def _group_kfold(records: Sequence[dict], n_splits: int, seed: int):
    y = [strat_key(r) for r in records]
    groups = [r.get("dup_cluster", i) for i, r in enumerate(records)]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return sgkf.split(np.zeros(len(records)), y, groups)


def _train_val(records: Sequence[dict], seed: int) -> tuple[list[str], list[str]]:
    tr_idx, va_idx = next(iter(_group_kfold(records, VAL_SPLITS, seed)))
    return sorted(records[i]["id"] for i in tr_idx), sorted(records[i]["id"] for i in va_idx)


def make_cv5(records: list[dict], seed: int = SEED, n_folds: int = N_FOLDS) -> dict:
    out: dict = {"meta": {"seed": seed, "n_folds": n_folds, "n": len(records),
                          "stratify": "label|scam_type", "group": "dup_cluster",
                          "val": f"1/{VAL_SPLITS} of train"}}
    for k, (rest_idx, te_idx) in enumerate(_group_kfold(records, n_folds, seed)):
        rest = [records[i] for i in rest_idx]
        train, val = _train_val(rest, seed + k + 1)
        out[f"fold_{k}"] = {"train": train, "val": val,
                            "test": sorted(records[i]["id"] for i in te_idx)}
    return out


def make_cross_source(records: list[dict], seed: int = SEED) -> dict:
    pub = [r for r in records if r["source"] == "PUB"]
    new = [r for r in records if r["source"] == "NEW"]
    train, val = _train_val(pub, seed)
    return {"meta": {"seed": seed, "train": "PUB", "test": "NEW", "n_test": len(new)},
            "train": train, "val": val, "test": sorted(r["id"] for r in new)}


def folds(splits: dict) -> dict[str, dict]:
    """The train/val/test dicts of a split file (cv5 -> 5 folds, cross_source -> 1)."""
    if "train" in splits:
        return {"cross_source": splits}
    return {k: v for k, v in splits.items() if k.startswith("fold_")}


def check_no_leak(records: list[dict], splits: dict, threshold: float = JACCARD_THRESHOLD,
                  check_jaccard: bool = True) -> list[str]:
    """Problems found (empty = OK): overlapping ids, unknown ids, a dup_cluster or a near-duplicate
    pair (Jaccard >= threshold) shared by train/val and test, or test folds that do not cover
    every record exactly once (cv5)."""
    by_id = {r["id"]: r for r in records}
    errs: list[str] = []
    pair_set: set[tuple[str, str]] = set()
    if check_jaccard:
        ids = [r["id"] for r in records]
        for i, j, _ in near_duplicate_pairs([r["text"] for r in records], threshold):
            pair_set.add((ids[i], ids[j]))
            pair_set.add((ids[j], ids[i]))
    test_count: dict[str, int] = {}
    for name, f in folds(splits).items():
        tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
        for a, b, la in ((tr, va, "train/val"), (tr, te, "train/test"), (va, te, "val/test")):
            if a & b:
                errs.append(f"{name}: {len(a & b)} ids in both {la}")
        unknown = (tr | va | te) - by_id.keys()
        if unknown:
            errs.append(f"{name}: {len(unknown)} unknown ids")
            continue
        fit = tr | va
        fit_clusters = {by_id[i].get("dup_cluster") for i in fit}
        shared = [i for i in te if by_id[i].get("dup_cluster") in fit_clusters
                  and by_id[i].get("dup_cluster") is not None]
        if shared:
            errs.append(f"{name}: {len(shared)} test ids share a dup_cluster with train/val")
        leaks = [(a, b) for a, b in pair_set if a in te and b in fit]
        if leaks:
            errs.append(f"{name}: {len(leaks)} near-duplicate pairs across train/val and test")
        for i in te:
            test_count[i] = test_count.get(i, 0) + 1
    if "train" not in splits:
        if set(test_count) != by_id.keys() or any(c != 1 for c in test_count.values()):
            errs.append("cv5 test folds do not cover every record exactly once")
    return errs
