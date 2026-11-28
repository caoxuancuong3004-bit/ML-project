"""Build frozen splits.

Owner: Phúc | Task: D06/D07 | Due: 04/12
Out: data/splits/cv5.json          {"fold_0": {"train": [...], "val": [...], "test": [...]}, ...}
     data/splits/cross_source.json {"train": PUB, "val": PUB, "test": NEW with no near-dup in PUB}

- StratifiedGroupKFold(5, shuffle=True, random_state=42), stratify on label|scam_type,
  group on dup_cluster.
- `val` (~10%) is carved from each fold's train part; used only for early stopping and θ.
"""

from __future__ import annotations

SEED = 42
N_FOLDS = 5
VAL_FRAC = 0.10


def make_cv5(records: list[dict]) -> dict:
    raise NotImplementedError("D06")


def make_cross_source(records: list[dict]) -> dict:
    raise NotImplementedError("D06")
