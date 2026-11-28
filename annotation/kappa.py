"""Cohen's κ for label and type, computed BEFORE adjudication.

Owner: Phúc | Task: D10 | Due: 06/12
In:  annotation/pilot_labels.csv or annotation/new_labels.csv (Drive, not git)
     columns: id, a_label, a_type, b_label, b_type
Type κ only on messages both annotators labeled scam. Target label κ >= 0.7.
"""

from __future__ import annotations


def kappa(path: str) -> dict:
    raise NotImplementedError("D10")
