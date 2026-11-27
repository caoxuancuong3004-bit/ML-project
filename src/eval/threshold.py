"""θ: on the fold's val set, the largest-TPR point with FPR <= 1%. Applied unchanged to all
test sets of that fold.

Owner: Kiên | Task: E01 | Due: 02/12
"""

from __future__ import annotations

MAX_FPR = 0.01


def choose_threshold(y_val, p_val, max_fpr: float = MAX_FPR) -> float:
    raise NotImplementedError("E01")
