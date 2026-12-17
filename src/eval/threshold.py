"""θ: on the fold's val set, the largest-TPR point with FPR <= 1%. Applied unchanged to all
test sets of that fold. A message is flagged as scam iff p_scam >= θ.

All models use val, so their F1 is comparable. With ~125 val negatives, 1% FPR allows a single
false positive, so one hard or mislabeled val negative can push θ far up (v0 fold 3: SVM recall
0.17 at θ, PR-AUC 0.99): always report PR-AUC too. The baselines can also apply the rule to
out-of-fold train+val scores (eval.theta_source: oof; see src.baselines.common).

Owner: Kiên | Task: E01
"""

from __future__ import annotations

import numpy as np

MAX_FPR = 0.01


def choose_threshold(y_val, p_val, max_fpr: float = MAX_FPR) -> float:
    """Largest TPR with FPR <= max_fpr on val (ties: the highest threshold, i.e. lowest FPR).

    If not even one scam can be flagged within the FPR budget, θ is set just above the highest
    score so that nothing is flagged. With a single class in val, θ = 0.5.
    """
    from sklearn.metrics import roc_curve

    y_val, p_val = np.asarray(y_val).astype(int), np.asarray(p_val, dtype=float)
    if len(np.unique(y_val)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_val, p_val)
    ok = np.flatnonzero(fpr <= max_fpr)  # never empty: the first ROC point has FPR 0
    i = ok[np.argmax(tpr[ok])]
    if not np.isfinite(thr[i]):
        return float(np.nextafter(p_val.max(), np.inf))
    return float(thr[i])
