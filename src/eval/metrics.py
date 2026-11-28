"""Metrics.

Owner: Kiên | Task: E01 | Due: 02/12
Detection: macro-F1 (primary; promo = negative), scam P/R/F1, PR-AUC, recall @ 1% FPR.
Typing: macro-F1 + per-type F1, on gold scams and end-to-end.
Robustness: Δπ = F1(clean) - F1(π(test)), mean ± std over folds.
"""

from __future__ import annotations


def detection_metrics(y_true, p_scam, theta: float) -> dict:
    raise NotImplementedError("E01")


def typing_metrics(type_true, type_pred, end_to_end_mask=None) -> dict:
    raise NotImplementedError("E01")


def robustness_gap(f1_clean: float, f1_perturbed: float) -> float:
    raise NotImplementedError("E01")
