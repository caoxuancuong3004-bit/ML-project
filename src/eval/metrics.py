"""Metrics.

Owner: Kiên | Task: E01
Detection: macro-F1 (primary; promo = negative), scam P/R/F1, PR-AUC, recall and FPR at θ
(θ is the val 1%-FPR threshold, so `recall` is "recall at 1% FPR" on unseen data).
Typing: macro-F1 + per-type F1, (a) on gold scams and (b) end-to-end (flagged AND right type).
Robustness: Δπ = F1(clean) - F1(π(test)), mean ± std over folds.
"""

from __future__ import annotations

import math

import numpy as np

NONE = "none"  # end-to-end typing label for "not flagged as scam" / "not a scam"


def _f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def binary_macro_f1(y_true, y_pred) -> float:
    """Macro-F1 over classes {0, 1}; fast (used inside the bootstrap)."""
    y, p = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    tp, fp, fn = np.sum(y & p), np.sum(~y & p), np.sum(y & ~p)
    tn = len(y) - tp - fp - fn
    return float((_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2)


def detection_metrics(y_true, p_scam, theta: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, p = np.asarray(y_true).astype(int), np.asarray(p_scam, dtype=float)
    pred = (p >= theta).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    both = n_pos > 0 and n_neg > 0
    return {
        "n": int(len(y)), "n_scam": n_pos,
        "macro_f1": binary_macro_f1(y, pred),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / n_pos if n_pos else math.nan,
        "f1": _f1(tp, fp, fn),
        "fpr": fp / n_neg if n_neg else math.nan,
        "pr_auc": float(average_precision_score(y, p)) if both else math.nan,
        "roc_auc": float(roc_auc_score(y, p)) if both else math.nan,
        "theta": float(theta),
    }


def _per_class(true: list, pred: list, labels) -> dict:
    out = {}
    for c in labels:
        tp = sum(t == c and q == c for t, q in zip(true, pred, strict=True))
        fp = sum(t != c and q == c for t, q in zip(true, pred, strict=True))
        fn = sum(t == c and q != c for t, q in zip(true, pred, strict=True))
        out[c] = {"f1": _f1(tp, fp, fn), "support": sum(t == c for t in true)}
    return out


def typing_metrics(type_true, type_pred, end_to_end_mask=None) -> dict:
    """`type_true[i]` is the gold scam type, or None for non-scams.

    Without `end_to_end_mask`: typing on gold scams only (type_pred of those messages).
    With it (bool per message, True = flagged as scam at θ): end-to-end over all messages,
    where an unflagged message predicts "none"; macro-F1 is over the scam types present in gold,
    so a non-scam flagged with type t counts as a false positive for t.
    """
    true = [t if t else None for t in type_true]
    pred = [q if isinstance(q, str) and q else None for q in type_pred]
    if end_to_end_mask is None:
        idx = [i for i, t in enumerate(true) if t is not None]
        t_, p_ = [true[i] for i in idx], [pred[i] or NONE for i in idx]
    else:
        m = list(end_to_end_mask)
        t_ = [t or NONE for t in true]
        p_ = [(q or NONE) if flag else NONE for q, flag in zip(pred, m, strict=True)]
    labels = sorted({t for t in t_ if t != NONE})
    if not labels:
        return {"n": 0, "macro_f1": math.nan, "accuracy": math.nan, "per_type": {}}
    per = _per_class(t_, p_, labels)
    gold = [i for i, t in enumerate(t_) if t != NONE]
    return {
        "n": len(gold),
        "macro_f1": float(np.mean([v["f1"] for v in per.values()])),
        "accuracy": float(np.mean([t_[i] == p_[i] for i in gold])),
        "per_type": per,
    }


def robustness_gap(f1_clean: float, f1_perturbed: float) -> float:
    return float(f1_clean - f1_perturbed)


def mean_std(values) -> dict:
    v = np.asarray([x for x in values if x is not None and not math.isnan(x)], dtype=float)
    if not len(v):
        return {"mean": math.nan, "std": math.nan, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "n": int(len(v))}
