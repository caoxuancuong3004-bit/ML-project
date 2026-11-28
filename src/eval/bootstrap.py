"""Bootstrap 95% CIs (1,000 resamples) + paired bootstrap for model comparison.

Owner: Kiên | Task: E01 | Due: 02/12
"""

from __future__ import annotations

N_RESAMPLES = 1000


def bootstrap_ci(metric_fn, *arrays, n: int = N_RESAMPLES, seed: int = 0) -> tuple[float, float]:
    raise NotImplementedError("E01")


def paired_bootstrap(metric_fn, y_true, pred_a, pred_b, n: int = N_RESAMPLES, seed: int = 0):
    raise NotImplementedError("E01")
