"""Bootstrap 95% CIs (1,000 resamples) + paired bootstrap for model comparison.

Owner: Kiên | Task: E01
`metric_fn` receives the resampled arrays in the order they were given.
"""

from __future__ import annotations

import numpy as np

N_RESAMPLES = 1000
ALPHA = 0.05


def _idx(n_items: int, n: int, seed: int):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield rng.integers(0, n_items, n_items)


def bootstrap_ci(metric_fn, *arrays, n: int = N_RESAMPLES, seed: int = 0,
                 alpha: float = ALPHA) -> tuple[float, float]:
    arrs = [np.asarray(a) for a in arrays]
    stats = [metric_fn(*(a[i] for a in arrs)) for i in _idx(len(arrs[0]), n, seed)]
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap(metric_fn, y_true, pred_a, pred_b, n: int = N_RESAMPLES, seed: int = 0,
                     alpha: float = ALPHA) -> dict:
    """Δ = metric(a) - metric(b) on the SAME resampled messages.

    p_value is two-sided: 2 · min(P(Δ* <= 0), P(Δ* >= 0)), capped at 1.
    """
    y, a, b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    delta = metric_fn(y, a) - metric_fn(y, b)
    ds = np.array([metric_fn(y[i], a[i]) - metric_fn(y[i], b[i]) for i in _idx(len(y), n, seed)])
    lo, hi = np.percentile(ds, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = min(1.0, 2 * min(np.mean(ds <= 0), np.mean(ds >= 0)))
    return {"delta": float(delta), "ci": [float(lo), float(hi)], "p_value": float(p), "n": n}
