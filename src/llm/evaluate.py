"""The arithmetic of the comparison: the uncertain band, the fair control, the metrics.

Owner: Cường
Used by src.llm.run. Messages are in three groups: 0 genuine, 1 scam with a link, 2 scam without.
"""

from __future__ import annotations

import numpy as np

from src.eval.bootstrap import paired_bootstrap
from src.eval.metrics import binary_macro_f1, mean_std

GENUINE, SCAM_LINK, SCAM_NO_LINK = 0, 1, 2


def _share(flagged) -> float:
    return float(np.mean(flagged)) if len(flagged) else float("nan")


RATES = {
    "recall": lambda g, flagged: _share(flagged[g != GENUINE]),
    "recall_link": lambda g, flagged: _share(flagged[g == SCAM_LINK]),
    "recall_no_link": lambda g, flagged: _share(flagged[g == SCAM_NO_LINK]),
    "false_alarms": lambda g, flagged: _share(flagged[g == GENUINE]),
    "macro_f1": lambda g, flagged: binary_macro_f1(g != GENUINE, flagged),
}


def rates(group, flagged) -> dict[str, float]:
    g, f = np.asarray(group), np.asarray(flagged, dtype=bool)
    return {name: fn(g, f) for name, fn in RATES.items()}


def band_edge(p, theta: float, share: float) -> float:
    """Lower edge of the band [edge, θ) that holds `share` of all these messages: the ones with the
    highest scores below θ. With share 0, or nothing below θ, the band is empty (edge = θ)."""
    p = np.asarray(p, dtype=float)
    below = np.sort(p[p < theta])[::-1]
    n = min(round(share * len(p)), len(below))
    return float(below[n - 1]) if n else float(theta)


def matched_threshold(group, p, false_alarms: int) -> float:
    """The lowest threshold that flags at most `false_alarms` of these genuine messages. It looks at
    the test labels, which favours the SVM: a second stage that only equals this row has added
    nothing that another threshold would not."""
    genuine = np.sort(np.asarray(p, dtype=float)[np.asarray(group) == GENUINE])[::-1]
    if false_alarms >= len(genuine):
        return float("-inf")
    return float(np.nextafter(genuine[false_alarms], np.inf))


def compare(group, a, b, n: int) -> dict[str, dict]:
    """Paired bootstrap of every rate, a minus b, over the same messages."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    return {name: paired_bootstrap(fn, group, a, b, n=n) for name, fn in RATES.items()}


def over_folds(rows: list[dict[str, float]]) -> dict:
    return {"folds": rows, "mean": {k: mean_std([r[k] for r in rows]) for k in rows[0]}}
