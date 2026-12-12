"""Evaluate one model from its prediction CSVs. ALL reported numbers come from here.

Owner: Kiên | Task: E01 (+ E08 robustness gaps)
Usage: python -m src.eval.evaluate --model mvphobert
       python -m src.eval.evaluate --model mvphobert --paired-with phobert_only
In:  results/preds/<model>/<split>/<fold>/<testset>.csv + data/processed/messages.jsonl
Out: results/metrics/<model>.json

Per split and test set: every fold's metrics, mean ± std over folds (the numbers to report),
Δπ = macro-F1(clean) - macro-F1(π) per fold, and a bootstrap 95% CI of macro-F1 on the pooled
out-of-fold predictions. `--paired-with` adds a paired bootstrap against another model on the
messages both models predicted (pooled over folds; each message keeps its own fold's θ).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.console import utf8_console
from src.common.io import read_jsonl, write_json
from src.common.schema import SCAM_TYPES, TESTSETS

from .bootstrap import N_RESAMPLES, bootstrap_ci, paired_bootstrap
from .metrics import (
    binary_macro_f1,
    detection_metrics,
    mean_std,
    robustness_gap,
    typing_metrics,
)

DET_KEYS = ("macro_f1", "precision", "recall", "f1", "fpr", "pr_auc", "roc_auc")


def read_preds(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _gold(messages_path) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(messages_path)}


def eval_file(rows: list[dict], gold: dict[str, dict]) -> dict:
    missing = [r["id"] for r in rows if r["id"] not in gold]
    if missing:
        raise KeyError(f"{len(missing)} prediction ids not in the dataset, e.g. {missing[:3]}")
    thetas = {r["theta"] for r in rows}
    if len(thetas) != 1:
        raise ValueError(f"one θ per prediction file expected, got {sorted(thetas)[:5]}")
    theta = float(thetas.pop())
    y = [int(gold[r["id"]]["y"]) for r in rows]
    p = [float(r["p_scam"]) for r in rows]
    out = {"detection": detection_metrics(y, p, theta)}
    types = [gold[r["id"]].get("scam_type") for r in rows]
    if any(r.get("type_pred") for r in rows) and any(types):
        tp = [r.get("type_pred") or None for r in rows]
        flagged = [q >= theta for q in p]
        out["typing_gold"] = typing_metrics(types, tp)
        out["typing_e2e"] = typing_metrics(types, tp, flagged)
    return out


def _summary(per_fold: dict[str, dict]) -> dict:
    folds = list(per_fold.values())
    s = {"detection": {k: mean_std([f["detection"][k] for f in folds]) for k in DET_KEYS}}
    for part in ("typing_gold", "typing_e2e"):
        have = [f[part] for f in folds if part in f]
        if have:
            s[part] = {"macro_f1": mean_std([h["macro_f1"] for h in have]),
                       "per_type": {t: mean_std([h["per_type"][t]["f1"] for h in have
                                                 if t in h["per_type"]])
                                    for t in SCAM_TYPES
                                    if any(t in h["per_type"] for h in have)},
                       "support": {t: sum(h["per_type"].get(t, {}).get("support", 0)
                                          for h in have) for t in SCAM_TYPES}}
    return s


def _pooled(rows_by_fold: dict[str, list[dict]], gold) -> tuple[list[str], np.ndarray, np.ndarray]:
    ids, y, pred = [], [], []
    for rows in rows_by_fold.values():
        for r in rows:
            ids.append(r["id"])
            y.append(int(gold[r["id"]]["y"]))
            pred.append(int(float(r["p_scam"]) >= float(r["theta"])))
    return ids, np.array(y), np.array(pred)


def evaluate(model: str, preds_dir: str | Path = paths.PREDS,
             messages: str | Path = paths.MESSAGES, out_dir: str | Path = paths.METRICS,
             paired_with: list[str] | None = None, n_boot: int = N_RESAMPLES,
             write: bool = True) -> dict:
    root = Path(preds_dir) / model
    if not root.is_dir():
        raise FileNotFoundError(f"no predictions for {model!r} under {preds_dir}")
    gold = _gold(messages)
    res: dict = {"model": model, "splits": {}}
    raw: dict = {}
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        split = split_dir.name
        files: dict[str, dict[str, list[dict]]] = {}
        for fold_dir in sorted((p for p in split_dir.iterdir() if p.is_dir()),
                               key=lambda p: (len(p.name), p.name)):
            for f in sorted(fold_dir.glob("*.csv")):
                files.setdefault(f.stem, {})[fold_dir.name] = read_preds(f)
        order = [t for t in TESTSETS if t in files] + sorted(set(files) - set(TESTSETS))
        out = {}
        for ts in order:
            per_fold = {k: eval_file(v, gold) for k, v in files[ts].items()}
            _, y, pred = _pooled(files[ts], gold)
            out[ts] = {"folds": per_fold, "mean": _summary(per_fold),
                       "pooled_macro_f1": binary_macro_f1(y, pred),
                       "pooled_macro_f1_ci95": list(bootstrap_ci(binary_macro_f1, y, pred,
                                                                  n=n_boot))
                       if n_boot else None}
        if "clean" in out:
            clean = out["clean"]["folds"]
            for ts in order:
                if ts == "clean":
                    continue
                gaps = [robustness_gap(clean[k]["detection"]["macro_f1"],
                                       out[ts]["folds"][k]["detection"]["macro_f1"])
                        for k in out[ts]["folds"] if k in clean]
                out[ts]["delta_macro_f1"] = mean_std(gaps)
        res["splits"][split] = out
        raw[split] = files
    for other in paired_with or []:
        res.setdefault("paired", {})[other] = _paired(raw, other, preds_dir, gold, n_boot)
    if write:
        write_json(Path(out_dir) / f"{model}.json", _clean_nan(res))
    return res


def _paired(raw, other: str, preds_dir, gold, n_boot) -> dict:
    out = {}
    for split, files in raw.items():
        for ts, by_fold in files.items():
            odir = Path(preds_dir) / other / split
            theirs = {}
            for fold in by_fold:
                f = odir / fold / f"{ts}.csv"
                if f.exists():
                    theirs.update({r["id"]: r for r in read_preds(f)})
            ids, y, a = _pooled(by_fold, gold)
            keep = [i for i, rid in enumerate(ids) if rid in theirs]
            if not keep:
                continue
            b = np.array([int(float(theirs[ids[i]]["p_scam"]) >= float(theirs[ids[i]]["theta"]))
                          for i in keep])
            out.setdefault(split, {})[ts] = paired_bootstrap(
                binary_macro_f1, y[keep], a[keep], b, n=max(n_boot, 1))
    return out


def _clean_nan(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean_nan(v) for v in o]
    return o


def _fmt(ms: dict) -> str:
    return "n/a" if ms["mean"] is None or math.isnan(ms["mean"]) else \
        f"{100 * ms['mean']:.1f} ± {100 * ms['std']:.1f}"


def main(argv=None) -> None:
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True, nargs="+")
    ap.add_argument("--paired-with", nargs="*", default=[])
    ap.add_argument("--preds-dir", default=str(paths.PREDS))
    ap.add_argument("--messages", default=str(paths.MESSAGES))
    ap.add_argument("--out-dir", default=str(paths.METRICS))
    ap.add_argument("--n-boot", type=int, default=N_RESAMPLES)
    a = ap.parse_args(argv)
    for model in a.model:
        res = evaluate(model, a.preds_dir, a.messages, a.out_dir, a.paired_with, a.n_boot)
        for split, sets in res["splits"].items():
            for ts, r in sets.items():
                gap = r.get("delta_macro_f1")
                print(f"{model:>24} {split:>12} {ts:>16}  macro-F1 "
                      f"{_fmt(r['mean']['detection']['macro_f1'])}"
                      + (f"  Δ {_fmt(gap)}" if gap else ""))
        print(f"-> {Path(a.out_dir) / (model + '.json')}")


if __name__ == "__main__":
    main()
