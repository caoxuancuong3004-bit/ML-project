"""Shared runner for the classical baselines: loop over splits / folds, choose θ, write the §5.4
prediction CSVs for every test set that exists, and one results/runs.csv line per fold.

θ (eval.theta_source):
  "val" (configs/baselines.yaml): the 1%-FPR rule on val, exactly what src.train does. Every model
        in a results table must use the same source, and oof is too costly for PhoBERT. With
        ~125 val negatives θ is noisy, so report the threshold-free PR-AUC next to F1.
  "oof": the same rule on out-of-fold scores of the fold's train+val (5 inner folds grouped by
        dup_cluster, ~1.2k negatives): steadier, but only comparable between baselines.

Owner: Kiên | Task: E03, E04 (E07 runs them over all folds)
Data paths, splits, test sets and the run log are the same as src.train uses.
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.io import read_json, read_jsonl, write_preds
from src.common.schema import SCAM_TYPES, TESTSETS
from src.eval.metrics import binary_macro_f1
from src.eval.threshold import choose_threshold

THETA_SOURCES = ("oof", "val")
INNER_FOLDS = 5

# fit(train_texts, train_y, train_types) -> predict(texts) -> (p_scam, type_probs | None)
Predictor = Callable[[list[str]], tuple[np.ndarray, np.ndarray | None]]
Fitter = Callable[[list[str], np.ndarray, list[str | None]], Predictor]


def fold_keys(cfg: dict, split: str) -> list[str]:
    from src.train import _data_paths

    p = _data_paths(cfg)["splits_dir"] / f"{split}.json"
    if not p.exists():
        return []
    obj = read_json(p)
    if "train" in obj:  # cross_source: single split
        return ["0"]
    # other top-level keys (e.g. "meta" from src.data.make_splits) are not folds
    return sorted((k.removeprefix("fold_") for k in obj if k.startswith("fold_")), key=int)


def oof_scores(fit: Fitter, texts: list[str], y: np.ndarray, types: list, groups: list,
               n_splits: int = INNER_FOLDS, seed: int = 42) -> np.ndarray:
    """Out-of-fold p_scam for every text: each inner fold scored by a model fit on the others.
    Grouped (near-duplicates stay in one inner fold) and stratified on y."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(y)
    p = np.full(len(texts), np.nan)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, ho in cv.split(np.zeros(len(texts)), y, groups):
        predict = fit([texts[i] for i in tr], y[tr], [types[i] for i in tr])
        p[ho] = predict([texts[i] for i in ho])[0]
    return p


def run_baseline(name: str, fit: Fitter, cfg: dict, splits=("cv5", "cross_source"),
                 folds: list[str] | None = None, target: str = "y",
                 fixed_theta: float | None = None, results_dir: str | Path | None = None,
                 config_path: str = "", verbose: bool = True,
                 augment: dict | None = None) -> list[dict]:
    """Train/score one baseline on every requested split and fold. Returns one summary per fold.

    target="orig_label": Tran et al.'s binary label (pipeline check; NEW messages are skipped).
    fixed_theta: use this θ instead of the 1%-FPR rule (the rules baseline is a fixed rule).
    augment: an `augment:` block like configs/mvphobert.yaml's. If enabled, each training message
        gets one perturbed copy (src.train.Augmenter, random.Random(seed + fold index)); the
        validation and test messages are never perturbed.
    """
    from src.train import (
        Augmenter,
        _data_paths,
        _git_hash,
        _who,
        append_run,
        load_split,
        load_testset,
    )

    log = print if verbose else (lambda *a, **k: None)
    results = Path(results_dir) if results_dir else paths.RESULTS
    messages = {r["id"]: r for r in read_jsonl(_data_paths(cfg)["messages"])}

    def keep(rid: str) -> bool:
        return target != "orig_label" or messages[rid].get("orig_label") is not None

    def y_of(rid: str) -> int:
        r = messages[rid]
        return int(r["orig_label"] if target == "orig_label" else r["y"])

    testsets = (cfg.get("eval", {}) or {}).get("testsets", list(TESTSETS))
    max_fpr = float((cfg.get("eval", {}) or {}).get("max_fpr", 0.01))
    source = (cfg.get("eval", {}) or {}).get("theta_source", "val")
    if source not in THETA_SOURCES:
        raise ValueError(f"eval.theta_source must be one of {THETA_SOURCES}, got {source!r}")
    if fixed_theta is not None:
        source = "fixed"
    seed = int(cfg.get("seed", 42))
    aug = Augmenter({"augment": augment}) if augment and augment.get("enabled") else None
    out = []
    for split in splits:
        for fold in folds or fold_keys(cfg, split):
            if split == "cross_source" and fold != "0":
                continue
            try:
                sp = load_split(cfg, split, fold)
            except (FileNotFoundError, KeyError):
                continue
            tr, va, te = ([i for i in sp[k] if keep(i)] for k in ("train", "val", "test"))
            def type_of(i):
                return messages[i].get("scam_type") if target == "y" else None

            tr_texts = [messages[i]["text"] for i in tr]
            tr_y = [y_of(i) for i in tr]
            tr_types = [type_of(i) for i in tr]
            if aug is not None:
                rng = random.Random(seed + int(fold))
                tr_texts = tr_texts + [aug(t, rng) for t in tr_texts]
                tr_y, tr_types = tr_y + tr_y, tr_types + tr_types
            predict = fit(tr_texts, np.array(tr_y), tr_types)
            p_va, _ = predict([messages[i]["text"] for i in va])
            y_va = [y_of(i) for i in va]
            if source == "fixed":
                theta = fixed_theta
            elif source == "val":
                theta = choose_threshold(y_va, p_va, max_fpr)
            else:
                fit_ids = tr + va
                p_oof = oof_scores(fit, [messages[i]["text"] for i in fit_ids],
                                   np.array([y_of(i) for i in fit_ids]),
                                   [type_of(i) for i in fit_ids],
                                   [messages[i].get("dup_cluster", i) for i in fit_ids],
                                   seed=int(cfg.get("seed", 42)))
                theta = choose_threshold([y_of(i) for i in fit_ids], p_oof, max_fpr)
            summ = {"model": name, "split": split, "fold": fold, "theta": theta,
                    "theta_source": source,
                    "val_macro_f1": binary_macro_f1(y_va, np.asarray(p_va) >= theta), "test": {}}
            for ts in testsets:
                texts = load_testset(cfg, ts, messages)
                ids = [i for i in te if texts and i in texts]
                if not ids:
                    continue
                p, t = predict([texts[i] for i in ids])
                summ["test"][ts] = binary_macro_f1([y_of(i) for i in ids], p >= theta)
                rows = []
                for k, i in enumerate(ids):
                    row = {"id": i, "p_scam": f"{p[k]:.6f}", "theta": f"{theta:.6f}"}
                    if t is not None:
                        row["type_pred"] = SCAM_TYPES[int(t[k].argmax())]
                        row.update({f"p_{ty}": f"{t[k][j]:.6f}" for j, ty in enumerate(SCAM_TYPES)})
                    rows.append(row)
                write_preds(results / "preds" / name / split / fold / f"{ts}.csv", rows)
            clean = summ["test"].get("clean", float("nan"))
            append_run({"date": dt.date.today().isoformat(), "who": _who(),
                        "git_hash": _git_hash(), "model": name, "config": config_path,
                        "split": split, "fold": fold, "seed": cfg.get("seed", 42),
                        "val_macro_f1": f"{summ['val_macro_f1']:.4f}",
                        "test_macro_f1": f"{clean:.4f}",
                        "notes": f"theta={theta:.4f} theta_source={source} target={target}"
                                 + (" augment=1 copy" if aug is not None else "")},
                       results / "runs.csv")
            log(f"[{name}] {split} fold={fold} θ={theta:.4f} val={summ['val_macro_f1']:.4f} "
                + " ".join(f"{k}={v:.4f}" for k, v in summ["test"].items()))
            out.append(summ)
    return out
