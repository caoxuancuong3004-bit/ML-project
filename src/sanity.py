"""Sanity checks before handing train.py to Kiên (D4 §6.3 step 5).

Owner: Cường | Task: M08
Usage: python -m src.sanity --config configs/mvphobert.yaml                 # all checks
       python -m src.sanity --config configs/mvphobert.yaml --checks overfit seed
       python -m src.sanity --config configs/mvphobert.yaml --set model.pretrained=tiny ...

 1 overfit     fits 32 training examples to >= 95% train accuracy
 2 pub_binary  PhoBERT-only on PUB with Tran et al.'s binary labels: report macro-F1
               (should be close to their ~96%; this validates the pipeline)
 3 url_only    branches=[url] beats chance (ROC-AUC > 0.55) on test messages that have a URL
 4 seed        same seed -> same val/test macro-F1 (within ±0.3 points)

Runs never touch results/runs.csv or results/preds/ (they write to a temp dir). The summary is
written to results/sanity.json.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.console import utf8_console
from src.common.io import read_jsonl, write_json

CHECKS = ("overfit", "pub_binary", "url_only", "seed")
PHOBERT_ONLY = paths.CONFIGS / "phobert_only.yaml"


def _merge(*dicts: dict) -> dict:
    from src.train import _deep_merge

    out: dict = {}
    for d in dicts:
        out = _deep_merge(out, d or {})
    return out


def _run(config, overrides, **kw):
    from src.train import train

    with tempfile.TemporaryDirectory() as tmp:
        return train(str(config), kw.pop("split", "cv5"), kw.pop("fold", "0"), overrides,
                     verbose=kw.pop("verbose", False), results_dir=tmp, **kw)


def check_overfit(config, base: dict, n: int = 32, epochs: int = 30) -> dict:
    from src.train import _data_paths, _target, load_config, load_split, predict

    ov = _merge(base, {
        "train": {"max_train_examples": n, "max_epochs": epochs, "patience": epochs,
                  "warmup_ratio": 0.0},
        "augment": {"enabled": False}, "model": {"branch_dropout": 0.0, "dropout": 0.0},
        "eval": {"testsets": []},
    })
    s = _run(config, ov, write_outputs=False)
    cfg = load_config(config, ov)
    msgs = {r["id"]: r for r in read_jsonl(_data_paths(cfg)["messages"])}
    recs = [msgs[i] for i in load_split(cfg, "cv5", "0")["train"][:n]]
    model, feat = s["_model"], s["_feat"]
    items = feat.featurize([r["text"] for r in recs])
    p, _ = predict(model, feat, items, 16, next(model.parameters()).device, False)
    y = np.array([_target(r, cfg)[0] for r in recs])
    acc = float(((p >= 0.5).astype(int) == y).mean())
    return {"train_acc": acc, "n": n, "epochs": epochs, "pass": acc >= 0.95}


def check_pub_binary(base: dict, config=PHOBERT_ONLY) -> dict:
    ov = _merge(base, {"train": {"target": "orig_label"}, "eval": {"testsets": ["clean"]}})
    s = _run(config, ov, write_outputs=False)
    f1 = s["test"].get("clean", {}).get("macro_f1")
    return {"test_macro_f1": f1, "reference": 0.96, "pass": f1 is not None and f1 >= 0.90}


def check_url_only(config, base: dict) -> dict:
    from sklearn.metrics import roc_auc_score

    from src.features.url_features import extract_urls
    from src.train import _data_paths, _target, load_config, load_split, predict

    ov = _merge(base, {"model": {"branches": ["url"], "type_head": False},
                       "eval": {"testsets": []}})
    s = _run(config, ov, write_outputs=False)
    cfg = load_config(config, ov)
    msgs = {r["id"]: r for r in read_jsonl(_data_paths(cfg)["messages"])}
    recs = [msgs[i] for i in load_split(cfg, "cv5", "0")["test"]]
    recs = [r for r in recs if extract_urls(r["text"])]
    y = np.array([_target(r, cfg)[0] for r in recs])
    if len(set(y.tolist())) < 2:
        return {"n_with_url": len(recs), "auc": None, "pass": False,
                "note": "test messages with URLs contain one class only"}
    model, feat = s["_model"], s["_feat"]
    p, _ = predict(model, feat, feat.featurize([r["text"] for r in recs]), 32,
                   next(model.parameters()).device, False)
    auc = float(roc_auc_score(y, p))
    return {"n_with_url": len(recs), "auc": auc, "pos_rate": float(y.mean()), "pass": auc > 0.55}


def check_seed(config, base: dict, tol: float = 0.003) -> dict:
    a = _run(config, base, write_outputs=False)
    b = _run(config, base, write_outputs=False)
    ta = a["test"].get("clean", {}).get("macro_f1", float("nan"))
    tb = b["test"].get("clean", {}).get("macro_f1", float("nan"))
    dv, dt = abs(a["val_macro_f1"] - b["val_macro_f1"]), abs(ta - tb)
    return {"val": [a["val_macro_f1"], b["val_macro_f1"]], "test": [ta, tb],
            "pass": bool(dv <= tol and (np.isnan(dt) or dt <= tol))}


def run_checks(config: str, checks=CHECKS, overrides: dict | None = None) -> dict:
    base = overrides or {}
    out = {}
    for c in checks:
        if c == "overfit":
            out[c] = check_overfit(config, base)
        elif c == "pub_binary":
            out[c] = check_pub_binary(base)
        elif c == "url_only":
            out[c] = check_url_only(config, base)
        elif c == "seed":
            out[c] = check_seed(config, base)
        else:
            raise ValueError(f"unknown check {c!r}; choose from {CHECKS}")
        print(f"[{'PASS' if out[c]['pass'] else 'FAIL'}] {c}: "
              f"{json.dumps({k: v for k, v in out[c].items() if k != 'pass'})}")
    return out


def _parse_sets(items: list[str]) -> dict:
    import yaml

    d: dict = {}
    for item in items:
        key, _, val = item.partition("=")
        node = d
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return d


def main(argv=None) -> None:
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(paths.CONFIGS / "mvphobert.yaml"))
    ap.add_argument("--checks", nargs="+", default=list(CHECKS), choices=CHECKS)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=str(paths.RESULTS / "sanity.json"))
    args = ap.parse_args(argv)
    res = run_checks(args.config, args.checks, _parse_sets(args.overrides))
    write_json(Path(args.out), res)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
