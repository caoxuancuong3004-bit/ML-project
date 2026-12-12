import json
import math

import numpy as np
import pytest

from src.common.io import write_jsonl, write_preds
from src.eval.bootstrap import bootstrap_ci, paired_bootstrap
from src.eval.metrics import (
    binary_macro_f1,
    detection_metrics,
    mean_std,
    robustness_gap,
    typing_metrics,
)
from src.eval.threshold import choose_threshold


def test_threshold_respects_fpr_budget():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(100)].astype(int)
    p = np.r_[rng.uniform(0, 0.8, 500), rng.uniform(0.3, 1, 100)]
    th = choose_threshold(y, p)
    fpr = np.mean(p[y == 0] >= th)
    assert fpr <= 0.01
    # no lower threshold keeps FPR <= 1% with more recall
    lower = np.sort(p[p < th])[-1]
    assert np.mean(p[y == 0] >= lower) > 0.01 or np.mean(p[y == 1] >= lower) == np.mean(
        p[y == 1] >= th)


def test_threshold_edge_cases():
    assert choose_threshold([0, 0, 0], [0.1, 0.2, 0.3]) == 0.5
    th = choose_threshold([0, 1], [0.9, 0.1])  # nothing can be flagged within the budget
    assert th > 0.9


def test_detection_metrics_known_values():
    d = detection_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], 0.5)
    assert d["precision"] == 0.5 and d["recall"] == 0.5 and d["fpr"] == 0.5
    assert d["macro_f1"] == pytest.approx(0.5)
    assert d["roc_auc"] == pytest.approx(0.75)
    assert math.isnan(detection_metrics([0, 0], [0.1, 0.2], 0.5)["pr_auc"])


def test_binary_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    assert binary_macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro"))


def test_typing_gold_and_end_to_end():
    true = ["bank", "bank", "loan", None]
    pred = ["bank", "loan", "loan", "bank"]
    g = typing_metrics(true, pred)
    assert g["n"] == 3 and g["accuracy"] == pytest.approx(2 / 3)
    # second bank scam not flagged; the non-scam flagged as bank = false positive
    e = typing_metrics(true, pred, [True, False, True, True])
    assert e["per_type"]["bank"]["f1"] == pytest.approx(0.5)
    assert e["per_type"]["loan"]["f1"] == 1.0
    assert math.isnan(typing_metrics([None], ["bank"])["macro_f1"])


def test_gap_and_mean_std():
    assert robustness_gap(0.9, 0.7) == pytest.approx(0.2)
    s = mean_std([0.1, 0.3, float("nan")])
    assert s["mean"] == pytest.approx(0.2) and s["n"] == 2


def test_bootstrap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    good = np.where(rng.random(300) < 0.9, y, 1 - y)
    bad = np.where(rng.random(300) < 0.6, y, 1 - y)
    lo, hi = bootstrap_ci(binary_macro_f1, y, good, n=200)
    assert lo <= binary_macro_f1(y, good) <= hi
    r = paired_bootstrap(binary_macro_f1, y, good, bad, n=200)
    assert r["delta"] > 0 and r["ci"][0] > 0 and r["p_value"] < 0.05
    assert paired_bootstrap(binary_macro_f1, y, good, good, n=50)["p_value"] == 1.0


def _write_model(root, model, gold, flip=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ids = list(gold)
    for k in range(2):
        for ts in ("clean", "nodiac"):
            rows = []
            for i in ids[k::2]:
                y = gold[i]["y"]
                p = 0.9 if y else 0.1
                if ts == "nodiac" and rng.random() < flip:
                    p = 1 - p
                rows.append({"id": i, "p_scam": p, "theta": 0.5,
                             "type_pred": gold[i]["scam_type"] or "bank"})
            write_preds(root / "preds" / model / "cv5" / str(k) / f"{ts}.csv", rows)


def test_evaluate_and_to_latex(tmp_path):
    from src.eval.evaluate import evaluate
    from src.eval.to_latex import robustness_figure, to_latex

    gold = {f"PUB-{i:05d}": {"id": f"PUB-{i:05d}", "text": "x", "y": int(i % 3 == 0),
                             "label": "scam" if i % 3 == 0 else "legitimate",
                             "scam_type": ("bank", "loan")[i % 2] if i % 3 == 0 else None,
                             "source": "PUB"} for i in range(60)}
    write_jsonl(tmp_path / "m.jsonl", gold.values())
    _write_model(tmp_path, "mvphobert", gold, flip=0.1)
    _write_model(tmp_path, "phobert_only", gold, flip=0.4, seed=1)
    kw = dict(preds_dir=tmp_path / "preds", messages=tmp_path / "m.jsonl",
              out_dir=tmp_path / "metrics", n_boot=50)
    evaluate("phobert_only", **kw)
    res = evaluate("mvphobert", paired_with=["phobert_only"], **kw)
    clean = res["splits"]["cv5"]["clean"]
    assert clean["mean"]["detection"]["macro_f1"]["mean"] == 1.0
    assert clean["mean"]["detection"]["macro_f1"]["n"] == 2
    assert clean["mean"]["typing_gold"]["per_type"]["bank"]["mean"] == 1.0
    assert 0 < res["splits"]["cv5"]["nodiac"]["delta_macro_f1"]["mean"] < 0.5
    assert res["paired"]["phobert_only"]["cv5"]["nodiac"]["delta"] > 0
    json.loads((tmp_path / "metrics" / "mvphobert.json").read_text(encoding="utf-8"))

    written = to_latex(tmp_path / "metrics", tmp_path / "tables")
    assert written == {"detection": 2, "robustness": 2, "typing": 2}
    det = (tmp_path / "tables" / "detection.tex").read_text(encoding="utf-8")
    assert "MV-PhoBERT & \\textbf{100.0}" in det  # ties: every best model is bold
    assert "PhoBERT + aug & \\textbf{100.0}" in det
    rob = (tmp_path / "tables" / "robustness.tex").read_text(encoding="utf-8")
    assert rob.count("\\\\") == 2 and "+" in rob
    pytest.importorskip("matplotlib")
    out = robustness_figure(tmp_path / "metrics", tmp_path / "fig" / "r.pdf")
    assert out.exists() and out.with_suffix(".png").exists()


def test_evaluate_rejects_unknown_ids(tmp_path):
    from src.eval.evaluate import evaluate

    write_jsonl(tmp_path / "m.jsonl", [{"id": "PUB-00001", "y": 0, "label": "legitimate",
                                        "scam_type": None, "source": "PUB", "text": "x"}])
    write_preds(tmp_path / "preds" / "x" / "cv5" / "0" / "clean.csv",
                [{"id": "PUB-99999", "p_scam": 0.1, "theta": 0.5}])
    with pytest.raises(KeyError):
        evaluate("x", tmp_path / "preds", tmp_path / "m.jsonl", tmp_path / "out", n_boot=0)
