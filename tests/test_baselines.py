import csv

import numpy as np
import pytest
from synth import write_dataset

from src.baselines.rules import rule_flags, rule_score
from src.common.schema import PRED_COLUMNS


def test_rules():
    assert rule_score("Chúc mừng bạn TRÚNG THƯỞNG xe máy") == 1.0
    assert rule_score("chuc mung ban trung thuong") == 1.0  # diacritic-insensitive
    assert rule_score("Xác minh tại vietcombank.vn-gll.top ngay") == 1.0  # non-official URL
    assert rule_score("Hóa đơn tiền điện tại evn.com.vn") == 0.0
    assert rule_score("Mã OTP của bạn là [OTP], không chia sẻ cho ai") == 0.0
    assert rule_score("trúng thưởngg") == 0.0  # whole words only
    assert rule_flags("Vay tiền không cần thế chấp")["keywords"]


def _cfg(blk):
    return {"data": blk}


@pytest.mark.parametrize("only", [["rules"], ["nb_word", "svm_char_url"], ["lr_char"]])
def test_tfidf_runs_write_preds(tmp_path, only):
    from src.baselines.tfidf import run

    blk = write_dataset(tmp_path, n=120)
    res = tmp_path / "results"
    out = run("configs/baselines.yaml", only=only, results_dir=res, verbose=False,
              overrides=_cfg(blk))
    for name in only:
        assert len(out[name]) == 6  # 5 CV folds + cross-source
        f = res / "preds" / name / "cv5" / "2" / "clean.csv"
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        assert tuple(rows[0]) == PRED_COLUMNS and len(rows) == 24
        if name != "rules":
            assert rows[0]["type_pred"]  # synthetic data has scam types
            assert out[name][0]["test"]["clean"] > 0.8
    runs = list(csv.DictReader(open(res / "runs.csv", encoding="utf-8")))
    assert len(runs) == 6 * len(only)


def test_orig_label_target(tmp_path):
    from src.baselines.tfidf import run

    blk = write_dataset(tmp_path, n=120)
    out = run("configs/baselines.yaml", only=["lr_word"], results_dir=tmp_path / "r",
              verbose=False, target="orig_label", overrides=_cfg(blk))
    assert "lr_word" in out and (tmp_path / "r" / "preds" / "lr_word_orig").is_dir()


def test_grid_plan_skips_finished_runs(tmp_path):
    from src.run_grid import plan

    cmds = plan(only=["mvphobert"], results=tmp_path)
    assert len(cmds) == 6 and cmds[-1][-4:] == ["--fold", "0", "--name", "mvphobert"]
    (tmp_path / "preds" / "mvphobert" / "cv5" / "0").mkdir(parents=True)
    (tmp_path / "preds" / "mvphobert" / "cv5" / "0" / "clean.csv").write_text("id\n")
    assert len(plan(only=["mvphobert"], results=tmp_path)) == 5
    no_aug = plan(only=["phobert_only_no_aug"], results=tmp_path, sets=["train.max_epochs=1"])
    assert "augment.enabled=false" in no_aug[0] and "train.max_epochs=1" in no_aug[0]
    # baselines + no_aug 5 + phobert 6 + mvphobert 5 (fold 0 done) + no_char 5 + no_url 5
    assert len(plan(results=tmp_path)) == 1 + 5 + 6 + 5 + 5 + 5  # nice ablations excluded


def test_fold_keys_ignore_meta(tmp_path):
    from src.baselines.common import fold_keys
    from src.common.io import read_json, write_json

    blk = write_dataset(tmp_path)
    for name in ("cv5", "cross_source"):  # split files written by src.data.make_splits
        f = tmp_path / "splits" / f"{name}.json"
        write_json(f, {"meta": {"seed": 42}, **read_json(f)})
    assert fold_keys({"data": blk}, "cv5") == ["0", "1", "2", "3", "4"]
    assert fold_keys({"data": blk}, "cross_source") == ["0"]


def test_theta_source(tmp_path):
    from src.baselines.common import oof_scores
    from src.baselines.tfidf import run

    blk = write_dataset(tmp_path, n=120)
    out = {}
    for src in ("oof", "val"):
        cfg = {**_cfg(blk), "eval": {"theta_source": src, "testsets": ["clean"]}}
        out[src] = run("configs/baselines.yaml", only=["lr_char"], results_dir=tmp_path / src,
                       verbose=False, overrides=cfg)["lr_char"]
        assert all(f["theta_source"] == src for f in out[src])
    assert [f["theta"] for f in out["oof"]] != [f["theta"] for f in out["val"]]
    bad = {**_cfg(blk), "eval": {"theta_source": "test"}}
    with pytest.raises(ValueError):
        run("configs/baselines.yaml", only=["lr_char"], results_dir=tmp_path / "x",
            verbose=False, overrides=bad)

    calls = []

    def fit(texts, y, types):
        calls.append(set(texts))
        return lambda t: (np.array([float(x.startswith("s")) for x in t]), None)

    texts = [f"s{i}" if i % 2 else f"l{i}" for i in range(20)]
    p = oof_scores(fit, texts, np.array([i % 2 for i in range(20)]), [None] * 20,
                   groups=[i // 2 for i in range(20)])
    assert len(calls) == 5 and not np.isnan(p).any()
    pairs = [{f"l{2 * g}", f"s{2 * g + 1}"} for g in range(10)]
    assert all(len(c & pair) != 1 for c in calls for pair in pairs)  # groups never split


def test_baselines_use_the_same_theta_rule_as_train():
    from src.train import load_config

    assert load_config("configs/baselines.yaml", None)["eval"]["theta_source"] == "val"


def test_set_seed_configures_cublas(monkeypatch):
    import os

    from src.common.seed import set_seed

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    set_seed(1)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_grid_skips_cross_source_without_its_split(tmp_path, monkeypatch, capsys):
    from src import run_grid

    monkeypatch.setattr(run_grid.paths, "SPLITS", tmp_path)
    run_grid.main(["--only", "mvphobert", "--force", "--dry-run"])
    out = capsys.readouterr().out
    assert "1 cross-source runs skipped" in out and "--split cross_source" not in out
    assert out.count("--split cv5") == 5
    (tmp_path / "cross_source.json").write_text("{}")
    run_grid.main(["--only", "mvphobert", "--force", "--dry-run"])
    assert capsys.readouterr().out.count("--split cross_source") == 1
