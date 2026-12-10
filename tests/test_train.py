import csv

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from synth import tiny_overrides, write_dataset  # noqa: E402

from src.common.schema import PRED_COLUMNS  # noqa: E402
from src.train import load_config, train  # noqa: E402


def test_config_inheritance_and_overrides():
    cfg = load_config("configs/ablations/no_char.yaml",
                      ["train.max_epochs=2", "loss.lambda_type=0.5"])
    assert cfg["name"] == "mvphobert_no_char"
    assert cfg["model"]["branches"] == ["ctx", "url"]
    assert cfg["model"]["type_head"] is True  # inherited
    assert cfg["train"]["max_epochs"] == 2 and cfg["loss"]["lambda_type"] == 0.5
    po = load_config("configs/phobert_only.yaml")
    assert po["model"]["branches"] == ["ctx"] and po["model"]["type_head"] is False
    assert po["train"]["lr_pretrained"] == 2e-5


def test_train_writes_preds_and_run_log(tmp_path):
    blk = write_dataset(tmp_path)
    res = tmp_path / "results"
    s = train("configs/mvphobert.yaml", "cv5", "1", tiny_overrides(blk), results_dir=res,
              verbose=False)
    assert 0.0 <= s["theta"] <= 1.0
    f = res / "preds" / "mvphobert" / "cv5" / "1" / "clean.csv"
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    assert tuple(rows[0].keys()) == PRED_COLUMNS
    assert len(rows) == 16 and rows[0]["type_pred"]
    log = list(csv.DictReader(open(res / "runs.csv", encoding="utf-8")))
    assert log[0]["model"] == "mvphobert" and log[0]["fold"] == "1"


def test_phobert_only_has_empty_type_columns(tmp_path):
    blk = write_dataset(tmp_path)
    res = tmp_path / "results"
    train("configs/phobert_only.yaml", "cross_source", "0", tiny_overrides(blk, max_epochs=1),
          results_dir=res, verbose=False)
    rows = list(csv.DictReader(open(res / "preds/phobert_only/cross_source/0/clean.csv")))
    assert rows[0]["type_pred"] == "" and rows[0]["p_bank"] == ""


def test_robustness_testsets_used_when_present(tmp_path):
    from src.common.io import read_jsonl, write_jsonl

    blk = write_dataset(tmp_path)
    recs = list(read_jsonl(blk["messages"]))
    write_jsonl(tmp_path / "testsets" / "nodiac.jsonl",
                [{"id": r["id"], "text": r["text"].upper()} for r in recs])
    s = train("configs/mvphobert.yaml", "cv5", "0", tiny_overrides(blk, max_epochs=1),
              write_outputs=False, verbose=False)
    assert set(s["test"]) == {"clean", "nodiac"}


def test_orig_label_target_skips_new_messages(tmp_path):
    from src.common.io import read_jsonl, write_jsonl

    blk = write_dataset(tmp_path)
    recs = list(read_jsonl(blk["messages"]))
    for r in recs[::10]:  # every 10th record is in the fold-0 test part
        r["orig_label"] = None
    write_jsonl(blk["messages"], recs)
    s = train("configs/phobert_only.yaml", "cv5", "0",
              tiny_overrides(blk, max_epochs=1, target="orig_label"),
              write_outputs=False, verbose=False)
    assert s["test"]["clean"]["n"] == 8


def test_fold_all_runs_cross_source_once(monkeypatch):
    import src.train as T

    calls = []
    monkeypatch.setattr(T, "train", lambda c, split, fold, *a, **k: calls.append((split, fold)))
    T.main(["--config", "x.yaml", "--split", "cross_source", "--fold", "all"])
    T.main(["--config", "x.yaml", "--fold", "all"])
    assert calls == [("cross_source", "0")] + [("cv5", str(k)) for k in range(5)]
