import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from synth import tiny_overrides, write_dataset  # noqa: E402

from src.lambda_search import search, write_lambda  # noqa: E402
from src.sanity import check_overfit, check_seed, check_url_only  # noqa: E402

CFG = "configs/mvphobert.yaml"


def test_overfit_32(tmp_path):
    ov = tiny_overrides(write_dataset(tmp_path), lr_pretrained=1e-3)
    r = check_overfit(CFG, ov, n=32, epochs=25)
    assert r["pass"], r


def test_url_only_beats_chance(tmp_path):
    r = check_url_only(CFG, tiny_overrides(write_dataset(tmp_path), max_epochs=8))
    assert r["pass"], r


def test_same_seed_same_numbers(tmp_path):
    r = check_seed(CFG, tiny_overrides(write_dataset(tmp_path), max_epochs=1))
    assert r["pass"], r


def test_lambda_search(tmp_path):
    ov = tiny_overrides(write_dataset(tmp_path), max_epochs=1)
    res = search(CFG, grid=(0.5, 2.0), overrides=ov, verbose=False)
    assert res["best_lambda"] in (0.5, 2.0) and len(res["grid"]) == 2
    cfg = tmp_path / "c.yaml"
    cfg.write_text("loss:\n  lambda_type: 1.0          # comment\n", encoding="utf-8")
    write_lambda(cfg, 2.0)
    assert cfg.read_text() == "loss:\n  lambda_type: 2.0          # comment\n"
