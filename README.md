# Is This Text a Scam? — Vietnamese scam detection with MV-PhoBERT

COMP3020 Machine Learning, Fall 2026 · Cao Xuân Cường · Hà Kiên · Đỗ Đình Phúc

Detect Vietnamese scam messages (`legitimate | promo | scam`) and classify scams into 8 types,
comparing rules / TF-IDF / PhoBERT with **MV-PhoBERT** (PhoBERT + char-CNN + URL features) on
clean, diacritic-free, obfuscated, homoglyph and cross-source test sets.
Full plan: [D4.md](D4.md).

> **Status:** project skeleton only. Every module under `src/` is a stub that raises
> `NotImplementedError("<task id>")`. Shared contracts in `src/common/` are implemented.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # full (torch, transformers, VnCoreNLP — needs Java)
pip install -r requirements-dev.txt    # light: everything except torch/VnCoreNLP + pytest/ruff
pytest
```

Data is **not in git**. Copy the restricted Google Drive folder into `data/` (see [data/README.md](data/README.md)).
On Colab use [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb).

## Layout

```
configs/          baselines.yaml, phobert_only.yaml, mvphobert.yaml, ablations/
data/             git-ignored except README + resources/ (allow-lists, keywords)
annotation/       guidelines, consent, kappa.py   (label CSVs live on Drive)
src/common/       schema.py (shared contracts), io.py, paths.py, seed.py
src/data/         merge, mask_pii, dedup, make_splits, stats           — Phúc
src/perturb/      diacritics, obfuscate, homoglyph, make_testsets      — Kiên
src/features/     url_features, segment                               — Cường
src/models/       mvphobert, char_cnn  + src/train.py                  — Cường
src/baselines/    rules, tfidf                                         — Kiên
src/eval/         metrics, threshold, bootstrap, evaluate, to_latex    — Kiên
notebooks/        thin Colab wrappers (no logic)
results/          preds/, metrics/, tables/, runs.csv
tests/
```

## Shared contracts (`src/common/schema.py`)

Agree before coding; change only through a PR that tags all three members.

| Artifact | Path | Defined by |
|---|---|---|
| Dataset | `data/processed/messages.jsonl` | `RECORD_FIELDS`, `validate_record()` |
| Splits | `data/splits/cv5.json`, `cross_source.json` | `{"fold_0": {"train", "val", "test"}}` |
| Test sets | `data/testsets/<name>.jsonl` | `TESTSETS`, `TESTSET_SEED` |
| Predictions | `results/preds/<model>/<split>/<fold>/<testset>.csv` | `PRED_COLUMNS`, `io.write_preds()` |
| Run log | `results/runs.csv` | `RUNS_COLUMNS` |

Labels: `legitimate, promo, scam` (y = 1 only for scam). Scam types:
`bank, delivery, telecom_gov, loan, gambling, job, prize, other`.

**Every reported number** comes from `python -m src.eval.evaluate --model <name>` →
`results/metrics/<name>.json` → `src/eval/to_latex.py` → `results/tables/*.tex`.

## Milestone 1 file map (deadline 10/12)

| Owner | Tasks → files |
|---|---|
| Phúc | D01 `data/raw/sources.csv` · D03 `annotation/consent.md` · D04 `annotation/guidelines_v1.md` · D05 `src/data/merge.py`, `mask_pii.py` · D06 `dedup.py`, `make_splits.py` · D07 `messages.jsonl`, `cv5.json` · D10 `annotation/kappa.py` · D13 `src/data/stats.py` |
| Cường | M01 `src/features/url_features.py`, `data/resources/official_domains.txt` · M02 `segment.py` · M03/M04 `src/models/` · M05 `src/train.py`, `configs/` · M06 `tests/test_url_features.py` |
| Kiên | E01 `src/eval/` · E02 `src/perturb/` · E03/E04 `src/baselines/`, `configs/baselines.yaml` · E06 `make_testsets.py` · E07/E09 `results/` · E10 `to_latex.py` |

## Working rules

- `main` must always pass CI. One branch per task (`phuc/dedup`, `kien/eval-harness`, `cuong/mvphobert`),
  PR + 1 review before merge. Commit prefixes: `data:`, `eval:`, `model:`, `report:`.
- **Never commit data, PII, consent records or model weights.** Drive only.
- Fixed seeds (`src.common.seed.set_seed`). Every reported number traces to a `runs.csv` line + git hash + config.
- Colab notebooks are thin wrappers: clone → install → mount Drive → `python -m src....`.
