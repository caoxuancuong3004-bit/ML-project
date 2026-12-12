# Is This Text a Scam? — Vietnamese scam detection with MV-PhoBERT

COMP3020 Machine Learning, Fall 2026 · Cao Xuân Cường · Hà Kiên · Đỗ Đình Phúc

Detect Vietnamese scam messages (`legitimate | promo | scam`) and classify scams into 8 types,
comparing rules / TF-IDF / PhoBERT with **MV-PhoBERT** (PhoBERT + char-CNN + URL features) on
clean, diacritic-free, obfuscated, homoglyph and cross-source test sets.
Full plan: [D4.md](D4.md).

> **Status:** shared contracts (`src/common/`), the model track **M01–M09** (Cường) and the
> eval / perturbation / baselines track **E01–E10** are implemented and tested. Data (D*) is in
> PR #4. No reported numbers yet: they come once data v1 is frozen (see *Experiments* below).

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

## Model track (Cường, M01–M09)

| Task | File | What |
|---|---|---|
| M01 | `src/features/url_features.py`, `data/resources/*.txt` | 12-d URL vector `u`, scheme-less URL extraction, refang, `UrlScaler` (train-fold stats) |
| M02 | `src/features/segment.py` | `[PHONE]→PHONETAG`, VnCoreNLP segmentation (or `none` backend), on-disk cache |
| M03 | `src/models/char_cnn.py` | `CharVocab` (train fold only, unseen→`<unk>`), masked max-pool Char-CNN → 256-d |
| M04 | `src/models/mvphobert.py` | `MVPhoBERT` with `branches`/`type_head` switches, branch dropout, `mv_loss`, 2 LR groups |
| M05 | `src/train.py`, `configs/` | config `base:` inheritance + `--set` overrides, AdamW, warm-up, fp16, class weights, aug, early stop |
| M06 | `tests/test_url_features.py` | hand-written URL cases (official, look-alike, shortener, defanged, IP/@, no URL) |
| M07 | `src/train.py` | θ on val (1% FPR), prediction CSVs for every test set, `results/runs.csv` line, optional checkpoint |
| M08 | `src/sanity.py` | §6.3 checks: overfit 32, PUB-binary ≈ 96%, URL-only > chance, seed determinism |
| M09 | `src/lambda_search.py` | λ ∈ {0.5, 1, 2} on fold 0 (val only), optional write-back into the config |

```bash
python -m src.features.segment --in data/processed/messages.jsonl --name messages   # pre-segment once
python -m src.features.segment --in data/testsets/nodiac.jsonl --name nodiac        # ... and each test set
python -m src.sanity --config configs/mvphobert.yaml                                # before the grid
python -m src.lambda_search --config configs/mvphobert.yaml --write-config          # fold 0 only
python -m src.train --config configs/mvphobert.yaml --split cv5 --fold all
python -m src.train --config configs/ablations/no_char.yaml --fold 0 --set train.max_epochs=3
```

Tests use `model.pretrained: tiny` (small random RoBERTa + hashing tokenizer) and the
`segment_backend: none` path, so they run on CPU without downloads or Java.

## Eval, perturbation and baselines track (E01–E10)

| Task | File | What |
|---|---|---|
| E01 | `src/eval/{metrics,threshold,bootstrap,evaluate}.py` | macro-F1, scam P/R/F1, PR-AUC, FPR at θ; θ = largest TPR with FPR ≤ 1% on val; typing on gold scams and end-to-end; bootstrap CI + paired bootstrap; mean ± std over folds |
| E02 | `src/perturb/{spans,diacritics,obfuscate,homoglyph}.py` | strip diacritics (đ→d), obfuscation (separators / spacing / leet), Latin→Cyrillic homoglyphs + inverse map; mask tags and URLs are never touched |
| E03 | `src/baselines/rules.py`, `data/resources/scam_keywords.txt` | non-official URL OR scam keyword (case/diacritic-insensitive, whole words), fixed θ = 0.5 |
| E04 | `src/baselines/tfidf.py`, `configs/baselines.yaml` | word 1–2 / char 2–5 TF-IDF × NB / LR / SVM, char-SVM + URL features, optional type classifier, `--target orig_label` (D3 Table 2 check) |
| E06 | `src/perturb/make_testsets.py` | frozen `data/testsets/*.jsonl` + `manifest.json`, one rng per message (seed 2026) |
| E07 / E09 | `src/run_grid.py` | baselines + the D4 neural grid, resumable (skips runs that already have predictions) |
| E08 | `src/eval/evaluate.py`, `to_latex.py --figure` | Δπ per fold (mean ± std) + `results/figures/robustness.pdf` |
| E10 | `src/eval/to_latex.py` | `results/tables/{detection,robustness,typing,cross_source}.tex` (rows only) |

```bash
python -m src.perturb.make_testsets                       # once per frozen data version
python -m src.baselines.tfidf                             # all baselines, 5 folds + cross-source
python -m src.run_grid --dry-run                          # neural grid (Colab); rerun to resume
python -m src.eval.evaluate --model mvphobert --paired-with phobert_only
python -m src.eval.to_latex --figure
```

## Working rules

- `main` must always pass CI. One branch per task (`phuc/dedup`, `kien/eval-harness`, `cuong/mvphobert`),
  PR + 1 review before merge. Commit prefixes: `data:`, `eval:`, `model:`, `report:`.
- **Never commit data, PII, consent records or model weights.** Drive only.
- Fixed seeds (`src.common.seed.set_seed`). Every reported number traces to a `runs.csv` line + git hash + config.
- Colab notebooks are thin wrappers: clone → install → mount Drive → `python -m src....`.
