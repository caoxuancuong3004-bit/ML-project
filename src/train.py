"""Single training entry point: PhoBERT-only, MV-PhoBERT and all ablations.

Owner: Cường | Task: M05-M07 | Due: 06/12-07/12
Usage: python -m src.train --config configs/mvphobert.yaml --split cv5 --fold 0

- AdamW, 2 param groups (PhoBERT 2e-5, new layers 1e-3), wd 0.01, batch 16, <=5 epochs,
  10% linear warm-up, fp16, early stopping on val macro-F1.
- On-the-fly augmentation via src.perturb (diacritics p=0.5, obfuscation p=0.3).
- Writes prediction CSVs (schema.PRED_COLUMNS) for every test set + one line in results/runs.csv.
"""

from __future__ import annotations

import argparse


def train(config_path: str, split: str, fold: str) -> None:
    raise NotImplementedError("M05")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="cv5", choices=["cv5", "cross_source"])
    ap.add_argument("--fold", default="0")
    args = ap.parse_args()
    train(args.config, args.split, args.fold)


if __name__ == "__main__":
    main()
