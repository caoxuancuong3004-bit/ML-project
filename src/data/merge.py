"""Merge public + new raw files into one normalized table.

Owner: Phúc | Task: D05 | Due: 03/12
In:  data/raw/public_*.csv, data/raw/new_messages.csv
Out: data/interim/merged.jsonl   (records following src.common.schema.RECORD_FIELDS)

Notes:
- Unicode NFC, collapse whitespace, refang URLs ("[.]" -> ".").
- Assign ids PUB-00001 / NEW-00001 (never reuse).
- Public [QC] ads -> label "promo".
"""

from __future__ import annotations

import argparse


def normalize_text(text: str) -> str:
    raise NotImplementedError("D05")


def refang(text: str) -> str:
    raise NotImplementedError("D05")


def merge(raw_dir: str, out_path: str) -> None:
    raise NotImplementedError("D05")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default="data/interim/merged.jsonl")
    args = ap.parse_args()
    merge(args.raw_dir, args.out)


if __name__ == "__main__":
    main()
