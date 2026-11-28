"""Evaluate one model from its prediction CSVs.

Owner: Kiên | Task: E01 | Due: 02/12
Usage: python -m src.eval.evaluate --model mvphobert
In:  results/preds/<model>/<split>/<fold>/<testset>.csv + data/processed/messages.jsonl
Out: results/metrics/<model>.json
"""

from __future__ import annotations

import argparse


def evaluate(model: str) -> dict:
    raise NotImplementedError("E01")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    evaluate(ap.parse_args().model)


if __name__ == "__main__":
    main()
