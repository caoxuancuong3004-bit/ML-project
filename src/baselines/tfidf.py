"""TF-IDF baselines: word 1-2 / char 2-5 (char_wb), sublinear tf, balanced class weights;
NB, LR, LinearSVC; plus char-SVM + 12-d URL features (E04).

Owner: Kiên | Task: E03, E04 | Due: 04/12, 05/12
Usage: python -m src.baselines.tfidf --config configs/baselines.yaml
"""

from __future__ import annotations

import argparse


def run(config_path: str) -> None:
    raise NotImplementedError("E03/E04")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/baselines.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
