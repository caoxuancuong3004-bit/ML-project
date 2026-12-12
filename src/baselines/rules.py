"""Rules baseline: flag if a URL domain is not allow-listed OR text has a scam keyword.

Owner: Kiên | Task: E03
Resources: data/resources/official_domains.txt, data/resources/scam_keywords.txt (frozen)
Usage: python -m src.baselines.rules [--config configs/baselines.yaml]

A fixed rule, so θ is fixed at 0.5 on the 0/1 score (not tuned on val). Keywords match whole
words, ignoring case and diacritics; mask tags and URLs are not searched for keywords.
"""

from __future__ import annotations

import argparse
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.common.io import read_lines
from src.common.paths import RESOURCES
from src.features.url_features import extract_urls, url_features
from src.perturb.diacritics import _strip
from src.perturb.homoglyph import map_confusables

OFFICIAL_IDX = 8  # url_features: official_match (1 only if every URL is official)
THETA = 0.5


def _norm(s: str) -> str:
    return " ".join(_strip(s.lower()).split())


@lru_cache(maxsize=4)
def keyword_regex(path: str | Path = RESOURCES / "scam_keywords.txt") -> re.Pattern | None:
    kws = sorted({_norm(k) for k in read_lines(path)}, key=len, reverse=True)
    if not kws:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in kws) + r")(?!\w)")


def rule_flags(text: str) -> dict:
    from src.perturb.spans import split_protected

    plain = " ".join(p for p, prot in split_protected(text) if not prot)
    kw = keyword_regex()
    hits = kw.findall(_norm(map_confusables(plain))) if kw else []
    has_url = bool(extract_urls(text))
    nonofficial = has_url and url_features(text)[OFFICIAL_IDX] == 0
    return {"keywords": hits, "nonofficial_url": nonofficial}


def rule_score(text: str) -> float:
    f = rule_flags(text)
    return float(bool(f["keywords"]) or f["nonofficial_url"])


def fit_rules(train_texts, train_y, train_types):
    def predict(texts):
        return np.array([rule_score(t) for t in texts]), None
    return predict


def run(config_path: str, results_dir=None, verbose: bool = True, target: str = "y",
        overrides: dict | None = None) -> list[dict]:
    from src.baselines.common import run_baseline
    from src.train import load_config

    cfg = load_config(config_path, overrides)
    name = "rules" + ("_orig" if target == "orig_label" else "")
    return run_baseline(name, fit_rules, cfg, target=target, fixed_theta=THETA,
                        results_dir=results_dir, config_path=str(config_path), verbose=verbose)


def main(argv=None) -> None:
    from src.common.console import utf8_console

    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/baselines.yaml")
    ap.add_argument("--target", default="y", choices=["y", "orig_label"])
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)
    run(a.config, a.results_dir, target=a.target)


if __name__ == "__main__":
    main()
