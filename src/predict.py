"""Score messages with the best detector of the results table, SVM (char) + URL + aug, and say why.

Owner: Cường
Usage: python -m src.predict "Tài khoản bị khóa, xác minh tại vietcombank.vn-xacminh.top"
       python -m src.predict < messages.txt     # one message per line
       python -m src.predict --report           # recall and false alarms of this model

The first call trains on the public messages of data/processed/messages.jsonl (about a minute) and
caches the model in cache/predict/ (git-ignored). Messages collected from phones are never used
here: their consent covers the course project only.

The threshold follows the report's rule, at most 1% of the genuine messages flagged, but is chosen
on the out-of-fold scores of all messages instead of one small validation set. The score is a
squashed SVM margin, not a probability. Messages under MIN_CHARS characters get no verdict: only
11 of the 2,173 v0 messages are that short, so the model has not learned what they look like.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.io import read_jsonl
from src.features.url_features import (
    FEATURE_NAMES,
    UrlScaler,
    batch_url_features,
    extract_urls,
    url_features,
)

RUN = "svm_char_url_aug"
CONFIG = paths.CONFIGS / "baselines.yaml"
CACHE = paths.ROOT / "cache" / "predict"
MIN_CHARS = 25
LINK_FLAGS = ("suspicious_tld", "shortener", "brand_in_nonofficial", "ip_or_at", "official_match")


@dataclass
class Detector:
    vec: object
    scaler: UrlScaler
    svm: object
    theta: float = 0.5
    report: dict | None = None

    def scores(self, texts: list[str]) -> np.ndarray:
        from scipy import sparse

        u = self.scaler.transform(batch_url_features(texts))
        X = sparse.hstack([self.vec.transform(texts), sparse.csr_matrix(u)], format="csr")
        return 1 / (1 + np.exp(-self.svm.decision_function(X)))

    def word_weights(self, text: str) -> list[tuple[str, float]]:
        """Each word's share of the SVM margin, in reading order. The character n-grams never
        cross a space, so the weight of an n-gram is split over the words that contain it."""
        row = self.vec.transform([text])
        weight = dict(zip(row.indices, row.data * self.svm.coef_[0][row.indices], strict=True))
        grams, vocab = self.vec.build_analyzer(), self.vec.vocabulary_
        words = text.split()
        found = [Counter(vocab[g] for g in grams(w) if g in vocab) for w in words]
        total = sum(found, Counter())
        return [(w, float(sum(weight[j] * n / total[j] for j, n in c.items())))
                for w, c in zip(words, found, strict=True)]

    def link_weight(self, text: str) -> float:
        """The share of the 12 link features, which also count when there is no link."""
        u = self.scaler.transform([url_features(text)])[0]
        return float(u @ self.svm.coef_[0][-len(u):])

    def explain(self, text: str) -> dict:
        text = text.strip()
        score = float(self.scores([text])[0])
        verdict = "scam" if score >= self.theta else "no_sign"
        flags = dict(zip(FEATURE_NAMES, url_features(text), strict=True))
        return {
            "verdict": verdict if len(text) >= MIN_CHARS else "too_short",
            "score": score,
            "theta": self.theta,
            "words": self.word_weights(text),
            "links": extract_urls(text),
            "link_flags": [f for f in LINK_FLAGS if flags[f]],
            "link_weight": self.link_weight(text),
        }


def fit(texts: list[str], y: np.ndarray, _types=None):
    """Train like the `svm_char_url_aug` run of src.baselines: every message plus one perturbed
    copy. Returns that run's predict function."""
    from src.baselines.tfidf import make_fitter
    from src.train import Augmenter, load_config

    cfg = load_config(CONFIG)
    spec = next(r for r in cfg["runs"] if r["name"] == RUN)
    aug, rng = Augmenter({"augment": spec["augment"]}), random.Random(cfg["seed"])
    fitter = make_fitter(cfg["tfidf"]["views"][spec["view"]], spec["model"], cfg,
                         url_features=True, type_head=False, params=spec.get("params"))
    return fitter(texts + [aug(t, rng) for t in texts], np.concatenate([y, y]),
                  [None] * 2 * len(y))


def train(records: list[dict]) -> Detector:
    from src.baselines.common import oof_scores
    from src.eval.threshold import choose_threshold

    recs = [r for r in records if r["source"] == "PUB"]
    texts, y = [r["text"] for r in recs], np.array([r["y"] for r in recs])
    p = oof_scores(fit, texts, y, [None] * len(y), [r.get("dup_cluster", r["id"]) for r in recs])
    theta = choose_threshold(y, p)
    hit, scam = p >= theta, y == 1
    link = np.array([bool(extract_urls(t)) for t in texts])
    report = {
        "messages": len(y), "scams": int(scam.sum()), "scams_no_link": int((scam & ~link).sum()),
        "theta": theta, "false_alarms": float(hit[~scam].mean()),
        "recall": float(hit[scam].mean()), "recall_link": float(hit[scam & link].mean()),
        "recall_no_link": float(hit[scam & ~link].mean()),
    }
    return Detector(*fit(texts, y).parts, theta, report)


def load(messages: Path = paths.MESSAGES, cache: Path = CACHE) -> Detector:
    """The cached model, or train it now. Any change of data, code, config, resources or
    scikit-learn version trains again and replaces the cached model."""
    import sklearn

    if not messages.exists():
        raise SystemExit(f"{messages} not found. Build it from the public data first:\n"
                         "  python -m src.data.fetch_public\n"
                         "  python -m src.data.build_dataset --version v0")
    key = hashlib.sha256(sklearn.__version__.encode())
    for src in (messages, CONFIG, *sorted((paths.ROOT / "src").rglob("*.py")),
                *sorted(paths.RESOURCES.glob("*.txt"))):
        key.update(src.read_bytes())
    f = cache / f"{RUN}-{key.hexdigest()[:12]}.pkl"
    if f.exists():
        return Detector(**pickle.loads(f.read_bytes()))
    print("Training once on the public messages, about a minute ...", file=sys.stderr, flush=True)
    det = train(list(read_jsonl(messages)))
    cache.mkdir(parents=True, exist_ok=True)
    for old in cache.glob(f"{RUN}-*.pkl"):
        old.unlink()
    f.write_bytes(pickle.dumps(vars(det)))  # a dict: under -m the class is __main__.Detector
    return det


def main(argv: list[str] | None = None) -> None:
    from src.common.console import utf8_console

    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("text", nargs="*", help="messages; read from stdin if none is given")
    ap.add_argument("--report", action="store_true", help="print recall and false alarms")
    a = ap.parse_args(argv)
    det = load()
    if a.report:
        print(json.dumps(det.report, indent=2))
        return
    for text in a.text or [line for line in sys.stdin if line.strip()]:
        r = det.explain(text)
        print(f"{r['verdict'].upper():<10} score {r['score']:.2f}, flagged from {r['theta']:.2f}"
              f" | {text.strip()}")
        if r["verdict"] == "scam":
            top = sorted(r["words"], key=lambda w: -w[1])[:5]
            print("  words: " + ", ".join(f"{w} {v:+.2f}" for w, v in top if v > 0))
            if r["links"]:
                print(f"  link:  {' '.join(r['links'])} {r['link_weight']:+.2f} "
                      f"({', '.join(r['link_flags']) or 'no known pattern'})")


if __name__ == "__main__":
    main()
