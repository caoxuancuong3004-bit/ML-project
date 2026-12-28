"""First stage: the SVM's scores, threshold and nearest training messages in every fold.

Owner: Cường
Used by src.llm.run. The train and val messages of a fold ("dev" below) are each scored by an SVM
that has not seen them: five inner folds, src.baselines.common.oof_scores. The threshold θ is chosen
on these scores, and so are the band, the prompt and the model of the second stage. The SVM that
scores the test messages is trained on all of dev. This is how src.predict trains the detector of
the demo, repeated inside every fold, so nothing is chosen on a test message.

The nearest messages are the examples of the `retrieved` prompt. They always come from the fold's
`train` list and, for a dev message, only from messages its SVM was trained on.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.io import read_json, write_json

# everything outside the arguments of `stage_one` that can change a score
CODE = ("src/predict.py", "src/train.py", "src/llm/svm.py", "src/baselines/*.py",
        "src/eval/threshold.py", "src/features/url_features.py", "src/perturb/*.py",
        "configs/baselines.yaml", "data/resources/*.txt")
TIMED = 100  # messages scored one by one to time the SVM


def nearest(vec, texts: list[str], pool: list[str], k: int) -> list[list[int]]:
    """Positions in `pool` of the k most similar texts (cosine of the SVM's TF-IDF vectors)."""
    sim = (vec.transform(texts) @ vec.transform(pool).T).toarray()
    return np.argsort(-sim, axis=1, kind="stable")[:, :k].tolist()


def _score_fold(job: tuple) -> dict:
    from src.baselines.common import oof_scores
    from src.eval.threshold import choose_threshold
    from src.predict import Detector, fit

    fold, records, variants, k, max_fpr = job
    dev = fold["train"] + fold["val"]
    texts, y = [records[i]["text"] for i in dev], np.array([records[i]["y"] for i in dev])
    id_of = dict(zip(texts, dev, strict=True))
    if len(id_of) != len(dev):
        raise ValueError("two messages have the same text: remove near-duplicates first")
    train = {records[i]["text"] for i in fold["train"]}
    near: dict[str, list[str]] = {}

    def neighbours(vec, queries, pool):
        return [[id_of[pool[j]] for j in row] for row in nearest(vec, queries, pool, k)]

    def fit_inner(tr_texts, tr_y, _types):
        predict = fit(tr_texts, tr_y)
        pool = [t for t in tr_texts if t in train]

        def scored(held_out):
            rows = neighbours(predict.parts[0], held_out, pool)
            near.update(zip([id_of[t] for t in held_out], rows, strict=True))
            return predict(held_out)

        return scored

    p = oof_scores(fit_inner, texts, y, [None] * len(y),
                   [records[i]["dup_cluster"] for i in dev])
    predict = fit(texts, y)
    vec, pool = predict.parts[0], [records[i]["text"] for i in fold["train"]]
    out = {"theta": choose_threshold(y, p, max_fpr),
           "dev": {i: {"p": float(s), "near": near[i]} for i, s in zip(dev, p, strict=True)},
           "test": {}}
    for name, changed in variants.items():
        ids = [i for i in fold["test"] if i in changed]
        queries = [changed[i] for i in ids]
        rows = zip(ids, predict(queries)[0], neighbours(vec, queries, pool), strict=True)
        out["test"][name] = {i: {"p": float(s), "near": n} for i, s, n in rows}
    detector, seconds = Detector(*predict.parts), []
    for i in fold["test"][:TIMED]:
        t0 = time.perf_counter()
        detector.scores([records[i]["text"]])
        seconds.append(time.perf_counter() - t0)
    out["seconds"] = seconds
    return out


def stage_one(folds: dict[str, dict], records: dict[str, dict], variants: dict[str, dict[str, str]],
              k: int, max_fpr: float, cache: Path, workers: int | None = None) -> dict[str, dict]:
    """{fold: {theta, dev: {id: {p, near}}, test: {variant: {id: {p, near}}}, seconds}}.

    `variants` maps a test set or attack to {id: text}. The folds are trained in parallel (about a
    minute in all) and the result is cached until the data, the code or a setting changes."""
    import sklearn

    small = {i: {f: r.get(f, i) for f in ("text", "y", "dup_cluster")} for i, r in records.items()}
    key = hashlib.sha256(json.dumps([sklearn.__version__, folds, small, variants, k, max_fpr],
                                    sort_keys=True).encode())
    for pattern in CODE:
        for f in sorted(paths.ROOT.glob(pattern)):
            key.update(f.read_bytes().replace(b"\r\n", b"\n"))  # the same on Windows and Linux
    file = Path(cache) / f"svm-{key.hexdigest()[:12]}.json"
    if file.exists():
        return read_json(file)
    jobs = [(f, small, variants, k, max_fpr) for f in folds.values()]
    if workers == 1:
        done = [_score_fold(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers or len(jobs)) as pool:
            done = list(pool.map(_score_fold, jobs))
    out = dict(zip(folds, done, strict=True))
    write_json(file, out)
    return out
