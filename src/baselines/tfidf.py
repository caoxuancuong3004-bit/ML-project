"""TF-IDF baselines: word 1-2 / char 2-5 (char_wb), sublinear tf, balanced class weights;
NB, LR, LinearSVC; plus char-SVM + 12-d URL features (E04).

Owner: Kiên | Task: E03, E04
Usage: python -m src.baselines.tfidf --config configs/baselines.yaml
       python -m src.baselines.tfidf --only svm_char svm_char_url
       python -m src.baselines.tfidf --target orig_label     # D3 Table 2 pipeline check
       python -m src.baselines.tfidf --set data.messages=... # same --set as src.train

Scores: NB / LR probabilities; for LinearSVC sigmoid(decision function) (monotone, so θ and
PR-AUC are unaffected). With `type_head: true` a second classifier of the same kind is trained
on the training scams to predict the scam type (needs >= 2 types in the training fold).
"""

from __future__ import annotations

import argparse

import numpy as np

from src.common.schema import SCAM_TYPES

TOKEN_PATTERN = r"(?u)\b\w+\b"  # keep 1-character Vietnamese syllables (ở, á, ...)


def _make_clf(kind: str, seed: int, balanced: bool, params: dict):
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB, MultinomialNB
    from sklearn.svm import LinearSVC

    cw = "balanced" if balanced else None
    if kind == "nb":
        return (ComplementNB if params.get("complement") else MultinomialNB)(
            alpha=float(params.get("alpha", 1.0)))
    if kind == "lr":
        c = float(params.get("C", 10.0))
        # scikit-learn >= 1.10 renames C to alpha = 1 / C (same model)
        reg = {"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
        return LogisticRegression(**reg, class_weight=cw,
                                  max_iter=int(params.get("max_iter", 3000)), random_state=seed)
    if kind == "svm":
        # liblinear's default of 1000 iterations is not enough on some folds
        return LinearSVC(C=float(params.get("C", 1.0)), class_weight=cw,
                         max_iter=int(params.get("max_iter", 50000)), random_state=seed)
    raise ValueError(f"unknown model {kind!r} (nb | lr | svm)")


def _scores(clf, X) -> np.ndarray:
    """(n, n_classes) scores in [0, 1] for any of the three classifiers."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    d = clf.decision_function(X)
    if d.ndim == 1:
        s = 1 / (1 + np.exp(-d))
        return np.stack([1 - s, s], axis=1)
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _sample_weight(y) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    w = {c: len(y) / (len(classes) * n) for c, n in zip(classes, counts, strict=True)}
    return np.array([w[v] for v in y])


def make_fitter(view: dict, kind: str, cfg: dict, url_features: bool = False,
                type_head: bool = True, params: dict | None = None):
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer

    from src.features.url_features import UrlScaler, batch_url_features

    tf = cfg.get("tfidf", {}) or {}
    seed = int(cfg.get("seed", 42))
    balanced = tf.get("class_weight") == "balanced"
    params = params or {}
    url_w = float(params.get("url_weight", 1.0))

    def fit(texts, y, types):
        word = {"token_pattern": TOKEN_PATTERN} if view["analyzer"] == "word" else {}
        vec = TfidfVectorizer(analyzer=view["analyzer"], ngram_range=tuple(view["ngram_range"]),
                              sublinear_tf=bool(tf.get("sublinear_tf", True)),
                              min_df=int(params.get("min_df", 1)), **word)
        X = vec.fit_transform(texts)
        scaler = None
        if url_features:
            scaler = UrlScaler().fit(batch_url_features(texts))

        def feats(ts):
            Xt = vec.transform(ts)
            if scaler is None:
                return Xt
            u = scaler.transform(batch_url_features(ts)) * url_w
            return sparse.hstack([Xt, sparse.csr_matrix(u)], format="csr")

        Xf = feats(texts) if scaler is not None else X
        if kind == "nb" and scaler is not None:
            raise ValueError("URL features (can be negative after scaling) need lr or svm")
        det = _make_clf(kind, seed, balanced, params)
        if kind == "nb" and balanced:
            det.fit(Xf, y, sample_weight=_sample_weight(y))
        else:
            det.fit(Xf, y)
        pos = list(det.classes_).index(1) if 1 in det.classes_ else None

        typ, typ_cols = None, None
        scam_idx = [i for i, (v, t) in enumerate(zip(y, types, strict=True)) if v == 1 and t]
        if type_head and len({types[i] for i in scam_idx}) >= 2:
            ty = np.array([types[i] for i in scam_idx])
            typ = _make_clf(kind, seed, balanced, params)
            if kind == "nb" and balanced:
                typ.fit(Xf[scam_idx], ty, sample_weight=_sample_weight(ty))
            else:
                typ.fit(Xf[scam_idx], ty)
            typ_cols = [SCAM_TYPES.index(c) for c in typ.classes_]

        def predict(ts):
            Z = feats(ts)
            s = _scores(det, Z)
            p = s[:, pos] if pos is not None else np.zeros(Z.shape[0])
            tp = None
            if typ is not None:
                tp = np.zeros((Z.shape[0], len(SCAM_TYPES)))
                tp[:, typ_cols] = _scores(typ, Z)
            return p, tp

        predict.parts = (vec, scaler, det)  # src.predict explains and caches them
        return predict

    return fit


def run(config_path: str = "configs/baselines.yaml", only: list[str] | None = None,
        results_dir=None, verbose: bool = True, target: str = "y",
        overrides: list[str] | dict | None = None) -> dict[str, list[dict]]:
    from src.baselines.common import run_baseline
    from src.baselines.rules import THETA as RULES_THETA
    from src.baselines.rules import fit_rules
    from src.train import load_config

    cfg = load_config(config_path, overrides)
    views = cfg["tfidf"]["views"]
    suffix = "_orig" if target == "orig_label" else ""
    out = {}
    for spec in cfg["runs"]:
        name = spec["name"]
        if only and name not in only:
            continue
        if name == "rules":
            fit, theta = fit_rules, RULES_THETA
        else:
            fit = make_fitter(views[spec["view"]], spec["model"], cfg,
                              url_features=bool(spec.get("url_features")),
                              type_head=bool(spec.get("type_head", cfg.get("type_head", True))),
                              params=spec.get("params"))
            theta = None
        out[name] = run_baseline(name + suffix, fit, cfg, target=target, fixed_theta=theta,
                                 results_dir=results_dir, config_path=str(config_path),
                                 verbose=verbose, augment=spec.get("augment"))
    return out


def main(argv=None) -> None:
    from src.common.console import utf8_console

    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/baselines.yaml")
    ap.add_argument("--only", nargs="+", default=None, help="run names from the config")
    ap.add_argument("--target", default="y", choices=["y", "orig_label"])
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)
    run(a.config, a.only, a.results_dir, target=a.target, overrides=a.overrides)


if __name__ == "__main__":
    main()
