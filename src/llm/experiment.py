"""SVM first, LLM second, on every fold: who reads which message, and with which setup.

Owner: Cường
Used by src.llm.run. A message is flagged if the SVM flags it, or if its score is in the band just
below the threshold and the LLM calls it a scam. Without a usable answer (a refusal, for example)
the SVM's verdict stands. A setup is a band, a model and a prompt. Every fold takes the one with
the highest macro-F1 on its validation messages; test messages are never used to choose.

Validation messages ("dev") are the fold's train and val messages, each scored by an SVM that has
not seen it (src.llm.svm).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from src.baselines.common import fold_keys
from src.common.io import read_jsonl
from src.features.url_features import extract_urls
from src.train import _data_paths, load_split, load_testset

from .attacks import ATTACKS, attack
from .client import Answers, Question
from .evaluate import GENUINE, SCAM_LINK, SCAM_NO_LINK, band_edge, rates
from .prompts import check_examples, system, user, version
from .svm import stage_one

NO_LLM = {"band": 0, "model": None, "prompt": None}


def public_records(cfg: dict) -> dict[str, dict]:
    """The public messages with their released labels. The consent for the messages we collected
    covers the course only, so they must never reach an API."""
    file = _data_paths(cfg)["messages"]
    if not file.exists():
        raise SystemExit(f"{file} not found: build v0 first (docs/LLM.md)")
    records = {r["id"]: r for r in read_jsonl(file) if r["source"] == "PUB"}
    if any(r["version"] != cfg["version"] for r in records.values()):
        raise SystemExit(f"{file} does not hold the {cfg['version']} labels: build v0. An LLM "
                         "decided most of the labels that v1 changed, so v1 cannot judge an LLM")
    return records


class Experiment:
    def __init__(self, cfg: dict, cache: Path, workers: int | None = None):
        self.cfg = cfg
        self.models = {name: spec for name, spec in cfg["models"].items() if spec}
        self.records = public_records(cfg)
        check_examples([r["text"] for r in self.records.values()])
        self.folds = {k: {part: [i for i in ids if i in self.records]
                          for part, ids in load_split(cfg, cfg["split"], k).items()}
                      for k in fold_keys(cfg, cfg["split"])}
        self.variants = self._variants()
        self.svm = stage_one(self.folds, self.records, self.variants, cfg["neighbours"],
                             cfg["max_fpr"], cache, workers)
        self.answers = Answers(self.models, cache / "answers")
        # fold -> validation result of everything that was tried, and the best of it
        self.trials: dict[str, list[dict]] = {}  # second stage: every setup
        self.best: dict[str, dict] = {}
        self.trials_alone: dict[str, list[dict]] = {}  # LLM without an SVM: every model
        self.best_alone: dict[str, dict] = {}

    def _variants(self) -> dict[str, dict[str, str]]:
        """{test set or attack: {id: text}}. Attacks exist for scams only."""
        clean = {i: r["text"] for i, r in self.records.items()}
        rewritten = {n: load_testset(self.cfg, n, self.records) for n in self.cfg["testsets"]}
        for name, texts in rewritten.items():
            if not texts or not clean.keys() <= texts.keys():
                raise SystemExit(f"test set {name} is missing or old: "
                                 "python -m src.perturb.make_testsets --force")
        scams = {i: t for i, t in clean.items() if self.records[i]["y"]}
        return ({"clean": clean} | rewritten
                | {a: {i: attack(a, t) for i, t in scams.items()} for a in ATTACKS})

    # --------------------------------------------------------- first stage ---
    # `part` is "dev", "clean", a rewritten test set or an attack

    def scores(self, fold: str, part: str) -> dict[str, dict]:
        """{id: {p: SVM score, near: nearest training messages}}"""
        return self.svm[fold]["dev"] if part == "dev" else self.svm[fold]["test"][part]

    def p(self, fold: str, part: str) -> np.ndarray:
        return np.array([v["p"] for v in self.scores(fold, part).values()])

    def groups(self, fold: str, part: str) -> np.ndarray:
        """Genuine, scam with a link or scam without one, by label and original text."""
        rows = [self.records[i] for i in self.scores(fold, part)]
        return np.array([GENUINE if not r["y"] else
                         SCAM_LINK if extract_urls(r["text"]) else SCAM_NO_LINK for r in rows])

    def in_band(self, fold: str, part: str, band: float) -> list[str]:
        """The messages in the band that holds the share `band` of the validation messages."""
        theta = self.svm[fold]["theta"]
        edge = band_edge(self.p(fold, "dev"), theta, band)
        return [i for i, v in self.scores(fold, part).items() if edge <= v["p"] < theta]

    # -------------------------------------------------------- second stage ---

    def question(self, setup: dict, fold: str, i: str, part: str, again: int = 0) -> Question:
        prompt, near = setup["prompt"], []
        if prompt == "retrieved":
            near = [(self.records[j]["text"], self.records[j]["y"])
                    for j in self.scores(fold, part)[i]["near"]]
        text = self.records[i]["text"] if part == "dev" else self.variants[part][i]
        return Question(setup["model"], version(prompt), system(prompt), user(prompt, text, near),
                        f"{i} {part}", again)

    def questions(self, setup: dict, fold: str, part: str, again: int = 0) -> dict[str, Question]:
        """{id: question} for the messages that the second stage reads."""
        band = self.in_band(fold, part, setup["band"]) if setup["band"] else []
        return {i: self.question(setup, fold, i, part, again) for i in band}

    def questions_alone(self, model: str, fold: str, part: str = "clean") -> dict[str, Question]:
        """{id: question} when an LLM reads every message. It gets the rules only, so this is what
        a detector without any labelled messages could do."""
        return {i: self.question({"model": model, "prompt": "zero"}, fold, i, part)
                for i in self.scores(fold, part)}

    def flagged(self, setup: dict, fold: str, part: str, again: int = 0) -> np.ndarray:
        """Flags of the SVM plus the second stage, in the order of `scores`."""
        scam = {i for i, q in self.questions(setup, fold, part, again).items()
                if self.answers.says_scam(q)}
        theta = self.svm[fold]["theta"]
        return np.array([v["p"] >= theta or i in scam for i, v in self.scores(fold, part).items()])

    def flagged_alone(self, model: str, fold: str, part: str = "clean") -> np.ndarray:
        return np.array([bool(self.answers.says_scam(q))
                         for q in self.questions_alone(model, fold, part).values()])

    # -------------------------------------------------------------- choice ---

    def setups(self, bands: list[float]) -> list[dict]:
        return [{"band": b, "model": m, "prompt": p}
                for b in bands for m, spec in self.models.items() for p in spec["prompts"]]

    def choose(self) -> None:
        """Try every setup on the validation messages of every fold and keep the best. On ties the
        first wins: no LLM, then the narrower band, then the order in the configuration."""
        for k in self.folds:
            group = self.groups(k, "dev")
            self.trials[k] = [{**s, **rates(group, self.flagged(s, k, "dev"))}
                              for s in [NO_LLM, *self.setups(self.cfg["bands"])]]
            self.best[k] = max(self.trials[k], key=lambda t: t["macro_f1"])

    def choose_alone(self) -> None:
        for k in self.folds:
            group = self.groups(k, "dev")
            self.trials_alone[k] = [{"model": m, "prompt": "zero",
                                     **rates(group, self.flagged_alone(m, k, "dev"))}
                                    for m in self.models]
            self.best_alone[k] = max(self.trials_alone[k], key=lambda t: t["macro_f1"])

    # -------------------------------------------------------------- stages ---

    def every_message(self) -> list[Question]:
        """What the LLM alone is asked, the same in every fold."""
        return [q for m in self.models for k in self.folds
                for q in self.questions_alone(m, k).values()]

    def stages(self) -> Iterator[tuple[str, list[Question]]]:
        """Every question of the comparison, in five steps. The next three depend on what the folds
        choose in the first, so ask one step before taking the next from this iterator."""
        validation = [q for k in self.folds for s in self.setups([max(self.cfg["bands"])])
                      for q in self.questions(s, k, "dev").values()]
        yield "validation messages near the threshold", validation
        if not self.answers.missing(validation):
            self.choose()
        else:  # only to count the rest: the setup with the longest prompt, which comes last
            self.best = dict.fromkeys(self.folds, self.setups([max(self.cfg["bands"])])[-1])
        yield "test messages near the threshold", [
            q for k in self.folds for q in self.questions(self.best[k], k, "clean").values()]
        rewritten = [(k, i, part) for k in self.folds for part in self.variants if part != "clean"
                     for i in self.questions(self.best[k], k, part)]
        yield "rewritten test messages and attacks", [
            self.question(self.best[k], k, i, version_of) for k, i, part in rewritten
            # the scams as they were written too, to see what the rewriting changes
            for version_of in ([part, "clean"] if self.records[i]["y"] else [part])]
        yield "test messages near the threshold, again", [
            q for again in range(1, self.cfg["repeats"]) for k in self.folds
            for q in self.questions(self.best[k], k, "clean", again).values()]
        yield "every message, for the LLM alone", self.every_message()
