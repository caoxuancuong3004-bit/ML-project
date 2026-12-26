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
        raise SystemExit(f"{file} does not hold the {cfg['version']} labels: build v0. Claude "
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
        self.trials: dict[str, list[dict]] = {}  # fold -> validation result of every setup
        self.best: dict[str, dict] = {}  # fold -> setup of the second stage
        self.alone: dict[str, dict] = {}  # fold -> setup of the LLM without an SVM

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

    def questions_alone(self, setup: dict, fold: str, part: str) -> dict[str, Question]:
        """{id: question} when the LLM reads everything: all test messages or, for a rewritten test
        set, all scams."""
        return {i: self.question(setup, fold, i, part) for i in self.scores(fold, part)
                if part == "clean" or self.records[i]["y"]}

    def flagged(self, setup: dict, fold: str, part: str, again: int = 0) -> np.ndarray:
        """Flags of the SVM plus the second stage, in the order of `scores`."""
        scam = {i for i, q in self.questions(setup, fold, part, again).items()
                if self.answers.says_scam(q)}
        theta = self.svm[fold]["theta"]
        return np.array([v["p"] >= theta or i in scam for i, v in self.scores(fold, part).items()])

    def flagged_alone(self, setup: dict, fold: str, part: str) -> dict[str, bool]:
        return {i: bool(self.answers.says_scam(q))
                for i, q in self.questions_alone(setup, fold, part).items()}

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
            self.best[k] = self.best_of(k)
            self.alone[k] = max((t for t in self.trials[k]
                                 if t["model"] and self.models[t["model"]]["alone"]),
                                key=lambda t: t["macro_f1"])

    def best_of(self, fold: str, model: str | None = None, prompt: str | None = None) -> dict:
        """The best setup of all or, with a model and prompt, the best band for these two."""
        return max((t for t in self.trials[fold]
                    if model is None or t is self.trials[fold][0]
                    or (t["model"], t["prompt"]) == (model, prompt)), key=lambda t: t["macro_f1"])

    def assume_dearest(self) -> None:
        """Before there are validation answers: the setups that cost most, so that the estimate for
        the later stages is not too low."""
        def dear(setup):
            return (self.models[setup["model"]]["usd_per_mtok"]["output"],
                    setup["prompt"] == "retrieved")

        widest = self.setups([max(self.cfg["bands"])])
        best = max(widest, key=dear)
        alone = max((s for s in widest if self.models[s["model"]]["alone"]), key=dear)
        self.best, self.alone = dict.fromkeys(self.folds, best), dict.fromkeys(self.folds, alone)

    # -------------------------------------------------------------- stages ---

    def stages(self) -> Iterator[tuple[str, list[Question]]]:
        """Every question of the comparison, in four steps. What the last two ask depends on what
        the folds choose, so ask one step before taking the next from this iterator."""
        widest = self.setups([max(self.cfg["bands"])])
        validation = [q for k in self.folds for s in widest
                      for q in self.questions(s, k, "dev").values()]
        yield "validation messages near the threshold", validation
        if self.answers.missing(validation):
            self.assume_dearest()
        else:
            self.choose()
        yield "test messages", [
            q for k in self.folds for s in widest
            for q in (self.questions_alone if self.models[s["model"]]["alone"] else self.questions)(
                s, k, "clean").values()]
        yield "rewritten test messages and attacks", [
            q for k in self.folds for part in self.variants if part != "clean"
            for q in [*self.questions(self.best[k], k, part).values(),
                      *self.questions_alone(self.alone[k], k, part).values()]]
        yield "same test questions, asked again", [
            q for again in range(1, self.cfg["repeats"]) for k in self.folds
            for q in self.questions(self.best[k], k, "clean", again).values()]
