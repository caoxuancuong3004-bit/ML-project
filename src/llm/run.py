"""Does an LLM catch the scams that the SVM misses? One command makes the whole comparison.

Owner: Cường
Usage: python -m src.llm.run              # from the stored answers; never asks anything
       python -m src.llm.run --dry-run    # only the number of questions, the hours and the cost
       python -m src.llm.run --ask        # ask what is missing; stop and go on whenever you like
       python -m src.llm.run --dry-run --set models.thorough=null     # leave one model out

In:  data/processed/messages.jsonl (v0), data/splits/, data/testsets/, configs/llm.yaml
Out: results/metrics/v0/llm_second_stage.json, three lines per fold in results/runs.csv and, not
     committed, cache/llm/ with every answer and what happened to every test message

docs/LLM.md explains the method and the results.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.console import utf8_console
from src.common.io import read_json, write_json, write_jsonl
from src.eval.metrics import mean_std
from src.train import _git_hash, _who, append_run, load_config

from .client import KEY, TOKENS, Busy, Question, UsedUp, usd
from .evaluate import (
    GENUINE,
    SCAM_NO_LINK,
    band_edge,
    compare,
    matched_threshold,
    over_folds,
    rates,
)
from .experiment import Experiment
from .prompts import GUIDELINES, version

CONFIG = "configs/llm.yaml"
CACHE = paths.ROOT / "cache" / "llm"
METRICS = paths.METRICS / "v0" / "llm_second_stage.json"
SHARES = (0, .025, .05, .075, .1, .15, .2, .25, .3, .4, .5, 1)  # for `more_to_the_llm`


# ================================================================= the plan ===

def plan(exp: Experiment, ask: bool, workers: int) -> list[Question] | None:
    """Print what every step asks and, if wanted, ask it. Returns all questions once every one of
    them has an answer."""
    print(f"{'step':<42}{'questions':>10}{'stored':>8}{'to ask':>8}{'hours':>7}")
    everything, open_, spare = [], [], exp.every_message()
    for name, questions in exp.stages():
        everything += questions
        missing, n = exp.answers.missing(questions), len({exp.answers.key(q) for q in questions})
        hours, _ = exp.answers.estimate(missing)
        print(f"{name:<42}{n:>10,}{n - len(missing):>8,}{len(missing):>8,}{hours:>7.1f}",
              flush=True)
        if ask:
            exp.answers.ask(missing, workers, spare)
        else:
            open_ += missing
    open_ = exp.answers.missing(open_)  # a question can belong to two steps
    if not open_:
        exp.choose_alone()
        return everything
    hours, cost = exp.answers.estimate(open_)
    print(f"Still to ask: {len(open_):,} questions, at least {hours:.1f} hours within the limits "
          f"of the free API,\nand longer when it is busy, because refused questions count too. "
          f"Cost: 0 USD there, about {cost:.2f} USD at a paid host.")
    if not exp.trials:
        print("The three steps in the middle depend on what the validation answers will choose. "
              "Until then they are counted\nwith the model and prompt that take longest.")
    return None


# =============================================================== the report ===

def test_rows(exp: Experiment, fold: str) -> dict[str, tuple]:
    """{row: (flags, questions behind them)} on the test messages of one fold."""
    group, p, theta = exp.groups(fold, "clean"), exp.p(fold, "clean"), exp.svm[fold]["theta"]

    def second_stage(setup):
        return exp.flagged(setup, fold, "clean"), exp.questions(setup, fold, "clean").values()

    def matched(flags):
        return p >= matched_threshold(group, p, int(flags[group == GENUINE].sum())), ()

    both = second_stage(exp.best[fold])
    each = {m: (exp.flagged_alone(m, fold), exp.questions_alone(m, fold).values())
            for m in exp.models}
    alone = each[exp.best_alone[fold]["model"]]
    return {"svm": (p >= theta, ()), "svm_matched_to_svm_llm": matched(both[0]), "svm_llm": both,
            "llm_alone": alone, "svm_matched_to_llm_alone": matched(alone[0])
            } | {f"llm_alone/{m}": row for m, row in each.items()}


def fold_row(exp: Experiment, group, flags, questions) -> dict[str, float]:
    """The rates of one row in one fold, and what the LLM needed for them."""
    asked = [(exp.models[q.model], exp.answers.get(q)) for q in questions]
    seconds = [a["seconds"] for _, a in asked] or [np.nan]
    per_1000 = 1000 / len(group)
    return {**rates(group, flags), "sent": len(asked) / len(group),
            "usd_per_1000": per_1000 * sum(usd(m, a["tokens"]) for m, a in asked),
            "seconds_median": float(np.median(seconds)),
            "seconds_p95": float(np.percentile(seconds, 95))}


def missed_scams(exp: Experiment) -> dict[str, dict]:
    """How many of the scams that the SVM misses lie in each band: the most an LLM could add.
    Summed over folds, so a validation message counts in four of them."""
    out = {}
    for part in ("dev", "clean"):
        missed = {k: {i for i, v in exp.scores(k, part).items()
                      if exp.records[i]["y"] and v["p"] < exp.svm[k]["theta"]} for k in exp.folds}
        out[part] = {"all": sum(map(len, missed.values()))} | {
            str(band): sum(len(missed[k].intersection(exp.in_band(k, part, band)))
                           for k in exp.folds) for band in exp.cfg["bands"]}
    return out


def more_to_the_llm(exp: Experiment, group) -> list[dict]:
    """What if a larger share of the messages went to the LLM (the one that has read them all)?
    Drawn after the fact on the test messages, so no setting may be taken from it."""
    folds = [(exp.p(k, "clean"), exp.svm[k]["theta"],
              exp.flagged_alone(exp.best_alone[k]["model"], k)) for k in exp.folds]
    out = []
    for share in SHARES:
        bands = [(p >= band_edge(p, theta, share)) & (p < theta) for p, theta, _ in folds]
        flags = [(p >= theta) | (band & scam)
                 for (p, theta, scam), band in zip(folds, bands, strict=True)]
        out.append({"sent": float(np.concatenate(bands).mean()),
                    **rates(group, np.concatenate(flags))})
    return out


def rewritten(exp: Experiment) -> dict[str, dict]:
    """The second stage on every rewriting and attack. `scams_read`: the scams that reach the LLM in
    this form, how many of them it calls a scam, and how many it does as they were written."""
    out = {}
    for part in exp.variants:
        rows: dict[str, list[dict]] = {"svm": [], "svm_llm": []}
        read = called = called_as_written = 0
        for k, setup in exp.best.items():
            group = exp.groups(k, part)
            rows["svm"].append(rates(group, exp.p(k, part) >= exp.svm[k]["theta"]))
            rows["svm_llm"].append(rates(group, exp.flagged(setup, k, part)))
            for i, q in exp.questions(setup, k, part).items():
                if exp.records[i]["y"]:
                    read += 1
                    called += bool(exp.answers.says_scam(q))
                    called_as_written += bool(exp.answers.says_scam(
                        exp.question(setup, k, i, "clean")))
        keys = ("recall", "false_alarms") if (group == GENUINE).any() else ("recall",)
        out[part] = {name: {key: mean_std([r[key] for r in rs]) for key in keys}
                     for name, rs in rows.items()} | {"scams_read": {
                         "all": read, "called_scam": called, "as_written": called_as_written}}
    return out


def asked_again(exp: Experiment, group) -> dict:
    """The second stage on the test messages, once for every time its questions were asked."""
    passes = range(exp.cfg["repeats"])
    verdicts = [[exp.answers.says_scam(q) for k in exp.folds
                 for q in exp.questions(exp.best[k], k, "clean", n).values()] for n in passes]
    flags = [np.concatenate([exp.flagged(exp.best[k], k, "clean", n) for k in exp.folds])
             for n in passes]
    return {"questions": len(verdicts[0]),
            "answers_that_changed": sum(len(set(v)) > 1 for v in zip(*verdicts, strict=True)),
            "passes": [rates(group, f) for f in flags]}


def without_pilot(exp: Experiment, group, flags: dict) -> dict:
    """The main rows without the test messages that the guidelines name as the reason for a rule:
    the rules in the prompt were written after reading them."""
    named = set(re.findall(r"PUB-\d{5}", GUIDELINES.read_text(encoding="utf-8")))
    keep = np.array([i not in named for k in exp.folds for i in exp.scores(k, "clean")])
    return {"messages_left_out": int((~keep).sum())} | {
        name: rates(group[keep], flags[name][keep]) for name in ("svm", "svm_llm")}


def answers_used(exp: Experiment, questions: list[Question]) -> dict:
    """How many answers the report rests on, what they cost, how often the API refused a question
    because it was busy, and how many answers could not be used."""
    lines = {exp.answers.key(q): (q.model, exp.answers.get(q)) for q in questions}.values()
    out = {"first": min(a["at"] for _, a in lines), "last": max(a["at"] for _, a in lines)}
    for name, spec in exp.models.items():
        own = [a for model, a in lines if model == name]
        tokens = {t: sum(a["tokens"][t] for a in own) for t in TOKENS}
        out[name] = {"id": spec["id"], "request": spec["request"], "answers": len(own),
                     "refused": sum(a["tries"] - 1 for a in own),
                     "tokens": tokens, "usd": usd(spec, tokens),
                     "unusable": dict(Counter(a["stop"] for a in own if a["answer"] is None))}
    return out


def report(exp: Experiment, questions: list[Question]) -> dict:
    groups = {k: exp.groups(k, "clean") for k in exp.folds}
    rows = {k: test_rows(exp, k) for k in exp.folds}
    names = list(next(iter(rows.values())))
    group = np.concatenate([*groups.values()])
    flags = {n: np.concatenate([rows[k][n][0] for k in exp.folds]) for n in names}
    pairs = [("svm_llm", "svm"), ("svm_llm", "svm_matched_to_svm_llm"), ("llm_alone", "svm"),
             ("llm_alone", "svm_matched_to_llm_alone"), ("svm_llm", "llm_alone")]
    return {
        "labels": exp.cfg["version"], "split": exp.cfg["split"], "messages": len(group),
        "scams": int((group != GENUINE).sum()),
        "scams_no_link": int((group == SCAM_NO_LINK).sum()),
        "prompts": {s["prompt"]: version(s["prompt"]) for s in exp.setups([0])},
        "answers": answers_used(exp, questions),
        "folds": {k: {"theta": exp.svm[k]["theta"], "second_stage": exp.best[k],
                      "llm_alone": exp.best_alone[k], "validation": exp.trials[k],
                      "validation_llm_alone": exp.trials_alone[k]} for k in exp.folds},
        "test": {n: over_folds([fold_row(exp, groups[k], *rows[k][n]) for k in exp.folds])
                 for n in names},
        "test_pooled": {n: rates(group, flags[n]) for n in names},
        "bootstrap": {f"{a} - {b}": compare(group, flags[a], flags[b], exp.cfg["bootstrap"])
                      for a, b in pairs},
        "missed_scams": missed_scams(exp), "more_to_the_llm": more_to_the_llm(exp, group),
        "rewritten": rewritten(exp),
        "asked_again": asked_again(exp, group),
        "without_pilot": without_pilot(exp, group, flags),
    }


def trace(exp: Experiment) -> list[dict]:
    """One line per test message: how the flags of the main rows came about."""
    out = []
    for k in exp.folds:
        sent = exp.questions(exp.best[k], k, "clean")
        alone = {m: exp.questions_alone(m, k) for m in exp.models}
        flags, theta = exp.flagged(exp.best[k], k, "clean"), exp.svm[k]["theta"]
        for (i, v), flag in zip(exp.scores(k, "clean").items(), flags, strict=True):
            out.append({"id": i, "fold": k, "y": exp.records[i]["y"], "p": v["p"], "theta": theta,
                        "svm": bool(v["p"] >= theta), "sent": i in sent, "svm_llm": bool(flag),
                        "second_stage": exp.answers.get(sent[i])["answer"] if i in sent else None,
                        "llm_alone": {m: exp.answers.get(qs[i])["answer"]
                                      for m, qs in alone.items()}})
    return out


# =============================================================== the tables ===

RATES = {"recall": "Scams caught", "recall_link": "with a link", "recall_no_link": "without a link",
         "false_alarms": "False alarms", "macro_f1": "Macro-F1"}
ROWS = {"svm": "SVM", "svm_matched_to_svm_llm": "SVM, same false alarms as SVM + LLM",
        "svm_llm": "SVM + LLM", "llm_alone": "LLM alone",
        "svm_matched_to_llm_alone": "SVM, same false alarms as LLM alone"}


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def pm(m: dict, digits: int = 1, scale: float = 100) -> str:
    return (f"{scale * m['mean']:.{digits}f} ± {scale * m['std']:.{digits}f}" if m["n"] else "–")


def difference(b: dict) -> str:
    """One bootstrap result in points. p = 0 means: less than one resample in n."""
    p = f"p = {b['p_value']:.4f}" if b["p_value"] else f"p < {1 / b['n']:g}"
    return "{:+.1f} [{:+.1f}, {:+.1f}], {}".format(
        100 * b["delta"], *(100 * v for v in b["ci"]), p)


def label(row: str) -> str:
    """Name of a row, for example "LLM alone (fast)"."""
    name, *model = row.split("/")
    return ROWS[name] + (f" ({model[0]})" if model else "")


def table(title: str, header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]]
    return "\n".join([f"### {title}", "", *lines])


def markdown(r: dict) -> str:
    """The tables of docs/LLM.md. Everything but cost and seconds is in %."""
    def test_row(name):
        m = r["test"][name]["mean"]
        return [label(name), *(pm(m[k]) for k in RATES), pm(m["sent"]),
                pm(m["usd_per_1000"], 3, 1), pm(m["seconds_median"], 1, 1),
                pm(m["seconds_p95"], 1, 1)]

    def chosen(name, f):
        s = {"svm_llm": f["second_stage"], "llm_alone": f["llm_alone"]}.get(name)
        if not s or not s["model"]:
            return "–"
        return (f"{s['model']}, {s['prompt']}, band {100 * s['band']:g}%" if name == "svm_llm"
                else s["model"])

    def row_rewritten(part, s):
        n = s["scams_read"]
        return [f"`{part}`", *(pm(s[name]["recall"]) for name in ("svm", "svm_llm")),
                *(pm(s[name].get("false_alarms", {"n": 0})) for name in ("svm", "svm_llm")),
                str(n["all"]), str(n["as_written"]), str(n["called_scam"])]

    head = ["", *RATES.values(), "Read by the LLM", "USD per 1,000 messages", "Seconds, median",
            "p95"]
    main = [n for n in r["test"] if "/" not in n]
    trials: dict[tuple, list[dict]] = {}
    for f in r["folds"].values():
        for t in f["validation"]:
            trials.setdefault((t["model"], t["prompt"], t["band"]), []).append(t)
    return "\n\n".join([
        table("Test messages, mean ± SD over folds", head, [test_row(n) for n in main]),
        table("LLM alone, each model", head, [test_row(n) for n in r["test"] if "/" in n]),
        table("Per fold", ["Fold", "", *RATES.values(), "Read by the LLM", "Chosen"],
              [[k, label(n), *(pct(r["test"][n]["folds"][j][key]) for key in [*RATES, "sent"]),
                chosen(n, f)]
               for j, (k, f) in enumerate(r["folds"].items()) for n in main]),
        table("Validation messages, mean ± SD over folds",
              ["Model", "Prompt", "Band", *RATES.values()],
              [[str(m or "no LLM"), str(p or "–"), f"{100 * b:g}%",
                *(pm(mean_std([t[key] for t in ts])) for key in RATES)]
               for (m, p, b), ts in trials.items()]),
        table("Differences in points, 95% interval and p (paired bootstrap)",
              ["", *RATES.values()],
              [[" minus ".join(map(label, pair.split(" - "))),
                *(difference(c[k]) for k in RATES)] for pair, c in r["bootstrap"].items()]),
        table("Scams that the SVM misses and the band contains",
              ["Band", "Validation messages", "Test messages"],
              [[f"{100 * float(band):g}%", *(f"{n[band]} of {n['all']}" for n in (
                  r["missed_scams"]["dev"], r["missed_scams"]["clean"]))]
               for band in r["missed_scams"]["dev"] if band != "all"]),
        table("Rewritten messages and attacks",
              ["Test messages", "Scams caught: SVM", "SVM + LLM", "False alarms: SVM", "SVM + LLM",
               "Scams read by the LLM", "called a scam as written", "called a scam in this form"],
              [row_rewritten(part, s) for part, s in r["rewritten"].items()]),
        table("If more messages went to the LLM (after the fact)",
              ["Read by the LLM", *RATES.values()],
              [[pct(c[k]) for k in ["sent", *RATES]] for c in r["more_to_the_llm"]]),
        table("The same test questions, asked again", ["Pass", *RATES.values()],
              [[str(n), *(pct(p[k]) for k in RATES)]
               for n, p in enumerate(r["asked_again"]["passes"], 1)]),
    ])


# ============================================================== the command ===

def rounded(x):
    """Ready for JSON: six decimals, so that repeating a run writes the same file, and null for a
    number that does not exist, such as the seconds of a row without an LLM."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [rounded(v) for v in x]
    if isinstance(x, float):
        return round(x, 6) if math.isfinite(x) else None
    return x


def log_runs(exp: Experiment, r: dict, config: str, runs_csv: Path) -> None:
    """The three main rows of every fold in results/runs.csv."""
    def llm(setup):
        if not setup["model"]:
            return " llm=none"
        llm_id = exp.models[setup["model"]]["id"]
        return f" llm={llm_id} setup={setup['model']} prompt={version(setup['prompt'])}"

    every = {"date": dt.date.today().isoformat(), "who": _who(), "git_hash": _git_hash(),
             "config": config, "split": exp.cfg["split"], "seed": 42}
    for j, (k, f) in enumerate(r["folds"].items()):
        svm, best = f["validation"][0], f["second_stage"]
        theta = f"data=v0 theta={f['theta']:.4f} theta_source=oof fit=train+val"
        for name, model, val, notes in (
                ("svm", "svm_char_url_aug", svm["macro_f1"], theta),
                ("svm_llm", "svm_llm", best["macro_f1"],
                 f"{theta}{llm(best)} band={best['band']}"),
                ("llm_alone", "llm_alone", f["llm_alone"]["macro_f1"],
                 "data=v0" + llm(f["llm_alone"]))):
            append_run({**every, "model": model, "fold": k, "notes": notes,
                        "val_macro_f1": f"{val:.4f}",
                        "test_macro_f1": f"{r['test'][name]['folds'][j]['macro_f1']:.4f}"},
                       runs_csv)


def run(config: str = CONFIG, overrides: list[str] | dict | None = None, dry_run: bool = False,
        ask: bool = False, workers: int = 12, cache: Path = CACHE, metrics: Path = METRICS,
        runs_csv: Path = paths.RUNS_CSV) -> dict | None:
    exp = Experiment(load_config(config, overrides), cache)
    try:
        questions = plan(exp, ask and not dry_run, workers)
    except (Busy, UsedUp) as e:
        raise SystemExit(f"{e}\nThe API does not answer now. The answers so far are stored: run "
                         "the same command again later to go on.") from None
    if questions is None:
        print(f"Nothing was asked. To get the missing answers, put an API key in the environment "
              f"variable {KEY} and add --ask.")
    if questions is None or dry_run:
        return None
    result = rounded(report(exp, questions))
    write_jsonl(cache / "test_messages.jsonl", trace(exp))
    print("\n" + markdown(result) + "\n")
    old = read_json(metrics) if metrics.exists() else {}
    if {k: v for k, v in old.items() if k != "run"} == result:
        print(f"Same numbers as in {metrics.name}.")
        return result
    seconds = float(np.median([s for f in exp.svm.values() for s in f["seconds"]]))
    write_json(metrics, {"run": {"date": dt.date.today().isoformat(), "git_hash": _git_hash(),
                                 "svm_seconds_median": seconds}, **result})
    log_runs(exp, result, config, runs_csv)
    print(f"New numbers -> {metrics}")
    return result


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true", help="only count the questions")
    ap.add_argument("--ask", action="store_true", help="ask what is missing")
    ap.add_argument("--workers", type=int, default=12, help="questions per model at the same time")
    a = ap.parse_args(argv)
    run(a.config, a.overrides, a.dry_run, a.ask, a.workers)


if __name__ == "__main__":
    main()
