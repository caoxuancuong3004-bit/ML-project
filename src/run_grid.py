"""Run the D4 §6.2 step-4 experiment grid, resumable across Colab sessions.

Owner: Kiên | Task: E07 (baselines), E09 (neural grid)
Usage: python -m src.run_grid --dry-run                 # print what would run
       python -m src.run_grid --only baselines phobert_only mvphobert
       python -m src.run_grid --nice                    # + N3 ablations (no aug, single task)
       python -m src.run_grid --report                  # evaluate + tables + figure at the end
       python -m src.run_grid --set train.max_epochs=3 ... (passed to every neural run)

A (model, split, fold) whose clean prediction file already exists is skipped, so after a
Colab disconnect just run the same command again (--force reruns everything selected).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, field

from src.common import paths
from src.common.console import utf8_console

CV5 = tuple(str(k) for k in range(5))


@dataclass(frozen=True)
class Job:
    name: str
    config: str
    splits: tuple[str, ...] = ("cv5",)
    overrides: tuple[str, ...] = field(default_factory=tuple)
    nice: bool = False


GRID: tuple[Job, ...] = (
    Job("phobert_only_no_aug", "configs/phobert_only.yaml", overrides=("augment.enabled=false",)),
    Job("phobert_only", "configs/phobert_only.yaml", ("cv5", "cross_source")),
    Job("mvphobert", "configs/mvphobert.yaml", ("cv5", "cross_source")),
    Job("mvphobert_no_char", "configs/ablations/no_char.yaml"),
    Job("mvphobert_no_url", "configs/ablations/no_url.yaml"),
    Job("mvphobert_no_aug", "configs/ablations/no_aug.yaml", nice=True),
    Job("mvphobert_single_task", "configs/ablations/single_task.yaml", nice=True),
)
BASELINES = "baselines"


def _done(model: str, split: str, fold: str, results=paths.RESULTS) -> bool:
    return (results / "preds" / model / split / fold / "clean.csv").exists()


def _folds(split: str) -> tuple[str, ...]:
    return ("0",) if split == "cross_source" else CV5


def plan(only=None, nice=False, force=False, sets=(), results=paths.RESULTS) -> list[list[str]]:
    py = [sys.executable, "-m"]
    cmds: list[list[str]] = []
    if not only or BASELINES in only:
        from src.train import load_config

        names = [r["name"] for r in load_config(paths.CONFIGS / "baselines.yaml")["runs"]]
        if force or not all(_done(n, "cv5", f, results) for n in names for f in CV5):
            cmds.append([*py, "src.baselines.tfidf", "--config", "configs/baselines.yaml"])
    for job in GRID:
        if (only and job.name not in only) or (job.nice and not nice and not only):
            continue
        for split in job.splits:
            for fold in _folds(split):
                if not force and _done(job.name, split, fold, results):
                    continue
                cmd = [*py, "src.train", "--config", job.config, "--split", split,
                       "--fold", fold, "--name", job.name]
                for s in (*job.overrides, *sets):
                    cmd += ["--set", s]
                cmds.append(cmd)
    return cmds


def report(models: list[str] | None = None) -> None:
    from src.eval.evaluate import evaluate
    from src.eval.to_latex import robustness_figure, to_latex

    have = sorted(p.name for p in paths.PREDS.iterdir() if p.is_dir()) if paths.PREDS.exists() \
        else []
    for m in models or have:
        others = ["phobert_only"] if m.startswith("mvphobert") else []
        if m == "mvphobert":  # full model against each ablation
            others += ["mvphobert_no_char", "mvphobert_no_url"]
        pw = [o for o in others if o in have]
        evaluate(m, paired_with=pw)
    print(f"tables: {to_latex()}")
    try:
        print(f"figure: {robustness_figure()}")
    except ImportError:
        print("matplotlib not installed: figure skipped")


def main(argv=None) -> None:
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None,
                    help=f"{BASELINES} and/or job names: {[j.name for j in GRID]}")
    ap.add_argument("--nice", action="store_true", help="include the N3 ablations")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true", help="evaluate + LaTeX + figure afterwards")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    cmds = plan(a.only, a.nice, a.force, a.sets)
    if not (paths.SPLITS / "cross_source.json").exists():  # v0 (public data only) has no NEW test
        n = len(cmds)
        cmds = [c for c in cmds if "cross_source" not in c]
        if len(cmds) < n:
            print(f"no cross_source.json: {n - len(cmds)} cross-source runs skipped")
    for i, cmd in enumerate(cmds, 1):
        print(f"[{i}/{len(cmds)}] {' '.join(cmd[1:])}", flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True, cwd=paths.ROOT)
    if not cmds:
        print("nothing to run (all selected runs have predictions; --force to rerun)")
    if a.report and not a.dry_run:
        report()


if __name__ == "__main__":
    main()
