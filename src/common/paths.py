"""Canonical paths. Import these instead of hard-coding strings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
TESTSETS = DATA / "testsets"
RESOURCES = DATA / "resources"

MESSAGES = PROCESSED / "messages.jsonl"
CV5 = SPLITS / "cv5.json"
CROSS_SOURCE = SPLITS / "cross_source.json"

CONFIGS = ROOT / "configs"
ANNOTATION = ROOT / "annotation"

RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
METRICS = RESULTS / "metrics"
TABLES = RESULTS / "tables"
RUNS_CSV = RESULTS / "runs.csv"


def pred_path(model: str, split: str, fold: str | int, testset: str) -> Path:
    """results/preds/<model>/<split>/<fold>/<testset>.csv"""
    return PREDS / model / split / str(fold) / f"{testset}.csv"
