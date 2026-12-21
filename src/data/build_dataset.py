"""Build one dataset version end to end: merge -> dedup -> splits -> checks.

Owner: Phúc | Task: D07 (v0 = PUB only), later v1 (PUB + NEW, frozen 10/12)
Usage: python -m src.data.build_dataset --version v0
Out:   data/processed/messages.jsonl, data/splits/cv5.json, data/splits/cross_source.json,
       data/interim/merged.jsonl, data/interim/dedup_conflicts.jsonl (for adjudication)
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

from src.common import paths
from src.common.io import write_json, write_jsonl
from src.common.schema import validate_record

from .dedup import dedup
from .make_splits import check_no_leak, make_cross_source, make_cv5
from .merge import merge


def build(version: str, raw_dir: Path = paths.RAW, new_labels: str | None = None,
          out_root: Path = paths.DATA, public_types: str | None = None,
          public_adjudication: str | None = None) -> dict:
    processed, splits_dir = out_root / "processed", out_root / "splits"
    interim = out_root / "interim"
    counts: dict = {}
    recs = merge(raw_dir, new_labels, public_types, public_adjudication, counts)
    for r in recs:
        r["version"] = version
    kept, conflicts = dedup(recs, prefer=frozenset(counts.get("reviewed_ids", ())))

    require_type = version != "v0"
    bad = {r["id"]: e for r in kept if (e := validate_record(r, require_type=require_type))}
    if bad:
        raise ValueError(f"{len(bad)} invalid records, e.g. {next(iter(bad.items()))}")

    cv5 = make_cv5(kept)
    cv5["meta"]["version"] = version
    errs = check_no_leak(kept, cv5)
    has_new = any(r["source"] == "NEW" for r in kept)
    xs = make_cross_source(kept) if has_new else None
    if xs:
        xs["meta"]["version"] = version
        errs += check_no_leak(kept, xs)
    if errs:
        raise RuntimeError("split leakage: " + "; ".join(errs))

    # merged.jsonl also lists the dropped (unreadable) messages, flagged, so Table 1's raw row
    # still describes the released file
    write_jsonl(interim / "merged.jsonl", recs + counts.get("dropped", []))
    write_jsonl(interim / "dedup_conflicts.jsonl", conflicts)
    write_jsonl(processed / "messages.jsonl", kept)
    write_json(splits_dir / "cv5.json", cv5)
    if xs:
        write_json(splits_dir / "cross_source.json", xs)

    summary = {
        "version": version,
        "merged": len(recs),
        "kept": len(kept),
        "removed_near_dup": len(recs) - len(kept),
        "dropped_unreadable": counts.get("dropped_unreadable", 0),
        "relabeled_public": counts.get("relabeled", 0),
        "label_conflict_clusters": len(conflicts),
        "labels": dict(Counter(r["label"] for r in kept)),
        "scam_types": dict(Counter(r["scam_type"] or "untyped" for r in kept if r["y"] == 1)),
        "by_source": dict(Counter(r["source"] for r in kept)),
        "fold_sizes": {k: {s: len(v[s]) for s in ("train", "val", "test")}
                       for k, v in cv5.items() if k.startswith("fold_")},
        "cross_source": bool(xs),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--version", default="v0")
    ap.add_argument("--raw-dir", default=str(paths.RAW))
    ap.add_argument("--new-labels", default=str(paths.ANNOTATION / "new_labels_final.csv"))
    ap.add_argument("--public-types", default=str(paths.ANNOTATION / "public_types_final.csv"),
                    help="reviewed sheet from src.data.suggest_types (used if it exists)")
    ap.add_argument("--public-adjudication",
                    default=str(paths.ANNOTATION / "public_types_adjudicated.csv"),
                    help="adjudicated flagged PUB rows (used if it exists)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = build(args.version, Path(args.raw_dir), args.new_labels, public_types=args.public_types,
              public_adjudication=args.public_adjudication)
    for k, v in s.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
