"""Inter-annotator agreement and label consolidation.

Owner: Phúc | Tasks: D10 (κ before adjudication), D13 (consolidate final labels)

1) κ, from the two INDEPENDENT sheets (columns: id, text, label, scam_type, note):
   python -m annotation.kappa kappa --a annotation/pilot_A.csv --b annotation/pilot_B.csv \
       --name pilot
   -> annotation/pilot_labels.csv          (id, text, a_label, a_type, b_label, b_type)
      annotation/pilot_disagreements.csv   (for Cường: fill adj_label, adj_type, adj_reason)
      results/tables/kappa_pilot.json
   Label κ over all shared ids; type κ only where BOTH annotators said scam. Target label κ >= 0.7.

2) consolidate, after adjudication:
   python -m annotation.kappa consolidate --labels annotation/new_labels.csv \
       --adjudication annotation/adjudication.csv --out annotation/new_labels_final.csv
   Agreed rows keep the shared label; disagreements take the adjudicated label; rows still
   unresolved are listed and left out.

All *.csv files here are git-ignored: keep them on the restricted Drive.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.schema import LABELS, SCAM_TYPES  # noqa: E402

NO_TYPE = "-"


def read_sheet(path: str | Path) -> pd.DataFrame:
    """One annotator's sheet -> id, text, label, scam_type (cleaned) and a list of problems."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in ("id", "label"):
        if c not in df.columns:
            raise ValueError(f"{path}: missing column {c!r}")
    df["label"] = df["label"].str.strip().str.lower()
    for c in ("scam_type", "text"):
        if c not in df.columns:
            df[c] = ""
    df["scam_type"] = df["scam_type"].str.strip().str.lower()
    return df[["id", "text", "label", "scam_type"]]


def sheet_problems(df: pd.DataFrame) -> list[str]:
    errs = []
    if df["id"].duplicated().any():
        errs.append(f"duplicate ids: {df.loc[df['id'].duplicated(), 'id'].tolist()[:5]}")
    for r in df.itertuples(index=False):
        if r.label not in LABELS:
            errs.append(f"{r.id}: label {r.label!r}")
        elif r.label == "scam" and r.scam_type not in SCAM_TYPES:
            errs.append(f"{r.id}: scam needs a type, got {r.scam_type!r}")
        elif r.label != "scam" and r.scam_type:
            errs.append(f"{r.id}: type {r.scam_type!r} on a non-scam")
    return errs


def pair_sheets(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    m = a.merge(b, on="id", suffixes=("_a", "_b"), how="inner")
    m["text"] = m["text_a"].where(m["text_a"] != "", m["text_b"])
    m = m.rename(columns={"label_a": "a_label", "label_b": "b_label",
                          "scam_type_a": "a_type", "scam_type_b": "b_type"})
    return m[["id", "text", "a_label", "a_type", "b_label", "b_type"]]


def agreement(pairs: pd.DataFrame) -> dict:
    """κ and raw agreement for the label and (both-scam) type."""
    out: dict = {"n": len(pairs)}
    if len(pairs) == 0:
        return out
    a, b = pairs["a_label"], pairs["b_label"]
    out["label_agreement"] = float((a == b).mean())
    out["label_kappa"] = float(cohen_kappa_score(a, b, labels=list(LABELS)))
    out["label_confusion"] = {"rows=a, cols=b": list(LABELS),
                              "matrix": confusion_matrix(a, b, labels=list(LABELS)).tolist()}
    ya, yb = (a == "scam"), (b == "scam")
    varied = ya.nunique() + yb.nunique() > 2
    out["binary_kappa"] = float(cohen_kappa_score(ya, yb)) if varied else None
    both = pairs[ya & yb]
    out["n_both_scam"] = len(both)
    if len(both):
        ta, tb = both["a_type"].replace("", NO_TYPE), both["b_type"].replace("", NO_TYPE)
        out["type_agreement"] = float((ta == tb).mean())
        out["type_kappa"] = float(cohen_kappa_score(ta, tb)) if len(set(ta) | set(tb)) > 1 else None
    return out


def disagreements(pairs: pd.DataFrame) -> pd.DataFrame:
    d = pairs[(pairs["a_label"] != pairs["b_label"])
              | ((pairs["a_label"] == "scam") & (pairs["a_type"] != pairs["b_type"]))].copy()
    d["adj_label"], d["adj_type"], d["adj_reason"] = "", "", ""
    return d


def consolidate(
    labels: pd.DataFrame, adjudication: pd.DataFrame | None
) -> tuple[pd.DataFrame, list[str]]:
    """Final (id, label, scam_type, ann_a, ann_b) from paired labels + adjudication."""
    adj = {} if adjudication is None else {
        r.id: (r.adj_label.strip().lower(), r.adj_type.strip().lower())
        for r in adjudication.itertuples(index=False) if str(r.adj_label).strip()
    }
    rows, unresolved = [], []
    for r in labels.itertuples(index=False):
        agree = r.a_label == r.b_label and (r.a_label != "scam" or r.a_type == r.b_type)
        if agree:
            label, stype = r.a_label, r.a_type
        elif r.id in adj:
            label, stype = adj[r.id]
        else:
            unresolved.append(r.id)
            continue
        if label not in LABELS or (label == "scam" and stype not in SCAM_TYPES):
            unresolved.append(r.id)
            continue
        rows.append({"id": r.id, "label": label, "scam_type": stype if label == "scam" else "",
                     "ann_a": json.dumps({"label": r.a_label, "scam_type": r.a_type or None}),
                     "ann_b": json.dumps({"label": r.b_label, "scam_type": r.b_type or None})})
    return pd.DataFrame(rows, columns=["id", "label", "scam_type", "ann_a", "ann_b"]), unresolved


def _cmd_kappa(args) -> None:
    a, b = read_sheet(args.a), read_sheet(args.b)
    for name, df in (("A", a), ("B", b)):
        for e in sheet_problems(df):
            print(f"[sheet {name}] {e}")
    pairs = pair_sheets(a, b)
    only = (set(a["id"]) ^ set(b["id"]))
    if only:
        print(f"warning: {len(only)} ids labeled by only one annotator (ignored)")
    res = agreement(pairs)
    out_dir = Path(args.out_dir)
    pairs.to_csv(out_dir / f"{args.name}_labels.csv", index=False)
    disagreements(pairs).to_csv(out_dir / f"{args.name}_disagreements.csv", index=False)
    tables = ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / f"kappa_{args.name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "label_confusion"}, indent=2))


def _cmd_consolidate(args) -> None:
    labels = pd.read_csv(args.labels, dtype=str, keep_default_na=False)
    adj = (pd.read_csv(args.adjudication, dtype=str, keep_default_na=False)
           if args.adjudication and Path(args.adjudication).exists() else None)
    final, unresolved = consolidate(labels, adj)
    final.to_csv(args.out, index=False)
    print(f"{len(final)} final labels -> {args.out}; {len(unresolved)} unresolved")
    if unresolved:
        print("unresolved:", ", ".join(unresolved[:20]), "..." if len(unresolved) > 20 else "")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kappa")
    k.add_argument("--a", required=True)
    k.add_argument("--b", required=True)
    k.add_argument("--name", default="pilot")
    k.add_argument("--out-dir", default=str(ROOT / "annotation"))
    c = sub.add_parser("consolidate")
    c.add_argument("--labels", required=True)
    c.add_argument("--adjudication", default=str(ROOT / "annotation" / "adjudication.csv"))
    c.add_argument("--out", default=str(ROOT / "annotation" / "new_labels_final.csv"))
    args = ap.parse_args(argv)
    {"kappa": _cmd_kappa, "consolidate": _cmd_consolidate}[args.cmd](args)


if __name__ == "__main__":
    main()
