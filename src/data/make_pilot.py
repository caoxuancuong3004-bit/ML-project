"""Prepare the 100-message annotation pilot (50 PUB + 50 NEW).

Owner: Phúc | Task: D08
Usage: python -m src.data.make_pilot
In:  data/processed/messages.jsonl (near-deduplicated PUB), data/raw/new_messages.csv (masked)
Out: data/raw/pilot_100.csv                 (id, source, text; shuffled)
     annotation/pilot_A.csv, pilot_B.csv    (blank sheets: id, text, label, scam_type, note)

PUB part: by default all 50 come from the public spam/scam messages (the ones we re-check, D4
§6.1 step 3). `--pub-nonscam N` swaps N of them for legitimate/promo messages so the pilot also
tests the promo/legitimate boundary.
Annotator sheets carry no source and no original label, so the labels stay independent.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from src.common import paths
from src.common.io import read_jsonl

SEED = 2026


def make_pilot(messages: list[dict], new_df: pd.DataFrame | None, n_pub: int = 50,
               n_new: int = 50, pub_nonscam: int = 0, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    pub = [r for r in messages if r["source"] == "PUB"]
    scam = sorted((r for r in pub if r.get("orig_label") == 1), key=lambda r: r["id"])
    other = sorted((r for r in pub if r.get("orig_label") == 0), key=lambda r: r["id"])
    picked = rng.sample(scam, n_pub - pub_nonscam) + rng.sample(other, pub_nonscam)
    rows = [{"id": r["id"], "source": "PUB", "text": r["text"]} for r in picked]
    if new_df is not None and len(new_df):
        col = "text_masked" if "text_masked" in new_df else "text"
        new = new_df[new_df["id"].str.startswith("NEW-")]
        take = new.sample(n=min(n_new, len(new)), random_state=seed)
        rows += [{"id": i, "source": "NEW", "text": t}
                 for i, t in zip(take["id"], take[col], strict=True)]
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=["id", "source", "text"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n-pub", type=int, default=50)
    ap.add_argument("--n-new", type=int, default=50)
    ap.add_argument("--pub-nonscam", type=int, default=0)
    args = ap.parse_args()
    new_path = paths.RAW / "new_messages.csv"
    new_df = pd.read_csv(new_path, dtype=str, keep_default_na=False) if new_path.exists() else None
    pilot = make_pilot(list(read_jsonl(paths.MESSAGES)), new_df, args.n_pub, args.n_new,
                       args.pub_nonscam)
    pilot.to_csv(paths.RAW / "pilot_100.csv", index=False)
    sheet = pilot[["id", "text"]].assign(label="", scam_type="", note="")
    for who in ("A", "B"):
        sheet.to_csv(Path(paths.ANNOTATION) / f"pilot_{who}.csv", index=False)
    n_new = int((pilot["source"] == "NEW").sum())
    print(f"pilot: {len(pilot)} messages ({len(pilot) - n_new} PUB, {n_new} NEW)")
    if n_new < args.n_new:
        print(f"warning: only {n_new} NEW messages available (need {args.n_new}); "
              "re-run once data/raw/new_messages.csv has them")


if __name__ == "__main__":
    main()
