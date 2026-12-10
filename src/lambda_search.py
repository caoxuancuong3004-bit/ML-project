"""λ (type-loss weight) search on fold 0 only, then fixed for every other run (D4 §6.3 step 4).

Owner: Cường | Task: M09
Usage: python -m src.lambda_search --config configs/mvphobert.yaml
       python -m src.lambda_search --config configs/mvphobert.yaml --grid 0.5 1 2 --write-config

Selection uses VALIDATION data only: score = mean(val detection macro-F1 @ θ,
val typing macro-F1 on gold scams). Ties -> the smaller λ. No test numbers are used.
Out: results/lambda_search.json; with --write-config, sets loss.lambda_type in the config file.
"""

from __future__ import annotations

import argparse
import math
import re
import tempfile
from pathlib import Path

from src.common import paths
from src.common.console import utf8_console
from src.common.io import write_json

GRID = (0.5, 1.0, 2.0)


def score(summary: dict) -> float:
    det = summary["val_macro_f1"]
    typ = summary.get("val_type_macro_f1")
    return det if typ is None or math.isnan(typ) else (det + typ) / 2


def search(config: str, grid=GRID, fold: str = "0", overrides: dict | None = None,
           verbose: bool = True) -> dict:
    from src.train import _deep_merge, train

    rows = []
    for lam in grid:
        ov = _deep_merge(overrides or {}, {"loss": {"lambda_type": float(lam)}})
        with tempfile.TemporaryDirectory() as tmp:
            s = train(config, "cv5", fold, ov, write_outputs=False, verbose=False,
                      results_dir=tmp)
        row = {"lambda": float(lam), "val_macro_f1": s["val_macro_f1"],
               "val_type_macro_f1": s["val_type_macro_f1"], "score": score(s),
               "best_epoch": s["best_epoch"]}
        rows.append(row)
        if verbose:
            print(f"λ={lam}: det={row['val_macro_f1']:.4f} "
                  f"type={row['val_type_macro_f1']:.4f} score={row['score']:.4f}")
    best = max(rows, key=lambda r: (r["score"], -r["lambda"]))
    return {"config": str(config), "fold": fold, "grid": rows, "best_lambda": best["lambda"]}


def write_lambda(config: str | Path, lam: float) -> None:
    """Set `lambda_type:` in the YAML file in place (keeps comments)."""
    p = Path(config)
    txt = p.read_text(encoding="utf-8")
    new, n = re.subn(r"(^\s*lambda_type:\s*)[0-9.eE+-]+", rf"\g<1>{lam}", txt, flags=re.M)
    if n != 1:
        raise ValueError(f"expected exactly one `lambda_type:` line in {p}")
    p.write_text(new, encoding="utf-8")


def main(argv=None) -> None:
    from src.sanity import _parse_sets

    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(paths.CONFIGS / "mvphobert.yaml"))
    ap.add_argument("--grid", nargs="+", type=float, default=list(GRID))
    ap.add_argument("--fold", default="0")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=str(paths.RESULTS / "lambda_search.json"))
    ap.add_argument("--write-config", action="store_true",
                    help="write the best λ into the config's loss.lambda_type")
    args = ap.parse_args(argv)
    res = search(args.config, args.grid, args.fold, _parse_sets(args.overrides))
    write_json(args.out, res)
    print(f"best λ = {res['best_lambda']} -> {args.out}")
    if args.write_config:
        write_lambda(args.config, res["best_lambda"])
        print(f"updated loss.lambda_type in {args.config}")


if __name__ == "__main__":
    main()
