"""Generate the frozen robustness test sets (seed = schema.TESTSET_SEED).

Owner: Kiên | Task: E06
Usage: python -m src.perturb.make_testsets            (refuses to overwrite; --force to rebuild)
In:  data/processed/messages.jsonl
Out: data/testsets/{clean,nodiac,obf,homoglyph,homoglyph_mapped}.jsonl + manifest.json

Each message gets its own rng, Random(f"{seed}:{testset}:{id}"), so the perturbed text of a
message does not depend on file order or on which other messages exist.
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from src.common import paths
from src.common.console import utf8_console
from src.common.io import read_jsonl, write_json, write_jsonl
from src.common.schema import TESTSET_SEED, TESTSETS

from .diacritics import strip_diacritics
from .homoglyph import homoglyph, map_confusables
from .obfuscate import obfuscate


def _rng(seed: int, name: str, rid: str) -> random.Random:
    return random.Random(f"{seed}:{name}:{rid}")


def perturb(name: str, text: str, rid: str, seed: int = TESTSET_SEED) -> str:
    if name == "clean":
        return text
    if name == "nodiac":
        return strip_diacritics(text)
    if name == "obf":
        return obfuscate(text, _rng(seed, name, rid))
    if name == "homoglyph":
        return homoglyph(text, _rng(seed, name, rid))
    if name == "homoglyph_mapped":
        return map_confusables(perturb("homoglyph", text, rid, seed))
    raise ValueError(f"unknown test set {name!r}; choose from {TESTSETS}")


def make_testsets(messages_path: str | Path = paths.MESSAGES,
                  out_dir: str | Path = paths.TESTSETS,
                  seed: int = TESTSET_SEED, force: bool = False) -> dict:
    out_dir = Path(out_dir)
    existing = [n for n in TESTSETS if (out_dir / f"{n}.jsonl").exists()]
    if existing and not force:
        raise FileExistsError(f"test sets are frozen, {existing} already exist in {out_dir}; "
                              "pass --force only if the dataset version changed")
    recs = list(read_jsonl(messages_path))
    manifest = {"seed": seed, "messages": str(messages_path), "n": len(recs),
                "messages_sha256": hashlib.sha256(Path(messages_path).read_bytes()).hexdigest(),
                "changed": {}}
    for name in TESTSETS:
        rows = [{"id": r["id"], "text": perturb(name, r["text"], r["id"], seed)} for r in recs]
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        manifest["changed"][name] = sum(a["text"] != b["text"] for a, b in zip(rows, recs,
                                                                               strict=True))
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def main(argv=None) -> None:
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--messages", default=str(paths.MESSAGES))
    ap.add_argument("--out-dir", default=str(paths.TESTSETS))
    ap.add_argument("--seed", type=int, default=TESTSET_SEED)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    m = make_testsets(a.messages, a.out_dir, a.seed, a.force)
    print(f"{m['n']} messages -> {a.out_dir}; changed per test set: {m['changed']}")


if __name__ == "__main__":
    main()
