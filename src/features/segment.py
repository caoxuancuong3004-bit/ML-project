"""PhoBERT preprocessing: protect mask tags, VnCoreNLP word segmentation, cache.

Owner: Cường | Task: M02 | Due: 02/12
- [PHONE] -> PHONETAG etc. before segmentation so brackets are not split.
- Cache segmented text per test set (VnCoreNLP needs Java; pre-segment off Colab if needed).
- Truncate to 256 subwords (vinai/phobert-base) -- done by the tokenizer (max_length).

Backends:
  "vncorenlp"  py_vncorenlp word segmentation (needs Java). Model files are downloaded once to
               $VNCORENLP_DIR (default: <repo>/cache/vncorenlp).
  "none"       tag protection + whitespace normalization only (tests / quick runs without Java).

Usage (pre-segment once, e.g. on a laptop, then copy cache/segment/ to Drive):
  python -m src.features.segment --name clean --in data/testsets/clean.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from src.common.console import utf8_console
from src.common.paths import ROOT
from src.common.schema import MASK_TAGS

MAX_SUBWORDS = 256
CACHE_DIR = ROOT / "cache" / "segment"
BACKENDS = ("vncorenlp", "none")

TAG_TOKENS: dict[str, str] = {t: t.strip("[]").upper() + "TAG" for t in MASK_TAGS}
_TAG_RE = re.compile("|".join(re.escape(t) for t in MASK_TAGS))
_WS = re.compile(r"\s+")


def protect_tags(text: str) -> str:
    """`[PHONE]` -> ` PHONETAG ` (padded so it never glues to a neighbouring word)."""
    out = _TAG_RE.sub(lambda m: f" {TAG_TOKENS[m.group(0)]} ", text)
    return _WS.sub(" ", out).strip()


# ------------------------------------------------------------------ backends --
_VNCORENLP = None


def _vncorenlp():
    global _VNCORENLP
    if _VNCORENLP is None:
        import py_vncorenlp

        save_dir = Path(os.environ.get("VNCORENLP_DIR", ROOT / "cache" / "vncorenlp")).resolve()
        save_dir.mkdir(parents=True, exist_ok=True)
        if not (save_dir / "VnCoreNLP-1.2.jar").exists():
            py_vncorenlp.download_model(save_dir=str(save_dir))
        cwd = os.getcwd()  # py_vncorenlp chdir()s into save_dir; restore afterwards
        try:
            _VNCORENLP = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(save_dir))
        finally:
            os.chdir(cwd)
    return _VNCORENLP


def _segment_one(text: str, backend: str) -> str:
    text = protect_tags(text)
    if backend == "none" or not text:
        return text
    sents = _vncorenlp().word_segment(text)
    return " ".join(sents).strip()


# ------------------------------------------------------------------ caching ---
def _key(text: str, backend: str) -> str:
    return hashlib.sha1(f"{backend}\x00{text}".encode()).hexdigest()


class SegmentCache:
    """JSON {sha1(backend, text): segmented} on disk. One file per name (test set / split)."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.data: dict[str, str] = {}  # persisted by save()
        self.mem: dict[str, str] = {}  # this process only (augmented texts, other caches)
        self.dirty = False
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def preload(self, path: str | Path) -> None:
        """Read another cache file (e.g. a pre-segmented test set) without re-writing it."""
        if Path(path).exists():
            self.mem.update(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self) -> None:
        if self.path and self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)
            self.dirty = False


def segment(
    texts: list[str],
    backend: str = "vncorenlp",
    cache: SegmentCache | str | Path | None = None,
    save: bool = True,
) -> list[str]:
    """Word-segment `texts` for PhoBERT (tags protected). Results are cached by text hash;
    with save=False new results stay in memory and never reach the file on disk."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if not isinstance(cache, SegmentCache):
        cache = SegmentCache(cache)
    out = []
    for t in texts:
        k = _key(t, backend)
        s = cache.data.get(k, cache.mem.get(k))
        if s is None:
            s = _segment_one(t, backend)
            if save:
                cache.data[k] = s
                cache.dirty = True
            else:
                cache.mem[k] = s
        out.append(s)
    if save:
        cache.save()
    return out


def cache_path(name: str, backend: str = "vncorenlp") -> Path:
    return CACHE_DIR / f"{name}.{backend}.json"


def main() -> None:
    from src.common.io import read_jsonl

    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="jsonl with a `text` field")
    ap.add_argument("--name", required=True, help="cache name, e.g. clean / nodiac / messages")
    ap.add_argument("--backend", default="vncorenlp", choices=BACKENDS)
    args = ap.parse_args()
    texts = [r["text"] for r in read_jsonl(args.inp)]
    segment(texts, args.backend, cache_path(args.name, args.backend))
    print(f"segmented {len(texts)} texts -> {cache_path(args.name, args.backend)}")


if __name__ == "__main__":
    main()
