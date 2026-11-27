"""Generate the frozen robustness test sets (seed = schema.TESTSET_SEED).

Owner: Kiên | Task: E06 | Due: 06/12
In:  data/processed/messages.jsonl
Out: data/testsets/{clean,nodiac,obf,homoglyph,homoglyph_mapped}.jsonl
"""

from __future__ import annotations


def make_testsets(messages_path: str, out_dir: str) -> None:
    raise NotImplementedError("E06")
