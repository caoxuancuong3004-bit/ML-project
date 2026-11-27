"""Dataset statistics -> Table 1.

Owner: Phúc | Task: D13 | Due: 10/12
Out: results/tables/dataset_stats.tex
Columns: Msgs, Legit, Promo, Scam, No diac., URL, Dup., and one count per scam type.
"""

from __future__ import annotations


def dataset_stats(records: list[dict]) -> dict:
    raise NotImplementedError("D13")


def to_tex(stats: dict) -> str:
    raise NotImplementedError("D13")
