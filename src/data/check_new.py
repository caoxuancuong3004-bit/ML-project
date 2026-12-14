"""Check the NEW collection sheet before it is used (D11), and track progress towards the 300.

Owner: Phúc | Task: D11
Usage: python -m src.data.check_new                          # data/raw/new_messages.csv
       python -m src.data.check_new --sheet path/to/new_messages.csv
In:  the collection sheet downloaded from Drive as CSV (columns of
     annotation/templates/collection_sheet.csv), data/raw/public_tran2026.csv, data/raw/sources.csv
Out: a report; exit code 1 if any row has an error. Nothing is changed.

Errors (fix in the sheet): bad or repeated id, empty text, unknown sub_source, PII that mask_pii
would still mask, live (not defanged) links, a volunteer row without consent_id, a row from a
published page without source_url, and a copy of a public message that differs only in its
numbers (see skeleton()): the build keeps such a row, so it would leak into the NEW test set.
Warnings: not yet checked by hand (pii_checked), screenshot not deleted, missing or unknown
channel / sender_type / date_received / collector, and near-duplicates (5-gram Jaccard >= 0.85)
of a public message or of an earlier NEW message. A near-duplicate of a public message is
dropped by the build (src.data.dedup keeps the PUB copy), so it does not count towards the plan.
Rows with 0.70 <= J < 0.85 to a public message are flagged too: a public message re-typed from a
screenshot often lands there, and the build would keep it. Two NEW rows that differ only in their
numbers count once.

prepare() is the same first pass for new transcriptions: normalize, mask_pii, defang. A person
still checks every message by hand for names and addresses (annotation/consent.md §3).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.common import paths
from src.common.schema import PII_TAGS, SUB_SOURCES
from src.common.text import normalize_text

from .dedup import JACCARD_THRESHOLD, near_duplicate_pairs
from .mask_pii import defang, mask_pii
from .merge import PUBLIC_FILE, clean_text, load_public

NEW_SUB_SOURCES = tuple(s for s in SUB_SOURCES if s != "public_tran2026")
PHONE_SOURCES = ("phone_own", "phone_volunteer")
PUBLISHED_SOURCES = tuple(s for s in NEW_SUB_SOURCES if s not in PHONE_SOURCES)
CHANNELS = ("SMS", "Zalo", "Messenger", "other")
SENDER_TYPES = ("bank", "telecom", "shortcode", "personal number", "unknown")
_ID = re.compile(r"^NEW-\d{5}$")
# Re-typing a public message from a screenshot can stay below 0.85 (one typo and http/https gave
# J=0.82 for PUB-02239), so NEW rows this similar to a public message are flagged for a look.
SIMILAR = 0.70

# Two sends of one template differ only in their numbers: another OTP, date or amount, or the same
# SMS masked another way. Tran et al. masked "5 phut", "48h" and short codes such as 9345 as [TIME]
# or [NUMBER], and mask_pii leaves them, so the GREEN SM OTP of PUB-01294 sent again with another
# code scored only J=0.77. skeleton() turns all of those into "#" before comparing.
_TAGS = re.compile("|".join(re.escape(t) for t in PII_TAGS))
_DIGITS = re.compile(r"\d+(?:[.,:/]\d+)*")
_UNITS = ("phut|phút|ph|p|giay|giây|s|gio|giờ|h|ngay|ngày|thang|tháng|nam|năm"
          "|vnd|vnđ|dong|đồng|d|đ|k|trieu|triệu|tr")
# a unit right after a number or a tag; not the start of a longer word ("5 sao", "[NUMBER] hoac")
_UNIT = re.compile(rf"#\s?(?:{_UNITS})(?![^\W\d_])", re.IGNORECASE)
_HASHES = re.compile(r"#(?:[\s/:-]*#)+")


def skeleton(text: str) -> str:
    """The text with every PII tag and every number as "#", the unit after one folded into it
    (5 phut, 48h, 17300d, [NUMBER] ngay), and a run of "#" (a date and time) as one."""
    s = _DIGITS.sub("#", _TAGS.sub("#", text))
    while (folded := _UNIT.sub("#", s)) != s:
        s = folded
    return _HASHES.sub("#", s)


@dataclass(frozen=True)
class Issue:
    row: str     # id, or "row N" when the id is missing
    level: str   # "ERROR" | "WARN"
    message: str


def prepare(text: str) -> str:
    """First pass for a new transcription: normalize, mask PII, defang links."""
    return defang(mask_pii(normalize_text(text)))


def _yes(v: str) -> bool:
    return v.strip().lower() in {"yes", "x", "true", "1", "y"}


def _date_ok(s: str) -> bool:
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y"):
        try:
            datetime.strptime(s.strip(), fmt)
            return True
        except ValueError:
            pass
    return False


def check_rows(rows: list[dict], pub: dict[str, str] | None = None,
               threshold: float = JACCARD_THRESHOLD) -> tuple[list[Issue], dict[str, str]]:
    """Issues for every row, and {row key: duplicate-of id} for rows that will not count.
    `pub` maps PUB ids to their cleaned text (None skips the public near-duplicate check)."""
    issues: list[Issue] = []
    seen: set[str] = set()
    keys = []
    for n, r in enumerate(rows, start=2):  # row 1 is the header
        g = lambda c, r=r: (r.get(c) or "").strip()  # noqa: E731
        key = g("id") or f"row {n}"
        keys.append(key)
        err = lambda m, key=key: issues.append(Issue(key, "ERROR", m))  # noqa: E731
        warn = lambda m, key=key: issues.append(Issue(key, "WARN", m))  # noqa: E731

        if not _ID.match(g("id")):
            err(f"id must look like NEW-00001, got {g('id')!r}")
        elif g("id") in seen:
            err("id used twice (ids are never reused)")
        seen.add(g("id"))

        text = g("text_masked")
        src = g("sub_source")
        if not text:
            err("text_masked is empty")
        else:
            if mask_pii(text) != text:
                err(f"PII left (mask_pii would give: {mask_pii(text)!r})")
            if defang(text) != text:
                err(f"live link, defang it: {defang(text)!r}")
        if src not in NEW_SUB_SOURCES:
            err(f"sub_source must be one of {', '.join(NEW_SUB_SOURCES)}, got {src!r}")
        if src == "phone_volunteer" and not g("consent_id"):
            err("volunteer message without consent_id")
        if src in PUBLISHED_SOURCES and not g("source_url"):
            err("message from a published page without source_url")

        if not _yes(g("pii_checked")):
            warn("pii_checked is not yes: check names and addresses by hand")
        if src in PHONE_SOURCES and not _yes(g("screenshot_deleted")):
            warn("screenshot_deleted is not yes: delete the screenshot after transcribing")
        if g("channel") not in CHANNELS:
            warn(f"channel should be one of {', '.join(CHANNELS)}, got {g('channel')!r}")
        if g("sender_type") not in SENDER_TYPES:
            warn(f"sender_type should be one of {', '.join(SENDER_TYPES)}, "
                 f"got {g('sender_type')!r}")
        if not _date_ok(g("date_received")):
            warn(f"date_received missing or not a date: {g('date_received')!r}")
        if not g("collector"):
            warn("collector is empty")

    dup_of: dict[str, str] = {}
    best_pub, best_new = _similar_pairs(rows, keys, pub or {}, min(threshold, SIMILAR))
    same_pub, same_new = _similar_pairs(rows, keys, pub or {}, threshold, skeletons=True)
    collapsed = "once numbers and tags are collapsed"
    for key in dict.fromkeys(keys):
        near, same = best_pub.get(key), same_pub.get(key)
        if near and near[1] >= threshold:
            dup_of[key] = near[0]
            issues.append(Issue(key, "WARN", f"near-duplicate of {near[0]} (J={near[1]:.2f}): "
                                             "dropped at build, does not count"))
        elif same:
            dup_of[key] = same[0]
            issues.append(Issue(key, "ERROR", f"copy of {same[0]} apart from numbers (J="
                                              f"{same[1]:.2f} {collapsed}): the build keeps it, so "
                                              "it would leak into the NEW test set; leave it out"))
        elif near:
            issues.append(Issue(key, "WARN", f"similar to {near[0]} (J={near[1]:.2f}): if it is "
                                             "the same message re-typed, leave it out (the build "
                                             "keeps it, so it would leak into the NEW test set)"))
    for key in dict.fromkeys(keys):
        if key in dup_of:
            continue
        near, same = best_new.get(key), same_new.get(key)
        if near and near[1] >= threshold:
            dup_of[key] = near[0]
            issues.append(Issue(key, "WARN", f"near-duplicate of {near[0]} (J={near[1]:.2f}): "
                                             "counts once"))
        elif same:
            dup_of[key] = same[0]
            issues.append(Issue(key, "WARN", f"copy of {same[0]} apart from numbers (J="
                                             f"{same[1]:.2f} {collapsed}): counts once; leave one "
                                             "out (the build keeps both)"))
    return issues, dup_of


def _similar_pairs(rows, keys, pub, threshold, skeletons=False):
    """({row key: (closest PUB id, J)}, {row key: (closest earlier NEW key, J)}) for J >= threshold,
    on the texts as they are or (skeletons=True) on their skeleton().
    LSH proposes the pairs (src.data.dedup), so a pair just above `threshold` can be missed."""
    pub_ids = list(pub)
    new_idx = [i for i, r in enumerate(rows) if (r.get("text_masked") or "").strip()]
    texts = [pub[p] for p in pub_ids] + [clean_text(rows[i]["text_masked"]) for i in new_idx]
    if skeletons:
        texts = [skeleton(t) for t in texts]
    name = pub_ids + [keys[i] for i in new_idx]
    best_pub: dict[str, tuple[str, float]] = {}
    best_new: dict[str, tuple[str, float]] = {}
    for a, b, jac in near_duplicate_pairs(texts, threshold):
        a, b = min(a, b), max(a, b)  # b is a NEW row; a is PUB or an earlier NEW row
        if b < len(pub_ids):
            continue  # PUB-PUB pairs are dedup's business
        best = best_pub if a < len(pub_ids) else best_new
        if name[b] not in best or jac > best[name[b]][1]:
            best[name[b]] = (name[a], jac)
    return best_pub, best_new


def load_targets(sources_csv: str | Path) -> list[tuple[tuple[str, ...], int]]:
    """[(sub_sources, planned_n)] for the NEW rows of data/raw/sources.csv."""
    out = []
    with open(sources_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            subs = tuple(s for s in r["sub_source"].split("|") if s in NEW_SUB_SOURCES)
            if subs and int(r["planned_n"] or 0) > 0:
                out.append((subs, int(r["planned_n"])))
    return out


def progress(rows: list[dict], issues: list[Issue], dup_of: dict[str, str],
             targets: list[tuple[tuple[str, ...], int]]) -> list[tuple[str, int, int]]:
    """[(sub_sources, usable rows, planned)]: rows without errors that are not duplicates."""
    bad = {i.row for i in issues if i.level == "ERROR"} | set(dup_of)
    have: dict[str, int] = defaultdict(int)
    for n, r in enumerate(rows, start=2):
        key = (r.get("id") or "").strip() or f"row {n}"
        if key not in bad:
            have[(r.get("sub_source") or "").strip()] += 1
    return [("+".join(subs), sum(have[s] for s in subs), planned) for subs, planned in targets]


def read_sheet(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sheet", default=str(paths.RAW / "new_messages.csv"))
    ap.add_argument("--public", default=str(paths.RAW / PUBLIC_FILE))
    ap.add_argument("--sources", default=str(paths.RAW / "sources.csv"))
    args = ap.parse_args()

    rows = read_sheet(args.sheet)
    pub = None
    if Path(args.public).exists():
        pub = {r["id"]: r["text"] for r in load_public(args.public)}
    else:
        print(f"note: {args.public} not found, near-duplicates of public messages not checked")
    issues, dup_of = check_rows(rows, pub)

    n_err = len({i.row for i in issues if i.level == "ERROR"})
    n_warn = len({i.row for i in issues if i.level == "WARN"})
    print(f"{args.sheet}: {len(rows)} rows, {n_err} with errors, {n_warn} with warnings")
    for i in sorted(issues, key=lambda i: (i.level != "ERROR", i.row)):
        print(f"{i.level:5s}  {i.row:10s}  {i.message}")
    print("\nusable rows / plan:")
    total_have = total_plan = 0
    for name, have, plan in progress(rows, issues, dup_of, load_targets(args.sources)):
        print(f"  {name:26s} {have:4d} / {plan}")
        total_have, total_plan = total_have + have, total_plan + plan
    print(f"  {'total':26s} {total_have:4d} / {total_plan}")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
