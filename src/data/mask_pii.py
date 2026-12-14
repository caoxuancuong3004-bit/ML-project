"""Mask PII in NEW messages so they look like the public data (Tran et al. 2026).

Owner: Phúc | Task: D05
Tags (src.common.schema.PII_TAGS) follow the public data: phones, account, ID-card and order
numbers -> [NUMBER]; amounts -> [MONEY]; full dates -> [DATE]; clock times -> [TIME];
e-mail addresses -> [EMAIL]. URLs and existing tags are never touched.

This is only a FIRST PASS. Names and addresses cannot be found reliably by regex: every message
must still be checked by hand (annotation/consent.md §3).

Usage: python -m src.data.mask_pii --in data/raw/new_raw.csv --col text \
           --out data/raw/new_masked.csv
"""

from __future__ import annotations

import argparse
import re

import pandas as pd

from src.common.schema import MASK_TAGS
from src.features.url_features import extract_urls, url_spans

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
# A date may end a sentence ("ngay 10/12/2026."), so only a "." followed by a digit blocks it.
_DATE = re.compile(r"(?<![\d/.-])\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})(?![\d/-]|\.\d)")
_TIME = re.compile(r"(?<![\d:])(?:[01]?\d|2[0-3])(?::|h)[0-5]\d(?::[0-5]\d)?(?![\d:])", re.I)
_MONEY = re.compile(
    r"(?<![\w.,])(?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d+)?\s?"
    r"(?:vnđ|vnd|đồng|dong|đ|d|k|tr|triệu|trieu|nghìn|nghin|ngàn|ngan|tỷ|ty)(?!\w)",
    re.I,
)
_MONEY_PREFIX = re.compile(r"(?:VND|VNĐ)\s?(?:\d{1,3}(?:[.,]\d{3})+|\d+)", re.I)
_PHONE = re.compile(r"(?<![\w+])(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\w)")
_LONG_NUMBER = re.compile(r"(?<!\w)\d{8,}(?!\w)")

# order matters: e-mail and dates before times; money before phone/number
_RULES: list[tuple[re.Pattern, str]] = [
    (_EMAIL, "[EMAIL]"),
    (_DATE, "[DATE]"),
    (_TIME, "[TIME]"),
    (_MONEY_PREFIX, "[MONEY]"),
    (_MONEY, "[MONEY]"),
    (_PHONE, "[NUMBER]"),
    (_LONG_NUMBER, "[NUMBER]"),
]

_DEFANGED = re.compile(r"[^\s]*(?:\[\.\]|\(\.\)|hxxps?|\[:\]|\[/\])[^\s]*", re.I)
_PROTECT = re.compile("|".join(re.escape(t) for t in MASK_TAGS))


def _protected_spans(text: str) -> list[tuple[int, int]]:
    spans = [m.span() for m in _PROTECT.finditer(text)]
    spans += [m.span() for m in _DEFANGED.finditer(text)]
    for u in extract_urls(text):
        start = 0
        while (i := text.find(u, start)) != -1:
            spans.append((i, i + len(u)))
            start = i + len(u)
    spans.sort()
    merged: list[list[int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _mask_plain(span: str) -> str:
    for pat, tag in _RULES:
        span = pat.sub(tag, span)
    return span


def mask_pii(text: str) -> str:
    """Mask PII outside URLs (plain or defanged) and existing tags."""
    text = str(text)
    # e-mails first: extract_urls would otherwise take "gmail.com" for a link
    text = _EMAIL.sub("[EMAIL]", text)
    out, last = [], 0
    for s, e in _protected_spans(text):
        out.append(_mask_plain(text[last:s]))
        out.append(text[s:e])
        last = e
    out.append(_mask_plain(text[last:]))
    return "".join(out)


_SCHEME = re.compile(r"https?://", re.I)


def _defang_url(url: str) -> str:
    head = ""
    if m := _SCHEME.match(url):
        head = "hxxps://" if m.group(0).lower().startswith("https") else "hxxp://"
        url = url[m.end():]
    host, sep, rest = url.partition("/")
    return head + host.replace(".", "[.]") + sep + rest


def defang(text: str) -> str:
    """Defang live links for the shared sheet (annotation/consent.md §3): `https://abc.vn/x` ->
    `hxxps://abc[.]vn/x`. Only the scheme and the host's dots change, so
    src.features.url_features.refang (used by src.data.merge) restores the link. Links that are
    already defanged are left alone."""
    text = str(text)
    out, last = [], 0
    for s, e in url_spans(text):
        out.append(text[last:s])
        out.append(_defang_url(text[s:e]))
        last = e
    out.append(text[last:])
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--col", default="text")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.inp, dtype=str, keep_default_na=False)
    df["text_masked"] = df[args.col].map(mask_pii)
    df["mask_changed"] = df["text_masked"] != df[args.col]
    df.to_csv(args.out, index=False)
    print(f"masked {int(df['mask_changed'].sum())}/{len(df)} messages -> {args.out}")
    print("Now check EVERY message by hand (names, addresses) before it enters the sheet.")


if __name__ == "__main__":
    main()
