"""Load the public and NEW messages into records that follow src.common.schema.

Owner: Phúc | Task: D05
In:  data/raw/public_tran2026.csv            (Tran et al. 2026: message_id, date, message, label)
     data/raw/new_messages.csv     optional  (collection sheet: id, sub_source, date_received,
                                              text_masked, ...; see annotation/templates/)
     annotation/new_labels.csv     optional  (final labels: id, label, scam_type)
Out: list of records (src.data.build_dataset writes them after dedup)

Rules
- text: Unicode NFC, zero-width chars removed, spaces collapsed, URLs refanged ("[.]" -> ".").
- PUB ids are PUB-00001.. in file order (the file is pinned; never re-number).
- v0 labels for PUB: orig 0 + "[QC]" in text -> promo; orig 0 -> legitimate; orig 1 -> scam with
  scam_type None (type comes from the public re-check, after v0).
- NEW messages without a final label are skipped (and counted).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.common.schema import LABELS, POSITIVE_LABEL, SCAM_TYPES
from src.common.text import has_diacritics, normalize_text
from src.features.url_features import extract_urls, refang

log = logging.getLogger(__name__)

PUBLIC_FILE = "public_tran2026.csv"
NEW_FILE = "new_messages.csv"


def clean_text(text: str) -> str:
    """normalize_text + refang, the form every model sees."""
    return normalize_text(refang(normalize_text(text)))


def _iso_date(s) -> str | None:
    if s is None or (isinstance(s, float) and pd.isna(s)) or not str(s).strip():
        return None
    s = str(s).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    log.warning("unparsed date %r", s)
    return None


def _record(id_, text, label, scam_type, source, sub_source, **extra) -> dict:
    return {
        "id": id_,
        "text": text,
        "label": label,
        "y": int(label == POSITIVE_LABEL),
        "scam_type": scam_type if label == POSITIVE_LABEL else None,
        "source": source,
        "sub_source": sub_source,
        "date": extra.pop("date", None),
        "orig_label": extra.pop("orig_label", None),
        "ann_a": extra.pop("ann_a", None),
        "ann_b": extra.pop("ann_b", None),
        "has_diacritics": has_diacritics(text),
        "has_url": bool(extract_urls(text)),
        **extra,
    }


def _ann(s) -> dict | None:
    return json.loads(s) if isinstance(s, str) and s.strip() else None


def public_label(orig_label: int, text: str) -> str:
    if int(orig_label) == 1:
        return "scam"
    return "promo" if "[QC]" in text else "legitimate"


def load_public(path: str | Path) -> list[dict]:
    df = pd.read_csv(path, dtype={"message_id": str, "date": str, "message": str})
    recs = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        text = clean_text(row.message)
        recs.append(_record(
            f"PUB-{i:05d}", text, public_label(row.label, text), None, "PUB", "public_tran2026",
            orig_label=int(row.label), orig_id=row.message_id, orig_date=_iso_date(row.date),
        ))
    return recs


def load_new(messages_path: str | Path, labels_path: str | Path | None) -> list[dict]:
    """NEW messages joined with their final labels (id, label, scam_type[, ann_a, ann_b])."""
    msgs = pd.read_csv(messages_path, dtype=str, keep_default_na=False)
    if labels_path is None or not Path(labels_path).exists():
        log.warning("no NEW labels file; %d NEW messages skipped", len(msgs))
        return []
    labels = pd.read_csv(labels_path, dtype=str, keep_default_na=False).set_index("id")
    recs, skipped = [], 0
    for row in msgs.to_dict("records"):
        if not row["id"].startswith("NEW-") or row["id"] not in labels.index:
            skipped += 1
            continue
        lab = labels.loc[row["id"]]
        label, stype = lab["label"].strip(), (lab.get("scam_type") or "").strip() or None
        if label not in LABELS or (label == "scam" and stype not in SCAM_TYPES):
            log.warning("bad final label for %s: %r/%r", row["id"], label, stype)
            skipped += 1
            continue
        recs.append(_record(
            row["id"], clean_text(row.get("text_masked") or row.get("text", "")), label, stype,
            "NEW", row.get("sub_source") or None, date=_iso_date(row.get("date_received")),
            ann_a=_ann(lab.get("ann_a")), ann_b=_ann(lab.get("ann_b")),
        ))
    if skipped:
        log.warning("%d NEW messages skipped (no id / no final label)", skipped)
    return recs


def merge(raw_dir: str | Path, new_labels: str | Path | None = None) -> list[dict]:
    raw_dir = Path(raw_dir)
    recs = load_public(raw_dir / PUBLIC_FILE)
    if (raw_dir / NEW_FILE).exists():
        recs += load_new(raw_dir / NEW_FILE, new_labels)
    ids = [r["id"] for r in recs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids after merge")
    return recs
