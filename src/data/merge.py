"""Load the public and NEW messages into records that follow src.common.schema.

Owner: Phúc | Task: D05
In:  data/raw/public_tran2026.csv            (Tran et al. 2026: message_id, date, message, label)
     data/raw/new_messages.csv     optional  (collection sheet: id, sub_source, date_received,
                                              text_masked, ...; see annotation/templates/)
     annotation/new_labels.csv     optional  (final labels: id, label, scam_type)
     annotation/public_types_final.csv optional (reviewed PUB scam types: id, scam_type, checked;
                                              made from src.data.suggest_types)
     annotation/public_types_adjudicated.csv optional (adjudicated flagged PUB rows: id, adj_label,
                                              adj_type; adj_label `drop` = unreadable, rule 9)
Out: list of records (src.data.build_dataset writes them after dedup)

Rules
- text: Unicode NFC, zero-width chars removed, spaces collapsed, URLs refanged ("[.]" -> ".").
- PUB ids are PUB-00001.. in file order (the file is pinned; never re-number).
- v0 labels for PUB: orig 0 + "[QC]" in text -> promo; orig 0 -> legitimate; orig 1 -> scam with
  scam_type None, or the reviewed type from public_types_final.csv (rows with `checked` only).
- v1: an adjudicated row overrides label and type; `drop` removes the message (guidelines v2,
  rule 9: nothing readable, so its label cannot be judged from the text).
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


def load_public_types(path: str | Path) -> dict[str, tuple[str, str]]:
    """Reviewed type sheet -> {PUB id: (scam_type, orig_id)}. Rows without `checked` are ignored;
    a checked row with an unknown type is an error (fix the sheet, do not guess)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = {"id", "scam_type", "checked"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    out, bad = {}, []
    for row in df.to_dict("records"):
        if not row["checked"].strip():
            continue
        stype = row["scam_type"].strip()
        if stype not in SCAM_TYPES:
            bad.append(f"{row['id']}: {stype!r}")
        out[row["id"].strip()] = (stype, row.get("orig_id", "").strip())
    if bad:
        raise ValueError(f"{path}: checked rows with an invalid scam_type: {', '.join(bad[:10])}")
    return out


def load_public_adjudication(path: str | Path) -> dict[str, tuple[str, str | None]]:
    """Adjudicated sheet -> {PUB id: (label, scam_type)}. label is legitimate/promo/scam or `drop`.
    Rows with an empty adj_label are not adjudicated yet and are ignored; an invalid row is an
    error (fix the sheet, do not guess)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = {"id", "adj_label", "adj_type"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    out, bad = {}, []
    for row in df.to_dict("records"):
        label, stype = row["adj_label"].strip(), row["adj_type"].strip() or None
        if not label:
            continue
        if label == "drop":
            stype = None
        elif label not in LABELS or (label == "scam") != (stype is not None) \
                or (stype is not None and stype not in SCAM_TYPES):
            bad.append(f"{row['id']}: {label!r}/{stype!r}")
        out[row["id"].strip()] = (label, stype)
    if bad:
        raise ValueError(f"{path}: invalid adjudicated rows: {', '.join(bad[:10])}")
    return out


def load_public(path: str | Path, types: dict[str, tuple[str, str]] | None = None,
                adjudicated: dict[str, tuple[str, str | None]] | None = None,
                counts: dict | None = None) -> list[dict]:
    df = pd.read_csv(path, dtype={"message_id": str, "date": str, "message": str})
    types, adjudicated = types or {}, adjudicated or {}
    counts = counts if counts is not None else {}
    recs = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        id_, text = f"PUB-{i:05d}", clean_text(row.message)
        label = public_label(row.label, text)
        stype = None
        if id_ in types:
            stype, orig_id = types[id_]
            if orig_id and orig_id != row.message_id:
                raise ValueError(
                    f"type sheet row {id_} is for {orig_id}, file has {row.message_id}")
            if label != "scam":
                log.warning("type given for non-scam %s ignored", id_)
        if id_ in adjudicated:
            adj_label, adj_type = adjudicated[id_]
            if adj_label == "drop":  # kept aside for Table 1's raw row, never modeled
                counts["dropped_unreadable"] = counts.get("dropped_unreadable", 0) + 1
                counts.setdefault("dropped", []).append(_record(
                    id_, text, public_label(row.label, text), None, "PUB", "public_tran2026",
                    orig_label=int(row.label), orig_id=row.message_id,
                    orig_date=_iso_date(row.date), dropped="unreadable"))
                continue
            if adj_label != label:
                counts["relabeled"] = counts.get("relabeled", 0) + 1
            label, stype = adj_label, adj_type
        if label != "scam":
            stype = None
        recs.append(_record(
            id_, text, label, stype, "PUB", "public_tran2026",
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


def merge(raw_dir: str | Path, new_labels: str | Path | None = None,
          public_types: str | Path | None = None, public_adjudication: str | Path | None = None,
          counts: dict | None = None) -> list[dict]:
    raw_dir = Path(raw_dir)
    types = adjudicated = None
    if public_types is not None and Path(public_types).exists():
        types = load_public_types(public_types)
        log.info("%d reviewed PUB scam types from %s", len(types), public_types)
    if public_adjudication is not None and Path(public_adjudication).exists():
        adjudicated = load_public_adjudication(public_adjudication)
        log.info("%d adjudicated PUB rows from %s", len(adjudicated), public_adjudication)
    if counts is not None:  # rows a person reviewed: dedup keeps them as cluster representatives
        counts["reviewed_ids"] = set(types or {}) | set(adjudicated or {})
    recs = load_public(raw_dir / PUBLIC_FILE, types, adjudicated, counts)
    if (raw_dir / NEW_FILE).exists():
        recs += load_new(raw_dir / NEW_FILE, new_labels)
    ids = [r["id"] for r in recs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids after merge")
    return recs
