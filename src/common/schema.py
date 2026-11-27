"""Shared contracts (D4 §5). Everyone codes against these. Do not change them silently:
open a PR and tag all three members.

- Dataset record  -> data/processed/messages.jsonl   (one JSON object per line)
- Splits          -> data/splits/cv5.json, data/splits/cross_source.json
- Test sets       -> data/testsets/<name>.jsonl      (same ids, only `text` changes)
- Predictions     -> results/preds/<model>/<split>/<fold>/<testset>.csv
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------- labels ----
LABELS: tuple[str, ...] = ("legitimate", "promo", "scam")
POSITIVE_LABEL = "scam"  # y = 1 iff label == "scam"; promo counts as negative

SCAM_TYPES: tuple[str, ...] = (
    "bank",         # bank / e-wallet impersonation
    "delivery",     # fake delivery or fee
    "telecom_gov",  # telecom / government impersonation (SIM, CCCD, tax)
    "loan",
    "gambling",
    "job",          # job / task scams
    "prize",        # prize / promotion
    "other",
)
MIN_TYPE_COUNT = 30  # types with fewer examples merge into "other"

SOURCES: tuple[str, ...] = ("PUB", "NEW")
SUB_SOURCES: tuple[str, ...] = (
    "public_tran2026",
    "phone_own",
    "phone_volunteer",
    "antifraud_page",
    "bank_warning",
    "gov_warning",
    "news",
    "community",
)

# PII mask tags (copy the exact set used by Tran et al. 2026; extend only via PR).
MASK_TAGS: tuple[str, ...] = (
    "[PHONE]",
    "[MONEY]",
    "[ACCOUNT]",
    "[OTP]",
    "[NAME]",
    "[DATE]",
)

# ---------------------------------------------------------- record fields ----
RECORD_FIELDS: dict[str, str] = {
    "id": "str: PUB-00001 / NEW-00001, never reused",
    "text": "str: masked text, URLs refanged, Unicode NFC",
    "label": "str: legitimate | promo | scam",
    "y": "int: 1 if label == scam else 0",
    "scam_type": "str | None: one of SCAM_TYPES, None if not scam",
    "source": "str: PUB | NEW",
    "sub_source": "str: one of SUB_SOURCES",
    "date": "str | None: YYYY-MM-DD (NEW only)",
    "orig_label": "int | None: Tran et al. binary label (PUB only)",
    "ann_a": "dict | None: {label, scam_type} from annotator A",
    "ann_b": "dict | None: {label, scam_type} from annotator B",
    "has_diacritics": "bool",
    "has_url": "bool",
    "dup_cluster": "int: near-duplicate cluster id",
}
REQUIRED_FIELDS: tuple[str, ...] = ("id", "text", "label", "y", "scam_type", "source")

# ------------------------------------------------------------- test sets ----
TESTSETS: tuple[str, ...] = ("clean", "nodiac", "obf", "homoglyph", "homoglyph_mapped")
TESTSET_SEED = 2026

# ----------------------------------------------------------- predictions ----
PRED_COLUMNS: tuple[str, ...] = (
    "id",
    "p_scam",
    "type_pred",
    *(f"p_{t}" for t in SCAM_TYPES),
    "theta",
)

# ------------------------------------------------------------------ runs ----
RUNS_COLUMNS: tuple[str, ...] = (
    "date", "who", "git_hash", "model", "config", "split", "fold", "seed",
    "val_macro_f1", "test_macro_f1", "notes",
)


def validate_record(rec: dict[str, Any]) -> list[str]:
    """Return a list of problems with one dataset record (empty list = valid)."""
    errs: list[str] = []
    for f in REQUIRED_FIELDS:
        if f not in rec:
            errs.append(f"missing field {f!r}")
    if errs:
        return errs
    if rec["label"] not in LABELS:
        errs.append(f"bad label {rec['label']!r}")
    if rec["y"] != int(rec["label"] == POSITIVE_LABEL):
        errs.append("y does not match label")
    if rec["label"] == POSITIVE_LABEL:
        if rec["scam_type"] not in SCAM_TYPES:
            errs.append(f"scam needs a valid scam_type, got {rec['scam_type']!r}")
    elif rec["scam_type"] is not None:
        errs.append("scam_type must be None for non-scam")
    if rec["source"] not in SOURCES:
        errs.append(f"bad source {rec['source']!r}")
    elif not str(rec["id"]).startswith(f"{rec['source']}-"):
        errs.append("id prefix does not match source")
    return errs
