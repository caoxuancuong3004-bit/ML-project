"""Suggest a scam type for each public scam, for annotators to confirm. Not a label source.

Owner: Phúc | Task: public re-check (scam types for PUB, needed by the type head)
Usage: python -m src.data.suggest_types
In:  data/processed/messages.jsonl (from src.data.build_dataset)
Out: annotation/public_types_sheet.csv (git-ignored: share it only via the restricted Drive)

Review: the sheet's `scam_type` column is pre-filled with the suggestion. Read each text,
correct `scam_type` if needed (guidelines_v1 §2-3) and write x in `checked`. Save the reviewed
sheet as annotation/public_types_final.csv and rebuild; only checked rows are used.

How: keyword cues from guidelines_v1 §2, matched on folded text (lowercase, no diacritics), and
on a compact form (no spaces or punctuation, repeated letters collapsed) so cues survive
obfuscation like "NhHậẬnNLLuUôônn". Bank names count only when they are not just the account a
fee is paid into ("vào STK [NUMBER] Vietinbank"). Ties follow the call-to-action order of rule 4
roughly (bank > telecom_gov > delivery > loan > job > gambling > prize > other).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from src.common import paths
from src.common.io import read_jsonl
from src.common.schema import SCAM_TYPES
from src.common.text import fold_text

# (cue, weight). Cues are folded (no diacritics). Weight 3 = defining cue, 2 = typical, 1 = weak.
CUES: dict[str, list[tuple[str, int]]] = {
    "bank": [
        ("ngan hang", 3), ("internet banking", 3), ("ibanking", 3), ("smart otp", 3),
        ("sinh trac hoc", 3), ("the tin dung", 3), ("the atm", 3), ("ma pin", 2),
        ("vi dien tu", 1), ("doc ma", 2), ("ma xac thuc", 2), ("giao dich", 1),
        ("dang nhap", 1), ("tai khoan cua ban", 1), ("bi khoa", 1), ("otp", 1),
    ],
    "delivery": [
        ("phi giao lai", 3), ("buu kien", 3), ("van don", 3), ("phi luu kho", 3),
        ("giao hang", 2), ("don hang", 2), ("shipper", 2), ("buu dien", 2), ("buu pham", 3),
        ("thue nhap khau", 2), ("hai quan", 2), ("ghtk", 3), ("ghn", 3), ("vnpost", 3),
        ("viettel post", 3), ("viettelpost", 3), ("jt express", 3), ("ninja van", 3),
        ("giao hang tiet kiem", 3), ("giao hang nhanh", 3), ("best express", 3),
    ],
    "telecom_gov": [
        ("thue bao", 3), ("khoa sim", 3), ("sim", 2), ("chuan hoa", 3), ("cccd", 2),
        ("can cuoc", 2), ("vneid", 3), ("dinh danh", 2), ("cong an", 3), ("toa an", 3),
        ("vien kiem sat", 3), ("co quan thue", 3), ("cuc thue", 3), ("nop thue", 3),
        ("quyet toan thue", 3), ("thue tncn", 3), ("tong cuc thue", 3), ("tongcucthue", 3),
        ("bhxh", 3), ("bao hiem xa hoi", 3), ("dich vu cong", 3), ("chinh phu", 2),
        ("phat nguoi", 3), ("giay phep lai xe", 2), ("vi pham giao thong", 3),
        ("cuc vien thong", 3), ("bo cong an", 3), ("cu tru", 2), ("viettel", 2),
        ("vinaphone", 2), ("mobifone", 2), ("vietnamobile", 2), ("chu ky so", 1),
        ("vi pham toc do", 3), ("bien so", 2), ("nop phat", 3), ("phi giao thong", 3),
        ("dang kiem", 3), ("bo giao thong", 3), ("vksnd", 3), ("canh sat", 3), ("hoan thue", 3),
        ("ho tro tu quy", 2), ("bhtn", 2), ("an ninh", 2), ("trieu tap", 3),
        # utilities: closest to telecom_gov, but the reviewer may prefer other
        ("tien dien", 2), ("cap dien", 2), ("dien luc", 2), ("cap nuoc", 2), ("cap quang", 2),
        ("vnpt", 2), ("fpt telecom", 2), ("truyen hinh", 3), ("vtvcab", 3),
    ],
    "loan": [
        ("khoan vay", 3), ("giai ngan", 3), ("the chap", 3), ("vay nhanh", 3),
        ("ho tro vay", 3), ("ho so vay", 3), ("vay tieu dung", 3), ("vay", 2),
        ("lai suat", 2), ("no qua han", 3), ("doi no", 3), ("thu hoi no", 3), ("han muc", 1),
        ("thu no", 3), ("xu ly no", 3),
    ],
    "gambling": [
        ("ca cuoc", 3), ("no hu", 3), ("game bai", 3), ("casino", 3), ("song bac", 3),
        ("xo so", 2), ("lo de", 3), ("tai xiu", 3), ("ban ca", 2), ("nha cai", 3),
        ("thang cuoc", 3), ("nap dau", 3), ("nap lan dau", 3), ("tan thu", 3),
        ("luot quay", 3), ("quay thuong", 2), ("giftcode", 2), ("code", 1), ("rut tien", 1),
        ("uy tin", 1), ("khuyen mai", 1),
        ("vong quay", 3), ("tang km", 3), ("nhan km", 3), ("dang ky nhan", 2), ("diem danh", 2),
        ("nap", 1), ("su kien", 1), ("bonus", 3), ("li xi", 2), ("lixi", 2), ("zalo me", 2),
        ("sm88", 3), ("qh88", 3), ("w88", 3), ("fb88", 3), ("188bet", 3),
        ("bet88", 3), ("8xbet", 3), ("kubet", 3), ("lc79", 3), ("tdtc", 3), ("sunwin", 3),
        ("hitclub", 3), ("go88", 3), ("789club", 3), ("iwin", 3), ("b52", 3), ("rikvip", 3),
    ],
    "job": [
        ("tuyen dung", 3), ("tuyen ctv", 3), ("ctv", 2), ("cong tac vien", 3),
        ("viec nhe luong cao", 3), ("lam nhiem vu", 3), ("nhiem vu", 2), ("hoa hong", 2),
        ("viec lam", 2), ("lam viec tai nha", 3), ("ban thoi gian", 3), ("tuyen nhan vien", 3),
        ("ung vien", 2), ("don ao", 3), ("kiem tien", 2), ("like video", 3),
        ("danh gia san pham", 2), ("tha tim", 2), ("luong", 1), ("thu nhap", 1),
        ("tien cong", 2), ("can nguoi", 2), ("tai nha", 1),
    ],
    "prize": [
        ("trung thuong", 3), ("giai thuong", 2), ("qua tang", 2), ("tang qua", 2),
        ("qua tri an", 3), ("tri an", 2), ("hoan tien", 2), ("voucher", 2), ("nhan qua", 2),
        ("phan thuong", 2), ("tich diem", 2), ("diem thuong", 2), ("doi diem", 2),
        ("quy doi", 2), ("point", 2), ("may man", 2), ("boc tham", 2), ("chuc mung", 1),
        ("mien phi", 1), ("li xi", 2), ("khach hang thu", 3),
        ("doi qua", 2), ("diem tich luy", 2), ("so diem", 2), ("diem cua ban", 2),
        ("ma giam gia", 2),
    ],
    "other": [
        ("dau tu", 3), ("tien ao", 3), ("bitcoin", 3), ("binance", 3), ("coin", 2),
        ("chung khoan", 2), ("loi nhuan", 2), ("san giao dich", 2), ("chuyen nham", 3),
        ("ky nghi", 3), ("nghi duong", 2), ("resort", 2), ("bat dong san", 2),
        ("tu thien", 3), ("vien phi", 2), ("ket tien", 2), ("chuyen gap", 2),
        ("muon tien", 2), ("anh rieng tu", 3), ("chuyen bay", 2), ("ve may bay", 2),
        ("hoa don dien tu", 2), ("tai khoan telegram", 3), ("tai khoan zalo", 3),
        ("tai khoan facebook", 3),
        ("gmail", 3), ("google", 2), ("telegram", 2), ("facebook", 2), ("uy thac", 3),
        ("vang mieng", 2), ("bao ho gia", 2), ("gia su", 3), ("hoc phi", 1),
        ("chuyen du", 3), ("chuyen tam", 2), ("dang hop", 2), ("me oi", 2), ("tam giu", 2),
        ("forex", 3), ("crypto", 3), ("co phieu", 2), ("trai phieu", 2), ("gop von", 3),
        ("khoa hoc", 2), ("dat nen", 2), ("hen ho", 3), ("ket ban", 2), ("sugar baby", 3),
        ("gai goi", 3), ("ban gai", 2), ("binh chon", 2), ("vote", 2), ("apple id", 3),
        ("icloud", 3), ("netflix", 3), ("whatsapp", 3), ("fanpage", 3), ("trung tuyen", 2),
    ],
}

BANK_BRANDS = (
    "vietcombank", "vcb", "techcombank", "tech com", "vietinbank", "bidv", "agribank",
    "sacombank", "mbbank", "mb bank", "acb", "tpbank", "vpbank", "shb", "hdbank", "ocb", "vib",
    "scb", "msb", "seabank", "eximbank", "lpbank", "momo", "zalopay", "vnpay", "shopeepay",
    "viettel money", "viettelpay",
)
# words right before a bank name that mean "pay into this account", not "this bank says"
_PAY_INTO = re.compile(r"\b(stk|tk|so tai khoan|tai khoan so|chuyen khoan|chuyen|vao|nop|number)\b")

TIE_ORDER = ("bank", "telecom_gov", "delivery", "loan", "job", "gambling", "prize", "other")
CONFIDENCE = ("high", "medium", "low", "none")
SHEET_COLUMNS = ("id", "orig_id", "dup_size", "text", "suggested_type", "confidence",
                 "second_type", "cues", "scam_type", "checked", "note")
_OBF_CHARS = set("~`^;:\"'!*$_<>(){}|")


def _spaced(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", fold_text(text)).strip() + " "


def _compact(text: str) -> str:
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[^a-z0-9]", "", fold_text(text)))


def is_obfuscated(text: str) -> bool:
    """Spam written to dodge filters: almost no spaces, or punctuation sprinkled inside words."""
    t = text.strip()
    if len(t) < 30:
        return False
    spaces = t.count(" ") / len(t)
    odd = sum(c in _OBF_CHARS for c in t) / len(t)
    return spaces < 0.04 or (odd > 0.08 and spaces < 0.12)


def _cue_hit(cue: str, spaced: str, compact: str) -> bool:
    if f" {cue} " in spaced:
        return True
    c = _compact(cue)
    return len(c) >= 6 and c in compact


def _brand_hit(brand: str, spaced: str) -> bool:
    for m in re.finditer(rf" {re.escape(brand)} ", spaced):
        if not _PAY_INTO.search(spaced[max(0, m.start() - 25):m.start() + 1]):
            return True
    return False


def score(text: str) -> tuple[Counter, dict[str, list[str]]]:
    spaced, compact = _spaced(text), _compact(text)
    scores: Counter = Counter()
    hits: dict[str, list[str]] = {}
    for t, cues in CUES.items():
        for cue, w in cues:
            if _cue_hit(cue, spaced, compact):
                scores[t] += w
                hits.setdefault(t, []).append(cue)
    brands = [b for b in BANK_BRANDS if _brand_hit(b, spaced)]
    if brands:
        scores["bank"] += 2
        hits.setdefault("bank", []).extend(brands)
    if is_obfuscated(text):
        scores["gambling"] += 2
        hits.setdefault("gambling", []).append("obfuscated spam")
    return scores, hits


def suggest(text: str) -> dict:
    """{'suggested_type', 'confidence', 'second_type', 'cues'} for one scam text."""
    scores, hits = score(text)
    if not scores:
        return {"suggested_type": "other", "confidence": "none", "second_type": "", "cues": ""}
    ranked = sorted(scores, key=lambda t: (-scores[t], TIE_ORDER.index(t)))
    top = ranked[0]
    second = ranked[1] if len(ranked) > 1 else ""
    margin = scores[top] - (scores[second] if second else 0)
    if scores[top] >= 3 and margin >= 2:
        conf = "high"
    elif margin >= 1:
        conf = "medium"
    else:
        conf = "low"
    cues = " | ".join(f"{t}: {', '.join(hits[t])}" for t in ranked)
    return {"suggested_type": top, "confidence": conf, "second_type": second, "cues": cues}


def make_sheet(records: list[dict]) -> list[dict]:
    rows = []
    for r in records:
        if r["label"] != "scam" or r["source"] != "PUB":
            continue
        s = suggest(r["text"])
        rows.append({
            "id": r["id"], "orig_id": r.get("orig_id") or "", "dup_size": r.get("dup_size") or 1,
            "text": r["text"], **s, "scam_type": s["suggested_type"], "checked": "", "note": "",
        })
    rows.sort(key=lambda x: (SCAM_TYPES.index(x["suggested_type"]),
                             CONFIDENCE.index(x["confidence"]), x["id"]))
    return rows


def write_sheet(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel shows Vietnamese correctly; Google Sheets and pandas read it either way
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--messages", default=str(paths.MESSAGES))
    ap.add_argument("--out", default=str(paths.ANNOTATION / "public_types_sheet.csv"))
    args = ap.parse_args()
    rows = make_sheet(list(read_jsonl(args.messages)))
    write_sheet(rows, args.out)
    print(f"{len(rows)} public scams -> {args.out}")
    for t in SCAM_TYPES:
        by = Counter(r["confidence"] for r in rows if r["suggested_type"] == t)
        print(f"  {t:12s} {sum(by.values()):4d}  " + "  ".join(f"{c}={by[c]}" for c in CONFIDENCE))


if __name__ == "__main__":
    main()
