"""D05/D06/D10/D13: masking, merge, dedup, κ and stats on small synthetic inputs."""

import pandas as pd
import pytest

from annotation.kappa import agreement, consolidate, disagreements, pair_sheets, sheet_problems
from src.common.schema import validate_record
from src.common.text import has_diacritics, normalize_text
from src.data.dedup import dedup, jaccard, shingles
from src.data.make_pilot import make_pilot
from src.data.mask_pii import mask_pii
from src.data.merge import clean_text, load_public, public_label
from src.data.stats import cue_figure, dataset_stats, to_tex


@pytest.mark.parametrize("raw, masked", [
    ("Goi 0912 345 678 hoac 0987654321", "Goi [NUMBER] hoac [NUMBER]"),
    ("Nhan 500.000d luc 10:30 ngay 12/05/2026", "Nhan [MONEY] luc [TIME] ngay [DATE]"),
    ("Livestream ngay 10/12/2026. Tran trong!", "Livestream ngay [DATE]. Tran trong!"),
    ("Chuyen 2tr vao STK 1903456789012", "Chuyen [MONEY] vao STK [NUMBER]"),
    ("email abc.de@gmail.com nhe", "email [EMAIL] nhe"),
    ("VND 1,500,000 phi 50k", "[MONEY] phi [MONEY]"),
    ("So du [MONEY] luc [TIME]", "So du [MONEY] luc [TIME]"),
    ("Ma OTP 259910, goi 198", "Ma OTP 259910, goi 198"),  # OTPs and short codes stay
])
def test_mask_pii(raw, masked):
    assert mask_pii(raw) == masked


@pytest.mark.parametrize("url", [
    "vietcombank.vn-gll[.]top/xac-minh?id=12345678",
    "https://bit.ly/4tVZggw",
    "hxxps://abc[.]vn/0912345678",
])
def test_mask_pii_keeps_urls(url):
    assert url in mask_pii(f"Vao {url} ngay, goi 0912345678")


def test_normalize_and_diacritics():
    assert normalize_text("  a​ b \r\n\r\n  c  ") == "a b\nc"
    assert has_diacritics("Đ") and has_diacritics("tài khoản")
    assert not has_diacritics("tai khoan 🎉️")


def test_clean_text_refangs():
    assert clean_text("vao abc[.]vn ngay") == "vao abc.vn ngay"


def test_public_label():
    assert public_label(1, "[QC] vay nhanh") == "scam"
    assert public_label(0, "[QC] uu dai") == "promo"
    assert public_label(0, "OTP 123") == "legitimate"


def test_load_public(tmp_path):
    p = tmp_path / "pub.csv"
    pd.DataFrame({"message_id": ["COM_1", "COM_2", "TE_3"], "date": ["28/05/2026", "", "1/6/2026"],
                  "message": ["[QC] Tặng 20%", "Vao abc[.]top", "OTP 1"],
                  "label": [0, 1, 0]}).to_csv(p, index=False)
    recs = load_public(p)
    assert [r["id"] for r in recs] == ["PUB-00001", "PUB-00002", "PUB-00003"]
    assert [r["label"] for r in recs] == ["promo", "scam", "legitimate"]
    assert recs[0]["orig_date"] == "2026-05-28" and recs[1]["has_url"]
    assert all(validate_record(r, require_type=False) == [] for r in recs)
    assert validate_record(recs[1]) != []  # v1 needs a scam type


def test_dedup_keeps_pub_and_majority_and_reports_conflicts():
    base = "Tai khoan cua ban bi khoa, vui long xac minh tai link sau de mo lai ngay hom nay"
    recs = [
        {"id": "NEW-00001", "text": base, "label": "scam", "source": "NEW"},
        {"id": "PUB-00002", "text": base + ".", "label": "legitimate", "source": "PUB"},
        {"id": "PUB-00003", "text": base + "!", "label": "scam", "source": "PUB"},
        {"id": "PUB-00004", "text": "Ma OTP cua ban la 123456", "label": "legitimate",
         "source": "PUB"},
    ]
    assert jaccard(shingles(base), shingles(base + ".")) >= 0.85
    kept, conflicts = dedup(recs)
    assert [r["id"] for r in kept] == ["PUB-00003", "PUB-00004"]
    assert kept[0]["dup_size"] == 3 and kept[1]["dup_size"] == 1
    assert len(conflicts) == 1 and conflicts[0]["kept_id"] == "PUB-00003"


def test_kappa_and_consolidate():
    a = pd.DataFrame({"id": list("12345"), "text": "",
                      "label": ["scam", "scam", "promo", "legitimate", "scam"],
                      "scam_type": ["bank", "loan", "", "", "job"]})
    b = a.copy()
    b.loc[1, "scam_type"] = "gambling"
    b.loc[3, "label"] = "promo"
    pairs = pair_sheets(a, b)
    res = agreement(pairs)
    assert res["n"] == 5 and res["label_agreement"] == 0.8 and res["n_both_scam"] == 3
    assert 0 < res["label_kappa"] < 1
    dis = disagreements(pairs)
    assert set(dis["id"]) == {"2", "4"}
    adj = dis.assign(adj_label=["scam", ""], adj_type=["loan", ""])
    final, unresolved = consolidate(pairs, adj)
    assert unresolved == ["4"]
    assert final.set_index("id").loc["2", "scam_type"] == "loan"
    assert sheet_problems(a.assign(label=["scam", "spam", "promo", "legitimate", "scam"]))


def test_stats_rows():
    rec = {"text": "a", "has_diacritics": False, "has_url": True, "scam_type": None}
    merged = [{**rec, "id": "PUB-1", "label": "scam", "source": "PUB"},
              {**rec, "id": "PUB-2", "label": "promo", "source": "PUB"},
              {**rec, "id": "PUB-3", "label": "promo", "source": "PUB"}]
    rows = dataset_stats(merged, merged[:2])
    pub = rows["Public (Tran et al., 2026)"]
    assert pub["msgs"] == 3 and pub["promo"] == 2 and pub["exact_dup_pct"] == 66.7
    assert pub["types"] is None
    assert pub["url_pct_by_label"] == {"promo": 100.0, "scam": 100.0}
    assert to_tex(rows).count("\\\\") == 2


def test_cue_figure(tmp_path):
    pytest.importorskip("matplotlib")
    rec = {"text": "a", "has_diacritics": False, "has_url": True, "scam_type": None}
    kept = [{**rec, "id": "PUB-1", "label": "scam", "source": "PUB"},
            {**rec, "id": "NEW-1", "label": "legitimate", "source": "NEW", "has_url": False}]
    out = cue_figure(dataset_stats(kept, kept), tmp_path / "cues.pdf")
    assert out.exists() and out.with_suffix(".png").exists()
    assert cue_figure({}, tmp_path / "none.pdf") is None


def test_make_pilot():
    msgs = [{"id": f"PUB-{i:05d}", "source": "PUB", "text": f"m{i}", "orig_label": i % 2}
            for i in range(200)]
    new = pd.DataFrame({"id": [f"NEW-{i:05d}" for i in range(80)],
                        "text_masked": [f"n{i}" for i in range(80)]})
    p = make_pilot(msgs, new, pub_nonscam=10)
    assert len(p) == 100 and (p["source"] == "NEW").sum() == 50
    pub_ids = {int(i[4:]) for i in p.loc[p["source"] == "PUB", "id"]}
    assert sum(i % 2 for i in pub_ids) == 40  # 40 orig spam/scam + 10 others
    assert p.equals(make_pilot(msgs, new, pub_nonscam=10))  # deterministic
