"""Public re-check: scam type suggestions and the reviewed sheet going back into the build."""

import pandas as pd
import pytest

from src.common.schema import validate_record
from src.common.text import fold_text
from src.data.merge import load_public, load_public_types
from src.data.suggest_types import (
    SHEET_COLUMNS,
    is_obfuscated,
    make_sheet,
    suggest,
    write_sheet,
)


def test_fold_text():
    assert fold_text("Đơn HÀNG bị GIỮ") == "don hang bi giu"
    assert fold_text("𝙉𝙝𝙖𝙣 ｑｕａ") == "nhan qua"


# the scam examples of guidelines_v1 §4, with and without diacritics
@pytest.mark.parametrize("text, expected", [
    ("Tai khoan cua ban dang duoc dang nhap tren thiet bi khac. Vui long vao "
     "vietcombank.vn-gll.top de xac minh", "bank"),
    ("Don hang cua ban bi giu do sai dia chi. Thanh toan phi giao lai [MONEY] tai ghtk-vn.xyz",
     "delivery"),
    ("Thuê bao của bạn sẽ bị khóa 2 chiều do chưa chuẩn hóa CCCD. Truy cập vneid-gov.cc",
     "telecom_gov"),
    ("Ho tro vay [MONEY] giai ngan trong 5 phut, khong can the chap. Zalo [NUMBER]", "loan"),
    ("Nạp đầu tặng 100%, nổ hũ cực lớn tại bet88vn.com", "gambling"),
    ("Tuyen CTV lam nhiem vu like video, hoa hong 30%/don, lien he Telegram", "job"),
    ("Chúc mừng bạn trúng thưởng xe SH. Nộp phí [MONEY] để nhận quà", "prize"),
    ("Xin lỗi, tôi vừa chuyển nhầm [MONEY] vào tài khoản của bạn, hoàn lại giúp mình", "other"),
])
def test_suggest_guideline_examples(text, expected):
    assert suggest(text)["suggested_type"] == expected


def test_bank_name_as_payee_is_not_bank_impersonation():
    s = suggest("Đơn hàng của bạn cần thanh toán phí lưu kho [MONEY] vào STK [NUMBER] "
                "(Vietinbank) trước [TIME] hôm nay")
    assert s["suggested_type"] == "delivery"
    assert "vietinbank" not in s["cues"]


def test_obfuscated_spam():
    t = "WbTKhjBanNapDau QqKjHn.WoBidv.com NhanCodeHaiTramCaGroupsgooglecomq"
    assert is_obfuscated(t)
    assert suggest(t)["suggested_type"] == "gambling"
    assert not is_obfuscated("Tai khoan cua ban bi khoa, vui long xac minh tai link")


def test_no_cue_is_other_with_no_confidence():
    s = suggest("điền ngay mã này 660 5 ?>>>")
    assert (s["suggested_type"], s["confidence"]) == ("other", "none")


def _recs():
    return [
        {"id": "PUB-00001", "orig_id": "COM_1", "dup_size": 2, "label": "scam", "source": "PUB",
         "text": "Ho tro vay nhanh, giai ngan trong 5 phut"},
        {"id": "PUB-00002", "orig_id": "COM_2", "label": "legitimate", "source": "PUB",
         "text": "Hen gap luc 5h"},
        {"id": "NEW-00001", "label": "scam", "source": "NEW", "text": "Trung thuong xe SH"},
    ]


def test_make_sheet_only_public_scams_prefilled_unchecked(tmp_path):
    rows = make_sheet(_recs())
    assert [r["id"] for r in rows] == ["PUB-00001"]
    r = rows[0]
    assert r["scam_type"] == r["suggested_type"] == "loan" and r["checked"] == ""
    p = tmp_path / "sheet.csv"
    write_sheet(rows, p)
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert tuple(df.columns) == SHEET_COLUMNS


def _public_csv(tmp_path):
    p = tmp_path / "pub.csv"
    pd.DataFrame({"message_id": ["COM_1", "COM_2", "COM_3"], "date": ["", "", ""],
                  "message": ["Vay nhanh giai ngan", "Trung thuong xe SH", "Hen gap luc 5h"],
                  "label": [1, 1, 0]}).to_csv(p, index=False)
    return p


def _sheet(tmp_path, rows):
    p = tmp_path / "types.csv"
    pd.DataFrame(rows, columns=["id", "orig_id", "scam_type", "checked"]).to_csv(p, index=False)
    return p


def test_reviewed_types_reach_records_only_when_checked(tmp_path):
    sheet = _sheet(tmp_path, [["PUB-00001", "COM_1", "loan", "x"],
                              ["PUB-00002", "COM_2", "prize", ""]])
    recs = load_public(_public_csv(tmp_path), load_public_types(sheet))
    assert [r["scam_type"] for r in recs] == ["loan", None, None]
    assert validate_record(recs[0]) == []
    assert validate_record(recs[1]) != []  # unchecked -> still untyped


def test_invalid_checked_type_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="invalid scam_type"):
        load_public_types(_sheet(tmp_path, [["PUB-00001", "COM_1", "banking", "x"]]))


def test_sheet_row_for_another_message_is_an_error(tmp_path):
    sheet = _sheet(tmp_path, [["PUB-00001", "COM_9", "loan", "x"]])
    with pytest.raises(ValueError, match="COM_9"):
        load_public(_public_csv(tmp_path), load_public_types(sheet))
