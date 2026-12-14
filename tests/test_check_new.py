"""D11: defanging links and checking the NEW collection sheet."""

import pytest

from src.common import paths
from src.data.check_new import check_rows, load_targets, prepare, progress, read_sheet, skeleton
from src.data.mask_pii import defang
from src.features.url_features import refang


@pytest.mark.parametrize("raw, defanged", [
    ("Vao https://vcb-xacthuc.top/login?id=1 ngay.",
     "Vao hxxps://vcb-xacthuc[.]top/login?id=1 ngay."),
    ("Truy cap bit.ly/3abc de nhan", "Truy cap bit[.]ly/3abc de nhan"),
    ("www.vneid-gov.cc", "www[.]vneid-gov[.]cc"),
    ("http://a.b.vn:8080/x.html", "hxxp://a[.]b[.]vn:8080/x.html"),
])
def test_defang_round_trips(raw, defanged):
    assert defang(raw) == defanged
    assert refang(defanged) == raw
    assert defang(defanged) == defanged


@pytest.mark.parametrize("text", ["Tp.HCM v.v. [MONEY]", "Lien he [NUMBER] tai abc[.]vn",
                                  "[EMAIL]"])
def test_defang_leaves_non_links_alone(text):
    assert defang(text) == text


def test_prepare_masks_then_defangs():
    assert prepare("Goi  0912 345 678 hoac vao https://evn-cskh.io.vn ngay") == \
        "Goi [NUMBER] hoac vao hxxps://evn-cskh[.]io[.]vn ngay"


PUB_TEXT = ("Tai khoan cua quy khach hien tai da bi khoa. Dang nhap http://www.vniatinbanks.cc "
            "de xac thuc ngay hom nay")


def _row(id_, text, **kw):
    base = {"id": id_, "collector": "Phuc", "consent_id": "", "sub_source": "phone_own",
            "channel": "SMS", "sender_type": "bank", "date_received": "2026-12-01",
            "date_collected": "2026-12-14", "source_url": "", "text_masked": text,
            "pii_checked": "yes", "screenshot_deleted": "yes", "notes": ""}
    return {**base, **kw}


def _msgs(issues, row, level):
    return [i.message for i in issues if i.row == row and i.level == level]


def test_clean_row_has_no_issues():
    row = _row("NEW-00001", "Don hang bi giu, phi giao lai [MONEY] tai abc[.]top")
    issues, dup = check_rows([row], pub={"PUB-00001": PUB_TEXT})
    assert issues == [] and dup == {}


@pytest.mark.parametrize("kw, expected", [
    ({"id": "NEW-1"}, "id must look like"),
    ({"text_masked": ""}, "text_masked is empty"),
    ({"text_masked": "Goi 0912345678 ngay"}, "PII left"),
    ({"text_masked": "Vao https://abc.top ngay"}, "live link"),
    ({"sub_source": "public_tran2026"}, "sub_source must be"),
    ({"sub_source": "phone_volunteer"}, "without consent_id"),
    ({"sub_source": "news"}, "without source_url"),
])
def test_errors(kw, expected):
    r = _row("NEW-00001", "Don hang bi giu, phi giao lai [MONEY]", **kw)
    issues, _ = check_rows([r])
    key = r["id"] or "row 2"
    assert any(expected in m for m in _msgs(issues, key, "ERROR"))


def test_repeated_id_is_an_error():
    issues, _ = check_rows([_row("NEW-00001", "Tin thu nhat [MONEY]"),
                            _row("NEW-00001", "Mot tin khac hoan toan [TIME]")])
    assert any("used twice" in i.message for i in issues)


def test_warnings_for_unchecked_rows():
    r = _row("NEW-00002", "Tin nhan [MONEY]", pii_checked="", screenshot_deleted="",
             channel="sms", sender_type="", date_received="hom qua", collector="")
    warns = " | ".join(_msgs(check_rows([r])[0], "NEW-00002", "WARN"))
    for part in ("pii_checked", "screenshot_deleted", "channel", "sender_type", "date_received",
                 "collector"):
        assert part in warns


def test_near_duplicates_of_public_and_of_earlier_new_rows():
    near_pub = PUB_TEXT.replace("http://www.vniatinbanks.cc", "hxxp://www[.]vniatinbanks[.]cc")
    other = "Chuc mung ban trung thuong xe SH, nop phi [MONEY] de nhan qua ngay hom nay nhe"
    rows = [_row("NEW-00001", near_pub), _row("NEW-00002", other),
            _row("NEW-00003", other + "!")]
    issues, dup = check_rows(rows, pub={"PUB-02239": PUB_TEXT})
    assert dup == {"NEW-00001": "PUB-02239", "NEW-00003": "NEW-00002"}
    assert any("dropped at build" in m for m in _msgs(issues, "NEW-00001", "WARN"))


def test_retyped_public_message_below_085_is_still_flagged():
    # PUB-02239 as it is in the public data, and the same SMS re-typed from a screenshot (J=0.82)
    pub = ("Vietinbank tran trong thong bao tai khoan cua quy khach hien tai da bi khoa dnag nhap "
           "https://www.vniatinbanks.cc de xac thuc ngay hom nay")
    retyped = ("Vietinbank tran trong thong bao tai khoan cua quy khach hien tai da bi khoa. Dang "
               "nhap hxxp://www[.]vniatinbanks[.]cc de xac thuc ngay hom nay")
    issues, dup = check_rows([_row("NEW-00001", retyped)], pub={"PUB-02239": pub})
    assert dup == {}  # the build keeps it, so the checker has to say so
    assert any("similar to PUB-02239" in m for m in _msgs(issues, "NEW-00001", "WARN"))


@pytest.mark.parametrize("new, pub", [
    # as mask_pii leaves it, and as Tran et al. masked it: OTP, duration, short code, date and time
    ("(GREEN SM) Ma xac thuc OTP cua ban la 7325. Ma OTP se het hieu luc sau 5 phut.",
     "(GREEN SM) Ma xac thuc OTP cua ban la 0519. Ma OTP se het hieu luc sau [TIME]."),
    ("Soan 3 gui 9345 de duoc ung goi 3(10 PHUT THOAI/Gia cuoc [MONEY])",
     "Soan 3 gui [NUMBER] de duoc ung goi 3([TIME] THOAI/Gia cuoc [MONEY])"),
    ("Kich hoat thanh cong luc 27/10/2026 01:08:39.", "Kich hoat thanh cong luc [DATE] [TIME]."),
    ("Goi 0912 345 678 ngay", "Goi [NUMBER] ngay"),
])
def test_skeleton_ignores_numbers_and_how_they_were_masked(new, pub):
    assert skeleton(new) == skeleton(pub)


def test_skeleton_keeps_the_words():
    assert skeleton("Ban co 3 hoac 5 sao, goi VD120 nhe") == "Ban co # hoac # sao, goi VD# nhe"


GREEN_SM = ("(GREEN SM) Ma xac thuc OTP cua ban la {}. Ma OTP se het hieu luc sau {}. Tuyet doi "
            "KHONG chia se ma OTP nay voi bat ky ai, ke ca nhan vien Green SM")


def test_public_message_sent_again_with_other_numbers_is_an_error():
    # PUB-01294, and the same SMS on Phuc's phone with another code: J=0.77 as is
    pub = {"PUB-01294": GREEN_SM.format("0519", "[TIME]")}
    issues, dup = check_rows([_row("NEW-00001", GREEN_SM.format("7325", "5 phut"))], pub=pub)
    assert dup == {"NEW-00001": "PUB-01294"}
    assert any("copy of PUB-01294 apart from numbers" in m
               for m in _msgs(issues, "NEW-00001", "ERROR"))
    assert _msgs(issues, "NEW-00001", "WARN") == []  # not "similar" as well


def test_two_sends_of_one_message_count_once():
    rows = [_row("NEW-00001", "Su dung ma xac minh 324354 de xac thuc Microsoft."),
            _row("NEW-00002", "Su dung ma xac minh 019255 de xac thuc Microsoft.")]
    issues, dup = check_rows(rows)
    assert dup == {"NEW-00002": "NEW-00001"}
    assert any("counts once" in m for m in _msgs(issues, "NEW-00002", "WARN"))
    assert _msgs(issues, "NEW-00001", "WARN") == []


def test_progress_counts_only_usable_rows():
    rows = [_row("NEW-00001", "Tin A [MONEY] mot hai ba"),
            _row("NEW-00002", "Goi 0912345678"),                       # error
            _row("NEW-00003", "Tin A [MONEY] mot hai ba."),            # duplicate of NEW-00001
            _row("NEW-00004", "Tin B [TIME]", sub_source="news", source_url="https://x.vn/a")]
    issues, dup = check_rows(rows)
    got = progress(rows, issues, dup, [(("phone_own",), 60), (("news", "community"), 20)])
    assert got == [("phone_own", 1, 60), ("news+community", 1, 20)]


def test_targets_from_sources_csv_add_up_to_300():
    targets = load_targets(paths.RAW / "sources.csv")
    assert sum(n for _, n in targets) == 300
    assert (("bank_warning", "gov_warning"), 40) in targets


def test_read_sheet_skips_blank_rows(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("id,text_masked\nNEW-00001,abc\n,\n", encoding="utf-8-sig")
    assert read_sheet(p) == [{"id": "NEW-00001", "text_masked": "abc"}]
