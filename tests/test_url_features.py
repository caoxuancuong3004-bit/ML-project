import numpy as np
import pytest

from src.features.url_features import (
    FEATURE_NAMES,
    N_URL_FEATURES,
    UrlScaler,
    extract_urls,
    refang,
    url_features,
)


def feats(text):
    v = url_features(text)
    assert len(v) == N_URL_FEATURES
    return dict(zip(FEATURE_NAMES, v, strict=True))


def test_no_url_is_all_zeros():
    assert url_features("Mẹ ơi tối nay con về muộn, Tp.HCM mưa to v.v.") == [0.0] * 12
    assert url_features("Bạn được cộng 1.000.000đ vào tài khoản [ACCOUNT]") == [0.0] * 12


def test_official_domain():
    f = feats("Xem chi tiết tại https://www.vietcombank.com.vn/vi.")
    assert f["has_url"] == 1 and f["n_urls"] == 1
    assert f["official_match"] == 1 and f["brand_in_nonofficial"] == 0
    assert f["edit_dist_official"] == 0 and f["suspicious_tld"] == 0


def test_government_subdomain_is_official():
    f = feats("Nộp hồ sơ tại dichvucong.gov.vn")
    assert f["official_match"] == 1


def test_lookalike_without_scheme():
    text = "TK cua ban bi khoa, xac minh tai vietcombank.vn-gll.top/xac-minh ngay"
    assert extract_urls(text) == ["vietcombank.vn-gll.top/xac-minh"]
    f = feats(text)
    assert f["official_match"] == 0
    assert f["brand_in_nonofficial"] == 1
    assert f["suspicious_tld"] == 1
    assert f["n_hyphens"] == 1 and f["n_dots"] == 2
    assert 0 < f["edit_dist_official"] < 1


def test_shortener():
    f = feats("Nhận quà tại bit.ly/abc123 nhé")
    assert f["shortener"] == 1 and f["official_match"] == 0


def test_defanged_url_is_refanged():
    assert refang("abc[.]xyz hxxps://a(.)vn") == "abc.xyz https://a.vn"
    assert extract_urls("vào abc[.]xyz nhé") == ["abc.xyz"]
    assert feats("vào abc[.]xyz nhé")["suspicious_tld"] == 1


def test_ip_host_and_at_sign():
    assert feats("Đăng nhập http://192.168.10.2/login")["ip_or_at"] == 1
    f = feats("https://vietcombank.com.vn@evil.top/x")
    assert f["ip_or_at"] == 1 and f["official_match"] == 0  # real host is evil.top


def test_digits_and_trailing_punctuation():
    assert extract_urls("Truy cập momo-vn24h.cc!") == ["momo-vn24h.cc"]
    f = feats("Truy cập momo-vn24h.cc!")
    assert f["n_digits"] == 2 and f["brand_in_nonofficial"] == 1


def test_multiple_urls_aggregate():
    f = feats("Trang chính thức vietcombank.com.vn, hoặc nhanh hơn tại vcb-hotro.top")
    assert f["n_urls"] == 2
    assert f["official_match"] == 0  # not every URL is official
    assert f["suspicious_tld"] == 1  # max over URLs


def test_mask_tags_are_not_urls():
    assert extract_urls("Gọi [PHONE] hoặc chuyển [MONEY] vào [ACCOUNT]") == []


@pytest.mark.parametrize("text", ["Vào http://[NAME].vn/login", "https://[PHONE]", "http://["])
def test_mask_tag_inside_url_does_not_crash(text):
    url_features(text)


def test_mask_tag_in_path_is_kept():
    assert extract_urls("xem https://abc.vn/[OTP].") == ["https://abc.vn/[OTP]"]
    assert extract_urls("(xem abc.vn/x)") == ["abc.vn/x"]


def test_ipv6_host():
    assert feats("http://[2001:db8::1]:80/a")["ip_or_at"] == 1


def test_email_is_not_a_url():
    assert extract_urls("lh nguyen.van.me@gmail.com hoặc a@vietcombank.com.vn") == []
    assert extract_urls("tiktok.com/@shop") == ["tiktok.com/@shop"]


def test_scaler_uses_train_stats_only():
    tr = np.array([url_features("abc.xyz"), url_features("không có link")])
    s = UrlScaler().fit(tr)
    z = s.transform(tr)
    assert z.shape == (2, 12)
    assert np.allclose(z.mean(axis=0), 0)
    # constant columns keep std 1 (no division by zero)
    assert np.isfinite(s.transform([url_features("https://1.2.3.4/a")])).all()
    s2 = UrlScaler.from_state_dict(s.state_dict())
    assert np.allclose(s2.transform(tr), z)
    with pytest.raises(RuntimeError):
        UrlScaler().transform(tr)
