from src.features.segment import SegmentCache, protect_tags, segment


def test_protect_tags():
    assert protect_tags("Gọi[PHONE]ngay, chuyển [MONEY].") == "Gọi PHONETAG ngay, chuyển MONEYTAG ."
    assert "[" not in protect_tags("[OTP] [ACCOUNT] [NAME] [DATE]")


def test_segment_none_backend_and_cache(tmp_path):
    p = tmp_path / "c.json"
    out = segment(["Mã [OTP]  của   bạn"], backend="none", cache=p)
    assert out == ["Mã OTPTAG của bạn"]
    assert p.exists()
    c = SegmentCache(p)
    assert list(c.data.values()) == out
    c.data = {k: "cached!" for k in c.data}
    assert segment(["Mã [OTP]  của   bạn"], backend="none", cache=c) == ["cached!"]
