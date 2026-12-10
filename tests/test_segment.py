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


def test_unsaved_texts_never_reach_disk(tmp_path):
    p = tmp_path / "c.json"
    c = SegmentCache(p)
    segment(["augmented"], backend="none", cache=c, save=False)
    segment(["original"], backend="none", cache=c)
    assert list(SegmentCache(p).data.values()) == ["original"]


def test_preload_reads_other_cache_without_copying_it(tmp_path):
    other, main = tmp_path / "nodiac.json", tmp_path / "messages.json"
    segment(["xin chao"], backend="none", cache=other)
    c = SegmentCache(main)
    c.preload(other)
    c.mem = {k: "from other" for k in c.mem}
    assert segment(["xin chao"], backend="none", cache=c) == ["from other"]
    assert not main.exists()
