import random
import unicodedata

import pytest

from src.perturb.diacritics import has_diacritics, strip_diacritics
from src.perturb.homoglyph import LATIN_TO_CYRILLIC, homoglyph, map_confusables
from src.perturb.make_testsets import make_testsets, perturb
from src.perturb.obfuscate import OPS, obfuscate
from src.perturb.spans import split_protected

MSG = ("Tài khoản Vietcombank của bạn bị khóa, gọi [PHONE] hoặc vào "
       "https://vietcombank.vn-gll.top/xac-minh?id=1 để nhận [MONEY] ngay. [QC] [NUMBER]")
PROTECTED = ["[PHONE]", "https://vietcombank.vn-gll.top/xac-minh?id=1", "[MONEY]", "[QC]",
             "[NUMBER]"]


def test_strip_diacritics():
    assert strip_diacritics("Đường") == "Duong"
    assert strip_diacritics("Tiếng Việt có dấu đ") == "Tieng Viet co dau d"
    assert strip_diacritics("👍️ ok") == "👍️ ok"  # emoji variation selector survives
    assert unicodedata.is_normalized("NFC", strip_diacritics(unicodedata.normalize("NFD", "Ẽ")))


def test_has_diacritics():
    assert has_diacritics("Đuong") and has_diacritics("bạn")
    assert not has_diacritics("ban oi [PHONE] 👍️")


def test_split_protected_roundtrip():
    pieces = split_protected(MSG)
    assert "".join(p for p, _ in pieces) == MSG
    assert [p for p, prot in pieces if prot] == PROTECTED


@pytest.mark.parametrize("fn", [
    strip_diacritics,
    *(lambda t, op=op, s=s: obfuscate(t, random.Random(s), op) for op in OPS for s in range(5)),
    lambda t: homoglyph(t, random.Random(0), rate=1.0),
])
def test_tags_and_urls_survive(fn):
    out = fn(MSG)
    for p in PROTECTED:
        assert p in out


def test_obfuscate_changes_text_and_is_deterministic():
    for op in OPS:
        a = obfuscate(MSG, random.Random(7), op)
        assert a != MSG and a == obfuscate(MSG, random.Random(7), op)
    assert obfuscate("[PHONE] https://a.vn", random.Random(0)) == "[PHONE] https://a.vn"


def test_separator_and_leet_shapes():
    s = obfuscate("nhận thưởng", random.Random(1), "separators")
    assert s.replace(".", "").replace("-", "").replace("_", "").replace("*", "") \
        .replace(" ", "") == "nhậnthưởng"
    leet = obfuscate("toi la ai " * 20, random.Random(0), "leet")
    n_slots = sum(c in "toila" for c in "toi la ai " * 20)  # 140 swappable letters
    assert 0.05 * n_slots - 1 <= sum(c.isdigit() for c in leet) <= 0.15 * n_slots + 1


def test_homoglyph_roundtrip_and_alphabet():
    h = homoglyph(MSG, random.Random(0), rate=1.0)
    assert h != MSG
    assert set(h) - set(MSG) <= set(LATIN_TO_CYRILLIC.values())
    assert map_confusables(h) == MSG


def test_make_testsets_frozen_and_order_independent(tmp_path):
    from src.common.io import read_jsonl, write_jsonl

    recs = [{"id": f"PUB-{i:05d}", "text": f"Bạn đã trúng thưởng {i}, nhận tại abc{i}.top"}
            for i in range(20)]
    write_jsonl(tmp_path / "m.jsonl", recs)
    m = make_testsets(tmp_path / "m.jsonl", tmp_path / "ts")
    assert m["changed"]["clean"] == 0 and m["changed"]["nodiac"] == 20
    with pytest.raises(FileExistsError):
        make_testsets(tmp_path / "m.jsonl", tmp_path / "ts")
    obf = {r["id"]: r["text"] for r in read_jsonl(tmp_path / "ts" / "obf.jsonl")}
    assert obf["PUB-00003"] == perturb("obf", recs[3]["text"], "PUB-00003")
    mapped = {r["id"]: r["text"] for r in read_jsonl(tmp_path / "ts" / "homoglyph_mapped.jsonl")}
    assert mapped["PUB-00005"] == recs[5]["text"]
