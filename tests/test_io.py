import csv

from src.common.io import read_jsonl, read_lines, write_jsonl, write_preds
from src.common.schema import PRED_COLUMNS


def test_jsonl_roundtrip(tmp_path):
    recs = [{"id": "NEW-00001", "text": "Tài khoản của bạn [PHONE]"}]
    p = tmp_path / "a.jsonl"
    write_jsonl(p, recs)
    assert list(read_jsonl(p)) == recs


def test_read_lines_skips_comments(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text("# header\nbit.ly\n\ntinyurl.com  # comment\n", encoding="utf-8")
    assert read_lines(p) == ["bit.ly", "tinyurl.com"]


def test_write_preds_header(tmp_path):
    p = tmp_path / "preds" / "clean.csv"
    write_preds(p, [{"id": "PUB-00001", "p_scam": 0.9, "theta": 0.5}])
    with open(p, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == PRED_COLUMNS
    assert rows[1][0] == "PUB-00001"
