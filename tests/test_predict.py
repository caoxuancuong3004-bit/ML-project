"""src.predict, src.demo and src.data.fetch_public on synthetic messages (nothing is downloaded)."""

import hashlib
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from synth import make_records

from src import predict
from src.common.io import write_jsonl
from src.data.fetch_public import fetch
from src.demo import MAX_CHARS, DemoServer

SCAM = "Tài khoản Vietcombank của bạn bị khóa, xác minh tại vietcombank.vn-77.top ngay"
GENUINE = "Hóa đơn tiền điện tháng này của bạn là [MONEY], xem tại evn.com.vn"
SHORT = "chào bạn"


@pytest.fixture(scope="module")
def detector():
    return predict.train(make_records(120))


def test_verdicts(detector):
    scam, genuine = detector.explain(SCAM), detector.explain(GENUINE)
    assert scam["verdict"] == "scam" and scam["links"] == ["vietcombank.vn-77.top"]
    assert {"brand_in_nonofficial", "suspicious_tld"} <= set(scam["link_flags"])
    assert genuine["verdict"] == "no_sign" and genuine["link_flags"] == ["official_match"]
    assert detector.explain(SHORT)["verdict"] == "too_short"


def test_same_scores_as_the_evaluated_run():
    recs = make_records(120)
    evaluated = predict.fit([r["text"] for r in recs], np.array([r["y"] for r in recs]))
    texts = [SCAM, GENUINE, SHORT]
    ours = predict.Detector(*evaluated.parts).scores(texts)
    assert np.allclose(ours, evaluated(texts)[0])


@pytest.mark.parametrize("text", [SCAM, GENUINE, "khóa khóa KHÓA khóa, a b"])
def test_explanation_adds_up_to_the_score(detector, text):
    e = detector.explain(text)
    margin = sum(w for _, w in e["words"]) + e["link_weight"] + detector.svm.intercept_[0]
    assert margin == pytest.approx(np.log(e["score"] / (1 - e["score"])))
    assert [w for w, _ in e["words"]] == text.split()


def test_only_public_messages_are_used():
    private = [{**r, "id": f"NEW-{i}", "source": "NEW", "text": r["text"] + " qzxw"}
               for i, r in enumerate(make_records(40))]
    det = predict.train(make_records(120) + private)
    assert det.report["messages"] == 120 and "qzxw" not in det.vec.vocabulary_


def test_model_is_cached_until_the_data_changes(tmp_path, monkeypatch):
    messages = tmp_path / "messages.jsonl"
    write_jsonl(messages, make_records(120))
    first = predict.load(messages, tmp_path / "cache")

    def no_training(records):
        raise AssertionError("trained again")

    monkeypatch.setattr(predict, "train", no_training)
    again = predict.load(messages, tmp_path / "cache")
    assert again.theta == first.theta and np.allclose(again.scores([SCAM]), first.scores([SCAM]))
    write_jsonl(messages, make_records(124))
    with pytest.raises(AssertionError, match="trained again"):
        predict.load(messages, tmp_path / "cache")
    with pytest.raises(SystemExit, match="fetch_public"):
        predict.load(tmp_path / "missing.jsonl", tmp_path / "cache")


def test_command_line(detector, monkeypatch, capsys):
    monkeypatch.setattr(predict, "load", lambda: detector)
    predict.main([SCAM, GENUINE])
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("SCAM") and out[-1].startswith("NO_SIGN")
    assert any("brand_in_nonofficial" in line for line in out)
    predict.main(["--report"])
    assert json.loads(capsys.readouterr().out)["scams"] == 60


def test_demo_server(detector):
    server = DemoServer(detector, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None):
        try:
            with urllib.request.urlopen(base + path, body, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def score(text):
        return call("/score", json.dumps({"text": text}).encode())

    try:
        assert call("/")[0] == 200
        assert json.loads(call("/report")[1])["scams"] == 60
        status, body = score(f"  {SCAM}\n")
        assert status == 200 and json.loads(body)["verdict"] == "scam"
        too_long = ["a" * (MAX_CHARS + 1), "a" * 10 * MAX_CHARS]
        assert [score(t)[0] for t in ("", "  ", 5, *too_long)] == [400] * 5
        assert call("/score", b"not json")[0] == 400
        assert call("/nothing")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_checks_the_file_and_never_overwrites(tmp_path):
    remote, out = tmp_path / "remote.csv", tmp_path / "raw" / "public.csv"
    remote.write_bytes(b"a,b\n")
    good = hashlib.sha256(b"a,b\n").hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(remote.as_uri(), out, "0" * 64)
    assert not out.exists()
    assert fetch(remote.as_uri(), out, good) is True
    remote.unlink()
    assert fetch(remote.as_uri(), out, good) is False  # already there: no second download
    out.write_bytes(b"other content")
    with pytest.raises(FileExistsError):
        fetch(remote.as_uri(), out, good)
    assert out.read_bytes() == b"other content"
