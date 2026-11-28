from src.common.schema import PRED_COLUMNS, SCAM_TYPES, validate_record


def rec(**kw):
    base = {"id": "PUB-00001", "text": "x", "label": "legitimate", "y": 0,
            "scam_type": None, "source": "PUB"}
    base.update(kw)
    return base


def test_valid_records():
    assert validate_record(rec()) == []
    assert validate_record(rec(label="promo")) == []
    assert validate_record(rec(label="scam", y=1, scam_type="bank")) == []


def test_invalid_records():
    assert validate_record(rec(label="spam"))
    assert validate_record(rec(label="scam", y=1, scam_type=None))
    assert validate_record(rec(scam_type="bank"))
    assert validate_record(rec(y=1))
    assert validate_record(rec(id="NEW-00001"))
    assert validate_record({"id": "PUB-00001"})


def test_pred_columns():
    assert PRED_COLUMNS[:3] == ("id", "p_scam", "type_pred")
    assert PRED_COLUMNS[-1] == "theta"
    assert len(PRED_COLUMNS) == 4 + len(SCAM_TYPES)
