"""D06: no id, dup_cluster or near-duplicate pair crosses train/val and test in any fold."""

import pytest

from src.common import paths
from src.common.io import read_json, read_jsonl
from src.data.dedup import dedup
from src.data.make_splits import check_no_leak, make_cross_source, make_cv5

LABEL_TYPES = [("legitimate", None), ("promo", None), ("scam", "bank"), ("scam", "loan")]


def synth_records(n=200, dup_every=7):
    recs = []
    for i in range(n):
        label, stype = LABEL_TYPES[i % len(LABEL_TYPES)]
        base = f"tin nhan so {i} noi dung rieng biet {i * 7919} {label} {stype or ''} " * 2
        recs.append({"id": f"PUB-{i + 1:05d}", "text": base, "label": label,
                     "y": int(label == "scam"), "scam_type": stype, "source": "PUB"})
        if i % dup_every == 0:  # near-duplicate with one extra character
            recs.append({**recs[-1], "id": f"PUB-{i + 1:05d}d", "text": base + "!"})
    return recs


def test_synthetic_cv5_has_no_leak():
    kept, _ = dedup(synth_records())
    splits = make_cv5(kept)
    assert check_no_leak(kept, splits) == []
    sizes = [len(splits[f"fold_{k}"]["test"]) for k in range(5)]
    assert sum(sizes) == len(kept) and max(sizes) - min(sizes) <= 2


def test_check_no_leak_catches_overlap():
    kept, _ = dedup(synth_records())
    splits = make_cv5(kept)
    f = splits["fold_0"]
    f["train"].append(f["test"][0])
    assert any("train/test" in e for e in check_no_leak(kept, splits, check_jaccard=False))


def test_check_no_leak_catches_near_duplicate():
    recs = synth_records(40, dup_every=1000)
    recs.append({**recs[0], "id": "PUB-99999", "text": recs[0]["text"] + "."})
    for i, r in enumerate(recs):  # pretend dedup was skipped: every record its own cluster
        r["dup_cluster"] = i
    splits = {"train": [r["id"] for r in recs[1:-1]], "val": [], "test": [recs[0]["id"]]}
    assert any("near-duplicate" in e for e in check_no_leak(recs, splits))


def test_cross_source_test_is_new_only():
    recs = synth_records(80)
    recs += [{**r, "id": f"NEW-{i:05d}", "source": "NEW", "text": f"tin moi {i} " * 5}
             for i, r in enumerate(recs[:20])]
    kept, _ = dedup(recs)
    xs = make_cross_source(kept)
    assert xs["test"] and all(i.startswith("NEW-") for i in xs["test"])
    assert all(i.startswith("PUB-") for i in xs["train"] + xs["val"])
    assert check_no_leak(kept, xs) == []


@pytest.mark.skipif(not (paths.MESSAGES.exists() and paths.CV5.exists()),
                    reason="real dataset not present (it lives on Drive)")
def test_real_splits_have_no_leak():
    recs = list(read_jsonl(paths.MESSAGES))
    assert check_no_leak(recs, read_json(paths.CV5)) == []
    if paths.CROSS_SOURCE.exists():
        assert check_no_leak(recs, read_json(paths.CROSS_SOURCE)) == []
