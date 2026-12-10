"""Tiny synthetic dataset (no real data, no PII) for trainer / sanity-check tests."""

from __future__ import annotations

import random

from src.common.io import write_json, write_jsonl
from src.common.schema import SCAM_TYPES

SCAM_TEMPLATES = {
    "bank": "Tài khoản Vietcombank của bạn bị khóa, xác minh tại vietcombank.vn-{k}.top ngay",
    "delivery": "Đơn hàng của bạn bị giữ, thanh toán phí [MONEY] tại ghtk-{k}.xyz",
    "telecom_gov": "Bộ Công an thông báo CCCD của bạn cần cập nhật tại dichvucong-{k}.icu",
    "loan": "Vay nhanh [MONEY] không cần thế chấp, liên hệ [PHONE] mã {k}",
    "gambling": "Nhà cái uy tín tặng [MONEY] cho thành viên mới, vào bit.ly/nc{k}",
    "job": "Tuyển cộng tác viên làm nhiệm vụ online lương [MONEY] mỗi ngày, mã {k}",
    "prize": "Chúc mừng bạn trúng thưởng xe máy, nhận quà tại quatang-{k}.vip",
    "other": "Bạn có một bưu kiện lạ, gọi [PHONE] để biết thêm, mã {k}",
}
LEGIT = [
    "Mã OTP của bạn là [OTP], không chia sẻ cho ai. Vietcombank",
    "Hẹn gặp bạn lúc 7 giờ tối nay ở quán cà phê nhé {k}",
    "Hóa đơn tiền điện tháng này của bạn là [MONEY], xem tại evn.com.vn",
    "Mẹ ơi con về muộn một chút nhé {k}",
]
PROMO = [
    "Shopee sale 12.12 giảm đến 50% tại shopee.vn, mã {k}",
    "[QC] Viettel tặng 20GB data khi gia hạn gói, soạn tin gửi 191 mã {k}",
]


def make_records(n: int = 80, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    recs = []
    for i in range(n):
        r = i % 4
        if r < 2:
            st = SCAM_TYPES[(i // 4) % len(SCAM_TYPES)]
            text, label = SCAM_TEMPLATES[st].format(k=rng.randint(10, 99)), "scam"
        elif r == 2:
            text, label, st = rng.choice(LEGIT).format(k=rng.randint(10, 99)), "legitimate", None
        else:
            text, label, st = rng.choice(PROMO).format(k=rng.randint(10, 99)), "promo", None
        recs.append({
            "id": f"PUB-{i + 1:05d}", "text": text, "label": label, "y": int(label == "scam"),
            "scam_type": st, "source": "PUB", "orig_label": int(label != "legitimate"),
        })
    return recs


def write_dataset(root, n: int = 80, seed: int = 0) -> dict:
    """Write messages.jsonl + cv5.json (+ cross_source.json) under `root`; return a `data:`
    config block pointing at them."""
    recs = make_records(n, seed)
    ids = [r["id"] for r in recs]
    folds = {}
    for k in range(5):
        test = ids[k::5]
        rest = [i for i in ids if i not in set(test)]
        folds[f"fold_{k}"] = {"train": rest[: int(len(rest) * 0.8)],
                              "val": rest[int(len(rest) * 0.8):], "test": test}
    write_jsonl(root / "messages.jsonl", recs)
    write_json(root / "splits" / "cv5.json", folds)
    write_json(root / "splits" / "cross_source.json", folds["fold_0"])
    return {"messages": str(root / "messages.jsonl"), "splits_dir": str(root / "splits"),
            "testsets_dir": str(root / "testsets"), "segment_backend": "none"}


def tiny_overrides(data_block: dict, **train) -> dict:
    t = {"max_epochs": 2, "batch_size": 8, "fp16": False, "cpu": True, "lr_pretrained": 1e-3}
    t.update(train)
    return {"data": data_block, "model": {"pretrained": "tiny"}, "train": t,
            "augment": {"enabled": False}}
