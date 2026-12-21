"""Single training entry point: PhoBERT-only, MV-PhoBERT and all ablations.

Owner: Cường | Task: M05-M07 | Due: 06/12-07/12
Usage: python -m src.train --config configs/mvphobert.yaml --split cv5 --fold 0
       python -m src.train --config configs/mvphobert.yaml --split cross_source
       python -m src.train --config configs/mvphobert.yaml --fold 0 --set loss.lambda_type=2

- AdamW, 2 param groups (PhoBERT 2e-5, new layers 1e-3), wd 0.01, batch 16, <=5 epochs,
  10% linear warm-up, fp16, early stopping on val macro-F1.
- On-the-fly augmentation via src.perturb (diacritics p=0.5, obfuscation p=0.3),
  rng = Random(seed + epoch).
- θ = largest-TPR point with FPR <= 1% on the fold's val (src.eval.threshold).
- Writes prediction CSVs (schema.PRED_COLUMNS) for every test set + one line in results/runs.csv.

Config keys (see configs/mvphobert.yaml). Optional `data:` block overrides the default paths:
  data: {messages: ..., splits_dir: ..., testsets_dir: ..., segment_backend: vncorenlp|none}
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import math
import os
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.common import paths
from src.common.console import utf8_console
from src.common.io import read_json, read_jsonl, write_preds
from src.common.schema import RUNS_COLUMNS, SCAM_TYPES, TESTSETS
from src.common.seed import set_seed

# ================================================================== config ====


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: list[str] | dict | None = None) -> dict:
    """Load a YAML config, resolving `base:` (relative to the file) recursively, then apply
    overrides: either a nested dict or a list of "a.b.c=value" strings (value parsed as YAML)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    if isinstance(overrides, dict):
        cfg = _deep_merge(cfg, overrides)
    elif overrides:
        for item in overrides:
            key, _, val = item.partition("=")
            node = cfg
            *parents, leaf = key.strip().split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = yaml.safe_load(val)
    return cfg


# ================================================================== data ======

TYPE_INDEX = {t: i for i, t in enumerate(SCAM_TYPES)}


def _data_paths(cfg: dict) -> dict[str, Path]:
    d = cfg.get("data", {}) or {}
    return {
        "messages": Path(d.get("messages", paths.MESSAGES)),
        "splits_dir": Path(d.get("splits_dir", paths.SPLITS)),
        "testsets_dir": Path(d.get("testsets_dir", paths.TESTSETS)),
    }


def load_split(cfg: dict, split: str, fold: str | int) -> dict[str, list[str]]:
    obj = read_json(_data_paths(cfg)["splits_dir"] / f"{split}.json")
    if "train" in obj:  # cross_source.json: single train/val/test
        return obj
    key = f"fold_{fold}" if not str(fold).startswith("fold_") else str(fold)
    return obj[key]


def load_testset(cfg: dict, name: str, messages: dict[str, dict]) -> dict[str, str] | None:
    """id -> text for a robustness test set; `clean` falls back to messages.jsonl."""
    p = _data_paths(cfg)["testsets_dir"] / f"{name}.jsonl"
    if p.exists():
        return {r["id"]: r["text"] for r in read_jsonl(p)}
    if name == "clean":
        return {i: r["text"] for i, r in messages.items()}
    return None


def _target(rec: dict, cfg: dict) -> tuple[int, int]:
    """(y, type index or -1). `train.target: orig_label` uses Tran et al.'s binary label
    (sanity check 2)."""
    if cfg.get("train", {}).get("target") == "orig_label":
        return int(rec["orig_label"]), -1
    y = int(rec["y"])
    c = TYPE_INDEX.get(rec.get("scam_type"), -1) if y == 1 else -1
    return y, c


# ================================================================ augmentation

class Augmenter:
    """Training-time perturbation using Kiên's src.perturb (falls back to no-op with a warning
    while those functions are still stubs). Never used at test time."""

    def __init__(self, cfg: dict):
        a = cfg.get("augment", {}) or {}
        self.enabled = bool(a.get("enabled", False))
        self.p_strip = float(a.get("p_strip_diacritics", 0.0))
        self.p_obf = float(a.get("p_obfuscate", 0.0))
        self._strip = self._obf = None
        if self.enabled:
            from src.perturb.diacritics import strip_diacritics
            from src.perturb.obfuscate import obfuscate

            self._strip = self._probe(strip_diacritics, "strip_diacritics")
            self._obf = self._probe(obfuscate, "obfuscate", rng=True)

    @staticmethod
    def _probe(fn, name, rng=False):
        try:
            fn("Thử nghiệm", random.Random(0)) if rng else fn("Thử nghiệm")
            return fn
        except NotImplementedError:
            warnings.warn(f"src.perturb {name} is not implemented yet: augmentation op skipped",
                          stacklevel=3)
            return None

    def __call__(self, text: str, rng: random.Random) -> str:
        if not self.enabled:
            return text
        if self._strip and rng.random() < self.p_strip:
            text = self._strip(text)
        if self._obf and rng.random() < self.p_obf:
            text = self._obf(text, rng)
        return text


# ================================================================== features ==

class Featurizer:
    """Turns raw texts into model inputs. Fitted on the training fold only (char vocab, URL
    scaler)."""

    def __init__(self, cfg: dict, train_texts: list[str], split_name: str):
        from src.features.segment import cache_path
        from src.features.url_features import UrlScaler, batch_url_features
        from src.models.char_cnn import CharVocab

        m = cfg["model"]
        self.branches = set(m["branches"])
        self.max_chars = int(m.get("char", {}).get("max_chars", 400))
        self.max_subwords = int(m.get("max_subwords", 256))
        self.backend = (cfg.get("data", {}) or {}).get("segment_backend", "vncorenlp")
        from src.features.segment import SegmentCache

        self.seg_cache = SegmentCache(cache_path(split_name, self.backend))
        # caches pre-segmented off Colab: python -m src.features.segment --name <testset> ...
        for ts in (cfg.get("eval", {}) or {}).get("testsets") or ():
            self.seg_cache.preload(cache_path(ts, self.backend))
        self.vocab = CharVocab.build(train_texts)
        self.scaler = UrlScaler().fit(batch_url_features(train_texts))
        self.tokenizer = None
        if "ctx" in self.branches:
            from src.models.mvphobert import load_tokenizer

            self.tokenizer = load_tokenizer(m.get("pretrained", "vinai/phobert-base"))

    def featurize(self, texts: list[str], persist: bool = True) -> list[dict]:
        """persist=False for augmented training texts: segmented in memory, not written to the
        on-disk cache (random obfuscations would only bloat it)."""
        from src.features.url_features import batch_url_features

        n = len(texts)
        seg = [None] * n
        if "ctx" in self.branches:
            from src.features.segment import segment

            seg = segment(texts, self.backend, self.seg_cache, save=persist)
        chars = [self.vocab.encode(t, self.max_chars) for t in texts] if "char" in self.branches \
            else [None] * n
        u = self.scaler.transform(batch_url_features(texts)).astype(np.float32) \
            if "url" in self.branches else [None] * n
        return [{"seg": seg[i], "chars": chars[i], "u": u[i]} for i in range(n)]

    def collate(self, items: list[dict]) -> dict:
        import torch

        from src.models.char_cnn import pad_char_batch

        b: dict[str, Any] = {}
        if "ctx" in self.branches:
            b["tok"] = dict(self.tokenizer([it["seg"] for it in items], padding=True,
                                           truncation=True, max_length=self.max_subwords,
                                           return_tensors="pt"))
        if "char" in self.branches:
            b["chars"] = pad_char_batch([it["chars"] for it in items])
        if "url" in self.branches:
            b["u"] = torch.tensor(np.stack([it["u"] for it in items]), dtype=torch.float32)
        if "y" in items[0]:
            b["y"] = torch.tensor([it["y"] for it in items], dtype=torch.long)
            b["c"] = torch.tensor([it["c"] for it in items], dtype=torch.long)
        return b


def _device(tr: dict):
    """CUDA (Colab), else Apple-silicon MPS, else CPU; `train.cpu: true` forces CPU. MPS runs in
    fp32 (fp16/AMP is CUDA-only here)."""
    import torch

    if tr.get("cpu"):
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = _to_device(v, device) if isinstance(v, dict) else v.to(device)
    return out


# ================================================================== metrics ===

def macro_f1(y, p, theta: float = 0.5) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(np.asarray(y), (np.asarray(p) >= theta).astype(int),
                          average="macro", labels=[0, 1], zero_division=0))


def type_macro_f1(c_true, type_probs) -> float:
    """Typing macro-F1 on gold scams only (c >= 0)."""
    from sklearn.metrics import f1_score

    c_true = np.asarray(c_true)
    m = c_true >= 0
    if type_probs is None or not m.any():
        return float("nan")
    pred = np.asarray(type_probs)[m].argmax(1)
    labels = sorted(set(c_true[m].tolist()))
    return float(f1_score(c_true[m], pred, average="macro", labels=labels, zero_division=0))


def choose_threshold(y_val, p_val, max_fpr: float = 0.01) -> float:
    """Kiên's src.eval.threshold if implemented, else the same rule implemented here:
    the largest-TPR ROC point with FPR <= max_fpr on val."""
    try:
        from src.eval.threshold import choose_threshold as _ct

        return float(_ct(y_val, p_val, max_fpr))
    except NotImplementedError:
        pass
    from sklearn.metrics import roc_curve

    y_val, p_val = np.asarray(y_val), np.asarray(p_val)
    if len(set(y_val.tolist())) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_val, p_val)
    ok = np.where(fpr <= max_fpr)[0]
    i = ok[np.argmax(tpr[ok])]
    return float(min(thr[i], 1.0))


# ================================================================== loop ======

def _batches(items: list[dict], bs: int, shuffle: bool, rng: random.Random):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [items[j] for j in idx[i: i + bs]]


def predict(model, feat: Featurizer, items: list[dict], bs: int, device, amp: bool):
    import torch

    model.eval()
    ps, ts = [], []
    with torch.no_grad():
        for chunk in _batches(items, bs * 2, False, random.Random(0)):
            b = _to_device(feat.collate(chunk), device)
            with torch.autocast(device_type=device.type, enabled=amp):
                det, typ = model(b)
            ps.append(torch.sigmoid(det.float()).cpu().numpy())
            if typ is not None:
                ts.append(torch.softmax(typ.float(), dim=-1).cpu().numpy())
    p = np.concatenate(ps) if ps else np.zeros(0)
    t = np.concatenate(ts) if ts else None
    return p, t


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=paths.ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _who() -> str:
    if os.environ.get("RUN_WHO"):
        return os.environ["RUN_WHO"]
    try:
        return subprocess.check_output(["git", "config", "user.name"], cwd=paths.ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip() or "unknown"
    except Exception:
        return "unknown"


def append_run(row: dict, runs_csv: Path | None = None) -> None:
    runs_csv = Path(runs_csv or paths.RUNS_CSV)
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    new = not runs_csv.exists() or runs_csv.stat().st_size == 0
    with open(runs_csv, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in RUNS_COLUMNS})


def build_model(cfg: dict, char_vocab_size: int):
    from src.models.mvphobert import MVPhoBERT

    m = cfg["model"]
    ch, url = m.get("char", {}) or {}, m.get("url", {}) or {}
    return MVPhoBERT(
        branches=m["branches"], n_types=len(SCAM_TYPES), char_vocab_size=char_vocab_size,
        type_head=bool(m.get("type_head", True)),
        pretrained=m.get("pretrained", "vinai/phobert-base"),
        max_subwords=int(m.get("max_subwords", 256)),
        char_emb=int(ch.get("emb", 32)), char_widths=tuple(ch.get("widths", (2, 3, 4, 5))),
        char_filters=int(ch.get("filters", 64)),
        url_in=int(url.get("in_dim", 12)), url_out=int(url.get("out_dim", 32)),
        fusion_dim=int(m.get("fusion_dim", 256)), dropout=float(m.get("dropout", 0.1)),
        revision=m.get("revision"),
    )


def train(
    config_path: str,
    split: str = "cv5",
    fold: str | int = "0",
    overrides: list[str] | dict | None = None,
    write_outputs: bool = True,
    model_name: str | None = None,
    verbose: bool = True,
    results_dir: str | Path | None = None,
) -> dict:
    """Train one (config, split, fold). Returns a summary dict (val/test metrics, θ, ...)."""
    import torch

    from src.models.mvphobert import mv_loss

    cfg = load_config(config_path, overrides)
    tr = cfg.get("train", {}) or {}
    seed = int(tr.get("seed", 42))
    set_seed(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    name = model_name or cfg.get("name", Path(config_path).stem)
    fold_tag = "0" if split == "cross_source" else str(fold).removeprefix("fold_")
    log = print if verbose else (lambda *a, **k: None)
    results = Path(results_dir) if results_dir else paths.RESULTS

    # ---------------------------------------------------------------- data
    messages = {r["id"]: r for r in read_jsonl(_data_paths(cfg)["messages"])}
    sp = load_split(cfg, split, fold_tag)
    tr_recs = [messages[i] for i in sp["train"]]
    va_recs = [messages[i] for i in sp["val"]]
    if tr.get("target") == "orig_label":
        keep = lambda r: r.get("orig_label") is not None  # noqa: E731
        tr_recs, va_recs = [r for r in tr_recs if keep(r)], [r for r in va_recs if keep(r)]
    max_train = tr.get("max_train_examples")
    if max_train:
        tr_recs = tr_recs[: int(max_train)]
    tr_t = [_target(r, cfg) for r in tr_recs]
    va_t = [_target(r, cfg) for r in va_recs]
    log(f"[{name}] split={split} fold={fold_tag} train={len(tr_recs)} val={len(va_recs)}")

    feat = Featurizer(cfg, [r["text"] for r in tr_recs], split_name="messages")
    va_items = feat.featurize([r["text"] for r in va_recs])
    for it, (y, c) in zip(va_items, va_t, strict=True):
        it.update(y=y, c=c)

    # ---------------------------------------------------------------- model
    device = _device(tr)
    model = build_model(cfg, len(feat.vocab)).to(device)
    amp = bool(tr.get("fp16", False)) and device.type == "cuda"

    ys = np.array([y for y, _ in tr_t])
    cs = np.array([c for _, c in tr_t])
    lc = cfg.get("loss", {}) or {}
    pos_weight = type_weight = None
    if lc.get("class_weights", True):
        n_pos = max(int(ys.sum()), 1)
        pos_weight = torch.tensor((len(ys) - n_pos) / n_pos, device=device)
        counts = np.bincount(cs[cs >= 0], minlength=len(SCAM_TYPES)).astype(float)
        tw = np.where(counts > 0, counts.sum() / (len(SCAM_TYPES) * np.maximum(counts, 1)), 1.0)
        type_weight = torch.tensor(tw, dtype=torch.float32, device=device)
    lam = float(lc.get("lambda_type", 1.0))

    bs = int(tr.get("batch_size", 16))
    epochs = int(tr.get("max_epochs", 5))
    steps = epochs * math.ceil(len(tr_recs) / bs)
    opt = torch.optim.AdamW(model.param_groups(float(tr.get("lr_pretrained", 2e-5)),
                                               float(tr.get("lr_new", 1e-3)),
                                               float(tr.get("weight_decay", 0.01))))
    warm = int(float(tr.get("warmup_ratio", 0.1)) * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else max(0.0, (steps - s) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    branch_drop = float(cfg["model"].get("branch_dropout", 0.0))
    patience = int(tr.get("patience", 2))
    aug = Augmenter(cfg)

    # ---------------------------------------------------------------- train
    best = {"score": -1.0, "epoch": -1, "state": None}
    history = []
    bad_epochs = 0
    t0 = time.time()
    for epoch in range(epochs):
        rng = random.Random(seed + epoch)
        texts = [aug(r["text"], rng) for r in tr_recs]
        items = feat.featurize(texts, persist=not aug.enabled)
        for it, (y, c) in zip(items, tr_t, strict=True):
            it.update(y=y, c=c)
        model.train()
        tot, nb = 0.0, 0
        for chunk in _batches(items, bs, True, rng):
            b = _to_device(feat.collate(chunk), device)
            with torch.autocast(device_type=device.type, enabled=amp):
                det, typ = model(b, branch_drop=branch_drop)
            loss, _ = mv_loss(det, typ, b["y"], b["c"], pos_weight, type_weight, lam)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr.get("max_grad_norm", 1.0)))
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            nb += 1
        p_va, t_va = predict(model, feat, va_items, bs, device, amp)
        y_va = [y for y, _ in va_t]
        score = macro_f1(y_va, p_va, 0.5)
        history.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "val_macro_f1": score})
        log(f"  epoch {epoch}: loss={tot / max(nb, 1):.4f} val_macro_f1@0.5={score:.4f} "
            f"({time.time() - t0:.0f}s)")
        if score > best["score"]:
            best = {"score": score, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"  early stop (patience {patience})")
                break

    model.load_state_dict(best["state"])

    # ---------------------------------------------------------------- θ on val
    p_va, t_va = predict(model, feat, va_items, bs, device, amp)
    y_va = [y for y, _ in va_t]
    theta = choose_threshold(y_va, p_va, float(cfg.get("eval", {}).get("max_fpr", 0.01)))
    summary = {
        "model": name, "split": split, "fold": fold_tag, "seed": seed, "theta": theta,
        "best_epoch": best["epoch"], "history": history,
        "val_macro_f1": macro_f1(y_va, p_va, theta),
        "val_macro_f1_at_0.5": best["score"],
        "val_type_macro_f1": type_macro_f1([c for _, c in va_t], t_va),
        "test": {},
    }

    # ---------------------------------------------------------------- test sets
    test_ids = list(sp["test"])
    if tr.get("target") == "orig_label":  # NEW messages have no Tran et al. label
        test_ids = [i for i in test_ids if keep(messages[i])]
    for ts_name in cfg.get("eval", {}).get("testsets", list(TESTSETS)):
        texts_by_id = load_testset(cfg, ts_name, messages)
        if texts_by_id is None:
            log(f"  test set {ts_name!r} not found, skipped")
            continue
        ids = [i for i in test_ids if i in texts_by_id]
        if not ids:
            continue
        items = feat.featurize([texts_by_id[i] for i in ids])
        p, t = predict(model, feat, items, bs, device, amp)
        y_te = [_target(messages[i], cfg)[0] for i in ids]
        summary["test"][ts_name] = {"n": len(ids), "macro_f1": macro_f1(y_te, p, theta)}
        if write_outputs:
            rows = []
            for k, i in enumerate(ids):
                row = {"id": i, "p_scam": f"{p[k]:.6f}", "theta": f"{theta:.6f}"}
                if t is not None:
                    row["type_pred"] = SCAM_TYPES[int(t[k].argmax())]
                    row.update({f"p_{ty}": f"{t[k][j]:.6f}" for j, ty in enumerate(SCAM_TYPES)})
                rows.append(row)
            write_preds(results / "preds" / name / split / fold_tag / f"{ts_name}.csv", rows)
        log(f"  test[{ts_name}] n={len(ids)} macro_f1@θ={summary['test'][ts_name]['macro_f1']:.4f}")

    if write_outputs:
        clean_f1 = summary["test"].get("clean", {}).get("macro_f1", float("nan"))
        append_run({
            "date": dt.date.today().isoformat(), "who": _who(), "git_hash": _git_hash(),
            "model": name, "config": str(config_path), "split": split, "fold": fold_tag,
            "seed": seed, "val_macro_f1": f"{summary['val_macro_f1']:.4f}",
            "test_macro_f1": f"{clean_f1:.4f}",
            "notes": f"theta={theta:.4f} best_epoch={best['epoch']} lambda={lam}"
                     + (f" overrides={overrides}" if overrides else ""),
        }, results / "runs.csv")
        ckpt = tr.get("save_checkpoint")
        if ckpt:
            out = Path(ckpt) / name / split / fold_tag
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best["state"], "config": cfg, "theta": theta,
                        "char_vocab": feat.vocab.state_dict(),
                        "url_scaler": feat.scaler.state_dict()}, out / "model.pt")

    summary["_model"], summary["_feat"] = model, feat  # for in-process callers (sanity checks)
    return summary


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="cv5", choices=["cv5", "cross_source"])
    ap.add_argument("--fold", default="0", help="fold index, or 'all' for folds 0-4")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="KEY=VALUE", help="override a config value, e.g. train.max_epochs=3")
    ap.add_argument("--name", default=None, help="model name for results/preds (default: cfg)")
    ap.add_argument("--results-dir", default=None, help="default: results/")
    args = ap.parse_args(argv)
    folds = [args.fold]
    if args.fold == "all":  # cross_source has a single train/val/test split
        folds = ["0"] if args.split == "cross_source" else [str(k) for k in range(5)]
    for f in folds:
        train(args.config, args.split, f, args.overrides, model_name=args.name,
              results_dir=args.results_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
