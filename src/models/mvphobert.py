"""MV-PhoBERT: PhoBERT (768) + Char-CNN (256) + URL MLP (32) -> fusion (256, dropout 0.1)
-> detection head (sigmoid) + type head (softmax over K scam types).

Owner: Cường | Task: M03, M04 | Due: 04/12, 05/12
Config switches: `branches` ⊆ {ctx, char, url}, `type_head`. PhoBERT-only = branches=[ctx],
type_head=false, so every baseline/ablation shares this code.
Loss: BCE(pos_weight) + λ · CE(type, scams only), class-weighted. Branch dropout p=0.1.

`pretrained="tiny"` builds a small randomly initialised RoBERTa + hashing tokenizer. It is
only for tests and the CPU sanity checks (no download, no GPU); real runs use
`vinai/phobert-base`.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import torch
from torch import nn

from .char_cnn import EMB_DIM, FILTERS, WIDTHS, CharCNN

BRANCHES = ("ctx", "char", "url")
FUSION_DIM = 256
TINY = "tiny"


# ------------------------------------------------------------------ backbone --
class TinyTokenizer:
    """Hashing word tokenizer with the HF call signature we use (RoBERTa ids: 0 <s>, 1 pad,
    2 </s>, 3 unk). Only for `pretrained="tiny"`."""

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = vocab_size

    def _ids(self, text: str, max_length: int) -> list[int]:
        body = [4 + zlib.crc32(w.encode()) % (self.vocab_size - 4) for w in text.split()]
        return [0, *body[: max_length - 2], 2]

    def __call__(self, texts, padding=True, truncation=True, max_length=256, return_tensors="pt"):
        seqs = [self._ids(t, max_length) for t in texts]
        n = max(len(s) for s in seqs)
        ids = torch.ones((len(seqs), n), dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def load_tokenizer(pretrained: str):
    if pretrained == TINY:
        return TinyTokenizer()
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(pretrained, use_fast=False)


def load_encoder(
    pretrained: str, max_subwords: int = 256, revision: str | None = None
) -> nn.Module:
    """`revision` picks a Hub revision of `pretrained`. vinai/phobert-base's main branch has only a
    legacy (non-zip) pytorch_model.bin, which torch >= 2.6 refuses to load with weights_only=True;
    refs/pr/3 (SFconvertbot) holds the same weights as model.safetensors. Use refs/pr/3, not
    refs/pr/9: #9 stores the word embeddings only under lm_head.decoder.weight, so an encoder-only
    load leaves them randomly initialised."""
    from transformers import AutoModel, RobertaConfig, RobertaModel

    if pretrained == TINY:
        cfg = RobertaConfig(
            vocab_size=TinyTokenizer().vocab_size, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=128,
            max_position_embeddings=max_subwords + 2, pad_token_id=1,
        )
        return RobertaModel(cfg, add_pooling_layer=False)
    return AutoModel.from_pretrained(pretrained, add_pooling_layer=False, revision=revision)


# ------------------------------------------------------------------ model ----
class MVPhoBERT(nn.Module):
    def __init__(
        self,
        branches: Sequence[str],
        n_types: int,
        char_vocab_size: int,
        type_head: bool = True,
        pretrained: str = "vinai/phobert-base",
        max_subwords: int = 256,
        char_emb: int = EMB_DIM,
        char_widths: Sequence[int] = WIDTHS,
        char_filters: int = FILTERS,
        url_in: int = 12,
        url_out: int = 32,
        fusion_dim: int = FUSION_DIM,
        dropout: float = 0.1,
        encoder: nn.Module | None = None,
        revision: str | None = None,
    ):
        super().__init__()
        bad = set(branches) - set(BRANCHES)
        if bad or not branches:
            raise ValueError(f"branches must be a non-empty subset of {BRANCHES}, got {branches}")
        self.branches = tuple(b for b in BRANCHES if b in branches)  # fixed concat order
        self.n_types = n_types
        d = 0
        if "ctx" in self.branches:
            self.ctx = encoder if encoder is not None else load_encoder(
                pretrained, max_subwords, revision)
            d += self.ctx.config.hidden_size
        if "char" in self.branches:
            self.char = CharCNN(char_vocab_size, char_emb, char_widths, char_filters)
            d += self.char.out_dim
        if "url" in self.branches:
            self.url = nn.Sequential(nn.Linear(url_in, url_out), nn.ReLU())
            d += url_out
        self.fuse = nn.Sequential(nn.Linear(d, fusion_dim), nn.ReLU(), nn.Dropout(dropout))
        self.det = nn.Linear(fusion_dim, 1)
        self.typ = nn.Linear(fusion_dim, n_types) if type_head else None

    def forward(self, batch: dict, branch_drop: float = 0.0):
        hs = []
        if "ctx" in self.branches:
            hs.append(self.ctx(**batch["tok"]).last_hidden_state[:, 0])
        if "char" in self.branches:
            hs.append(self.char(batch["chars"]))
        if "url" in self.branches:
            hs.append(self.url(batch["u"]))
        if self.training and branch_drop > 0 and len(hs) > 1:
            # zero each view independently w.p. branch_drop, per example
            hs = [h * (torch.rand(h.size(0), 1, device=h.device) >= branch_drop).to(h.dtype)
                  for h in hs]
        z = self.fuse(torch.cat(hs, dim=-1))
        det = self.det(z).squeeze(-1)
        return det, (self.typ(z) if self.typ is not None else None)

    def param_groups(self, lr_pretrained: float, lr_new: float, weight_decay: float) -> list[dict]:
        """AdamW groups: PhoBERT vs new layers, each split into decay / no-decay (bias, LN)."""
        groups = {k: [] for k in ("pre_d", "pre_nd", "new_d", "new_nd")}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            pre = "pre" if name.startswith("ctx.") else "new"
            nd = p.ndim < 2 or "LayerNorm" in name or name.endswith(".bias")
            groups[f"{pre}_{'nd' if nd else 'd'}"].append(p)
        spec = [
            ("pre_d", lr_pretrained, weight_decay), ("pre_nd", lr_pretrained, 0.0),
            ("new_d", lr_new, weight_decay), ("new_nd", lr_new, 0.0),
        ]
        return [{"params": groups[k], "lr": lr, "weight_decay": wd}
                for k, lr, wd in spec if groups[k]]


def mv_loss(
    det_logits: torch.Tensor,
    type_logits: torch.Tensor | None,
    y: torch.Tensor,
    c: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    type_weight: torch.Tensor | None = None,
    lambda_type: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """BCEWithLogits(pos_weight) + λ · CE(type_logits[y==1], c[y==1], weight).

    `c` holds the scam-type index for scams and -1 otherwise. The type term is skipped when the
    batch has no scams (or the model has no type head).
    """
    det = nn.functional.binary_cross_entropy_with_logits(
        det_logits.float(), y.float(), pos_weight=pos_weight
    )
    parts = {"det": det.item(), "type": 0.0}
    loss = det
    if type_logits is not None and lambda_type > 0:
        m = (y == 1) & (c >= 0)
        if m.any():
            typ = nn.functional.cross_entropy(type_logits[m].float(), c[m], weight=type_weight)
            loss = loss + lambda_type * typ
            parts["type"] = typ.item()
    return loss, parts
