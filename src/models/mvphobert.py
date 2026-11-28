"""MV-PhoBERT: PhoBERT (768) + Char-CNN (256) + URL MLP (32) -> fusion (256, dropout 0.1)
-> detection head (sigmoid) + type head (softmax over K scam types).

Owner: Cường | Task: M03, M04 | Due: 04/12, 05/12
Config switches: `branches` ⊆ {ctx, char, url}, `type_head`. PhoBERT-only = branches=[ctx],
type_head=false, so every baseline/ablation shares this code.
Loss: BCE(pos_weight) + λ · CE(type, scams only), class-weighted. Branch dropout p=0.1.
"""

from __future__ import annotations

BRANCHES = ("ctx", "char", "url")
FUSION_DIM = 256


class MVPhoBERT:  # TODO(M03/M04): subclass torch.nn.Module
    def __init__(self, branches, n_types: int, char_vocab_size: int, type_head: bool = True):
        raise NotImplementedError("M03/M04")
