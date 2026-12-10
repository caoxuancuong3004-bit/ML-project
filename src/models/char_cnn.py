"""Character CNN branch: 32-d embeddings, widths 2-5 x 64 filters, max-over-time -> 256-d.

Owner: Cường | Task: M03 | Due: 04/12
- Keep raw characters (no lower-casing), max ~400 chars.
- Vocabulary from the training fold only; unseen chars (e.g. Cyrillic) -> <unk>.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import torch
from torch import nn

EMB_DIM = 32
WIDTHS = (2, 3, 4, 5)
FILTERS = 64
MAX_CHARS = 400

PAD, UNK = 0, 1


class CharVocab:
    """char -> id. 0 = <pad>, 1 = <unk>. Build on the TRAINING fold only."""

    def __init__(self, chars: Iterable[str] = ()) -> None:
        self.itos: list[str] = ["<pad>", "<unk>", *chars]
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1) -> CharVocab:
        cnt = Counter(c for t in texts for c in t)
        return cls(sorted(c for c, n in cnt.items() if n >= min_freq))

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int = MAX_CHARS) -> list[int]:
        """Unpadded ids, truncated to max_len (at least one id so the CNN never sees len 0)."""
        ids = [self.stoi.get(c, UNK) for c in text[:max_len]]
        return ids or [PAD]

    def state_dict(self) -> dict:
        return {"itos": self.itos[2:]}

    @classmethod
    def from_state_dict(cls, d: dict) -> CharVocab:
        return cls(d["itos"])


def pad_char_batch(seqs: list[list[int]], min_len: int = max(WIDTHS)) -> torch.Tensor:
    n = max(min_len, max(len(s) for s in seqs))
    out = torch.full((len(seqs), n), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


class CharCNN(nn.Module):
    """(B, L) char ids -> (B, len(widths) * filters). Padding positions are masked out of the
    max-pool so the representation does not depend on how much a batch is padded."""

    def __init__(self, vocab_size: int, emb: int = EMB_DIM, widths=WIDTHS, filters: int = FILTERS):
        super().__init__()
        self.widths = tuple(widths)
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(emb, filters, w) for w in self.widths)
        self.out_dim = filters * len(self.widths)

    def forward(self, chars: torch.Tensor) -> torch.Tensor:
        if chars.size(1) < max(self.widths):
            chars = nn.functional.pad(chars, (0, max(self.widths) - chars.size(1)), value=PAD)
        lengths = (chars != PAD).sum(dim=1).clamp(min=1)  # (B,)
        x = self.emb(chars).transpose(1, 2)  # (B, E, L)
        outs = []
        for w, conv in zip(self.widths, self.convs, strict=True):
            h = torch.relu(conv(x))  # (B, F, L - w + 1)
            pos = torch.arange(h.size(2), device=h.device)
            # a window is valid if it starts inside the text (short texts keep window 0)
            valid = pos[None, :] < (lengths - w + 1).clamp(min=1)[:, None]
            h = h.masked_fill(~valid[:, None, :], float("-inf"))
            outs.append(h.max(dim=2).values)
        return torch.cat(outs, dim=1)
