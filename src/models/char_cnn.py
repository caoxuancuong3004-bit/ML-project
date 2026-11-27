"""Character CNN branch: 32-d embeddings, widths 2-5 x 64 filters, max-over-time -> 256-d.

Owner: Cường | Task: M03 | Due: 04/12
- Keep raw characters (no lower-casing), max ~400 chars.
- Vocabulary from the training fold only; unseen chars (e.g. Cyrillic) -> <unk>.
"""

from __future__ import annotations

EMB_DIM = 32
WIDTHS = (2, 3, 4, 5)
FILTERS = 64
MAX_CHARS = 400


class CharCNN:  # TODO(M03): subclass torch.nn.Module
    def __init__(self, vocab_size: int, emb: int = EMB_DIM, widths=WIDTHS, filters: int = FILTERS):
        raise NotImplementedError("M03")
