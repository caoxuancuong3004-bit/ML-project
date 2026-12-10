import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.models.char_cnn import CharCNN, CharVocab, pad_char_batch  # noqa: E402
from src.models.mvphobert import MVPhoBERT, TinyTokenizer, mv_loss  # noqa: E402


def test_char_vocab_unk_for_unseen():
    v = CharVocab.build(["abc", "Đường"])
    ids = v.encode("aа")  # second char is Cyrillic
    assert ids[0] > 1 and ids[1] == 1
    assert v.encode("") == [0]
    assert CharVocab.from_state_dict(v.state_dict()).itos == v.itos
    assert v.encode("A") == [1]  # case kept: "A" was never seen


def test_char_cnn_shape_and_padding_invariance():
    torch.manual_seed(0)
    m = CharCNN(10).eval()
    x = pad_char_batch([[2, 3, 4, 5, 6, 7]])
    x_pad = torch.cat([x, torch.zeros(1, 20, dtype=torch.long)], dim=1)
    assert m(x).shape == (1, 256)
    # conv kernels vectorize differently per length, so allow float32 rounding (~4e-7)
    assert torch.allclose(m(x), m(x_pad), atol=1e-5)
    assert m(pad_char_batch([[2]])).shape == (1, 256)  # shorter than widest filter


def _batch(n=4):
    tok = TinyTokenizer()(["xin chào"] * n)
    return {"tok": tok, "chars": pad_char_batch([[2, 3, 4]] * n), "u": torch.zeros(n, 12)}


@pytest.mark.parametrize("branches,type_head", [
    (["ctx", "char", "url"], True), (["ctx"], False), (["char", "url"], True), (["url"], False),
])
def test_mvphobert_switches(branches, type_head):
    m = MVPhoBERT(branches, n_types=8, char_vocab_size=10, type_head=type_head, pretrained="tiny")
    det, typ = m(_batch())
    assert det.shape == (4,)
    assert (typ is None) == (not type_head)
    if type_head:
        assert typ.shape == (4, 8)
    assert hasattr(m, "ctx") == ("ctx" in branches)


def test_bad_branches():
    with pytest.raises(ValueError):
        MVPhoBERT(["foo"], 8, 10, pretrained="tiny")


def test_param_groups_split_lrs():
    m = MVPhoBERT(["ctx", "url"], 8, 10, pretrained="tiny")
    groups = m.param_groups(2e-5, 1e-3, 0.01)
    n = sum(len(g["params"]) for g in groups)
    assert n == len([p for p in m.parameters() if p.requires_grad])
    assert {g["lr"] for g in groups} == {2e-5, 1e-3}


def test_loss_skips_type_term_without_scams():
    det = torch.zeros(3)
    typ = torch.zeros(3, 8)
    y = torch.tensor([0, 0, 0])
    c = torch.tensor([-1, -1, -1])
    loss, parts = mv_loss(det, typ, y, c)
    assert parts["type"] == 0.0 and torch.isfinite(loss)
    y = torch.tensor([1, 0, 1])
    c = torch.tensor([2, -1, 5])
    loss2, parts2 = mv_loss(det, typ, y, c, lambda_type=2.0)
    assert parts2["type"] > 0
    assert torch.isclose(loss2, torch.tensor(parts2["det"] + 2.0 * parts2["type"]))


def test_branch_dropout_only_in_training():
    m = MVPhoBERT(["char", "url"], 8, 10, pretrained="tiny").eval()
    b = _batch()
    a1, _ = m(b, branch_drop=0.9)
    a2, _ = m(b, branch_drop=0.0)
    assert torch.allclose(a1, a2)
