"""Arabic letter LM checks. Needs PyTorch: run with `uv run pytest`."""

import pytest

torch = pytest.importorskip("torch")

from no2ta.models.char_lm import CharLM  # noqa: E402
from no2ta.models.fusion import Fused  # noqa: E402
from no2ta.vocab import BOS  # noqa: E402

from test_ensemble import model  # noqa: E402
from test_transformer import batch  # noqa: E402


def lm(vocab_size=30, seed=0):
    torch.manual_seed(seed)
    return CharLM(vocab_size, layers=2, d_model=32, heads=4, ff=64, dropout=0.0).eval()


def test_cannot_see_future_letters():
    m = lm()
    a = torch.tensor([[BOS, 5, 6, 7, 8, 9]])
    b = torch.tensor([[BOS, 5, 6, 7, 20, 21]])        # same first 4, different future
    with torch.no_grad():
        assert torch.allclose(m(a)[0, :4], m(b)[0, :4], atol=1e-5)


def test_step_with_cache_matches_full_pass():
    m = lm()
    ids = torch.tensor([[BOS, 5, 6, 7, 8], [BOS, 9, 9, 4, 12]])
    with torch.no_grad():
        full = m(ids)
        st = m._start(ids, 10)
        steps = torch.stack([m._step(ids[:, t], t, st) for t in range(ids.size(1))], dim=1)
    assert torch.allclose(full, steps, atol=1e-4)


def test_learns_a_pattern():
    torch.manual_seed(0)
    m = CharLM(30, layers=2, d_model=32, heads=4, ff=64, dropout=0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    seq = torch.tensor([[BOS] + [5, 6, 7, 8] * 5])
    first = None
    for _ in range(150):
        loss = torch.nn.functional.cross_entropy(m(seq[:, :-1])[0], seq[0, 1:])
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first / 5


def test_fusion_with_char_lm_weight_zero_is_the_model():
    src, tgt, b = batch()
    single = model(0, src, tgt)
    fused = Fused(model(0, src, tgt), lm(len(tgt)), weight=0.0, lm_src_id=0).eval()
    assert fused.beam(b["src"], b["src_len"], k=3, max_len=25) == single.beam(b["src"], b["src_len"], k=3, max_len=25)
    Fused(model(0, src, tgt), lm(len(tgt)), weight=0.3, lm_src_id=0).eval().beam(b["src"], b["src_len"], k=3,
                                                                                 max_len=25)
