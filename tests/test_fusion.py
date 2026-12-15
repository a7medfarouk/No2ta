"""Shallow-fusion checks. Needs PyTorch: run with `uv run pytest`."""

import pytest

torch = pytest.importorskip("torch")

from no2ta.models.ensemble import Ensemble  # noqa: E402
from no2ta.models.fusion import Fused  # noqa: E402
from no2ta.vocab import BOS, EOS  # noqa: E402

from test_ensemble import model  # noqa: E402
from test_transformer import PAIRS, batch  # noqa: E402


def test_weight_zero_decodes_like_the_model():
    src, tgt, b = batch()
    single = model(0, src, tgt)
    fused = Fused(model(0, src, tgt), model(5, src, tgt), weight=0.0, lm_src_id=4).eval()
    assert fused.greedy(b["src"], b["src_len"], max_len=25) == single.greedy(b["src"], b["src_len"], max_len=25)
    assert fused.beam(b["src"], b["src_len"], k=3, max_len=25) == single.beam(b["src"], b["src_len"], k=3, max_len=25)


def test_step_adds_the_lm_except_on_ending():
    src, tgt, b = batch()
    tm, lm = model(0, src, tgt), model(5, src, tgt)
    fused = Fused(Ensemble([tm]), lm, weight=0.3, lm_src_id=4).eval()
    token = torch.full((len(PAIRS),), BOS)
    with torch.no_grad():
        got = fused._step(token, 0, fused._start(b["src"], 10))
        want = tm._step(token, 0, tm._start(b["src"], 10)).float().log_softmax(-1)
        lm_src = torch.full((len(PAIRS), 1), 4)
        lm_logp = lm._step(token, 0, lm._start(lm_src, 10)).float().log_softmax(-1)
    assert torch.allclose(got[:, EOS], want[:, EOS], atol=1e-5)
    other = [i for i in range(got.size(1)) if i != EOS]
    assert torch.allclose(got[:, other], want[:, other] + 0.3 * lm_logp[:, other], atol=1e-5)
    fused.beam(b["src"], b["src_len"], k=3, max_len=25)        # runs end to end with the LM's own cache
