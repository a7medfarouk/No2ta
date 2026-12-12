"""Ensemble checks. Needs PyTorch: run with `uv run pytest`."""

import math

import pytest

torch = pytest.importorskip("torch")

from no2ta.decode import NeuralTranslator  # noqa: E402
from no2ta.models.ensemble import Ensemble  # noqa: E402
from no2ta.models.transformer import CharTransformer  # noqa: E402
from no2ta.vocab import BOS, CharVocab  # noqa: E402

from test_transformer import PAIRS, batch, vocabs  # noqa: E402


def model(seed, src, tgt):
    torch.manual_seed(seed)
    return CharTransformer(len(src), len(tgt), enc_layers=2, dec_layers=2, d_model=64, heads=4, ff=128,
                           dropout=0.0).eval()


def test_ensemble_of_copies_decodes_like_the_model():
    """Two identical models average to the same probabilities: greedy and beam must match the single model.
    Untrained, so outputs are long and beams swap often (a cache not moved along would show)."""
    src, tgt, b = batch()
    single = model(0, src, tgt)
    for members in ([model(0, src, tgt)], [model(0, src, tgt), model(0, src, tgt)]):
        ens = Ensemble(members).eval()
        assert ens.greedy(b["src"], b["src_len"], max_len=25) == single.greedy(b["src"], b["src_len"], max_len=25)
        assert ens.beam(b["src"], b["src_len"], k=3, max_len=25) == single.beam(b["src"], b["src_len"], k=3,
                                                                                    max_len=25)


def test_step_is_the_average_probability():
    src, tgt, b = batch()
    a, c = model(0, src, tgt), model(1, src, tgt)
    ens = Ensemble([a, c]).eval()
    token = torch.full((len(PAIRS),), BOS)
    with torch.no_grad():
        got = ens._step(token, 0, ens._start(b["src"], 10)).exp()
        want = (a._step(token, 0, a._start(b["src"], 10)).softmax(-1)
                + c._step(token, 0, c._start(b["src"], 10)).softmax(-1)) / 2
    assert torch.allclose(got, want, atol=1e-6)
    assert math.isclose(got.sum(-1).mean().item(), 1.0, abs_tol=1e-5)


def save(m, src, tgt, path):
    torch.save({"kind": "transformer", "config": m.config, "model": m.state_dict(), "src_unit": "char",
                "src_vocab": src.to_dict(), "tgt_vocab": tgt.to_dict()}, path)


def test_load_several_checkpoints(tmp_path):
    src, tgt = vocabs()
    save(model(0, src, tgt), src, tgt, tmp_path / "a.pt")
    save(model(1, src, tgt), src, tgt, tmp_path / "b.pt")
    tr = NeuralTranslator.from_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"], beam=2)
    assert isinstance(tr.model, Ensemble)
    out = tr.translate(["salam", ""])
    assert len(out) == 2 and out[1] == ""
    other = CharVocab.build(["xyz"], min_count=1)
    save(CharTransformer(len(other), len(tgt), enc_layers=1, dec_layers=1, d_model=16, heads=2, ff=32),
         other, tgt, tmp_path / "c.pt")
    with pytest.raises(ValueError):
        NeuralTranslator.from_checkpoints([tmp_path / "a.pt", tmp_path / "c.pt"])
