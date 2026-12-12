"""Transformer checks. Needs PyTorch: run with `uv run pytest`."""

import pytest

torch = pytest.importorskip("torch")

from no2ta.data import PieceData  # noqa: E402
from no2ta.decode import NeuralTranslator  # noqa: E402
from no2ta.models.transformer import SIZES, CharTransformer  # noqa: E402
from no2ta.vocab import PAD, CharVocab  # noqa: E402

PAIRS = [("salam", "سلام"), ("mesh", "مش"), ("3ayez", "عايز"), ("ana", "أنا"),
         ("gedan", "جداً"), ("el bet", "البيت"), ("ezayak ya 3am", "إزيك يا عم")]


def vocabs():
    return (CharVocab.build([f for f, _ in PAIRS], min_count=1),
            CharVocab.build([a for _, a in PAIRS], min_count=1))


def tiny_model(src, tgt):
    torch.manual_seed(0)
    return CharTransformer(len(src), len(tgt), enc_layers=2, dec_layers=2, d_model=64, heads=4, ff=128, dropout=0.0)


def batch():
    src, tgt = vocabs()
    data = PieceData(PAIRS, src, tgt)
    return src, tgt, data.collate(list(range(len(data))))


def test_forward_shapes():
    src, tgt, b = batch()
    model = tiny_model(src, tgt)
    logits = model(b["src"], b["src_len"], b["tgt_in"])
    assert logits.shape == (len(PAIRS), b["tgt_in"].shape[1], len(tgt))
    assert len(model.greedy(b["src"], b["src_len"], max_len=5)) == len(PAIRS)


@pytest.mark.parametrize("size", list(SIZES))
def test_every_size_builds(size):
    model = CharTransformer(191, 165, **SIZES[size])
    assert sum(p.numel() for p in model.parameters()) > 1_000_000


def test_padding_changes_nothing():
    """A piece must get the same scores alone as in a batch with longer pieces (masks work)."""
    src, tgt, b = batch()
    model = tiny_model(src, tgt).eval()
    together = model(b["src"], b["src_len"], b["tgt_in"])
    for k in range(len(PAIRS)):
        s_len, t_len = int(b["src_len"][k]), int((b["tgt_out"][k] != PAD).sum())
        alone = model(b["src"][k:k + 1, :s_len], b["src_len"][k:k + 1], b["tgt_in"][k:k + 1, :t_len])
        assert torch.allclose(alone[0], together[k, :t_len], atol=1e-4)


def test_decoder_cannot_see_the_future():
    """Changing later Arabic letters must not change the scores of earlier positions."""
    src, tgt, b = batch()
    model = tiny_model(src, tgt).eval()
    before = model(b["src"], b["src_len"], b["tgt_in"])
    changed = b["tgt_in"].clone()
    changed[:, 3:] = 5
    after = model(b["src"], b["src_len"], changed)
    assert torch.allclose(before[:, :3], after[:, :3], atol=1e-5)
    assert not torch.allclose(before[:, 3:], after[:, 3:], atol=1e-5)


def slow_greedy(model, src, max_len):
    """Reference: re-run the decoder on everything written so far, every step (no cache)."""
    memory, src_pad = model.encode(src)
    ys = torch.full((src.size(0), 1), 1, dtype=torch.long)   # 1 = <s>
    for _ in range(max_len):
        ys = torch.cat([ys, model.decode(ys, memory, src_pad)[:, -1].argmax(-1, keepdim=True)], dim=1)
    return ys[:, 1:]


def test_cached_greedy_matches_slow_greedy():
    """The KV cache must change only the speed, never a single output letter."""
    src, tgt, b = batch()
    model = tiny_model(src, tgt).eval()
    with torch.no_grad():   # an untrained model never writes </s>, so every row runs all 30 steps
        slow = slow_greedy(model, b["src"], 30).tolist()
    fast = model.greedy(b["src"], b["src_len"], max_len=30)
    assert [row[:len(f)] for row, f in zip(slow, fast)] == fast
    assert sum(map(len, fast)) > 100


def test_learns_a_tiny_set():
    """The model must be able to memorize 7 pairs: if not, something is wired wrong."""
    src, tgt, b = batch()
    model = tiny_model(src, tgt)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD)
    for _ in range(300):
        loss = loss_fn(model(b["src"], b["src_len"], b["tgt_in"]).flatten(0, 1), b["tgt_out"].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    out = NeuralTranslator(model, src, tgt).translate([f for f, _ in PAIRS])
    assert out == [a for _, a in PAIRS]


def test_checkpoint_round_trip(tmp_path):
    src, tgt = vocabs()
    model = tiny_model(src, tgt)
    ckpt = {"kind": "transformer", "config": model.config, "model": model.state_dict(), "src_unit": "char",
            "src_vocab": src.to_dict(), "tgt_vocab": tgt.to_dict()}
    torch.save(ckpt, tmp_path / "best.pt")
    texts = [f for f, _ in PAIRS] + [""]
    before = NeuralTranslator(model, src, tgt).translate(texts)
    after = NeuralTranslator.from_checkpoint(tmp_path / "best.pt").translate(texts)
    assert before == after and after[-1] == ""
