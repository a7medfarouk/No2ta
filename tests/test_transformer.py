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
    beam = NeuralTranslator(model, src, tgt, beam=4).translate([f for f, _ in PAIRS])
    assert beam == [a for _, a in PAIRS]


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


def test_beam_of_one_is_greedy():
    src, tgt, b = batch()
    model = tiny_model(src, tgt).eval()
    assert model.beam(b["src"], b["src_len"], k=1, max_len=30) == model.greedy(b["src"], b["src_len"], max_len=30)


def test_beam_rows_do_not_mix():
    """Each piece gets the same beam output alone as inside a batch (no mix-up between pieces' beams)."""
    src, tgt, b = batch()
    model = tiny_model(src, tgt).eval()
    together = model.beam(b["src"], b["src_len"], k=4, max_len=20)
    for i in range(len(PAIRS)):
        n = int(b["src_len"][i])
        alone = model.beam(b["src"][i:i + 1, :n], b["src_len"][i:i + 1], k=4, max_len=20)
        assert alone[0] == together[i]


def slow_beam(model, src_row, k, max_len, alpha=1.0):
    """Reference beam search for one piece: no cache, the whole prefix through decode() every step."""
    from no2ta.vocab import BOS, EOS
    memory, pad = model.encode(src_row)
    beams, best, best_seq = [([], 0.0)], float("-inf"), None
    for t in range(max_len):
        tgt_in = torch.tensor([[BOS] + seq for seq, _ in beams])
        n = len(beams)
        logp = model.decode(tgt_in, memory.expand(n, -1, -1), pad.expand(n, -1))[:, -1].float().log_softmax(-1)
        cand = sorted(((sc + logp[j, c].item(), j, c) for j, (_, sc) in enumerate(beams)
                       for c in range(logp.size(-1))), reverse=True)[:2 * k]
        for sc, j, c in cand[:k]:
            if c == EOS and sc / (t + 1) ** alpha > best:
                best, best_seq = sc / (t + 1) ** alpha, beams[j][0]
        beams = [(beams[j][0] + [c], sc) for sc, j, c in cand if c != EOS][:k]
        if best >= beams[0][1] / (t + 1) ** alpha:
            break
    return best_seq if best_seq is not None else beams[0][0]


def test_cached_beam_matches_slow_beam():
    """Untrained (long outputs, beams swap parents often) and partly trained (outputs end at
    different lengths): in both, the fast beam must give exactly the reference's outputs."""
    src, tgt, b = batch()
    model = tiny_model(src, tgt)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD)
    for train_steps in (0, 60):
        for _ in range(train_steps):
            loss = loss_fn(model(b["src"], b["src_len"], b["tgt_in"]).flatten(0, 1), b["tgt_out"].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            fast = model.beam(b["src"], b["src_len"], k=3, max_len=25)
            for i in range(len(PAIRS)):
                n = int(b["src_len"][i])
                assert fast[i] == slow_beam(model, b["src"][i:i + 1, :n], k=3, max_len=25), (train_steps, i)
        model.train()
