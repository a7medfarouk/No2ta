"""BiLSTM, decoding and training helpers. Needs PyTorch: run with `uv run pytest`."""

import pytest

torch = pytest.importorskip("torch")

from no2ta.decode import NeuralTranslator  # noqa: E402
from no2ta.models.lstm_attn import LSTMAttn  # noqa: E402
from no2ta.data import PieceData  # noqa: E402
from no2ta.train import lr_at, train_file  # noqa: E402
from no2ta.vocab import PAD, CharVocab, WordVocab  # noqa: E402

PAIRS = [("salam", "سلام"), ("mesh", "مش"), ("3ayez", "عايز"), ("ana", "أنا"),
         ("gedan", "جداً"), ("el bet", "البيت"), ("ezayak ya 3am", "إزيك يا عم")]


def vocabs(word=False):
    src = (WordVocab if word else CharVocab).build([f for f, _ in PAIRS], min_count=1)
    return src, CharVocab.build([a for _, a in PAIRS], min_count=1)


def small_model(src, tgt, representation="char"):
    torch.manual_seed(0)
    return LSTMAttn(len(src), len(tgt), representation, emb_dim=32, hidden=64, enc_layers=1, dec_layers=1, dropout=0.0)


@pytest.mark.parametrize("representation", ["onehot", "char", "word"])
def test_forward_shapes(representation):
    src, tgt = vocabs(word=representation == "word")
    data = PieceData(PAIRS, src, tgt)
    b = data.collate(list(range(len(data))))
    model = small_model(src, tgt, representation)
    logits = model(b["src"], b["src_len"], b["tgt_in"])
    assert logits.shape == (len(PAIRS), b["tgt_in"].shape[1], len(tgt))
    assert len(model.greedy(b["src"], b["src_len"], max_len=5)) == len(PAIRS)


def test_learns_a_tiny_set():
    """The model must be able to memorize 7 pairs: if not, something is wired wrong."""
    src, tgt = vocabs()
    data = PieceData(PAIRS, src, tgt)
    b = data.collate(list(range(len(data))))
    model = small_model(src, tgt)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD)
    for _ in range(400):
        loss = loss_fn(model(b["src"], b["src_len"], b["tgt_in"]).flatten(0, 1), b["tgt_out"].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    out = NeuralTranslator(model, src, tgt).translate([f for f, _ in PAIRS])
    assert out == [a for _, a in PAIRS]


def test_checkpoint_round_trip(tmp_path):
    src, tgt = vocabs()
    model = small_model(src, tgt)
    ckpt = {"kind": "lstm", "config": model.config, "model": model.state_dict(), "src_unit": "char",
            "src_vocab": src.to_dict(), "tgt_vocab": tgt.to_dict()}
    torch.save(ckpt, tmp_path / "best.pt")
    texts = [f for f, _ in PAIRS] + [""]
    before = NeuralTranslator(model, src, tgt).translate(texts)
    after = NeuralTranslator.from_checkpoint(tmp_path / "best.pt").translate(texts)
    assert before == after and after[-1] == ""


def test_lr_schedule():
    assert lr_at(50, 1e-3, 100) == pytest.approx(5e-4)
    assert lr_at(100, 1e-3, 100) == pytest.approx(1e-3)
    assert lr_at(400, 1e-3, 100) == pytest.approx(5e-4)


def test_train_file_cycles_slices():
    names = [train_file("slices", e).name for e in (1, 2, 5, 6, 7)]
    assert names == ["train_2m_1.tsv", "train_2m_2.tsv", "train_2m_5.tsv", "train_2m_1.tsv", "train_2m_2.tsv"]
    assert train_file("train_100k", 3).name == "train_100k.tsv"
