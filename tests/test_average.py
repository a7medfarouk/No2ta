"""Checkpoint snapshots and averaging. Needs PyTorch: run with `uv run pytest`."""

import pytest

torch = pytest.importorskip("torch")

from no2ta.average import average, save_snapshot, snapshot_paths  # noqa: E402
from no2ta.decode import NeuralTranslator  # noqa: E402
from no2ta.models.transformer import CharTransformer  # noqa: E402
from no2ta.vocab import CharVocab  # noqa: E402

SRC = CharVocab.build(["salam", "mesh"], min_count=1)
TGT = CharVocab.build(["سلام", "مش"], min_count=1)


def checkpoint(fill: float) -> dict:
    model = CharTransformer(len(SRC), len(TGT), enc_layers=1, dec_layers=1, d_model=16, heads=2, ff=32)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(fill)
    return {"kind": "transformer", "config": model.config, "model": model.state_dict(), "src_unit": "char",
            "src_vocab": SRC.to_dict(), "tgt_vocab": TGT.to_dict()}


def test_snapshots_keep_only_the_newest(tmp_path):
    for step in (1000, 2000, 3000, 4000):
        save_snapshot(checkpoint(step), tmp_path, step, keep=3)
    assert [p.name for p in snapshot_paths(tmp_path)] == ["step_0002000.pt", "step_0003000.pt", "step_0004000.pt"]


def test_average_is_the_mean_and_loads(tmp_path):
    for step, fill in ((1, 1.0), (2, 2.0), (3, 6.0)):
        save_snapshot(checkpoint(fill), tmp_path, step, keep=10)
    avg = average(snapshot_paths(tmp_path))
    weights = [v for v in avg["model"].values() if v.is_floating_point()]
    assert all(torch.allclose(w, torch.full_like(w, 3.0)) for w in weights)
    torch.save(avg, tmp_path / "avg.pt")
    out = NeuralTranslator.from_checkpoint(tmp_path / "avg.pt").translate(["salam", ""])
    assert len(out) == 2 and out[1] == ""
