"""Ensemble: several trained Transformers writing together.

At every letter each model gives its probabilities for the next letter; the
ensemble uses their average. Where one model is unsure or wrong and the other
is right, the average often picks the right letter.

All models must share the same vocabularies (decode.py checks it). Greedy and
beam search are the Transformer's own (they only need _start, _step and
_reorder), so the ensemble decodes exactly like a single model.

    python -m no2ta.predict --model runs/a/avg2.pt,runs/b/avg2.pt --beam 3
"""

from __future__ import annotations

import math

import torch
from torch import nn

from no2ta.models.transformer import CharTransformer


class Ensemble(nn.Module):
    def __init__(self, models: list[CharTransformer]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def _start(self, src: torch.Tensor, max_len: int, repeat: int = 1) -> list[dict]:
        return [m._start(src, max_len, repeat) for m in self.models]

    def _step(self, token: torch.Tensor, t: int, states: list[dict]) -> torch.Tensor:
        """log of the average probability over the models, (B, V)."""
        logp = torch.stack([m._step(token, t, st).float().log_softmax(-1) for m, st in zip(self.models, states)])
        return torch.logsumexp(logp, dim=0) - math.log(len(self.models))

    def _reorder(self, states: list[dict], rows: torch.Tensor) -> None:
        for m, st in zip(self.models, states):
            m._reorder(st, rows)

    greedy = CharTransformer.greedy
    beam = CharTransformer.beam
