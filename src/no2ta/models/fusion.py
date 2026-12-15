"""Shallow fusion: a translation model (or ensemble) helped by an Arabic letter language model (LM).

At every letter: score = log p_model(letter) + weight * log p_LM(letter).
The LM is our Transformer trained with a dummy source "." on Arabic text only,
so it only knows what usually comes next in Arabic. It gets no say on where a
piece ends (its end-of-text score is ignored), so it cannot push outputs
toward typical piece lengths. With weight 0 the output is exactly the model's own.

    python -m no2ta.predict --model a.pt,b.pt --beam 3 --lm lm.pt --lm-weight 0.2
"""

from __future__ import annotations

import torch
from torch import nn

from no2ta.models.transformer import CharTransformer
from no2ta.vocab import EOS


class Fused(nn.Module):
    def __init__(self, model: nn.Module, lm: CharTransformer, weight: float, lm_src_id: int):
        super().__init__()
        self.model, self.lm, self.weight, self.lm_src_id = model, lm, weight, lm_src_id

    def _start(self, src: torch.Tensor, max_len: int, repeat: int = 1) -> list:
        lm_src = torch.full((src.size(0), 1), self.lm_src_id, dtype=torch.long, device=src.device)
        return [self.model._start(src, max_len, repeat), self.lm._start(lm_src, max_len, repeat)]

    def _step(self, token: torch.Tensor, t: int, states: list) -> torch.Tensor:
        logp = self.model._step(token, t, states[0]).float().log_softmax(-1)
        lm = self.lm._step(token, t, states[1]).float().log_softmax(-1)
        lm[:, EOS] = 0.0                                   # the LM does not vote on ending
        return logp + self.weight * lm

    def _reorder(self, states: list, rows: torch.Tensor) -> None:
        self.model._reorder(states[0], rows)
        self.lm._reorder(states[1], rows)

    greedy = CharTransformer.greedy
    beam = CharTransformer.beam
