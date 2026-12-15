"""Arabic letter language model (LM): a decoder-only Transformer (GPT-style).

It reads Arabic letters and predicts the next one; no Franco input, no encoder.
Used only for shallow fusion (models/fusion.py): during beam search its opinion
on the next letter is added to the translation model's, with a small weight.

Written from scratch (own attention, own blocks): pre-norm blocks, causal
self-attention, sine/cosine positions, a KV cache for one-letter-at-a-time use.
Same Arabic letter list as the translation models, so the scores line up.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from no2ta.models.transformer import positions
from no2ta.vocab import PAD


class Block(nn.Module):
    """norm -> causal self-attention -> add; norm -> feed-forward -> add."""

    def __init__(self, d_model: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Linear(ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cache=None):
        """x (B, T, D). With a cache (k, v of earlier letters), x is the new letter only (T = 1)."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = (z.view(b, t, self.heads, d // self.heads).transpose(1, 2) for z in (q, k, v))
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None and t > 1,
                                             dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(att.transpose(1, 2).reshape(b, t, d)))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, (k, v)


class CharLM(nn.Module):
    def __init__(self, vocab_size: int, layers: int = 6, d_model: int = 384, heads: int = 6, ff: int = 1536,
                 dropout: float = 0.1):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, layers=layers, d_model=d_model, heads=heads, ff=ff,
                           dropout=dropout)
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        nn.init.normal_(self.emb.weight, 0.0, d_model ** -0.5)
        nn.init.zeros_(self.emb.weight[PAD])
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, heads, ff, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (B, T) = <s> + letters; returns next-letter scores (B, T, V)."""
        x = self.drop(self.emb(ids) * math.sqrt(self.d_model) + positions(ids.size(1), self.d_model, ids.device))
        for block in self.blocks:
            x, _ = block(x)
        return self.out(self.norm(x))

    # ---- one letter at a time (fusion uses these, like the translation models) ----
    def _start(self, src: torch.Tensor, max_len: int, repeat: int = 1) -> dict:
        """src is only used for its batch size and device: the LM reads no Franco."""
        return dict(pos=positions(max_len + 1, self.d_model, src.device), cache=[None] * len(self.blocks))

    def _step(self, token: torch.Tensor, t: int, st: dict) -> torch.Tensor:
        x = self.emb(token)[:, None] * math.sqrt(self.d_model) + st["pos"][t]
        for i, block in enumerate(self.blocks):
            x, st["cache"][i] = block(x, st["cache"][i])
        return self.out(self.norm(x))[:, 0]

    def _reorder(self, st: dict, rows: torch.Tensor) -> None:
        st["cache"] = [(k[rows], v[rows]) for k, v in st["cache"]]
