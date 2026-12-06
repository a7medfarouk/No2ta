"""The three ways of feeding the Franco into a model (the feature experiment).

  representation   unit     vector per symbol                         learned?
  "onehot"  (R1)   letter   zeros with a single 1 at the letter's ID   no
  "char"    (R2)   letter   a trainable embedding                      yes
  "word"    (R3)   word     a trainable embedding per Franco word      yes

The Arabic side always uses learned letter embeddings: the output is letters.
"""

from __future__ import annotations

import torch
from torch import nn

from no2ta.vocab import PAD

REPRESENTATIONS = ("onehot", "char", "word")


def source_unit(representation: str) -> str:
    """Letters or words: which vocabulary the Franco needs."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}, use one of {REPRESENTATIONS}")
    return "word" if representation == "word" else "char"


class OneHot(nn.Module):
    """R1: a fixed vector per letter (identity matrix row). Nothing is learned."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.out_dim = vocab_size
        self.register_buffer("table", torch.eye(vocab_size), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table[ids]


class Learned(nn.Embedding):
    """R2 (letters) and R3 (words): a trainable vector per symbol."""

    def __init__(self, vocab_size: int, dim: int):
        super().__init__(vocab_size, dim, padding_idx=PAD)
        self.out_dim = dim


def source_embedding(representation: str, vocab_size: int, dim: int) -> nn.Module:
    source_unit(representation)  # validates the name
    return OneHot(vocab_size) if representation == "onehot" else Learned(vocab_size, dim)
