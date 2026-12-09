"""Model 2: BiLSTM encoder + LSTM decoder with attention (Luong, "general").

Encoder  reads the whole Franco piece in both directions.
Decoder  writes the Arabic one letter at a time. At each step it looks back at
         all encoder positions (attention) to decide which Franco letters matter now.

Training uses teacher forcing: the decoder reads the true previous Arabic letter,
so all steps run at once. Prediction (greedy) feeds back its own best guess.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from no2ta.features import source_embedding
from no2ta.vocab import BOS, EOS, PAD

DEFAULTS = dict(representation="char", emb_dim=128, hidden=256, enc_layers=2, dec_layers=2, dropout=0.2)


class LSTMAttn(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, representation: str = "char",
                 emb_dim: int = 128, hidden: int = 256, enc_layers: int = 2, dec_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.config = dict(src_vocab_size=src_vocab_size, tgt_vocab_size=tgt_vocab_size,
                           representation=representation, emb_dim=emb_dim, hidden=hidden,
                           enc_layers=enc_layers, dec_layers=dec_layers, dropout=dropout)
        self.dec_layers = dec_layers
        self.drop = nn.Dropout(dropout)

        self.src_emb = source_embedding(representation, src_vocab_size, emb_dim)
        self.encoder = nn.LSTM(self.src_emb.out_dim, hidden, enc_layers, batch_first=True,
                               bidirectional=True, dropout=dropout if enc_layers > 1 else 0.0)
        self.bridge_h = nn.Linear(2 * hidden, hidden)   # encoder's final state -> decoder's first state
        self.bridge_c = nn.Linear(2 * hidden, hidden)

        self.tgt_emb = nn.Embedding(tgt_vocab_size, emb_dim, padding_idx=PAD)
        self.decoder = nn.LSTM(emb_dim, hidden, dec_layers, batch_first=True,
                               dropout=dropout if dec_layers > 1 else 0.0)
        self.att_key = nn.Linear(2 * hidden, hidden, bias=False)
        self.combine = nn.Linear(3 * hidden, hidden)
        self.out = nn.Linear(hidden, tgt_vocab_size)

    # ---- pieces -------------------------------------------------------------
    def encode(self, src: torch.Tensor, src_len: torch.Tensor):
        emb = self.drop(self.src_emb(src))
        packed = pack_padded_sequence(emb, src_len.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, c) = self.encoder(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        # last encoder layer, both directions joined -> starting state for every decoder layer
        h = torch.cat([h[-2], h[-1]], dim=-1)
        c = torch.cat([c[-2], c[-1]], dim=-1)
        h = torch.tanh(self.bridge_h(h)).unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous()
        c = self.bridge_c(c).unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous()
        memory = dict(out=out, keys=self.att_key(out), mask=src != PAD)
        return memory, (h, c)

    def _step_logits(self, dec_out: torch.Tensor, memory: dict) -> torch.Tensor:
        scores = torch.bmm(dec_out, memory["keys"].transpose(1, 2))           # (B, T, S)
        scores = scores.masked_fill(~memory["mask"].unsqueeze(1), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights, memory["out"])                           # (B, T, 2H)
        combined = torch.tanh(self.combine(torch.cat([dec_out, context], dim=-1)))
        return self.out(self.drop(combined))                                  # (B, T, V)

    # ---- training -----------------------------------------------------------
    def forward(self, src: torch.Tensor, src_len: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, state = self.encode(src, src_len)
        dec_out, _ = self.decoder(self.drop(self.tgt_emb(tgt_in)), state)
        return self._step_logits(dec_out, memory)

    # ---- prediction ---------------------------------------------------------
    @torch.no_grad()
    def greedy(self, src: torch.Tensor, src_len: torch.Tensor, max_len: int | None = None) -> list[list[int]]:
        memory, state = self.encode(src, src_len)
        b = src.size(0)
        max_len = max_len or int(src_len.max()) * 2 + 10
        token = torch.full((b, 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(b, dtype=torch.bool, device=src.device)
        steps = []
        for _ in range(max_len):
            dec_out, state = self.decoder(self.tgt_emb(token), state)
            token = self._step_logits(dec_out, memory).argmax(-1)              # (B, 1)
            steps.append(token)
            done |= token.squeeze(1) == EOS
            if done.all():
                break
        ids = torch.cat(steps, dim=1).tolist()
        return [row[:row.index(EOS)] if EOS in row else row for row in ids]
