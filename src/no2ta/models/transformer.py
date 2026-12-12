"""Model 3 (final): a letter-level encoder-decoder Transformer.

Encoder  reads the whole Franco piece. Every layer lets each letter look at
         every other letter (self-attention), so context decides e.g. 3 -> ع.
Decoder  writes the Arabic one letter at a time. It looks at the letters it
         already wrote (masked so it can't see the future) and at the encoder.

Same interface as the BiLSTM (forward for training, greedy for prediction), so
train.py, decode.py and predict.py use it unchanged. It also has beam search
(predict.py --beam K). Letters are learned
embeddings (R2, the winner of the feature experiment).

Sizes: pick one with train.py --size (see SIZES). Pre-norm layers (norm_first)
keep deep stacks stable.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from no2ta.vocab import BOS, EOS, PAD

SIZES = {
    #          enc dec width heads feed-forward
    "small":  dict(enc_layers=4, dec_layers=3, d_model=256, heads=4, ff=1024),   # ~6M weights
    "medium": dict(enc_layers=6, dec_layers=3, d_model=384, heads=6, ff=1536),   # ~16M
    "big":    dict(enc_layers=8, dec_layers=4, d_model=512, heads=8, ff=2048),   # ~42M
}


def positions(length: int, dim: int, device) -> torch.Tensor:
    """Fixed sine/cosine position codes (length, dim): no maximum length to learn."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10_000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class CharTransformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, enc_layers: int = 4, dec_layers: int = 3,
                 d_model: int = 256, heads: int = 4, ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.config = dict(src_vocab_size=src_vocab_size, tgt_vocab_size=tgt_vocab_size, enc_layers=enc_layers,
                           dec_layers=dec_layers, d_model=d_model, heads=heads, ff=ff, dropout=dropout)
        self.d_model = d_model
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD)
        for emb in (self.src_emb, self.tgt_emb):   # scaled by sqrt(d_model) below -> about unit size
            nn.init.normal_(emb.weight, 0.0, d_model ** -0.5)
            nn.init.zeros_(emb.weight[PAD])
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True),
            enc_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True),
            dec_layers, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, tgt_vocab_size)

    def _embed(self, emb: nn.Embedding, ids: torch.Tensor) -> torch.Tensor:
        x = emb(ids) * math.sqrt(self.d_model) + positions(ids.size(1), self.d_model, ids.device)
        return self.drop(x)

    # ---- pieces -------------------------------------------------------------
    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad = src == PAD                                   # True = padding, ignored by attention
        return self.encoder(self._embed(self.src_emb, src), src_key_padding_mask=pad), pad

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_pad: torch.Tensor) -> torch.Tensor:
        t = tgt_in.size(1)
        future = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        # Padding in tgt_in only comes after the real letters, and the causal mask already
        # stops real letters from looking ahead, so the target needs no padding mask.
        out = self.decoder(self._embed(self.tgt_emb, tgt_in), memory, tgt_mask=future,
                           memory_key_padding_mask=src_pad, tgt_is_causal=True)
        return self.out(out)                                # (B, T, V)

    # ---- training -----------------------------------------------------------
    def forward(self, src: torch.Tensor, src_len: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, src_pad = self.encode(src)
        return self.decode(tgt_in, memory, src_pad)

    # ---- prediction ---------------------------------------------------------
    # greedy() and beam() only use _start, _step and _reorder, so an Ensemble of models
    # (models/ensemble.py) that has the same three methods reuses them unchanged.
    def _start(self, src: torch.Tensor, max_len: int, repeat: int = 1) -> dict:
        """Encode, and prepare what every decoding step needs: the encoder's keys/values
        (computed once), the mask, positions. repeat=k copies each piece k times (beam search)."""
        memory, src_pad = self.encode(src)
        if repeat > 1:
            memory, src_pad = memory.repeat_interleave(repeat, 0), src_pad.repeat_interleave(repeat, 0)
        d = self.d_model
        heads = self.decoder.layers[0].self_attn.num_heads
        split = lambda x: x.view(x.size(0), x.size(1), heads, -1).transpose(1, 2)  # (B, T, D) -> (B, H, T, D/H)
        mem_kv = []
        for layer in self.decoder.layers:
            w, bias = layer.multihead_attn.in_proj_weight, layer.multihead_attn.in_proj_bias
            k, v = nn.functional.linear(memory, w[d:], bias[d:]).chunk(2, dim=-1)
            mem_kv.append((split(k), split(v)))
        return dict(split=split, mem_kv=mem_kv, keep=~src_pad[:, None, None, :],   # True = a real Franco letter
                    pos=positions(max_len + 1, d, memory.device), cache=[None] * len(self.decoder.layers))

    def _step(self, token: torch.Tensor, t: int, st: dict) -> torch.Tensor:
        """Run one new letter per row through the decoder (KV cache); return the next-letter scores (B, V)."""
        d, split = self.d_model, st["split"]
        merge = lambda x: x.transpose(1, 2).reshape(x.size(0), x.size(2), -1)     # (B, H, T, D/H) -> (B, T, D)
        cache = st["cache"]
        x = self.tgt_emb(token)[:, None] * math.sqrt(d) + st["pos"][t]            # (B, 1, D)
        for i, layer in enumerate(self.decoder.layers):
            sa = layer.self_attn
            q, k, v = nn.functional.linear(layer.norm1(x), sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
            k, v = split(k), split(v)
            if cache[i] is not None:
                k, v = torch.cat([cache[i][0], k], dim=2), torch.cat([cache[i][1], v], dim=2)
            cache[i] = (k, v)
            x = x + sa.out_proj(merge(nn.functional.scaled_dot_product_attention(split(q), k, v)))
            ca = layer.multihead_attn
            q = nn.functional.linear(layer.norm2(x), ca.in_proj_weight[:d], ca.in_proj_bias[:d])
            x = x + ca.out_proj(merge(nn.functional.scaled_dot_product_attention(
                split(q), *st["mem_kv"][i], attn_mask=st["keep"])))
            x = x + layer._ff_block(layer.norm3(x))
        return self.out(self.decoder.norm(x))[:, 0]

    def _reorder(self, st: dict, rows: torch.Tensor) -> None:
        """Beam search: row i now continues the output that was in row rows[i]; move its cache along."""
        st["cache"] = [(k[rows], v[rows]) for k, v in st["cache"]]

    @torch.no_grad()
    def greedy(self, src: torch.Tensor, src_len: torch.Tensor, max_len: int | None = None) -> list[list[int]]:
        """Write one letter at a time, always the most likely one, keeping each layer's keys and values (KV cache).

        Each step runs only the new letter through the decoder; it looks back at
        the stored keys/values of the letters before it. Same result as running
        decode() on the whole prefix every step (tests/test_transformer.py checks it).
        """
        max_len = max_len or int(src_len.max()) * 2 + 10
        st = self._start(src, max_len)
        token = torch.full((src.size(0),), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        steps = []
        for t in range(max_len):
            token = self._step(token, t, st).argmax(-1)                            # (B,)
            steps.append(token)
            done |= token == EOS
            if done.all():
                break
        ids = torch.stack(steps, dim=1).tolist()
        return [row[:row.index(EOS)] if EOS in row else row for row in ids]

    @torch.no_grad()
    def beam(self, src: torch.Tensor, src_len: torch.Tensor, k: int = 4, max_len: int | None = None,
             alpha: float = 1.0) -> list[list[int]]:
        """Beam search: keep the k most likely partial outputs per piece instead of only one.

        Each step extends every kept output by every letter and keeps the k best
        (by total log-probability). An output that ends (EOS) is finished; its
        score is divided by its length**alpha so short outputs are not favoured.
        A piece stops once its best finished output beats every kept one.
        With k=1 this gives exactly the greedy output (tests check it).
        """
        b, device = src.size(0), src.device
        max_len = max_len or int(src_len.max()) * 2 + 10
        st = self._start(src, max_len, repeat=k)
        scores = torch.full((b, k), float("-inf"), device=device)
        scores[:, 0] = 0.0                                                         # start from one output, not k copies
        token = torch.full((b * k,), BOS, dtype=torch.long, device=device)
        seqs = torch.empty((b * k, 0), dtype=torch.long, device=device)
        best = torch.full((b,), float("-inf"), device=device)                      # best finished (normalized) score
        best_seq: list[list[int] | None] = [None] * b
        done = torch.zeros(b, dtype=torch.bool, device=device)
        offset = torch.arange(b, device=device)[:, None] * k
        for t in range(max_len):
            logp = self._step(token, t, st).float().log_softmax(-1)               # (B*k, V)
            vocab = logp.size(-1)
            cand = (scores.view(b, k, 1) + logp.view(b, k, vocab)).view(b, -1)    # (B, k*V)
            top, idx = cand.topk(2 * k, dim=-1)                                    # 2k: at least k don't end
            from_beam, letter = idx // vocab, idx % vocab
            # Outputs that end now (EOS among the k best): keep the best per piece.
            ends = (letter[:, :k] == EOS) & ~done[:, None]
            normed = (top[:, :k] / (t + 1) ** alpha).masked_fill(~ends, float("-inf"))
            end_score, end_at = normed.max(-1)
            for i in (end_score > best).nonzero().flatten().tolist():
                best[i] = end_score[i]
                best_seq[i] = seqs[i * k + from_beam[i, end_at[i]]].tolist()
            # The k best that go on.
            alive, pick = top.masked_fill(letter == EOS, float("-inf")).topk(k, dim=-1)
            rows = (offset + from_beam.gather(1, pick)).view(-1)
            token = letter.gather(1, pick).view(-1)
            self._reorder(st, rows)
            seqs = torch.cat([seqs[rows], token[:, None]], dim=1)
            scores = alive
            done |= best >= scores[:, 0] / (t + 1) ** alpha                       # nothing kept can beat it now
            if done.all():
                break
        return [best_seq[i] if best_seq[i] is not None else seqs[i * k].tolist() for i in range(b)]
