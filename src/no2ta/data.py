"""Training data: pieces encoded once, served in batches of similar length.

Batches are built by a token budget (longest piece x number of pieces <=
max_tokens), so short pieces come in big batches and long ones in small
batches, which keeps the GPU busy without running out of memory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from no2ta.pieces import read_pieces
from no2ta.vocab import BOS, EOS, PAD, UNK, CharVocab, Vocab


class TextEncoder:
    """Fast text -> IDs. Letters go through a lookup table indexed by code point."""

    def __init__(self, vocab: Vocab):
        self.vocab = vocab
        self.table = None
        if isinstance(vocab, CharVocab):
            self.table = np.full(0x110000, UNK, dtype=np.int32)
            for i, symbol in enumerate(vocab.symbols):
                if i > UNK and len(symbol) == 1:
                    self.table[ord(symbol)] = i

    def __call__(self, text: str) -> np.ndarray:
        if self.table is not None:
            return self.table[np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)]
        return np.asarray(self.vocab.encode(text), dtype=np.int32)


class PieceData:
    def __init__(self, pairs: list[tuple[str, str]], src_vocab: Vocab, tgt_vocab: Vocab):
        enc_src, enc_tgt = TextEncoder(src_vocab), TextEncoder(tgt_vocab)
        self.src: list[np.ndarray] = []
        self.tgt: list[np.ndarray] = []
        self.pairs: list[tuple[str, str]] = []
        for franco, arabic in pairs:
            s, t = enc_src(franco), enc_tgt(arabic)
            if len(s) and len(t):
                self.src.append(s)
                self.tgt.append(t)
                self.pairs.append((franco, arabic))
        # +1 for the <s> / </s> added on the Arabic side
        self.lengths = np.array([max(len(s), len(t) + 1) for s, t in zip(self.src, self.tgt)], dtype=np.int64)

    @classmethod
    def from_file(cls, path: Path, src_vocab: Vocab, tgt_vocab: Vocab, limit: int | None = None) -> "PieceData":
        pairs = read_pieces(path)
        return cls(pairs[:limit] if limit else pairs, src_vocab, tgt_vocab)

    def __len__(self) -> int:
        return len(self.src)

    def batches(self, max_tokens: int, shuffle: bool = True, seed: int = 0, epoch: int = 0) -> list[list[int]]:
        """Lists of piece indices. Shuffled per epoch (fixed by seed + epoch), similar lengths together."""
        n = len(self)
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(n) if shuffle else np.arange(n)
        chunk = 50_000  # sort by length within chunks: similar lengths, but still random
        batches: list[list[int]] = []
        for start in range(0, n, chunk):
            part = order[start:start + chunk]
            part = part[np.argsort(self.lengths[part], kind="stable")]
            batch: list[int] = []
            longest = 0
            for i in part.tolist():
                length = int(self.lengths[i])
                if batch and max(longest, length) * (len(batch) + 1) > max_tokens:
                    batches.append(batch)
                    batch, longest = [], 0
                batch.append(i)
                longest = max(longest, length)
            if batch:
                batches.append(batch)
        if shuffle:
            rng.shuffle(batches)
        return batches

    def collate(self, idx: list[int], device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Padded tensors for one batch.

        src      Franco IDs                       (B, S)
        src_len  real lengths (kept on the CPU)   (B,)
        tgt_in   <s> + Arabic IDs                 (B, T)   what the decoder reads
        tgt_out  Arabic IDs + </s>                (B, T)   what it should write
        """
        src = [self.src[i] for i in idx]
        tgt = [self.tgt[i] for i in idx]
        b, s_len, t_len = len(idx), max(len(x) for x in src), max(len(x) for x in tgt) + 1
        src_t = torch.full((b, s_len), PAD, dtype=torch.long)
        tgt_in = torch.full((b, t_len), PAD, dtype=torch.long)
        tgt_out = torch.full((b, t_len), PAD, dtype=torch.long)
        for k, (s, t) in enumerate(zip(src, tgt)):
            src_t[k, :len(s)] = torch.from_numpy(s.astype(np.int64))
            tgt_in[k, 0] = BOS
            tgt_in[k, 1:len(t) + 1] = torch.from_numpy(t.astype(np.int64))
            tgt_out[k, :len(t)] = torch.from_numpy(t.astype(np.int64))
            tgt_out[k, len(t)] = EOS
        return {"src": src_t.to(device), "src_len": torch.tensor([len(x) for x in src]),
                "tgt_in": tgt_in.to(device), "tgt_out": tgt_out.to(device)}
