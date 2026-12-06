"""Turn text into ID numbers and back.

CharVocab: one ID per character (Franco or Arabic), used by every model.
WordVocab: one ID per Franco word, only for the word-embedding experiment (R3).

Special IDs, the same in every vocabulary:
    0 <pad>  fills short pieces up to the batch length
    1 <s>    "start writing" (fed to the decoder first)
    2 </s>   "stop" (the decoder writes it when the Arabic is finished)
    3 <unk>  any character or word too rare to keep
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]

# Words for R3: lowercase, punctuation as its own token, apostrophes kept inside (3'ala).
_WORD = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")


def word_tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class Vocab:
    """A list of symbols; a symbol's position in the list is its ID."""

    def __init__(self, symbols: list[str]):
        self.symbols = list(symbols)
        self.index = {s: i for i, s in enumerate(self.symbols)}

    def __len__(self) -> int:
        return len(self.symbols)

    @classmethod
    def from_counts(cls, counts: Counter, min_count: int = 1, max_size: int | None = None):
        kept = [s for s, n in counts.most_common(max_size) if n >= min_count and s not in SPECIALS]
        return cls(SPECIALS + sorted(kept))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"kind": type(self).__name__, "symbols": self.symbols},
                                         ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "Vocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return {"CharVocab": CharVocab, "WordVocab": WordVocab}[data["kind"]](data["symbols"])

    def to_dict(self) -> dict:
        return {"kind": type(self).__name__, "symbols": self.symbols}

    @staticmethod
    def from_dict(data: dict) -> "Vocab":
        return {"CharVocab": CharVocab, "WordVocab": WordVocab}[data["kind"]](data["symbols"])


class CharVocab(Vocab):
    @classmethod
    def build(cls, texts: Iterable[str], min_count: int = 20) -> "CharVocab":
        counts = Counter()
        for text in texts:
            counts.update(text)
        return cls.from_counts(counts, min_count)

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [self.index.get(ch, UNK) for ch in text]
        return ([BOS] if bos else []) + ids + ([EOS] if eos else [])

    def decode(self, ids: Iterable[int]) -> str:
        """IDs -> text, stopping at </s> and skipping <pad>, <s> and <unk>."""
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i > UNK:
                out.append(self.symbols[i])
        return "".join(out)


class WordVocab(Vocab):
    @classmethod
    def build(cls, texts: Iterable[str], max_size: int = 50_000, min_count: int = 2) -> "WordVocab":
        counts = Counter()
        for text in texts:
            counts.update(word_tokens(text))
        return cls.from_counts(counts, min_count, max_size)

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [self.index.get(w, UNK) for w in word_tokens(text)]
        return ([BOS] if bos else []) + ids + ([EOS] if eos else [])

    def unknown_share(self, texts: Iterable[str]) -> float:
        known = total = 0
        for text in texts:
            for w in word_tokens(text):
                total += 1
                known += w in self.index
        return 1 - known / max(total, 1)
