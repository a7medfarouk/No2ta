"""Word-lookup baseline (M1): each Franco word becomes the Arabic word it was
most often paired with in training.

Franco writes some small words apart that Arabic attaches to the next word
("el ra2m" -> "الرقم", "w el beit" -> "والبيت"), so those prefix words are
first glued to the following word. The lookup is then built from training
pieces whose Franco and Arabic have the same number of words, pairing words
by position. Punctuation at the edges of a word is
handled separately (a Franco "?" becomes whatever Arabic mark it was most
often paired with, usually "؟"). Unknown words are copied unchanged, except
plain numbers, which are written in Arabic digits.

Simple on purpose: it's a safety-net submission and a reference point for
the neural models, not a contender.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from no2ta.normalize import to_arabic_digits

_EDGES = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)
# Franco words that Arabic writes attached to the next word: el (ال), w (و),
# b (ب), l (ل) and their combinations, in their common spellings.
PREFIXES = {"el", "il", "al", "l", "le", "lel", "w", "we", "wa", "wel", "b", "be", "bel"}
_PLAIN_NUMBER = re.compile(r"^\d+(?:[.,]\d+)*$")


def split_edges(token: str) -> tuple[str, str, str]:
    """'(ezayak?' -> ('(', 'ezayak', '?'). Apostrophes inside Franco words stay (3'ala)."""
    lead, core, trail = _EDGES.match(token).groups()
    if not core:  # the token is only punctuation
        return "", token, ""
    return lead, core, trail


def _key(core: str) -> str:
    return core.lower()


def group_tokens(tokens: list[str]) -> list[str]:
    """Glue prefix words to the next word: ['w', 'el', 'beit'] -> ['w el beit']."""
    groups, pending = [], []
    for token in tokens:
        pending.append(token)
        if token.lower() not in PREFIXES:
            groups.append(" ".join(pending))
            pending = []
    if pending:
        groups.append(" ".join(pending))
    return groups


class WordLookup:
    def __init__(self, words: dict[str, str] | None = None, marks: dict[str, str] | None = None):
        self.words = words or {}   # Franco word (lowercase) -> Arabic word
        self.marks = marks or {}   # Franco punctuation run -> Arabic punctuation run

    @classmethod
    def build(cls, pieces: Iterable[tuple[str, str]], min_count: int = 1) -> "WordLookup":
        word_counts: dict[str, Counter] = defaultdict(Counter)
        mark_counts: dict[str, Counter] = defaultdict(Counter)
        for franco, arabic in pieces:
            f_tokens, a_tokens = group_tokens(franco.split()), arabic.split()
            if len(f_tokens) != len(a_tokens):
                continue
            for f_tok, a_tok in zip(f_tokens, a_tokens):
                f_lead, f_core, f_trail = split_edges(f_tok)
                a_lead, a_core, a_trail = split_edges(a_tok)
                word_counts[_key(f_core)][a_core] += 1
                for f_mark, a_mark in ((f_lead, a_lead), (f_trail, a_trail)):
                    if f_mark:
                        mark_counts[f_mark][a_mark] += 1
        words = {}
        for f_word, counts in word_counts.items():
            a_word, n = counts.most_common(1)[0]
            if n >= min_count:
                words[f_word] = a_word
        marks = {f: counts.most_common(1)[0][0] for f, counts in mark_counts.items()}
        return cls(words, marks)

    def translate_word(self, token: str) -> tuple[str, bool]:
        """Translate one Franco token or prefix group. Returns (arabic, known)."""
        lead, core, trail = split_edges(token)
        known = _key(core) in self.words
        if known:
            out = self.words[_key(core)]
        elif " " in core:  # an unseen group: first prefix word + the rest, attached
            first, rest = core.split(" ", 1)
            head, _ = self.translate_word(first)
            tail, known = self.translate_word(rest)
            out = head + tail
        elif _PLAIN_NUMBER.match(core):
            out, known = to_arabic_digits(core), True
        else:
            out = core  # unknown: copied unchanged
        return self.marks.get(lead, lead) + out + self.marks.get(trail, trail), known

    def translate(self, pieces: list[str]) -> list[str]:
        """Translate a list of Franco pieces (the interface every model offers)."""
        return [" ".join(self.translate_word(g)[0] for g in group_tokens(piece.split())) for piece in pieces]

    def unknown_share(self, pieces: Iterable[str]) -> float:
        known = total = 0
        for piece in pieces:
            for group in group_tokens(piece.split()):
                total += 1
                known += self.translate_word(group)[1]
        return 1 - known / max(total, 1)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"words": self.words, "marks": self.marks}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "WordLookup":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["words"], data["marks"])
