"""Cutting documents into short pieces, and gluing predictions back together.

Training (both sides, already normalized):
  1. Document: Franco and Arabic must have the same number of non-blank
     lines, otherwise the whole document is skipped (we can't tell which
     line pairs with which).
  2. Long Franco documents (> 4000 chars) that don't end cleanly were often
     cut off mid-sentence while the Arabic is complete, so their last line
     pair is dropped.
  3. Line: if both sides have the same number of sentences, the line is cut
     into sentence pairs; otherwise the whole line is kept as one piece.
  4. Piece: the special-case rules (special.py, from the TA notes) drop it
     or fix it (English words removed, Arabic-Indic digits).
  5. Piece: dropped if either side is longer than MAX_LEN, or if the
     Arabic/Franco length ratio is outside RATIO_RANGE (likely a bad pair).

Prediction (Franco only):
  cut_for_prediction() cuts a document into sentence pieces (long ones are
  split at a comma or space) and remembers the exact text between pieces
  (space, nothing, newline, blank line). glue() puts the translated pieces
  back together with those same separators.

Numbers measured on a 5% sample of the dataset (27,148 documents):
  - 99.7% of pieces fit in MAX_LEN = 384
  - Arabic/Franco ratio: 1st-99th percentile 0.70-1.07, median 0.83
  - only ~1% of lines have different sentence counts on the two sides
"""

from __future__ import annotations

import re
from collections import Counter

from no2ta.special import apply_rules

MAX_LEN = 384             # max characters per piece, on either side
RATIO_RANGE = (0.5, 1.5)  # allowed Arabic/Franco length ratio for training pieces
CUTOFF_DOC_LEN = 4000     # Franco documents longer than this are often cut off

# A sentence ends at . ! ? ؟ or … followed by a space.
_SENT_END = re.compile(r"(?<=[.!?؟…])( +)")
# A document "ends cleanly" if its last character closes a sentence or quote.
CLEAN_END = re.compile(r"[.!?؟…:\")»]\s*$")


def nonblank_lines(text: str) -> list[str]:
    return [line for line in text.split("\n") if line.strip()]


def sentences(line: str) -> list[str]:
    """Cut one line into sentences (separating spaces are dropped)."""
    return [part for part in _SENT_END.split(line)[::2] if part.strip()]


# --------------------------------------------------------------- training ---

def cut_training_pair(franco: str, arabic: str) -> tuple[list[tuple[str, str]], dict]:
    """Cut one normalized (Franco, Arabic) document into aligned pieces.

    Returns (pieces, info). info["status"] is "ok", "empty" or
    "line_mismatch"; the other keys count what was dropped or how lines
    were cut, so split.py can report them.
    """
    info = {"status": "ok", "truncated": 0, "too_long": 0, "bad_ratio": 0,
            "lines_split": 0, "lines_whole": 0,
            "kinds": [],         # per kept piece: "split", "single" or "whole" line
            "dropped": [],       # (reason, franco, arabic) for every dropped piece
            "special": Counter(),  # special-case drops, by reason
            "fixes": Counter()}    # special-case fixes, by kind
    f_lines, a_lines = nonblank_lines(franco), nonblank_lines(arabic)
    if not f_lines or not a_lines:
        info["status"] = "empty"
        return [], info
    if len(f_lines) != len(a_lines):
        info["status"] = "line_mismatch"
        return [], info
    if len(franco) > CUTOFF_DOC_LEN and not CLEAN_END.search(franco):
        info["dropped"].append(("truncated", f_lines[-1], a_lines[-1]))
        f_lines, a_lines = f_lines[:-1], a_lines[:-1]
        info["truncated"] = 1

    pieces = []
    for f_line, a_line in zip(f_lines, a_lines):
        f_sents, a_sents = sentences(f_line), sentences(a_line)
        if len(f_sents) == len(a_sents):
            pairs = list(zip(f_sents, a_sents))
            kind = "split" if len(pairs) > 1 else "single"
            info["lines_split"] += kind == "split"
        else:
            pairs = [(f_line, a_line)]
            kind = "whole"
            info["lines_whole"] += 1
        for f_orig, a_orig in pairs:
            f, a, reason, fixes = apply_rules(f_orig, a_orig)
            if reason:
                info["special"][reason] += 1
                info["dropped"].append((reason, f_orig, a_orig))
                continue
            info["fixes"].update(fixes)
            if len(f) > MAX_LEN or len(a) > MAX_LEN:
                info["too_long"] += 1
                info["dropped"].append(("too_long", f, a))
            elif not RATIO_RANGE[0] <= len(a) / len(f) <= RATIO_RANGE[1]:
                info["bad_ratio"] += 1
                info["dropped"].append(("bad_ratio", f, a))
            else:
                pieces.append((f, a))
                info["kinds"].append(kind)
    return pieces, info


# ------------------------------------------------------------- prediction ---

def _balanced_cut(text: str, max_len: int) -> tuple[str, str, str]:
    """One cut for balanced splitting: (part, separator, rest), aiming at an equal share.

    The text needs k = ceil(len / max_len) parts; the cut aims at len / k. It takes the
    ", " closest to that point (within a quarter of it), else the closest space, else a
    hard cut; never making a part longer than max_len.
    """
    k = -(-len(text) // max_len)
    target = len(text) / k
    commas = [i for i in range(len(text)) if text.startswith(", ", i) and i + 1 <= max_len
              and abs(i + 1 - target) <= target / 4]
    if commas:
        cut = min(commas, key=lambda i: abs(i + 1 - target))
        return text[:cut + 1], " ", text[cut + 2:]
    spaces = [i for i in range(1, min(len(text), max_len + 1)) if text[i] == " "]
    if spaces:
        cut = min(spaces, key=lambda i: abs(i - target))
        return text[:cut], " ", text[cut + 1:]
    cut = int(target)
    return text[:cut], "", text[cut:]


def split_long(text: str, max_len: int = MAX_LEN, balanced: bool = False) -> list[tuple[str, str]]:
    """Split text longer than max_len into (part, separator) pairs.

    Default (greedy): cuts after the last ", " before max_len (if it's past the
    middle), otherwise at the last space, otherwise hard at max_len.
    balanced=True: as few parts as needed, of about equal length (see _balanced_cut),
    so a long sentence never leaves a tiny last fragment.
    """
    parts = []
    if balanced:
        while len(text) > max_len:
            part, sep, text = _balanced_cut(text, max_len)
            parts.append((part, sep))
        parts.append((text, ""))
        return parts
    while len(text) > max_len:
        cut = text.rfind(", ", 0, max_len)
        if cut >= max_len // 2:
            parts.append((text[:cut + 1], " "))
            text = text[cut + 2:]
            continue
        cut = text.rfind(" ", 0, max_len)
        if cut > 0:
            parts.append((text[:cut], " "))
            text = text[cut + 1:]
        else:
            parts.append((text[:max_len], ""))
            text = text[max_len:]
    parts.append((text, ""))
    return parts


def cut_for_prediction(franco_doc: str, max_len: int = MAX_LEN, balanced: bool = False) -> list[tuple[str, str]]:
    """Cut a normalized Franco document into (piece, separator_after) pairs.

    Joining every piece followed by its separator gives back the document
    exactly, so glue() can rebuild the layout around the translations.
    """
    out: list[tuple[str, str]] = []
    for line_and_gap in re.split(r"(?<=\n)(?=[^\n])", franco_doc):
        line = line_and_gap.rstrip("\n")
        gap = line_and_gap[len(line):]
        chunks = _SENT_END.split(line)          # sentence, spaces, sentence, ...
        for i in range(0, len(chunks), 2):
            sep = chunks[i + 1] if i + 1 < len(chunks) else gap
            parts = split_long(chunks[i], max_len, balanced)
            parts[-1] = (parts[-1][0], parts[-1][1] + sep)
            out.extend(p for p in parts if p[0] or p[1])
    return out


def glue(translated: list[str], separators: list[str], keep_blank_lines: bool = True) -> str:
    """Join translated pieces using the separators from cut_for_prediction().

    keep_blank_lines=False turns every blank-line gap into a single newline.
    """
    if not keep_blank_lines:
        separators = [re.sub(r"\n{2,}", "\n", s) for s in separators]
    return "".join(t + s for t, s in zip(translated, separators)).strip()


def read_pieces(path) -> list[tuple[str, str]]:
    """Read a pieces .tsv file (one "franco<TAB>arabic" per line, no header)."""
    with open(path, encoding="utf-8") as fh:
        return [tuple(line.rstrip("\n").split("\t")) for line in fh]
