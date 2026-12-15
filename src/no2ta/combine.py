"""Combine several systems' predictions by agreement (MBR system combination).

MBR = Minimum Bayes Risk: among the candidates, pick the one with the smallest
total edit distance to all the others (the "consensus" answer). That is the
candidate expected to have the lowest CER if the others are roughly right.

Per document, every candidate is cut at sentence ends (". ! ? ؟ …" followed by
spaces, or line breaks); cutting keeps every character, so gluing the parts
gives back the text exactly.
- All candidates have the same number of sentences: choose per sentence.
- Otherwise: choose per whole document.
On a tie the earlier file wins, so list the best system first.
A looping candidate is far from all the others, so it is never chosen.

    python -m no2ta.combine --pred ens.csv,m1.csv,m2.csv --output combined.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from no2ta.metrics import edit_distance

CUT = re.compile(r"[.!?؟…]+\s+|\n+")


def sentences(text: str) -> list[str]:
    """Cut after each sentence end (keeping the spaces with it) and after line breaks."""
    parts, start = [], 0
    for m in CUT.finditer(text):
        parts.append(text[start:m.end()])
        start = m.end()
    parts.append(text[start:])
    return parts


def consensus(cands: list[str]) -> int:
    """Index of the candidate with the smallest total edit distance to the others (first on a tie)."""
    totals = [sum(edit_distance(a, b) for b in cands) for a in cands]
    return totals.index(min(totals))


def combine_doc(cands: list[str]) -> tuple[str, bool]:
    """The combined text, and whether it was chosen per sentence (True) or per document (False)."""
    split = [sentences(c) for c in cands]
    if len({len(s) for s in split}) == 1:
        return "".join(parts[consensus(list(parts))] for parts in zip(*split)), True
    return cands[consensus(cands)], False


def main() -> None:
    ap = argparse.ArgumentParser(description="Combine prediction files by agreement (MBR).")
    ap.add_argument("--pred", required=True, help="prediction CSVs (ID, Egyptian) joined by commas; best system first")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    paths = args.pred.split(",")
    if len(paths) < 3:
        raise SystemExit("need at least 3 files (with 2, every tie keeps the first)")
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig") for p in paths]
    ids = frames[0]["ID"].tolist()
    texts = []
    for p, f in zip(paths, frames):
        if sorted(f["ID"]) != sorted(ids):
            raise SystemExit(f"{p}: IDs differ from {paths[0]}")
        texts.append(dict(zip(f["ID"], f["Egyptian"])))

    out, per_sentence, changed = [], 0, 0
    for i in ids:
        cands = [t[i] for t in texts]
        text, by_sentence = combine_doc(cands)
        out.append(text)
        per_sentence += by_sentence
        changed += text != cands[0]
    pd.DataFrame({"ID": ids, "Egyptian": out}).to_csv(args.output, index=False)
    print(f"{len(ids):,} documents: {per_sentence:,} chosen per sentence, {len(ids) - per_sentence:,} per document; "
          f"{changed:,} differ from the first file -> {args.output}")


if __name__ == "__main__":
    main()
