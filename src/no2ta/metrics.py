"""Scores for No2ta: CER, WER and exact match on whole documents.

All scores are corpus-level: edits are added up over all documents and
divided by the total length of the references, so a long document counts
more than a short one.

    CER = total character edits / total reference characters
    WER = total word edits / total reference words
    exact match = share of documents that are identical to the reference

An "edit" is one inserted, deleted or substituted character (or word): the
Levenshtein distance. Spaces, new lines and punctuation are characters too.
Scores are computed on the text exactly as given. The answer key is the
test-like version of dev or test (test_like/*.csv: Arabic digits, no
emojis, no English words), because that is how the hidden test looks.

Command line (prediction file: a CSV with ID and Egyptian columns):
    python -m no2ta.metrics --pred preds.csv
    python -m no2ta.metrics --pred preds.csv --ref data/processed/test_like/test_internal.csv --worst 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Hashable, Sequence

import pandas as pd

try:  # fast C++ implementation (a project dependency)
    from rapidfuzz.distance import Levenshtein as _rapidfuzz_lev
except ImportError:  # pragma: no cover - only on machines without rapidfuzz
    _rapidfuzz_lev = None

DEFAULT_REF = Path(__file__).resolve().parents[2] / "data" / "processed" / "test_like" / "dev.csv"


def _bitparallel_distance(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Levenshtein distance with the bit-parallel algorithm (Myers 1999, Hyyrö 2001).

    Exact, and fast enough in pure Python for whole documents; used only
    when rapidfuzz is not installed.
    """
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    m = len(b)
    peq: dict = {}
    for i, item in enumerate(b):
        peq[item] = peq.get(item, 0) | (1 << i)
    mask, last = (1 << m) - 1, 1 << (m - 1)
    pv, mv, dist = mask, 0, m
    for item in a:
        eq = peq.get(item, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & last:
            dist += 1
        elif mh & last:
            dist -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return dist


def edit_distance(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Fewest insertions, deletions and substitutions turning a into b.

    Works on strings (characters) and on lists of words.
    """
    if _rapidfuzz_lev is not None:
        return _rapidfuzz_lev.distance(a, b)
    return _bitparallel_distance(a, b)


def _check(references: Sequence[str], predictions: Sequence[str]) -> None:
    if len(references) != len(predictions):
        raise ValueError(f"{len(references)} references but {len(predictions)} predictions")


def score(references: Sequence[str], predictions: Sequence[str]) -> dict:
    """All scores at once, plus the counts behind them and each document's CER."""
    _check(references, predictions)
    char_edits = word_edits = ref_chars = ref_words = exact = 0
    doc_cer = []
    for ref, pred in zip(references, predictions):
        edits = edit_distance(ref, pred)
        char_edits += edits
        ref_chars += len(ref)
        doc_cer.append(edits / max(len(ref), 1))
        ref_tokens = ref.split()
        word_edits += edit_distance(ref_tokens, pred.split())
        ref_words += len(ref_tokens)
        exact += ref == pred
    n = len(references)
    return {
        "cer": char_edits / max(ref_chars, 1),
        "wer": word_edits / max(ref_words, 1),
        "exact_match": exact / max(n, 1),
        "documents": n,
        "char_edits": char_edits,
        "ref_chars": ref_chars,
        "word_edits": word_edits,
        "ref_words": ref_words,
        "doc_cer": doc_cer,
    }


def cer(references: Sequence[str], predictions: Sequence[str]) -> float:
    return score(references, predictions)["cer"]


def wer(references: Sequence[str], predictions: Sequence[str]) -> float:
    return score(references, predictions)["wer"]


def exact_match(references: Sequence[str], predictions: Sequence[str]) -> float:
    _check(references, predictions)
    return sum(r == p for r, p in zip(references, predictions)) / max(len(references), 1)


def score_files(pred_path: Path, ref_path: Path = DEFAULT_REF, column: str = "Egyptian") -> tuple[dict, pd.DataFrame]:
    """Score a prediction CSV against an answer-key CSV, matching rows by ID."""
    read = dict(dtype={"ID": int, column: str}, keep_default_na=False)
    ref = pd.read_csv(ref_path, usecols=["ID", "Egyptian"], **{**read, "dtype": {"ID": int, "Egyptian": str}})
    pred = pd.read_csv(pred_path, usecols=["ID", column], **read)
    if pred["ID"].duplicated().any():
        raise ValueError(f"{pred_path}: repeated IDs")
    missing = sorted(set(ref["ID"]) - set(pred["ID"]))
    extra = sorted(set(pred["ID"]) - set(ref["ID"]))
    if missing or extra:
        raise ValueError(f"{pred_path}: {len(missing)} IDs missing (e.g. {missing[:3]}), "
                         f"{len(extra)} unknown IDs (e.g. {extra[:3]})")
    merged = ref.merge(pred.rename(columns={column: "prediction"}), on="ID")
    result = score(list(merged["Egyptian"]), list(merged["prediction"]))
    merged["cer"] = result["doc_cer"]
    return result, merged


def main() -> None:
    ap = argparse.ArgumentParser(description="Score predictions: CER, WER and exact match.")
    ap.add_argument("--pred", type=Path, required=True, help="CSV with ID and Egyptian (the predicted Arabic)")
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF, help="answer key CSV (default: test_like/dev.csv)")
    ap.add_argument("--column", default="Egyptian", help="prediction column name (default: Egyptian)")
    ap.add_argument("--worst", type=int, default=0, help="also list the N documents with the highest CER")
    ap.add_argument("--json", type=Path, help="also save the scores to this JSON file")
    args = ap.parse_args()

    result, merged = score_files(args.pred, args.ref, args.column)
    print(f"documents: {result['documents']:,}")
    print(f"CER:   {result['cer']:.4%}   ({result['char_edits']:,} edits / {result['ref_chars']:,} characters)")
    print(f"WER:   {result['wer']:.4%}   ({result['word_edits']:,} edits / {result['ref_words']:,} words)")
    print(f"exact match: {result['exact_match']:.2%}")
    if args.worst:
        print(f"\nworst {args.worst} documents by CER:")
        for row in merged.sort_values("cer", ascending=False).head(args.worst).itertuples():
            print(f"  ID {row.ID}: CER {row.cer:.2%}")
    if args.json:
        summary = {k: v for k, v in result.items() if k != "doc_cer"}
        args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
