"""Error analysis: where do each model's character errors come from?

For every document the prediction is lined up with the answer key letter by
letter (the same Levenshtein edits CER counts), and every edit is put into
one category:

    missing text  part of a run of 10+ reference characters deleted in a row
                  (a chunk of text the output doesn't have)
    extra text   part of a run of 10+ characters inserted in a row (e.g. a loop)
    space        a space inserted, deleted or replaced (a word split or joined)
    line break   a new line inserted, deleted or replaced
    alef/hamza   any edit involving ء أ إ آ ؤ ئ (e.g. أ written as ا)
    ya/alef maqsura   ي swapped with ى
    ta marbuta   ة swapped with ه
    vowel letters  ا و ي ى added, dropped or swapped for each other
                 (Franco writes vowels freely or leaves them out)
    digits       any edit involving a digit
    diacritics   any edit involving tashkeel (fatha, damma, shadda, ...)
    punctuation  any edit involving punctuation or a symbol
    other: wrong letter / missing letter / extra letter   every other edit,
                 split by kind (substitution / deletion / insertion)

The first matching category wins, in this order. The category counts add up
exactly to the CER edit count (checked for every run).

Also reported per model: CER by document length (quarters of the answer
key), the share of all errors made in the worst 5% of documents, and the
documents whose output is much longer or shorter than the Franco (the
submission checker's loop/cut-off rule).

Outputs:
    results/error_analysis.csv     one row per model (numbers only, safe for git)
    results/error_confusions.csv   the most common character confusions per model
    predictions/error_examples_<run>.txt   most common wrong words and worst
        document IDs (dataset text: predictions/ is gitignored)

Command line (default: the 9 dev prediction files in predictions/):
    python -m no2ta.error_analysis
    python -m no2ta.error_analysis --pred ensemble=predictions/dev_ensemble.csv --ref data/processed/test_like/dev.csv
"""

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

from no2ta.metrics import DEFAULT_REF, score_files

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "predictions"
RESULTS = ROOT / "results"

# name -> dev prediction file, weakest to strongest (all with the punctuation rule applied)
DEFAULT_RUNS = {
    "lookup": PRED / "dev_lookup_v2.csv",
    "lstm_word": PRED / "dev_lstm_word_v2.csv",
    "lstm_onehot": PRED / "dev_lstm_onehot_v2.csv",
    "lstm_char": PRED / "dev_lstm_char_v2.csv",
    "tf_small": PRED / "dev_tf_small_v2.csv",
    "lstm_char_full": PRED / "dev_lstm_char_full_v2.csv",
    "model2_avg4": PRED / "dev_model2_avg4.csv",
    "model1_avg2": PRED / "dev_model1_avg2.csv",
    "ensemble": PRED / "dev_ensemble.csv",
}

CATEGORIES = ["missing text", "extra text", "space", "line break", "alef/hamza", "ya/alef maqsura",
              "ta marbuta", "vowel letters", "digits", "diacritics", "punctuation",
              "other: wrong letter", "other: missing letter", "other: extra letter"]
HAMZA = set("ءأإآؤئ")
VOWELS = set("اويى")
CHUNK = 10   # a run of at least this many deletions (insertions) in a row = missing (extra) text
TASHKEEL = {chr(c) for c in range(0x064B, 0x0653)} | {"ٰ"}
LOOP_LOW, LOOP_HIGH = 0.5, 1.2   # output/Franco length outside this = cut off or looping (as check_submission)


def category(ref_char: str | None, pred_char: str | None) -> str:
    """The category of one edit: ref_char -> pred_char (None = nothing, i.e. an insertion or deletion)."""
    chars = {c for c in (ref_char, pred_char) if c is not None}
    if " " in chars:
        return "space"
    if "\n" in chars or "\r" in chars:
        return "line break"
    if chars & HAMZA:   # also covers ا <-> أ/إ/آ, و <-> ؤ, ي <-> ئ
        return "alef/hamza"
    if chars == {"ي", "ى"}:
        return "ya/alef maqsura"
    if chars == {"ة", "ه"}:
        return "ta marbuta"
    if chars <= VOWELS:
        return "vowel letters"
    if any(c.isdigit() for c in chars):
        return "digits"
    if chars & TASHKEEL:
        return "diacritics"
    if any(unicodedata.category(c)[0] in "PS" for c in chars):
        return "punctuation"
    if ref_char is None:
        return "other: extra letter"
    if pred_char is None:
        return "other: missing letter"
    return "other: wrong letter"


def char_edits(ref: str, pred: str) -> list[tuple[str | None, str | None]]:
    """The minimal edits turning ref into pred, as (ref_char, pred_char) pairs."""
    out = []
    for op in Levenshtein.editops(ref, pred):
        if op.tag == "replace":
            out.append((ref[op.src_pos], pred[op.dest_pos]))
        elif op.tag == "delete":
            out.append((ref[op.src_pos], None))
        else:  # insert
            out.append((None, pred[op.dest_pos]))
    return out


def categorise(ref: str, pred: str) -> list[tuple[str, str | None, str | None]]:
    """Every edit turning ref into pred as (category, ref_char, pred_char). Edits in a run of
    CHUNK+ deletions (insertions) in a row are missing (extra) text; the rest go by category()."""
    ops = Levenshtein.editops(ref, pred)
    chunk = [False] * len(ops)
    i = 0
    while i < len(ops):
        j = i
        if ops[i].tag in ("delete", "insert"):   # extend the run of the same kind, side by side
            step = (1, 0) if ops[i].tag == "delete" else (0, 1)
            while (j + 1 < len(ops) and ops[j + 1].tag == ops[i].tag
                   and ops[j + 1].src_pos == ops[j].src_pos + step[0]
                   and ops[j + 1].dest_pos == ops[j].dest_pos + step[1]):
                j += 1
            if j - i + 1 >= CHUNK:
                chunk[i:j + 1] = [True] * (j - i + 1)
        i = j + 1
    out = []
    for op, in_chunk in zip(ops, chunk):
        a = ref[op.src_pos] if op.tag != "insert" else None
        b = pred[op.dest_pos] if op.tag != "delete" else None
        if in_chunk:
            out.append(("missing text" if op.tag == "delete" else "extra text", a, b))
        else:
            out.append((category(a, b), a, b))
    return out


def word_confusions(ref: str, pred: str) -> list[tuple[str, str]]:
    """Reference words replaced by another word in the prediction."""
    r, p = ref.split(), pred.split()
    return [(r[op.src_pos], p[op.dest_pos]) for op in Levenshtein.editops(r, p) if op.tag == "replace"]


def show(c: str | None) -> str:
    return {None: "∅", " ": "␣", "\n": "⏎", "\r": "␍"}.get(c, c)


def analyse(name: str, pred_path: Path, ref_path: Path, franco: pd.Series, length_edges: list[int]) -> tuple[dict, Counter, Counter, list]:
    result, merged = score_files(pred_path, ref_path)
    cats, pairs, words = Counter(), Counter(), Counter()
    doc_edits = []
    for ref, pred in zip(merged["Egyptian"], merged["prediction"]):
        edits = categorise(ref, pred)
        doc_edits.append(len(edits))
        for cat, a, b in edits:
            cats[cat] += 1
            if not cat.endswith(" text"):   # single-letter confusions only
                pairs[(show(a), show(b))] += 1
        words.update(word_confusions(ref, pred))
    total = sum(doc_edits)
    if total != result["char_edits"]:
        raise RuntimeError(f"{name}: categorised {total:,} edits but CER counts {result['char_edits']:,}")

    merged["edits"] = doc_edits
    merged["ref_len"] = merged["Egyptian"].str.len()
    row = {"run": name, "documents": result["documents"], "char_edits": total,
           "cer_pct": round(100 * result["cer"], 4), "wer_pct": round(100 * result["wer"], 4)}
    for c in CATEGORIES:
        row[f"{c} %"] = round(100 * cats[c] / max(total, 1), 2)

    # CER by document length (same length quarters for every model)
    bucket = pd.cut(merged["ref_len"], bins=length_edges, labels=False, include_lowest=True)
    for q in range(4):
        part = merged[bucket == q]
        row[f"cer_len_q{q + 1}_pct"] = round(100 * part["edits"].sum() / max(part["ref_len"].sum(), 1), 4)

    # concentration: share of all edits in the worst 5% of documents (by CER)
    worst = merged.sort_values("cer", ascending=False).head(max(1, round(0.05 * len(merged))))
    row["worst5pct_docs_share_of_edits_pct"] = round(100 * worst["edits"].sum() / max(total, 1), 2)

    # loops / cut-offs: output length far from the Franco length
    f_len = merged["ID"].map(franco).str.len()
    ratio = merged["prediction"].str.len() / f_len.where(f_len > 0)
    long_, short = ratio > LOOP_HIGH, ratio < LOOP_LOW
    row["too_long_docs"] = int(long_.sum())
    row["too_short_docs"] = int(short.sum())
    row["too_long_share_of_edits_pct"] = round(100 * merged.loc[long_, "edits"].sum() / max(total, 1), 2)

    worst_ids = list(worst["ID"].head(20))
    return row, pairs, words, worst_ids


def save_by_run(path: Path, new: pd.DataFrame) -> None:
    """Write results, keeping the rows of runs not analysed this time.

    Rows of a run analysed again are replaced; new runs are added at the end.
    Existing rows are read as text, so they are written back unchanged.
    """
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        old = old[~old["run"].isin(set(new["run"]))]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Error analysis of dev predictions.")
    ap.add_argument("--pred", action="append", help="name=path to a prediction CSV (repeatable; default: the 9 dev runs)")
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF, help="answer key (default: test_like/dev.csv)")
    ap.add_argument("--top", type=int, default=15, help="confusions per model in error_confusions.csv")
    args = ap.parse_args()

    runs = dict(p.split("=", 1) for p in args.pred) if args.pred else DEFAULT_RUNS
    key = pd.read_csv(args.ref, dtype={"ID": int, "Franco": str, "Egyptian": str}, keep_default_na=False)
    franco = key.set_index("ID")["Franco"]
    lengths = key["Egyptian"].str.len()
    edges = [0, *(int(lengths.quantile(q)) for q in (0.25, 0.5, 0.75)), int(lengths.max())]

    RESULTS.mkdir(exist_ok=True)
    rows, confusion_rows = [], []
    for name, path in runs.items():
        row, pairs, words, worst_ids = analyse(name, Path(path), args.ref, franco, edges)
        rows.append(row)
        for (a, b), n in pairs.most_common(args.top):
            confusion_rows.append({"run": name, "reference": a, "prediction": b, "count": n,
                                   "share_of_edits_pct": round(100 * n / row["char_edits"], 2)})
        with open(PRED / f"error_examples_{name}.txt", "w", encoding="utf-8") as f:
            f.write(f"{name}: most common wrong words (reference -> prediction: count)\n")
            for (r, p), n in words.most_common(100):
                f.write(f"{r} -> {p}: {n}\n")
            f.write(f"\nworst documents by CER (IDs): {worst_ids}\n")
        print(f"{name:15s} CER {row['cer_pct']:.4f}%  " +
              "  ".join(f"{c.replace('other: ', '')} {row[f'{c} %']:.1f}" for c in CATEGORIES))

    save_by_run(RESULTS / "error_analysis.csv", pd.DataFrame(rows))
    save_by_run(RESULTS / "error_confusions.csv", pd.DataFrame(
        confusion_rows, columns=["run", "reference", "prediction", "count", "share_of_edits_pct"]))
    print(f"length quarters (reference characters): {edges}")
    print(f"-> {RESULTS / 'error_analysis.csv'}, {RESULTS / 'error_confusions.csv'}, {PRED}/error_examples_*.txt")


if __name__ == "__main__":
    main()
