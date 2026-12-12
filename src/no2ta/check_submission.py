"""Check a submission file against the hidden test file before sending it.

    python -m no2ta.check_submission --input hidden_test.csv --submission submission.csv

Errors (exit code 1): the file can't be read, wrong columns, a different
number of rows, IDs missing / extra / repeated / in another order, an empty
answer for a document that has Franco text, or Latin % , ; ? left (the hidden
test writes them ٪ ، ؛ ؟, TA FAQ).
Warnings (worth a look, not fatal): Latin letters in the Arabic, and answers
much shorter or longer than their Franco (a cut-off or a loop).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

COLUMNS = ["ID", "Egyptian"]
LATIN = re.compile(r"[A-Za-z]")


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def check(input_path: Path, submission_path: Path) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    given = read(input_path)
    try:
        sub = read(submission_path)
    except Exception as e:  # noqa: BLE001 - any read failure is an error to report
        return [f"can't read {submission_path}: {e}"], []
    if list(sub.columns) != COLUMNS:
        return [f"columns are {list(sub.columns)}, expected {COLUMNS}"], []
    if len(sub) != len(given):
        errors.append(f"{len(sub):,} rows, but the input has {len(given):,}")
    if sub["ID"].duplicated().any():
        errors.append(f"repeated IDs: {sub['ID'][sub['ID'].duplicated()].head(5).tolist()}")
    missing = set(given["ID"]) - set(sub["ID"])
    extra = set(sub["ID"]) - set(given["ID"])
    if missing or extra:
        errors.append(f"IDs missing: {sorted(missing)[:5]} ({len(missing)}), extra: {sorted(extra)[:5]} ({len(extra)})")
    elif len(sub) == len(given) and not (sub["ID"].values == given["ID"].values).all():
        errors.append("same IDs, but not in the input's order")
    if not errors:
        franco = given["Franco"].str.strip()
        empty = sub["Egyptian"].str.strip().eq("") & franco.ne("")
        if empty.any():
            errors.append(f"{empty.sum()} empty answers for documents with Franco, e.g. IDs {sub['ID'][empty].head(5).tolist()}")
        text = "".join(sub["Egyptian"])
        left = {c: text.count(c) for c in "%,;?" if text.count(c)}
        if left:
            errors.append(f"Latin punctuation left in the Arabic: {left}")
        latin = sub["Egyptian"].str.count(LATIN.pattern)
        if latin.sum():
            warnings.append(f"{latin.sum():,} Latin letters in {int((latin > 0).sum())} answers, e.g. IDs "
                            f"{sub['ID'][latin > 0].head(5).tolist()}")
        ratio = sub["Egyptian"].str.len() / franco.str.len().where(franco.ne(""))
        odd = (ratio < 0.5) | (ratio > 1.2)   # clean documents: Arabic is 0.75-0.97x the Franco
        if odd.any():
            warnings.append(f"{int(odd.sum())} answers much shorter or longer than their Franco "
                            f"(cut off or looping?), e.g. IDs {sub['ID'][odd].head(5).tolist()}")
    return errors, warnings


def main() -> None:
    ap = argparse.ArgumentParser(description="Check a submission file before sending it.")
    ap.add_argument("--input", type=Path, required=True, help="the hidden test CSV (ID, Franco)")
    ap.add_argument("--submission", type=Path, required=True, help="our CSV (ID, Egyptian)")
    args = ap.parse_args()
    errors, warnings = check(args.input, args.submission)
    for w in warnings:
        print("WARNING:", w)
    for e in errors:
        print("ERROR:", e)
    print("FAILED" if errors else f"OK: {len(read(args.submission)):,} answers, ready to send")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
