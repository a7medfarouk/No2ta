"""Check the files made by `python -m no2ta.split` before anyone trains on them.

    python scripts/check_split.py            # checks data/processed
    python scripts/check_split.py --out DIR

Prints PASS / FAIL / INFO lines and exits with code 1 if anything failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from no2ta.normalize import normalize_arabic, normalize_franco  # noqa: E402
from no2ta.pieces import MAX_LEN, RATIO_RANGE, cut_for_prediction, glue  # noqa: E402
from no2ta.normalize import EMOJI  # noqa: E402
from no2ta.special import ARABIC_LETTER, OTHER_SCRIPT  # noqa: E402
from no2ta.split import N_DEV, N_DEVMINI, N_TEST, PIECES, RAW_DOCS, N_SLICES, SLICES, SMALL_SHARE, TEST_LIKE, _text_hash  # noqa: E402

failed = 0


def check(ok: bool, message: str) -> None:
    global failed
    failed += not ok
    print(("PASS  " if ok else "FAIL  ") + message)


def info(message: str) -> None:
    print("INFO  " + message)


LATIN = re.compile(r"[A-Za-z]")
WESTERN_DIGIT = re.compile(r"[0-9]")


def test_like_problems(franco: str, arabic: str) -> list[str]:
    """What would not be allowed in the hidden test (TA notes)."""
    problems = []
    if ARABIC_LETTER.search(franco):
        problems.append("Arabic letters in the Franco")
    if LATIN.search(arabic):
        problems.append("English letters in the Arabic")
    if WESTERN_DIGIT.search(arabic):
        problems.append("Western digits in the Arabic")
    if EMOJI.search(franco) or EMOJI.search(arabic):
        problems.append("emojis")
    if OTHER_SCRIPT.search(franco) or OTHER_SCRIPT.search(arabic):
        problems.append("other scripts")
    return problems


def check_pieces_file(path: Path) -> int:
    """Every line: one tab, both sides non-empty, length and ratio limits, and test-like content."""
    n = bad = 0
    content = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            n += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 2 or not fields[0] or not fields[1]:
                bad += 1
                continue
            f, a = fields
            if len(f) > MAX_LEN or len(a) > MAX_LEN or not RATIO_RANGE[0] <= len(a) / len(f) <= RATIO_RANGE[1]:
                bad += 1
            for problem in test_like_problems(f, a):
                content[problem] = content.get(problem, 0) + 1
    name = f"{path.parent.name}/{path.name}"
    check(bad == 0 and n > 0, f"{name}: {n:,} pieces, {bad} badly formed or out of limits")
    check(not content, f"{name}: no Arabic letters in the Franco, no English letters, Western digits, emojis or other scripts"
                       f" in the Arabic {'' if not content else content}")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "processed")
    out = ap.parse_args().out
    report = json.loads((out / "split_report.json").read_text(encoding="utf-8"))
    per = report["per_split"]

    print("== 1. The split")
    asg = pd.read_csv(out / "assignments.csv")
    check(not asg["ID"].duplicated().any(), f"every ID appears once in assignments ({len(asg):,} documents)")
    counts = asg["split"].value_counts().to_dict()
    info(f"documents per split: {counts}")
    docs = {s: pd.read_csv(out / RAW_DOCS / f"{s}.csv", dtype={"Franco": str, "Egyptian": str}, keep_default_na=False)
            for s in ("dev", "devmini", "test_internal")}
    check(len(docs["dev"]) == N_DEV and len(docs["test_internal"]) == N_TEST and len(docs["devmini"]) == N_DEVMINI,
          f"sizes: dev {len(docs['dev'])}, devmini {len(docs['devmini'])}, test_internal {len(docs['test_internal'])}")
    dev, mini, test = (set(docs[s]["ID"]) for s in ("dev", "devmini", "test_internal"))
    train = set(asg.loc[asg["split"] == "train", "ID"])
    check(not (dev & test) and not (dev & train) and not (test & train), "no document is in two of train / dev / test")
    check(mini <= dev and list(docs["devmini"]["ID"]) == list(docs["dev"]["ID"][:N_DEVMINI]),
          "devmini = the first 200 dev documents")
    check(all(docs[s]["Franco"].str.strip().ne("").all() and docs[s]["Egyptian"].str.strip().ne("").all()
              for s in docs), "no empty documents in dev / test")

    print("== 2. Duplicates")
    train_hashes = set(asg.loc[asg["split"] == "train", "hash"])
    for s in ("dev", "test_internal"):
        hashes = docs[s]["Franco"].map(_text_hash)
        check(hashes.tolist() == asg.set_index("ID").loc[docs[s]["ID"], "hash"].tolist(),
              f"{s}: fingerprints match the assignments")
        leak = hashes.isin(train_hashes).sum()
        check(leak == 0, f"{s}: {leak} documents whose Franco text also appears in train")
    info(f"exact duplicates set aside: {counts.get('duplicate', 0)}, empty documents skipped: {counts.get('empty', 0)}")

    print("== 3. Do dev and test look like train?  (per document)")
    rows = {}
    for s in ("train", "dev", "test_internal"):
        st = per[s]
        kept = st["status_ok"]
        rows[s] = {
            "Franco chars": st["franco_chars"] / st["docs"],
            "lines": st["franco_lines"] / st["docs"],
            "line mismatch %": 100 * st.get("status_line_mismatch", 0) / st["docs"],
            "pieces per kept doc": st["pieces"] / kept,
        }
    table = pd.DataFrame(rows).round(2)
    print(table.to_string())
    for s in ("dev", "test_internal"):
        worst = max(abs(rows[s][k] / rows["train"][k] - 1) for k in ("Franco chars", "lines", "pieces per kept doc"))
        check(worst < 0.10, f"{s}: averages within 10% of train (largest gap {worst:.1%})")

    print("== 4. The cutting")
    t = per["train"]
    check(t.get("rebuild_failed", 0) == 0,
          f"pieces glue back to the original text: {t.get('rebuild_failed', 0)} failures in {t['rebuild_checked']:,} documents")
    kept_pieces = t["pieces"]
    dropped = t["too_long"] + t["bad_ratio"]
    info(f"train documents: {t['docs']:,} | kept {t['status_ok'] / t['docs']:.1%} | "
         f"line mismatch {t.get('status_line_mismatch', 0) / t['docs']:.1%} | last line dropped (cut off) {t['truncated']:,}")
    info(f"train pieces: {kept_pieces:,} kept | dropped {dropped / (kept_pieces + dropped):.2%} "
         f"(too long {t['too_long']:,}, bad ratio {t['bad_ratio']:,}) | lines kept whole {t['lines_whole']:,}")
    shares = [t[f"pieces_{name}"] / kept_pieces for name in SLICES]
    share_100k = t["pieces_train_100k"] / kept_pieces
    check(all(abs(x - 1 / N_SLICES) < 0.01 for x in shares) and abs(sum(shares) - 1) < 1e-9
          and abs(share_100k - SMALL_SHARE) < 0.002,
          "sampling: the 5 slices hold " + ", ".join(f"{x:.2%}" for x in shares)
          + f" of the pieces (together {sum(shares):.2%}), train_100k {share_100k:.2%}")
    drops = {k[5:]: v for k, v in t.items() if k.startswith("drop_")}
    fixes = {k[4:]: v for k, v in t.items() if k.startswith("fix_")}
    info(f"special-case drops (pieces): {drops}")
    info(f"special-case fixes (pieces): {fixes} | documents with emojis: {t.get('docs_with_emoji', 0):,}")
    mism = t.get("status_line_mismatch", 0)
    info(f"merged-lines idea: {t.get('recoverable_docs', 0):,} of {mism:,} line-mismatch documents "
         f"({t.get('recoverable_docs', 0) / max(mism, 1):.0%}) have equal sentence totals, "
         f"giving {t.get('recoverable_pieces', 0):,} extra pieces ({t.get('recoverable_pieces', 0) / kept_pieces:.1%} more)")

    print("== 5. Prediction cut and glue on the real dev / test documents")
    for s in ("dev", "test_internal"):
        franco_bad = arabic_bad = too_long = n_pieces = 0
        for f_raw, a_raw in zip(docs[s]["Franco"], docs[s]["Egyptian"]):
            # Franco: the real prediction path (clean, cut, put back with the saved separators).
            franco = normalize_franco(f_raw)
            cut = cut_for_prediction(franco)
            n_pieces += len(cut)
            too_long += sum(len(p) > MAX_LEN for p, _ in cut)
            if glue([p for p, _ in cut], [sep for _, sep in cut]) != franco:
                franco_bad += 1
            # Arabic: same cut and glue on Arabic text (Arabic punctuation, right-to-left).
            arabic = normalize_arabic(a_raw)
            cut = cut_for_prediction(arabic)
            if glue([p for p, _ in cut], [sep for _, sep in cut]) != arabic:
                arabic_bad += 1
        n = len(docs[s])
        check(franco_bad == 0 and too_long == 0,
              f"{s}: Franco cut + glue rebuilds {n - franco_bad} of {n} documents exactly; "
              f"{n_pieces:,} pieces, {too_long} over {MAX_LEN} chars")
        check(arabic_bad == 0, f"{s}: the same cut + glue on the Arabic rebuilds {n - arabic_bad} of {n} documents exactly")

    print("== 6. The test-like answer keys (what we score against)")
    like = {s: pd.read_csv(out / TEST_LIKE / f"{s}.csv", dtype={"Franco": str, "Egyptian": str}, keep_default_na=False)
            for s in ("dev", "devmini", "test_internal")}
    for s in ("dev", "test_internal"):
        mostly = per[s].get("test_like_left_out_mostly_arabic", 0)
        other = per[s].get("test_like_left_out_other_script", 0)
        check(len(like[s]) + mostly + other == len(docs[s]) and set(like[s]["ID"]) <= set(docs[s]["ID"]),
              f"{s}: {len(like[s]):,} test-like documents + {mostly} left out (Franco mostly Arabic)"
              f" + {other} left out (other scripts) = {len(docs[s]):,}")
        problems = {}
        for f, a in zip(like[s]["Franco"], like[s]["Egyptian"]):
            for problem in test_like_problems(f, a):
                problems[problem] = problems.get(problem, 0) + 1
        check(not problems, f"{s}: test-like documents have no Arabic letters in the Franco and no English letters,"
                            f" Western digits, emojis or other scripts in the Arabic {'' if not problems else problems}")
    check(list(like["devmini"]["ID"]) == [i for i in docs["devmini"]["ID"] if i in set(like["dev"]["ID"])],
          f"devmini test-like = the test-like versions of the devmini documents ({len(like['devmini'])})")

    print("== 7. The files")
    for name, n in report["files"].items():
        if not name.startswith(PIECES + "/"):
            continue
        got = check_pieces_file(out / name)
        if got != n:
            check(False, f"{name}: report says {n:,} lines, file has {got:,}")
    reviews = sorted(p.name for p in (out / "review").glob("*.tsv"))
    info(f"review samples to read by hand: {', '.join(reviews)}")

    print(f"\n{'ALL CHECKS PASSED' if failed == 0 else f'{failed} CHECK(S) FAILED'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
