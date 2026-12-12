"""Split the dataset by document, then cut the documents into pieces.

Run everything in one go (about 6 minutes):
    python -m no2ta.split all

Or stage by stage (useful on small machines with time limits):
    python -m no2ta.split assign
    python -m no2ta.split cut --part 0 --nparts 4     # ... up to --part 3
    python -m no2ta.split merge --nparts 4

Stages
  assign  Read every document once. Skip empty ones, mark exact duplicates
          (same Franco text), shuffle with a fixed seed and give the first
          2,000 documents to dev, the next 2,000 to test_internal and the
          rest to train.
          -> data/processed/assignments.csv
  cut     Clean (normalize) and cut every document into pieces with
          pieces.cut_training_pair(). Each training piece gets a fixed
          random number in [0, 1) that puts it in one of 5 slices of ~20%
          each (train_2m_1 ... train_2m_5, one slice per epoch of the final
          run); the ~1% below 0.01 also go to train_100k (inside train_2m_1). Dev/test documents are kept whole as the answer key.
  merge   Join the parts and write the final files, the review samples and
          split_report.json.

Outputs in data/processed/
  assignments.csv                    which set each document went to
  split_report.json                  every count, to check the numbers
  raw_docs/{dev,devmini,test_internal}.csv
                                     whole documents exactly as in the dataset (ID, Franco, Egyptian)
  test_like/{dev,devmini,test_internal}.csv
                                     the same documents made to look like the hidden test (special.py):
                                     THE ANSWER KEY we score against. Left out: documents whose Franco is
                                     mostly Arabic, or with another script (Hebrew, Chinese...), since the
                                     hidden test is all Arabic; and documents whose Franco and Arabic have
                                     a different number of lines (broken pairs, also dropped from training).
                                     devmini = the first 200 documents of test_like/dev.
  pieces/train_2m_{1..5}.tsv         cleaned + cut training pairs, "franco<TAB>arabic", 5 slices of ~2M
  pieces/train_100k.tsv              ~100k of them, for quick experiments
  pieces/{dev,devmini,test_internal}.tsv
                                     cleaned + cut pairs, for quick loss checks
  review/*.tsv                       50 random examples of each kind, to read by hand

Same code + same seed -> same files on every machine.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import pickle
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from no2ta.normalize import EMOJI, normalize_arabic, normalize_franco, to_arabic_digits
from no2ta.pieces import MAX_LEN, RATIO_RANGE, cut_training_pair, nonblank_lines, sentences
from no2ta.special import OTHER_SCRIPT, make_test_like, mostly_arabic_franco

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "dataset.csv"
OUT = ROOT / "data" / "processed"
RAW_DOCS = "raw_docs"     # subfolder of OUT
TEST_LIKE = "test_like"   # subfolder of OUT
PIECES = "pieces"         # subfolder of OUT

SEED = 42
N_DEV = 2_000
N_DEVMINI = 200          # the first 200 documents of the test-like dev
N_TEST = 2_000
N_SLICES = 5             # ~10M training pieces -> 5 slices of ~2M (train_2m_1 ... train_2m_5)
SMALL_SHARE = 0.01       # -> ~100k in train_100k (inside train_2m_1)
SLICES = [f"train_2m_{k}" for k in range(1, N_SLICES + 1)]
CHUNK_ROWS = 20_000
N_REVIEW = 50
EVAL_SPLITS = ("dev", "test_internal")


def _unit(*key) -> float:
    """A fixed pseudo-random number in [0, 1) for a key (same on every machine)."""
    digest = hashlib.blake2b(":".join(map(str, (SEED, *key))).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def _text_hash(text: str) -> str:
    """Fingerprint for spotting duplicates (ignores spacing and letter case)."""
    return hashlib.blake2b(" ".join(text.split()).lower().encode(), digest_size=8).hexdigest()


def _chunks(raw: Path):
    yield from pd.read_csv(raw, chunksize=CHUNK_ROWS, dtype=str, keep_default_na=False)


# ----------------------------------------------------------------- assign ---

def assign(raw: Path, out: Path) -> dict:
    ids, hashes, empty = [], [], []
    for chunk in _chunks(raw):
        for doc_id, franco, arabic in zip(chunk["ID"], chunk["Franco"], chunk["Egyptian"]):
            ids.append(int(doc_id))
            hashes.append(_text_hash(franco))
            empty.append(not franco.strip() or not arabic.strip())
    df = pd.DataFrame({"ID": ids, "hash": hashes, "empty": empty})
    if df["ID"].duplicated().any():
        raise SystemExit(f"{df['ID'].duplicated().sum()} repeated IDs in {raw}; fix before splitting")

    # Shuffle once with a fixed seed; the position in this order is the "rank".
    df = df.sort_values("ID").reset_index(drop=True)
    df = df.iloc[np.random.default_rng(SEED).permutation(len(df))].reset_index(drop=True)
    df["rank"] = np.arange(len(df))

    df["split"] = "train"
    df.loc[df["empty"], "split"] = "empty"
    duplicate = ~df["empty"] & df["hash"].where(~df["empty"]).duplicated()
    df.loc[duplicate, "split"] = "duplicate"           # the first copy (in shuffled order) is kept
    usable = df.index[df["split"] == "train"]
    df.loc[usable[:N_DEV], "split"] = "dev"
    df.loc[usable[N_DEV:N_DEV + N_TEST], "split"] = "test_internal"

    out.mkdir(parents=True, exist_ok=True)
    df[["ID", "split", "rank", "hash"]].to_csv(out / "assignments.csv", index=False)
    counts = df["split"].value_counts().to_dict()
    print("assign:", counts)
    return counts


# -------------------------------------------------------------------- cut ---

def _keep_smallest(heaps: dict, category: str, u: float, item: tuple) -> None:
    """Keep the N_REVIEW items with the smallest random number per category."""
    heap = heaps.setdefault(category, [])
    if len(heap) < N_REVIEW:
        heapq.heappush(heap, (-u, item))
    elif -u > heap[0][0]:
        heapq.heapreplace(heap, (-u, item))


def _recoverable(franco: str, arabic: str) -> list[tuple[str, str]] | None:
    """For a line-mismatch document: pair sentences across the whole document.

    Returns the pairs that pass the piece checks if both sides have the same
    total number of sentences, else None. (Only measured, not used for training.)
    """
    fs = [s for line in nonblank_lines(franco) for s in sentences(line)]
    as_ = [s for line in nonblank_lines(arabic) for s in sentences(line)]
    if len(fs) != len(as_):
        return None
    return [(f, a) for f, a in zip(fs, as_)
            if len(f) <= MAX_LEN and len(a) <= MAX_LEN
            and RATIO_RANGE[0] <= len(a) / len(f) <= RATIO_RANGE[1]]


def _no_space(text: str) -> str:
    return re.sub(r"\s", "", text)


def cut(raw: Path, out: Path, work: Path, part: int = 0, nparts: int = 1) -> None:
    asg = pd.read_csv(out / "assignments.csv", usecols=["ID", "split", "rank"])
    split_of = dict(zip(asg["ID"], asg["split"]))
    rank_of = dict(zip(asg["ID"], asg["rank"]))
    del asg

    work.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Counter] = {}
    review: dict[str, list] = {}
    eval_docs = {s: [] for s in EVAL_SPLITS}
    eval_test_like = {s: [] for s in EVAL_SPLITS}
    eval_pieces = {s: [] for s in EVAL_SPLITS}

    for c, chunk in enumerate(_chunks(raw)):
        if c % nparts != part:
            continue
        # One small file per chunk, joined in chunk order by merge(): the same
        # files come out whatever the number of parts.
        outs = {name: open(work / f"{name}.c{c:04d}.tsv", "w", encoding="utf-8", newline="\n")
                for name in (*SLICES, "train_100k")}
        for doc_id, f_raw, a_raw in zip(chunk["ID"], chunk["Franco"], chunk["Egyptian"]):
            doc_id = int(doc_id)
            split = split_of[doc_id]
            st = stats.setdefault(split, Counter())
            st["docs"] += 1
            if split in ("empty", "duplicate"):
                continue

            franco, arabic = normalize_franco(f_raw), normalize_arabic(a_raw)
            st["franco_chars"] += len(franco)
            st["arabic_chars"] += len(arabic)
            st["franco_lines"] += len(nonblank_lines(franco))
            pieces, info = cut_training_pair(franco, arabic)
            st["status_" + info["status"]] += 1
            for key in ("truncated", "too_long", "bad_ratio", "lines_split", "lines_whole"):
                st[key] += info[key]
            st["pieces"] += len(pieces)
            st["docs_with_emoji"] += bool(EMOJI.search(f_raw) or EMOJI.search(a_raw))
            for reason, count in info["special"].items():
                st["drop_" + reason] += count
            for fix, count in info["fixes"].items():
                st["fix_" + fix] += count

            if split in EVAL_SPLITS:
                rank = rank_of[doc_id]
                eval_docs[split].append((rank, doc_id, f_raw, a_raw))
                if mostly_arabic_franco(f_raw):
                    st["test_like_left_out_mostly_arabic"] += 1
                elif OTHER_SCRIPT.search(f_raw) or OTHER_SCRIPT.search(a_raw):
                    st["test_like_left_out_other_script"] += 1
                elif info["status"] == "line_mismatch":
                    st["test_like_left_out_line_mismatch"] += 1
                else:
                    eval_test_like[split].append((rank, doc_id, *make_test_like(f_raw, a_raw)))
                eval_pieces[split].extend((rank, doc_id, f, a) for f, a in pieces)
                continue

            for j, (f, a) in enumerate(pieces):
                u = _unit(doc_id, j)
                k = int(u * N_SLICES)  # 0.0-0.2 -> slice 1, 0.2-0.4 -> slice 2, ...
                outs[SLICES[k]].write(f"{f}\t{a}\n")
                st[f"pieces_{SLICES[k]}"] += 1
                if u < SMALL_SHARE:
                    outs["train_100k"].write(f"{f}\t{a}\n")
                    st["pieces_train_100k"] += 1

            # Review samples and checks.
            for j, ((f, a), kind) in enumerate(zip(pieces, info["kinds"])):
                _keep_smallest(review, f"kept_{kind}", _unit("r", doc_id, j), (doc_id, f, a))
            for j, (reason, f, a) in enumerate(info["dropped"]):
                _keep_smallest(review, f"dropped_{reason}", _unit("d", doc_id, j), (doc_id, f, a))
            if info["status"] == "line_mismatch":
                recovered = _recoverable(franco, arabic)
                if recovered is not None:
                    st["recoverable_docs"] += 1
                    st["recoverable_pieces"] += len(recovered)
                    for j, (f, a) in enumerate(recovered[:3]):
                        _keep_smallest(review, "recoverable", _unit("m", doc_id, j), (doc_id, f, a))
            # Rebuild check: with nothing dropped and no words removed, the pieces
            # must add up to the cleaned text (with the digits written in Arabic).
            if info["status"] == "ok" and not info["dropped"] and not info["fixes"]["latin_removed"]:
                st["rebuild_checked"] += 1
                if (_no_space("".join(f for f, _ in pieces)) != _no_space(franco)
                        or _no_space("".join(a for _, a in pieces)) != _no_space(to_arabic_digits(arabic))):
                    st["rebuild_failed"] += 1
        for fh in outs.values():
            fh.close()

    with open(work / f"part{part}.pkl", "wb") as fh:
        pickle.dump({"stats": stats, "review": review, "eval_docs": eval_docs,
                     "eval_test_like": eval_test_like, "eval_pieces": eval_pieces}, fh)
    print(f"cut part {part}/{nparts}: train pieces {stats.get('train', Counter())['pieces']:,}")


# ------------------------------------------------------------------ merge ---

def _write_pieces(path: Path, rows) -> int:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for f, a in rows:
            fh.write(f"{f}\t{a}\n")
    return len(rows)


def merge(out: Path, work: Path, nparts: int = 1) -> dict:
    parts = [pickle.load(open(work / f"part{k}.pkl", "rb")) for k in range(nparts)]
    raw_dir, like_dir, pieces_dir = out / RAW_DOCS, out / TEST_LIKE, out / PIECES
    for folder in (raw_dir, like_dir, pieces_dir):
        folder.mkdir(parents=True, exist_ok=True)

    lines = {}  # file path (relative to out) -> number of documents or pieces
    for name in (*SLICES, "train_100k"):
        count = 0
        with open(pieces_dir / f"{name}.tsv", "wb") as dst:
            for chunk_file in sorted(work.glob(f"{name}.c*.tsv")):
                data = chunk_file.read_bytes()
                dst.write(data)
                count += data.count(b"\n")
        lines[f"{PIECES}/{name}.tsv"] = count

    for split in EVAL_SPLITS:
        docs = sorted((d for p in parts for d in p["eval_docs"][split]), key=lambda d: d[0])
        pieces = sorted((x for p in parts for x in p["eval_pieces"][split]), key=lambda x: x[0])
        frame = pd.DataFrame([d[1:] for d in docs], columns=["ID", "Franco", "Egyptian"])
        frame.to_csv(raw_dir / f"{split}.csv", index=False)
        lines[f"{RAW_DOCS}/{split}.csv"] = len(frame)
        lines[f"{PIECES}/{split}.tsv"] = _write_pieces(pieces_dir / f"{split}.tsv", [x[2:] for x in pieces])
        like = sorted((d for p in parts for d in p["eval_test_like"][split]), key=lambda d: d[0])
        # Also applied here so part files made before this rule give the same result.
        other = [d for d in like if OTHER_SCRIPT.search(d[2]) or OTHER_SCRIPT.search(d[3])]
        if other:
            like = [d for d in like if d not in other]
            for p in parts:
                p["stats"].setdefault(split, Counter())["test_like_left_out_other_script"] = 0
            parts[0]["stats"][split]["test_like_left_out_other_script"] = len(other)
        like_frame = pd.DataFrame([d[1:] for d in like], columns=["ID", "Franco", "Egyptian"])
        like_frame.to_csv(like_dir / f"{split}.csv", index=False)
        lines[f"{TEST_LIKE}/{split}.csv"] = len(like_frame)
        if split == "dev":
            mini_ids = set(like_frame["ID"][:N_DEVMINI])
            frame[frame["ID"].isin(mini_ids)].to_csv(raw_dir / "devmini.csv", index=False)
            lines[f"{RAW_DOCS}/devmini.csv"] = len(mini_ids)
            mini_like = like_frame[like_frame["ID"].isin(mini_ids)]
            mini_like.to_csv(like_dir / "devmini.csv", index=False)
            lines[f"{TEST_LIKE}/devmini.csv"] = len(mini_like)
            lines[f"{PIECES}/devmini.tsv"] = _write_pieces(
                pieces_dir / "devmini.tsv", [x[2:] for x in pieces if x[1] in mini_ids])

    review_dir = out / "review"
    review_dir.mkdir(exist_ok=True)
    categories = sorted({c for p in parts for c in p["review"]})
    for cat in categories:
        items = sorted((-neg_u, item) for p in parts for neg_u, item in p["review"].get(cat, []))
        with open(review_dir / f"{cat}.tsv", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("ID\tfranco\tarabic\n")
            for _, (doc_id, f, a) in items[:N_REVIEW]:
                fh.write(f"{doc_id}\t{f}\t{a}\n")

    stats: dict[str, Counter] = {}
    for p in parts:
        for split, st in p["stats"].items():
            stats.setdefault(split, Counter()).update(st)

    report = {
        "settings": {"seed": SEED, "n_dev": N_DEV, "n_devmini": N_DEVMINI, "n_test": N_TEST,
                     "n_slices": N_SLICES, "small_share": SMALL_SHARE,
                     "max_len": MAX_LEN, "ratio_range": list(RATIO_RANGE)},
        "files": lines,
        "per_split": {s: dict(sorted(st.items())) for s, st in sorted(stats.items())},
    }
    with open(out / "split_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("merge:", json.dumps(lines))
    return report


# -------------------------------------------------------------------- cli ---

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["assign", "cut", "merge", "all"])
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--work", type=Path, default=None, help="folder for part files (default: OUT/parts)")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    args = ap.parse_args()
    work = args.work or args.out / "parts"

    if args.stage in ("assign", "all"):
        assign(args.raw, args.out)
    if args.stage == "cut":
        cut(args.raw, args.out, work, args.part, args.nparts)
    if args.stage == "all":
        cut(args.raw, args.out, work, 0, 1)
    if args.stage in ("merge", "all"):
        merge(args.out, work, args.nparts if args.stage == "merge" else 1)
    if args.stage == "all" and args.work is None:
        shutil.rmtree(work, ignore_errors=True)  # the part files are only needed between stages


if __name__ == "__main__":
    main()
