# No2ta — Data Pipeline Summary

Nov 27, 2026 · @Egaby

## Where we are

The data is ready to train on: we cleaned it, split it, and cut it into **9,965,723 short Franco–Arabic pairs**, of which **1,993,138** form our main training file. Every automatic check passed, and the measured numbers matched the plan's estimates, so the plan did not change.

The three phases, in one line each:

1. **Cleaning** removes only things the model could never guess, like stray spaces and the stretching character in "كـــده".
2. **Splitting** puts each whole document into exactly one of train, dev or test, so we never test on text the model has seen.
3. **Cutting** turns each training document into short sentence pairs the model can read in one go.

## The flow in numbers

&#91;embedded content: training data flow · documents, then pieces\]

Only two steps remove whole documents: the split (4,027 set aside) and the line-count check (62,212 skipped). After that, the unit changes from documents to pieces, and `train_2m` is a random 20% of those pieces.

## Phase 1 — Cleaning (`normalize.py`)

Cleaning changed only **0.002%** of Franco characters and **0.018%** of Arabic characters, because we remove only things the model could never predict from the input. CER compares our output with the exact reference, so anything we clean away too eagerly becomes a wrong character.

|  | What happens | Example |
| --- | --- | --- |
| **Removed** (both sides) | invisible marks, odd control characters, the stretching character (tatweel) | كـــده → كده |
| **Fixed** (both sides) | odd spaces → one normal space; spaces at line ends removed; old "shaped" Arabic letters → normal letters | `ana   ro7t` → `ana ro7t` |
| **Unified** (Arabic targets only) | Arabic digits → Western digits | ٢٠٢٦ → 2026 |
| **Never touched** | Franco capital letters, the letter-digits 2 3 5 7, hamza, ة, ى, diacritics (جداً), punctuation, Arabic words inside Franco, blank lines | `3ayez` stays `3ayez` |

Why the digit rule: Western digits are about 90% of the digits in the Arabic, and the Franco almost never shows which style the writer used, so picking the majority is the best the model can do. The cost on the hidden test is at most about 0.1% CER.

We checked it on a 27,148-document sample: the count of 2/3/5/7 in Franco was identical before and after (3,141,176), no document's line count changed, and cleaning twice gives the same result as cleaning once.

## Phase 2 — Splitting (`split.py assign`)

We split **whole documents** before cutting anything, so no part of a dev or test document can ever be seen in training. Cutting first would spread one document's sentences across train and dev, and dev would score too well.

1. Skip the **12 empty** documents.
2. Set aside **15 duplicates**: documents whose Franco text (ignoring spaces and capitals) already appeared. One copy is kept; the others are used nowhere.
3. Shuffle everything once with a fixed seed (42), so every teammate gets identical files.
4. Take consecutive slices: the first 2,000 → **dev** (its first 200 = **devmini**), the next 2,000 → **internal test**, the rest → **train**.

| Set | Documents | Used for |
| --- | --- | --- |
| Train | 538,920 | learning |
| Dev | 2,000 | tuning settings, comparing models |
| Devmini | 200 (inside dev) | quick checks during training, early stopping, saving the best checkpoint |
| Internal test | 2,000 | the final honest score, used once |

Dev and test are kept **whole and uncleaned**: they are the answer key, and the hidden test will be scored on raw text too. Documents with mismatched line counts stay in dev and test (about 11.7%), because the hidden test will have them as well.

## Phase 3 — Cutting (`pieces.py`, `split.py cut`)

A document is about 2,300 characters and 11 lines, too long for a letter-by-letter model, so we cut each training document into **pieces**: short Franco–Arabic pairs, usually one sentence. Each document gives about **21 pieces**.

The rules, checked in this order:

1. **Document:** Franco and Arabic must have the same number of non-blank lines. If not, we can't tell which line goes with which, so the whole document is skipped (11.5%).
2. **Cut-off Franco:** a Franco document over 4,000 characters that stops mid-sentence lost its ending, so its last line pair is dropped from both sides.
3. **Line:** if both sides have the same number of sentences, the line is cut into sentence pairs. If not, the whole line stays as one piece. Nothing is dropped here.
4. **Piece:** dropped if either side is over 384 characters, or if the Arabic is less than half or more than 1.5 times the Franco's length (a sign of a wrong pair).

An example line with two sentences on each side becomes two pieces:

| Franco | Arabic |
| --- | --- |
| ana ro7t el gam3a. | أنا روحت الجامعة. |
| el doctor kan ghaleb 3aleina | الدكتور كان غالب علينا |

Finally, each kept piece gets a fixed random number that sends about 20% of pieces to `train_2m` and 1% to `train_100k`. We sample **pieces, not documents**, so almost every document has about 4 pieces in `train_2m`, which gives the model more variety. The other 80% stay available if we later want a fresh slice for each epoch.

**At prediction time** (dev, test, the hidden test) we cut only the Franco into sentences, translate each piece, and glue them back with the exact spaces and new lines from the Franco. Punctuation stays inside the pieces, so the model translates it too.

## Checks and what we learned

All checks in `scripts/check_split.py` passed on the full data, and 16 unit tests pass.

| Check | Result |
| --- | --- |
| No document in two of train / dev / test | ✅ none |
| No dev or test Franco text also in train | ✅ 0 |
| Dev and test look like train (length, lines, mismatch rate, pieces per document) | ✅ largest gap 0.7% |
| Training pieces join back into the cleaned text (432,098 documents with nothing dropped) | ✅ 0 failures |
| Prediction cut + glue rebuilds the Franco exactly (27,148-document sample) | ✅ 27,148 of 27,148 |
| Every line of every piece file well formed and within the limits | ✅ |
| Same files whether run in one go or in parts | ✅ identical (sample) |

What we learned along the way:

- **Empty lines:** copying the Franco's empty lines when gluing costs 0.085% CER, never adding them costs 0.111%, so we copy them.
- **Cut-off rule works:** 37% of last lines in long, badly-ending Franco documents had mismatched lengths, against 1% or less elsewhere.
- **Merged-lines idea dropped:** pairing sentences across a whole mismatched document would recover only 3% of those documents (+0.5% pieces), and the pairs we read were often wrong.
- **Known noise:** about 4.5% of pieces have Franco already in Arabic letters, often with a target reworded into formal Arabic (`3'er keda` → علاوة على ذلك). We keep them, since the hidden test probably has them too, and will watch for them in error analysis.

Not yet checked: the prediction cut + glue on the actual 2,000 dev and 2,000 test documents (only on the sample), and the hand reading of the `review/` files by the team.

## Files

The data files are in `data/processed/` (about 590 MB, ignored by git). Anyone can rebuild identical files with `uv run python -m no2ta.split all` (about 6 minutes), then check them with `uv run python scripts/check_split.py`.

| File | What's in it | Size |
| --- | --- | --- |
| `train_2m.tsv` | training pieces, `franco<TAB>arabic` | 1,993,138 pieces |
| `train_100k.tsv` | smaller sample for quick experiments (inside `train_2m`) | 99,239 pieces |
| `dev_docs.csv`, `devmini_docs.csv`, `test_internal_docs.csv` | whole raw documents, the answer key | 2,000 / 200 / 2,000 docs |
| `dev_pieces.tsv`, `devmini_pieces.tsv`, `test_internal_pieces.tsv` | aligned pieces for quick loss checks | 37,130 / 3,539 / 37,185 pieces |
| `assignments.csv` | which set each document went to | 542,947 rows |
| `review/*.tsv` | 50 random examples of each kind, kept and dropped, to read by hand | 7 files |
| `split_report.json` | every count from the run | — |

Code: `src/no2ta/normalize.py` (committed), `src/no2ta/pieces.py`, `src/no2ta/split.py`, `scripts/check_split.py`, `tests/test_normalize.py` (committed), `tests/test_pieces.py`. Everything except the two marked committed still needs to be committed.

## Next steps

- [ ] Commit `pieces.py`, `split.py`, `check_split.py` and `test_pieces.py`.
- [ ] Read the `review/` files by hand (about 50 pieces each, roughly an hour split among the four of us) and note any wrong pairs.
- [ ] Add the prediction cut + glue check on the real dev and test documents to `check_split.py`.
- [ ] Share `data/processed/` as a private Kaggle dataset, or have each teammate rebuild it with `split.py all`.
- [ ] **Phase 5 — the ruler:** write `metrics.py` (CER, WER and exact match on whole documents, against the raw Arabic).
- [ ] **Phase 6 — the safety net:** build the word-lookup baseline and get its first dev score.
- [ ] Then the models: BiLSTM + attention and the small Transformer, first on `train_100k`.

Still open: whether training on sentences beats training on whole lines, and whether to use a fresh 2M slice each epoch. Both are cheap 100k experiments once the models run.
