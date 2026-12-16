# EDA brief: techniques used, why, and what they told us

Companion to `notebooks/01_eda.ipynb`. Each technique lists **where** it is used (notebook section), **why** we used it, and **how it helped** (the decision it led to). The data: 542,947 Franco/Arabic pairs in a 3.25 GB CSV.

Written on 27 November. Where a later decision or measurement differs, a **Changed after the EDA** line says so (added 16 December).

## 1. Chunked (streaming) reading
- **Where:** section 2.
- **Why:** the file is 3.25 GB. Loading it whole in pandas needs roughly 8-10 GB of RAM, more than many laptops have.
- **How:** `pd.read_csv(..., chunksize=20_000)` reads 20k rows at a time. For every row we keep only a few numbers (lengths, line counts, hashes) and throw the text away. The summary is cached, so later runs take seconds.
- **Helped:** every count in the notebook covers the **full dataset**, not a guess, and the notebook runs on an ordinary laptop.

## 2. Systematic sampling
- **Where:** section 2 (`ID % 20 == 7`); used from section 3 onward.
- **Why:** text-level checks (characters, words, sentences) are slow on 1.25 billion characters, and percentages barely change with more data.
- **How:** keep every 20th row by ID (about 27k documents). The sample is the same on every run and spread evenly across the file.
- **Helped:** detailed checks run in seconds and are reproducible, so teammates get identical numbers.

## 3. Hashing for duplicate detection
- **Where:** sections 2 and 4.
- **Why:** comparing 543k long strings directly is memory-heavy. Duplicates between train and dev would make dev scores look better than they are.
- **How:** a short MD5 hash of each text. Equal hashes mean equal texts.
- **Helped:** found 14 duplicate pairs and 2 conflicting ones. The data is clean, and the dev split will be leak-free.

## 4. Descriptive statistics, percentiles and threshold shares
- **Where:** sections 5 and 7.
- **Why:** the mean hides long tails. Percentiles (50%, 95%, 99%) and "share longer than N" answer the practical question: what maximum length keeps almost all the data?
- **Helped:** revealed that **rows are documents** (median 2,000 characters, 13 lines), not sentences. After cutting, 99.7% of pieces are 384 characters or shorter, so `max_len = 384`.

## 5. Histograms (distribution shape)
- **Where:** sections 5 and 7.
- **Why:** a picture shows patterns that summary numbers miss: several peaks, cliffs, long tails.
- **Helped:** the document-length histogram has a second peak and a sharp cliff near 5,000 characters, a sign of a length cap (followed up in technique 9). The second histogram shows that splitting lines into sentences moves almost everything under the length limit.

## 6. Structural alignment checks (line and sentence counts)
- **Where:** sections 6 and 7.
- **Why:** to cut documents into training pieces, the Franco and Arabic pieces must correspond one to one. If both sides have the same number of lines (or sentences), piece *i* matches piece *i*.
- **How:** count non-blank lines on each side, then sentences inside long lines (split after `. ! ? ؟`).
- **Helped:** line counts match in 88.6% of documents, and sentence counts in 98.6% of long lines. This gives the chunking recipe and about 10 million aligned training pieces.
- **Changed after the EDA:** the final training data has 9.31 million pieces.

## 7. Ratio-based outlier detection
- **Where:** section 8.
- **Why:** Arabic is consistently shorter than Franco (median ratio 0.83), because short vowels are not written. A pair far from that ratio is probably broken.
- **How:** Arabic length divided by Franco length; flag anything outside 0.5-1.5.
- **Helped:** 0.2% of pieces flagged, all of them noise (misaligned, truncated, or MSA translations). Rule: drop them from training.

## 8. Manual inspection of examples (qualitative EDA)
- **Where:** sections 3, 6 and 8 (`show_pair`, mismatched documents, outliers).
- **Why:** numbers say *how much*; reading examples says *what kind*.
- **How:** always print each script on its own lines. Mixed-direction lines display out of order, which is only a display effect.
- **Helped:** showed that mismatched documents drift because the Arabic splits paragraphs. It also found targets that are **formal translations, not transliterations**, a source of CER that no model can remove.
- **Changed after the EDA:** the mismatched documents turned out to matter far more than expected. In most of them the Franco is cut off, and documents with different line counts were 5.15 of the old 10.00 CER points. They were removed from the dev and test answer keys.

## 9. Grouped comparison by bucket
- **Where:** section 5b.
- **Why:** to test the "length cap" idea from the histogram.
- **How:** bucket documents by length and compare how often each side ends with final punctuation.
- **Helped:** above 4,000 characters the **Franco is cut off** (it ends cleanly only 20-45% of the time) while the Arabic is complete. Rule: drop the last line pair of such documents in training.

## 10. Character frequency and coverage analysis
- **Where:** section 9.
- **Why:** a character model's vocabulary is the set of characters. We need to know how many matter.
- **How:** `Counter` over all characters, then the cumulative share covered by the top N.
- **Helped:** about 1,100-1,300 distinct characters, but the top 150 cover 99.98%. Vocabulary = characters seen at least about 50 times; the rest map to `<unk>`.
- **Changed after the EDA:** the threshold actually used is 20, not 50 (`CharVocab.build` in `src/no2ta/vocab.py`).

## 11. Unicode-range and case checks (mixed scripts)
- **Where:** section 9.
- **Why:** Franco is not purely Latin, and the Arabic is not purely Arabic. We had to know before deciding on normalization.
- **How:** regexes over Unicode ranges (`؀-ۿ` for Arabic), uppercase counts, and a check of whether Latin words in the Arabic are copied from the Franco with the same capitals.
- **Helped:** 17% of Franco documents contain Arabic script, and 34% of Arabic documents contain Latin text copied with its capitals (90%). That **reversed our plan to lowercase the input**.

## 12. Regex pattern counting (digits and numbers)
- **Where:** section 10.
- **Why:** the project forbids removing 2, 3, 5, 7. We needed to see how digits behave as letters versus as numbers.
- **How:** count each digit on both sides, digit + apostrophe forms (`3'` = غ), and whether multi-digit numbers survive into the Arabic.
- **Helped:** confirmed 2/3/7/5 are mostly letters. Found that 10% of Arabic digits are Arabic-Indic, chosen unpredictably (even mixed inside one document). Rule: keep every input digit, and map ٠-٩ to 0-9 in training targets only.
- **Changed after the EDA:** the digit rule was **reversed** after the TAs' note of 6 December. `0-9` on the Arabic side became `٠-٩`, in both the training pieces and the answer keys. Franco digits are still kept as they are.

## 13. Orthographic variant frequencies
- **Where:** section 11.
- **Why:** some common Arabic normalizations (merging أ إ آ into ا, ة into ه) would *add* CER errors if the reference answers use the full forms.
- **Helped:** hamza forms, ة and ى are frequent, so we keep them. Tatweel is rare, so we remove it. Punctuation maps systematically (`?` to `؟`), so we keep it on both sides.
- **Changed after the EDA:** training data still keeps its own punctuation mix, but `% , ; ?` become `٪ ، ؛ ؟` in the answer keys and in every prediction, to match the hidden test (`special.to_test_punctuation`).

## 14. Held-out vocabulary (OOV) analysis
- **Where:** section 12.
- **Why:** the project asks whether character-level features beat word-level ones. The key factor is how often test words were never seen in training.
- **How:** split the sample 90/10, build a word vocabulary on the 90%, and measure unseen words in the 10%.
- **Helped:** 11% of held-out Franco words are unseen, and 27% fall outside a 50k vocabulary. The Arabic side has only 4.5% unseen. This is direct evidence for the character-level approach, for the report.

## 15. Positional word alignment (spelling variants)
- **Where:** section 12.
- **Why:** to show concretely how inconsistent Arabizi spelling is.
- **How:** in lines with equal word counts, pair word *i* with word *i* and list the Franco spellings of each Arabic word.
- **Helped:** `عشان` has hundreds of Franco spellings, and the most common one covers under half of the uses. This explains why a lookup table fails and gives a ready example for the report.
