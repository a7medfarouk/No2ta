# No2ta: walkthrough and handoff (as of 2026-12-15, competition day)

Read this to (a) understand everything we did and why, for the discussion, and (b) continue the work:
give an AI assistant this file plus the repository and it has the full context. `CLAUDE.md` in the
repo root is the short version of the same state; this file adds the reasoning.

Conventions used below: **measured** numbers come from our runs (files named); **estimates** are
labelled as such. CER/WER are on the **clean dev** (1,713 whole documents) unless another set is named.

---

## 1. The task, the rules, the grade

- **Task:** Franco / Arabizi (Egyptian Arabic written in Latin letters and digits, e.g. `ana 3ayez aroo7`)
  → Egyptian Arabic in Arabic script (`أنا عايز أروح`). Character-level sequence-to-sequence.
- **Data:** one file of 542,947 rows (ID, Franco, Egyptian), 3.25 GB. Rows are **whole documents**
  (median ~2,000 characters, ~11–13 lines), not sentences.
- **Course requirements:** at least 3 feature representations (all must be tried; the final model may use one),
  at least 2 models, experimental comparison, error analysis (CER, WER, exact match), a Gradio demo,
  a report, workload division, and **each member must understand the whole project** (graded in the discussion).
- **Forbidden:** external datasets, pretrained transliteration resources, training on the test.
  Any of these = grade zero. Sharing code or predictions with other teams = zero.
- **Ranking:** CER on a hidden test, on Kaggle (private InClass competition, 100 submissions/day).
  The public leaderboard uses part of the test; the final ranking uses all of it.

**CER** = total character edits (insertions + deletions + substitutions, Levenshtein) ÷ total reference
characters, over the whole set. Spaces and line breaks count. **WER** = the same on words.
**Exact match** = share of documents that are 100% right (near 0% for 2,000-character documents, so not very informative).

---

## 2. How we worked (the method behind every decision)

1. **Plan first, then code.** Each step was discussed and agreed before anything was written. No overengineering.
2. **Measure, don't guess.** Every choice was made with a number on the dev set. Estimates are kept separate from measurements.
3. **Decide the rule before seeing the result.** E.g. "the ensemble must beat the single model by ≥0.05 on dev". This stops us from fooling ourselves.
4. **Three sets with different jobs:**
   - **devmini** (200 docs): quick check during training, picks `best.pt`. Noisy (±0.1) and easier than dev, so never a final number.
   - **dev** (1,713 docs): all comparisons and choices.
   - **test_internal** (1,698 docs): scored once at the end, the honest number.
5. **Small experiments first** (`train_100k`, 100k pieces) to compare features/models fairly, then the best setup on all the data.
6. **Never change the training data after it was frozen**; rules for the hidden test's format are applied **after** prediction.

---

## 3. Data analysis (EDA) and what it decided

Notebook `notebooks/01_eda.ipynb`, write-up `report/eda_brief.md`. Key findings → decisions:

| Finding (measured) | Decision |
|---|---|
| Rows are documents (median ~2,000 chars, 99.7% of sentence pieces ≤ 384 chars) | Cut documents into short pieces for training; max piece length 384 |
| Franco and Arabic have the same number of lines in 88.6% of documents; sentences match in 98.6% of long lines | Align line by line, then sentence by sentence |
| Arabic is ~0.83× the Franco's length (short vowels not written) | Pieces outside 0.5–1.5× are broken pairs → dropped (0.2%) |
| Franco documents over ~4,000 chars are often **cut off** (end cleanly only 20–45%) | Drop the last line pair of such documents in training |
| 17% of Franco docs contain Arabic script; 34% of Arabic docs contain Latin copied with its capitals | **No lowercasing** (our first plan was to lowercase; the data reversed it) |
| 2, 3, 5, 7 are mostly letters (ء/ع/خ/ح), not numbers | Never remove or change digits in the Franco |
| Hamza forms, ة, ى are frequent in the targets | **No letter normalization** (it would add CER errors). Later confirmed by the TAs |
| ~1,100–1,300 distinct characters, top 150 cover 99.98% | Vocabulary = frequent characters (191 Franco, 165 Arabic symbols); rare → `<unk>` |
| Some targets are formal translations, not transliterations (`3'er keda` → علاوة على ذلك) | Noise no model can learn; kept (the test probably has it too), noted in error analysis |

---

## 4. The data pipeline (`normalize.py`, `special.py`, `split.py`, `pieces.py`)

Rebuild everything with `uv run python -m no2ta.split all` (~14 min); check with `scripts/check_split.py`.

1. **Cleaning (`normalize.py`)** removes only what a model could never guess: invisible marks, control
   characters, tatweel (كـــده → كده), odd spaces, presentation-form letters. It changed 0.002% of Franco
   and 0.018% of Arabic characters. Never touched: capitals, digits, hamza, ة, ى, diacritics, punctuation.
2. **TA rules (`special.py`, after the TA notes of 6 Dec).** The hidden test has Arabic-Indic digits, no emojis,
   no Arabic in the Franco, no English in the Arabic. So training pieces are filtered or fixed:
   pieces with Arabic letters in the Franco are dropped (5.4%), other scripts/HTML/plain-English/fully-vocalized
   pieces dropped (<0.5% together), English words on both sides removed from both (4.8%), and **digits in the
   Arabic become ٠-٩** (11.8%). *Thought process:* our first plan mapped Arabic digits to Western ones (the
   majority in the data); the TA notes reversed it.
3. **Split by whole documents, before cutting** (seed 42): 2,000 dev (first 200 = devmini), 2,000 internal
   test, 538,920 train; 12 empty and 15 duplicate documents set aside. *Why before cutting:* cutting first
   would put sentences of one document in both train and dev, and dev would score too well.
4. **Cutting into pieces:** same line count → line pairs; same sentence count → sentence pairs; length and
   ratio filters. Documents with different line counts are skipped for training (we can't align them).
   Result: ~9.3M training pieces in **5 random slices** `train_2m_1..5` (~1.86M each). One slice = one
   "epoch"; 5 epochs = one full **pass** over the data. `train_100k` (in slice 1) is for quick experiments.
5. **Prediction path (same for dev, test, hidden test, demo):** clean the Franco → cut at sentence ends
   (and by length) → translate each piece → glue back with the exact spaces/new lines of the input →
   punctuation rule. Checked: cut + glue rebuilds the Franco exactly (27,148 of 27,148 documents).
6. **Answer keys (`data/processed/test_like/`):** dev/test documents made to look like the hidden test
   (same TA rules on the Arabic, applied word by word).

### Two later decisions about the answer keys
- **Broken documents removed from dev/test (user's decision, 12 Dec).** Documents whose Franco and Arabic
  have different line counts (mostly a cut-off Franco) were **5.15 of the BiLSTM's 10.00 CER points**.
  No model can translate text that isn't in the input, and the hidden test (made by the TAs, "cleaner")
  won't have them. So the keys keep only the clean documents: dev 2,000 → 1,713, test 1,698.
  Old full keys are kept in `test_like_full/` to back this finding.
- **Punctuation (TA FAQ, 12 Dec):** the hidden test writes `% , ; ?` as `٪ ، ؛ ؟` (also commas inside numbers;
  the decimal point stays a dot; quotes unchanged). Our training data mixes both forms. **Options we weighed:**
  re-run the split with the rule (the user worried the files might change), or fix the keys in place.
  **Chosen:** keys fixed in place (backup `test_like_before_punct/`), training pieces unchanged, and the rule
  `to_test_punctuation()` applied to every prediction. No retraining. Worth ~0.02 points.

---

## 5. The three feature representations (`features.py`)

Same BiLSTM, same `train_100k`, same settings, so only the input representation differs:

| Representation | What the model sees | Clean dev CER / WER |
|---|---|---|
| R1 one-hot letters | a fixed vector per letter (nothing learned) | 8.38% / 22.08% |
| **R2 learned letter embeddings** | a trainable 128-d vector per letter | **7.57% / 19.00%** |
| R3 word embeddings | a trainable vector per Franco word (50k vocabulary) | 46.06% / 57.12% |

- **Learned letters win:** the model learns which letters behave alike (e.g. vowels, `3`/`2`).
- **Words fail badly:** Franco spelling is free (`3ayez`, `3ayz`, `3aiz`), so many test words were never seen
  → `<unk>` → the model can't spell them. Letter models never have unseen letters.
- The final model uses R2 (allowed: TA Q10 says all three must be tried, the final may use one).

---

## 6. The models

| Model | Idea | Result |
|---|---|---|
| **Word lookup** (`baselines.py`) | each Franco word → its most common Arabic spelling in training; unknown words copied | 14.08% — the safety net |
| **BiLSTM + attention** (`lstm_attn.py`) | 2-layer bidirectional LSTM encoder, 2-layer LSTM decoder, Luong attention, emb 128, hidden 256, ~4M weights | 7.57% (100k); **6.17%** on all data (1 pass) |
| **Small Transformer** (`transformer.py`, `--size small`) | 4 enc / 3 dec layers, d=256, 4 heads, 6.45M weights | 7.41% (100k) |
| **Big Transformer** (`--size big`) | 8 enc / 4 dec layers, d=512, 8 heads, ff 2048, pre-norm, sinusoidal positions, 42.3M weights | 4.63% after 3 passes (avg2, beam 3) |
| **Ensemble** (`ensemble.py`) | two big Transformers (seeds 42 and 7) averaging their probabilities at every letter | **4.58%** — the final model |

**Why the Transformer won, honestly:** at the same small size and data it only ties the BiLSTM
(7.41 vs 7.57). Its lead comes from **scale**: 10× the weights *and* all 9.3M pieces. The BiLSTM couldn't
use more data: its training loss stopped at ~0.965 while the floor set by label smoothing is ~0.83, i.e. it
was **capacity-limited** (more data didn't help it). That's why we didn't build a bigger BiLSTM
(user asked "bigger BiLSTM or is 7% fine?" → we moved the effort to the Transformer).

### Training setup (big Transformer, `train.py`)
- Colab A100 80 GB, bf16, AdamW (weight decay 0.01), label smoothing 0.1, dropout 0.1.
- Learning rate: warm-up to 7e-4 over 1,000 steps, then slow inverse-square-root decay (never ends, so a
  run can always be continued with `--resume`).
- Token-based batches (48,000 tokens), ~18 min per slice, ~86–107 min per pass.
- Every 500 steps: dev loss (on dev pieces) and devmini CER; `best.pt` = lowest devmini CER; `last.pt` = resume point.
- Every 2,000 steps a weights-only **snapshot** (newest 8 kept) for checkpoint averaging.

**"Why is the train loss (~0.91) much higher than the dev loss (~0.15)?"** Label smoothing 0.1 means the
training target is never 100% sure, so the training loss can't go below ~0.83; dropout is also on only in
training. The dev loss is plain cross-entropy with dropout off. Normal.

---

## 7. Making the trained model better without retraining

| Technique | What it does | Measured gain |
|---|---|---|
| **More passes** | pass 2: −0.40; pass 3: −0.20 | 5.39 → 4.99 → ~4.63 |
| **Beam search (K=3)** | keeps the 3 best partial outputs instead of 1, length-normalised | ≈ −0.1; never worse in our checks; beam 5 added nothing over 3 |
| **Checkpoint averaging** | average the weights of the last K snapshots (smoother model) | avg2 ≈ −0.07; avg4/avg8 helped less (older copies are worse) |
| **Ensemble of 2 seeds** | average two models' predictions letter by letter (works with beam) | −0.05 (the two models make very similar mistakes) |
| **KV-cache decoding** | reuse past attention keys/values instead of recomputing | speed only (same output, tested) |

Pass-3 averages (dev, beam 3): model 1 avg2/avg4/avg8 = 4.631 / 4.638 / 4.659; model 2 = 4.712 / 4.707 / 4.719.
Weights from *different* runs can't be averaged (different training paths); only their predictions can (ensemble).

---

## 8. The final choice (and how it was made)

- **Rule set beforehand:** use the ensemble only if it beats the best single model by ≥0.05 on dev.
- **Dev:** ensemble 4.583 vs model 1 avg2 4.631 → −0.048, just under the bar → the rule picked the single model
  (test_internal 4.60% / WER 11.51%).
- **User's call:** run the ensemble on test_internal too → 4.54% / 11.38% (−0.054, the same gain as on dev on a
  second set) → **final = ensemble** (`tf_big_p3/avg2.pt` + `tf_big2/avg4.pt`, beam 3, punctuation rule).
  Caveat we state openly: test_internal was then also used for a choice, so 4.54% is very slightly optimistic.
- **Trying every average on Kaggle (user's question):** rejected. Differences of 0.005–0.03 are below the
  public leaderboard's noise; choosing on it would be choosing on luck.

---

## 9. Competition day (15 Dec)

- **Hidden test:** 5,668 documents, 9.6M Franco characters (2.7× our dev), columns ID/Franco; IDs match
  `sample_submission.csv` (ID, Egyptian). **No line breaks at all** (every document is one line) — our dev had
  them. Our cutting still produces similar pieces (median 95 vs 89 characters), so nothing changed.
- **Hardware:** T4 can't run our bf16 decoding and TPUs don't run our code; used an **L4** in Colab via
  `notebooks/colab_competition.ipynb` (5 parts saved on Drive, resumable). Ensemble: 25 min.
- **Checker:** `OK: 5,668 answers`, 2 warnings (IDs 2166, 4488: output length outside 0.5–1.2× the Franco,
  i.e. a possible loop or cut-off). The check compares our output with its own input, not with answers.
- **Kaggle public scores:** ensemble **0.02346**, single 0.02402 (same −0.056 gap as ours). Rank 6 at the time
  (1st 0.01809, 5th 0.02311). Kaggle's numbers are about half of ours for both models — the TAs' test is
  easier/cleaner or scored differently (e.g. averaged per document); unknown, doesn't change any decision.
- **Final selection on Kaggle:** mark the ensemble (and the single) as final yourselves; don't let the public
  leaderboard choose.

---

## 10. Error analysis (`src/no2ta/error_analysis.py`, `results/error_analysis.csv`)

Every character edit is classified (the counts add up exactly to the CER edits). For the final ensemble on dev:

| Category | Share of errors |
|---|---|
| other letter errors (wrong 27%, missing 15%, extra 9%) | ~52% |
| vowel letters (ا و ي ى added/dropped) | 20% |
| alef/hamza (أ إ آ vs ا …) | 9% |
| spaces (word split/joined) | 7% |
| missing text (runs of 10+ deleted chars) | 6% |
| diacritics, line breaks, digits, punctuation, ة/ه, ي/ى | each ≤ 2% |

- **Errors are concentrated:** the worst 5% of documents hold ~30% of all errors.
- **Longer documents are harder:** CER 3.1% in the 2nd length quarter vs 5.7% in the longest quarter.
- **Vowels and hamza** are inherently ambiguous: Franco often doesn't show them; the "right" spelling is a
  writer's choice. Estimated floor that no model removes: ~0.5–1 point (estimate).
- Weak models fail differently: words model → missing text (unseen words); small models → more extra text (loops).
- Note: the error analysis re-predicted the single big models on a teammate's machine, so its model 1/2 CERs
  (4.637 / 4.716) differ by ~0.01 from the Colab numbers (4.631 / 4.707); the ensemble rows are identical.

---

## 11. Decision log: suggestions, what we did, why

| Suggestion / question (who) | Outcome | Why |
|---|---|---|
| Lowercase the Franco (original plan) | Rejected | EDA: Latin text is copied into the Arabic with its capitals |
| Map Arabic digits to Western (original plan) | Reversed | TA notes: hidden test uses Arabic-Indic digits |
| Merge lines to align mismatched documents | Rejected | recovers 3% of them, and the pairs read were often wrong |
| Remove broken documents from dev/test keys (user) | **Done** | hidden test won't have them; they were half the CER and unfixable |
| Re-split vs fix keys in place for punctuation (user worried files would change) | Fixed in place + rule after prediction | no retraining, training data stays frozen |
| Bigger BiLSTM (user) | Not done | capacity-limited at that size; effort better spent on the Transformer |
| Bigger Transformer vs 3rd pass (user) | 3rd pass | cheaper, measured −0.20; a bigger model would need a new full training |
| Keep pass 3 in a separate folder (user) | **Done** (`tf_big_p3`) | pass-2 results stay untouched |
| Second model for an ensemble | Done (seed 7) | ensembles usually help; measured −0.05 |
| Stop model 2 after pass 2 / at epoch 14 (user) | Let it finish | user chose to let it finish; it reached 4.71% |
| Score once, after model 2 (user) | **Done** | one scoring round instead of two, saves units |
| Ensemble vs single (rule said single by 0.002) | **Ensemble** (user's call after test_internal) | same gain on two separate sets |
| Try every average on Kaggle (user) | Rejected | below the public leaderboard's noise |
| T4 / TPU for test day (user) | Rejected; L4 used | T4 has no bf16; our code doesn't run on TPU |
| Laptop vs Colab for predictions (user) | Colab L4 | faster; laptop kept as backup |
| More passes on both models on competition day (user) | **In progress**: passes 4–5 (`tf_big_p5`, `tf_big2_p5`) | ~−0.1 expected on dev (estimate); rule: use only if the new ensemble beats 4.583 by ≥0.03 on dev |
| Fix the 2 flagged test documents with the single model's output | Optional, not done yet | ~0.0003 on Kaggle (estimate), no training, no answers used |
| Make the repo private | Recommended | rules give zero for sharing code with other teams |

**Built but not used / not built:** `--size medium` Transformer (never needed); a loop guard in decoding
(not built; only 2 test documents affected); an fp16 fallback for T4 (not built; used L4); beam 5 (no gain).

---

## 12. Likely discussion questions (short answers)

- **Why character level?** Franco→Arabic is mostly letter-to-letter; letters have no unseen-word problem (words got 46% CER).
- **Why cut documents into pieces?** Documents are ~2,000 characters; attention cost grows with length², and pieces give ~10M training examples. At prediction we cut, translate, and glue back exactly.
- **Why split before cutting?** So no sentence of a dev/test document is seen in training (no leakage).
- **How is CER computed?** Total Levenshtein character edits ÷ total reference characters over the set; spaces and new lines count.
- **What is teacher forcing?** In training the decoder reads the true previous letter; at prediction it reads its own guess.
- **What is attention?** At each output letter the decoder weighs all input positions to decide which Franco letters matter now.
- **Why did the Transformer beat the BiLSTM?** Not at equal size (7.41 vs 7.57); it wins because it scales: 42M weights + all data, trained in parallel. The BiLSTM was capacity-limited.
- **What is label smoothing and why is train loss > dev loss?** Targets are 90% on the right letter, 10% spread; it prevents over-confidence and sets a loss floor ~0.83; dropout is also train-only.
- **Beam search?** Keep K best partial outputs, score by average log-probability (length-normalised), pick the best finished one. K=3: −0.1.
- **Checkpoint averaging?** Average weights of the last snapshots of one run → a smoother model. Only within one run.
- **Ensemble?** Average two independently trained models' probabilities each step; −0.05 because they make similar mistakes.
- **How did you avoid overfitting to dev?** devmini only for training checks; rules set before results; test_internal scored once.
- **Why remove broken documents from dev?** Their Franco is cut off — the answer contains text that isn't in the input. They inflated CER by 5 points and the hidden test doesn't have them.
- **What are the remaining errors?** Vowel letters and hamza choices Franco doesn't show, letter confusions in rare words, word splits, missing text in long documents.
- **What would you do with more time?** Longer training / bigger Transformer, more ensemble members, a loop guard, training on whole lines to learn context across sentences.
- **Where does the hidden test's format enter?** `special.py` (digits, punctuation) and `predict.translate_documents` (same path for dev and test).

---

## 13. Repository and files (where everything is)

```
src/no2ta/   normalize.py special.py pieces.py split.py vocab.py data.py features.py
             models/{baselines,lstm_attn,transformer,ensemble}.py train.py decode.py predict.py
             metrics.py average.py error_analysis.py check_submission.py
tests/       pytest suite (80 tests)      demo/app.py   Gradio demo (all models selectable)
notebooks/   01_eda.ipynb · colab_train.ipynb · colab_competition.ipynb · colab_pass5_model{1,2}.ipynb
results/     results.csv (every model's scores) · error_analysis.csv · error_confusions.csv
report/      latex/ (the report; \todo marks the gaps) · runs/*/log.csv · eda_brief.md · this file
CLAUDE.md    short project state for AI assistants   README.md   setup and usage
```
Not in git (gitignored): `data/` (raw + processed data, test files in `data/test/`), `checkpoints/`, `predictions/`.

**Google Drive `My Drive/no2ta/`** (owner's account, shared with the team):
`no2ta_data.zip` (processed data; old answer keys) · `test_like_v2/` (current keys) · `test.csv` ·
`runs/tf_big`, `tf_big_p3` (model 1), `tf_big2` (model 2), `final_scores/` (all final predictions) ·
`laptop_models/no2ta_laptop_models.zip` (BiLSTMs, tf_small, lookup + their dev predictions) ·
`competition_parts/`, `submission_ensemble.csv`, `submission_single.csv` · new: `runs/tf_big_p5`, `tf_big2_p5`, `final_scores_p5/`.

**Commands**
```
uv sync                                                    # install
uv run pytest -q                                           # tests
uv run python -m no2ta.predict --model checkpoints/final/model1.pt,checkpoints/final/model2.pt --beam 3 --input X.csv --output Y.csv
uv run python -m no2ta.metrics --pred Y.csv [--ref data/processed/test_like/test_internal.csv]
uv run python -m no2ta.check_submission --input test.csv --submission Y.csv
uv run python -m no2ta.error_analysis                      # rebuild results/error_analysis.csv
uv run python scripts/make_figures.py                      # rebuild the report figures
uv run python demo/app.py                                  # demo at http://127.0.0.1:7860
```

---

## 14. Status and next steps (for whoever continues)

**Done:** data pipeline, 3 features, 4 model types, beam/averaging/ensemble, final model, error analysis,
demo, README, report draft, competition submissions (ensemble 0.02346 public).

**In progress (15 Dec, from 3 pm):** passes 4–5 for both big models on Colab (`colab_pass5_model1/2.ipynb`,
~3.5 h on A100). Then:
1. Cell 8 of each notebook: avg2/4/8 dev scores (in `runs/final_scores_p5/`).
2. Score the new ensemble (best average of each) on dev. **Use it only if it beats 4.583% by ≥0.03.**
3. If it wins: score it once on test_internal; predict the test (competition notebook with new model paths);
   submit; mark it final with the current ensemble. Add rows to `results/results.csv`; run `error_analysis`
   with `--pred ensemble_p5=...`; copy the new `log.csv` files to `report/runs/` and rerun `make_figures.py`;
   point the demo/README/CLAUDE.md at the new files. If it doesn't win: one sentence in the report.

**Report to finish (`report/latex`, search `\todo`):** team names, workload table, demo screenshot
(`figures/demo.png`), a competition section (§9 above), the 4.637 vs 4.631 note (§10). Recompile with XeLaTeX.

**Other open items:** download the final models to a laptop (`checkpoints/final/model1.pt`, `model2.pt`) for the
demo; optional fix for the 2 flagged documents; laptop cleanup (`last.pt` files, the local zip, old keys
backup); make the GitHub repo private; upload deliverables to Classroom.
