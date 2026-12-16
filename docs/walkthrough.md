# No2ta: walkthrough and handoff (as of 2026-12-16, after the competition)

Team: Abdelrahman Ahmed Ragab, Abdelrahman Mostafa Radwan, Ahmed Mohamed Farouk, Mohamed Raed Sayed.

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

Notebook `notebooks/01_eda.ipynb`, write-up `docs/eda_brief.md`. Key findings → decisions:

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
| **Big Transformer** (`--size big`) | 8 enc / 4 dec layers, d=512, 8 heads, ff 2048, pre-norm, sinusoidal positions, 42.3M weights | 4.63% after 3 passes, **4.34% after 7** (avg2, beam 3) |
| **Ensemble** (`ensemble.py`) | two big Transformers (seeds 42 and 7) averaging their probabilities at every letter | 4.58% (3 passes), **4.31% (7 passes) — the final model** |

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
| **More passes** | pass 2: −0.40; pass 3: −0.20; passes 4–5: −0.21; passes 6–7 (cooldown): −0.08 (model 1) | 5.39 → 4.99 → 4.63 → 4.42 → 4.34 |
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
- **This was the 3-pass choice. The final model changed on 15–16 Dec (§8b).**

## 8b. Passes 4–7 and the final model (15–16 Dec)

- **Training longer, more gently:** both models continued for 4 more passes (epochs 16–35). The schedule is
  `lr = base × min(step/1000, √(1000/step))`; `--resume` with a new `--lr` changes the base from the next step.
  From the logs: model 1 7e-4 → 3.5e-4 from epoch 23, 3.5e-4 all of pass 6, then a **cooldown** halving
  every epoch (8.75e-5, 4.4e-5, 2.2e-5) stopped after epoch 33 (6.6 passes); model 2 7e-4 → 3.5e-4 from epoch
  21, 1.75e-4 in epochs 29–30, then a gentler cooldown 8.75e-5 → 2.2e-5 over epochs 31–35.
  The actual rate is about 0.1 × base at these steps.
- **Snapshot choice:** after 5 and 7 passes, avg2/avg4/avg8/best of each model scored on full dev (beam 3),
  best kept. 7 passes: model 1 avg2 **4.3439%**, model 2 best **4.4003%**. After the cooldown all four
  candidates are within 0.03 (snapshots of a slow run are almost the same model).
- **Ensembles:** 5 passes 4.3930% (rule: beat model 1 alone by ≥0.02 → passed); **7 passes 4.3117%,
  WER 10.76%** (rule: beat the 5-pass ensemble by ≥0.02 → passed by 0.081). Final files: `tf_big_p7/avg2.pt` +
  `tf_big2_p7/best.pt` = `checkpoints/final/model1.pt`, `model2.pt`. Not re-scored on test_internal.
- **Kaggle public:** model 1 (5 passes) 0.02279 · ensemble 5 passes 0.02226 · **ensemble 7 passes 0.02201** ·
  same + balanced cutting 0.02202. Finals marked: the last two. Every step improved Kaggle in the same order as dev.
- **Tried and rejected (rules set before results, ≥0.02 on dev):**
  - **MBR** (`combine.py`): per sentence pick the output closest to the others; ensemble + model 1 + model 2 →
    4.3895 vs 4.3930 (−0.004, 178 docs changed). Fails because the outputs are correlated.
  - **LM shallow fusion** (`models/char_lm.py`, `models/fusion.py`, `train_lm.py`): a 10.8M decoder-only Arabic
    letter LM trained only on our Arabic (perplexity 3.13); score = log p_model + λ·log p_LM (LM's end-of-text
    ignored). Small Transformer: 6.88 → 6.74 (λ 0.2) → 6.70 (λ 0.4), helps. 7-pass ensemble: 4.3328 / 4.3757 /
    4.4441 at λ 0.2 / 0.3 / 0.4, worse. Why: same Arabic as the decoder already learned, without the Franco
    context; fusion gains in the literature come from extra text, which we can't use. A first attempt (the
    translation model with a dummy input as LM) diverged 3 times.
  - **Beam length setting α:** α > 1 changed nothing on a small check; only α = 0 changed outputs (shorter).
- **Used: balanced cutting** (`--cut balanced`): sentences over 384 letters are cut into equal parts instead of
  384 + a short rest. The hidden test has no line breaks (243 sentences over 384). On the 161 dev documents
  (line breaks removed) whose cut changes: small model 11.05 → 10.90, ensemble 5.81 → 5.77.
- **Test input check:** test Franco vs dev Franco: no unseen characters, fewer unseen words (2.90% vs 3.88%),
  shorter docs (median 1,581 vs 1,891), no URLs. Dev is a fair stand-in.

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

Every character edit is classified (the counts add up exactly to the CER edits). For the final (7-pass) ensemble on dev:

| Category | Share of errors |
|---|---|
| other letter errors (wrong 27%, missing 15%, extra 9%) | ~51% |
| vowel letters (ا و ي ى added/dropped) | 19% |
| alef/hamza (أ إ آ vs ا …) | 9% |
| spaces (word split/joined) | 7% |
| missing text (runs of 10+ deleted chars) | 6% |
| diacritics, line breaks, digits, punctuation, ة/ه, ي/ى | each ≤ 2% |

- **Errors are concentrated:** the worst 5% of documents hold ~31% of all errors.
- **Longer documents are harder:** CER 2.9% in the 2nd length quarter vs 5.4% in the longest quarter.
- **3 → 7 passes: −8,100 errors**, almost all single letters (wrong −3,094, vowels −2,160, missing −1,359,
  hamza −700); missing/extra chunks got slightly worse (+345). Model 1, model 2 and the ensemble have the same
  error mix (within 0.1 points per category), so the ensemble gains only 0.03.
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
| More passes on both models on competition day (user) | **Done**: passes 4–7 | 4.583 → 4.393 (5 passes) → 4.312 (7 passes) on dev |
| Lower the learning rate even more for pass 7 (user) | **Done** (cooldown) | −0.08 per model on top of pass 5 |
| MBR on set A only (user) | Rejected | −0.004, below the 0.02 rule |
| A small language model in decoding (user's idea) | Built, rejected for the final | helped the small model, hurt the ensemble at every λ |
| n-gram LM instead (user) | Not built | research: neural LM stronger; same data problem |
| Compare the test input with dev (user) | **Done** | dev is a fair stand-in |
| Balanced cutting of long sentences | **Used** (2nd final submission) | −0.04 on the long-sentence documents |
| Beam length setting α | Not used | no change for α > 1 |
| Demo: only the final ensemble (beam 3 / greedy) + earlier models (user) | **Done** | single-model options were just weaker versions of the final |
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
- **What would you do with more time?** A more different second model for the ensemble, a loop guard, training on whole lines to learn context across sentences. More passes would give less each time (−0.21, then −0.08).
- **Why lower the learning rate at the end (cooldown)?** Late in training the steps mostly jiggle around a good point; smaller steps let the model settle into it. Measured −0.08 per model for passes 6–7.
- **Why didn't the language model help?** It learned the same Arabic as the decoder, without seeing the Franco; for a strong model it is a worse second opinion. It only helps a lot with extra text, which the rules forbid. It did help the weak small model.
- **What is MBR?** Pick, per sentence, the candidate that agrees most with the others (smallest total edit distance). It needs different candidates; ours were too similar (−0.004).
- **Where does the hidden test's format enter?** `special.py` (digits, punctuation) and `predict.translate_documents` (same path for dev and test).

---

## 13. Repository and files (where everything is)

```
src/no2ta/   normalize.py special.py pieces.py split.py vocab.py data.py features.py
             models/{baselines,lstm_attn,transformer,ensemble,char_lm,fusion}.py train.py decode.py predict.py
             metrics.py average.py error_analysis.py check_submission.py combine.py train_lm.py
tests/       pytest suite (95 tests)      demo/app.py   Gradio demo (final ensemble beam 3/greedy + earlier models)
notebooks/   01_eda.ipynb · colab_train.ipynb · colab_competition.ipynb · colab_pass5_model{1,2}.ipynb
results/     results.csv (every model's scores) · error_analysis.csv · error_confusions.csv
report/      latex/ (the report) · runs/*/log.csv · No2ta__Final__Report.pdf
docs/        this file · eda_brief.md · data pipeline summary · the project plans
CLAUDE.md    short project state for AI assistants   README.md   setup and usage
```
Not in git (gitignored): `data/` (raw + processed data, test files in `data/test/`), `checkpoints/`, `predictions/`.

**Google Drive `My Drive/no2ta/`** (owner's account, shared with the team):
`no2ta_data.zip` (processed data; old answer keys) · `test_like_v2/` (current keys) · `test.csv` ·
`runs/tf_big`, `tf_big_p3` (model 1), `tf_big2` (model 2), `final_scores/` (all final predictions) ·
`laptop_models/no2ta_laptop_models.zip` (BiLSTMs, tf_small, lookup + their dev predictions) ·
`competition_parts/`, `submission_ensemble.csv`, `submission_single.csv` · `runs/tf_big_p5..p7`, `tf_big2_p5..p7`,
`final_scores_p5/` (pass 5–7 scores, `dev_ens_final.csv`, `submission_ens_final.csv`, `submission_ens_final_balanced.csv`) · `lm/lm.pt` (the letter LM).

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

**Done:** data pipeline, 3 features, 4 model types, beam/averaging/ensemble, 7 passes with a learning-rate
cooldown, final model (7-pass ensemble, dev 4.31%, Kaggle 0.02201), tried methods (MBR, LM fusion, balanced
cutting), error analysis on the final model, demo on the final models, README, report (all sections updated),
competition finals marked (ensemble 7 passes, with and without balanced cutting).

**Left:**
1. Report (`report/latex`, search `\todo`): team names, workload table, demo screenshot (`figures/demo.png`).
   Recompile with XeLaTeX and check the new tables fit the page (Tables 5, 9 and the tried-methods table).
2. Optional: score the final ensemble on test_internal (~25 min A100) for one more independent number.
3. Optional: copy the pass 5–7 `log.csv` files from Drive into `report/runs/` to extend the training-curve figure.
4. Make the GitHub repo private; upload deliverables to Classroom; laptop cleanup
   (`data/processed/pieces/lm_train.tsv`, failed LM runs in `C:\no2ta_runs`).
