# The Transformer (our final model)

Study notes for the discussion. Values in the small worked examples are **made up** to show the calculation.

## Where the code is

| Topic | File | Main names |
|---|---|---|
| The Transformer, greedy and beam search | [`models/transformer.py`](../src/no2ta/models/transformer.py) | `CharTransformer`, `SIZES`, `positions`, `beam` |
| Training loop, loss, learning rate | [`train.py`](../src/no2ta/train.py) | `main`, `lr_at` |
| Batches | [`data.py`](../src/no2ta/data.py) | `PieceData.batches` |
| Averaging snapshots | [`average.py`](../src/no2ta/average.py) | – |
| Ensemble of two models | [`models/ensemble.py`](../src/no2ta/models/ensemble.py) | `Ensemble` |
| Prediction on documents | [`decode.py`](../src/no2ta/decode.py), [`predict.py`](../src/no2ta/predict.py) | `NeuralTranslator`, `translate_documents` |
| Error analysis | [`error_analysis.py`](../src/no2ta/error_analysis.py), [`results/error_analysis.csv`](../results/error_analysis.csv) | `save_by_run` |
| Demo | [`demo/app.py`](../demo/app.py) | `translate`, `MODELS` |
| Colab notebooks | [`notebooks/`](../notebooks) | `colab_train.ipynb` and the pass 5 ones |
| Tests | [`tests/test_transformer.py`](../tests/test_transformer.py), [`tests/test_ensemble.py`](../tests/test_ensemble.py), [`tests/test_average.py`](../tests/test_average.py) | – |

---

## The idea

It reads the Franco, then writes the Arabic letter by letter, like the BiLSTM, but **every letter looks directly at every other letter** instead of passing a memory along.

| | BiLSTM | Transformer |
|---|---|---|
| Reads the Franco | step by step, both directions | all letters at once |
| Context comes from | the memory (h, c) | self-attention |
| Order comes from | reading in order | position codes |
| Decoder sees all encoder outputs | yes (attention) | yes (cross-attention) |

```text
Franco → embedding + position → ENCODER layers ─────────────┐
Arabic so far → embedding + position → DECODER layers ← looks at it
                                            → output layer → next letter
```

## Sizes

| | Small | **Big (final)** |
|---|---|---|
| Encoder / decoder layers | 4 / 3 | **8 / 4** |
| Width (numbers per letter) | 256 | **512** |
| Attention heads | 4 (64 each) | **8 (64 each)** |
| Feed-forward size | 1,024 | **2,048** |
| Weights | 6.45M | **42.3M** |

In the big model: encoder 25.2M, decoder 16.8M. Feed-forward layers hold about 60% and attention about 40%.

## 1. Input: embeddings and positions

```text
letter → ID → embedding (512) × √512 + position code (512)
```

- **Embedding:** a learned vector per letter. Franco and Arabic have their own tables.
- **Position code:** without it, `ab` and `ba` would look the same. It is built from sine and cosine waves, **fixed** (not learned), and depends only on the position.
- **× √512:** brings the embeddings to about the same size as the position codes.

A 300-letter piece becomes a 300 × 512 table.

## 2. Self-attention

Each letter's vector is turned into three vectors by learned layers:

| Vector | Its question |
|---|---|
| Query | what am I looking for? |
| Key | what do I offer? |
| Value | what do I pass on? |

`scores = query · key` → `÷ √64` → `softmax` → `weighted average of the values`

Example: the letter `3` in `3ay`, query `[1, 0, 2]`:

| Looks at | Key | Score | ÷ √3 | Weight | Value |
|---|---|---|---|---|---|
| `3` | [0, 1, 0.5] | 1 | 0.58 | 0.08 | [1, 0] |
| `a` | [2, 1, 1.5] | 5 | 2.89 | 0.78 | [0, 1] |
| `y` | [1, 2, 0.5] | 2 | 1.15 | 0.14 | [1, 1] |

New vector for `3` = **[0.22, 0.92]**. (The example has 3 numbers, so it divides by √3.)

All letters do this at the same time: 300 × 512 in, 300 × 512 out.

## 3. Multiple heads

8 heads run side by side, each with its own query, key and value layers on 64 numbers. Their results are joined (8 × 64 = 512) and mixed by one more linear layer.

**Why:** different heads can look at different things (neighbours, word boundaries, other words). This is an illustration; we did not inspect our heads.

## 4. What is around attention

One encoder layer:

```text
x = x + self_attention( normalize(x) )
x = x + feed_forward(   normalize(x) )
```

| Part | What it does |
|---|---|
| Feed-forward | `512 → 2048 → ReLU → 512`, on each letter separately, same weights for all letters |
| Skip connection (`x +`) | a block only learns what to change; information isn't lost; training signals pass back easily |
| Layer normalization | rescales each letter's vector so training stays stable |
| Pre-norm | normalization comes **before** each block, which is more stable for deep models |
| Dropout 0.1 | training only |

**Layer normalization** of `[2, 4, 6]`: subtract the average (4) → `[-2, 0, 2]`; divide by the spread (1.63) → `[-1.22, 0, 1.22]`; then a learned stretch and shift.

Each layer has its own weights and builds on the previous layer's output. Only the last (8th) layer's output goes to the decoder.

## 5. The decoder

Input: the Arabic written so far, starting with `<s>`. Each of the 4 layers does:

```text
x = x + masked_self_attention( normalize(x) )        ← what have I written?
x = x + cross_attention( normalize(x), encoder )     ← which Franco letters matter now?
x = x + feed_forward( normalize(x) )
```

- **Cross-attention:** the query comes from the decoder; the keys and values come from the encoder's outputs. All outputs get a weight; nothing is just picked.
- **Output:** the last letter's vector (512) → 165 scores → softmax → next letter.

**The mask:** a letter can't see the ones after it. Writing `عايز`:

| Position | Can see | Must predict |
|---|---|---|
| `<s>` | `<s>` | ع |
| ع | `<s>` ع | ا |
| ا | `<s>` ع ا | ي |
| ي | `<s>` ع ا ي | ز |
| ز | `<s>` ع ا ي ز | `</s>` |

In training all rows are computed at once from the correct Arabic (teacher forcing), so the mask is what hides the answer. At prediction it goes one letter at a time, keeping earlier keys and values in a **cache** (for speed only). The encoder runs once per piece.

## 6. Training

| Setting | Small | Big |
|---|---|---|
| Data | `train_100k` | all 9.31M pieces, 7 passes |
| Batch (letters) | 12,000 (about 125 pieces) | 48,000 (about 475 pieces) |
| Peak base learning rate | 0.0005 | 0.0007, lowered later |
| Warm-up steps | 4,000 | 1,000 |
| Hardware | laptop GPU, about 16 min | Colab A100, bf16, about 86 min per pass |

A **pass** is all 5 slices. The batch is fixed by letters (longest piece × number of pieces), and one batch is one weight update. Pieces per batch are estimates from the logs.

| Setting | Meaning |
|---|---|
| Cross-entropy loss | −log of the probability given to the correct letter, padding ignored |
| Label smoothing 0.1 | target is about 90% on the correct letter, not 100% |
| AdamW, weight decay 0.01 | Adam (own step size per weight, momentum) plus slightly shrinking the weights |
| Gradient clipping 1.0 | very large updates are scaled down |
| Dropout 0.1 | 10% of the **values** (not weights) set to 0, in training only |

**Label smoothing** stops overconfidence, which suits inconsistent spelling (انت / إنت). We did not train without it.

**Why train loss (0.89) is far above dev loss (0.14):** label smoothing and dropout are on for training and off for dev. With smoothing, a perfect model still has a loss of about 0.83.

### Learning rate

Rises for 1,000 steps, then falls: `lr = base × min(step/1000, √(1000/step))`. We lowered the **base** by hand late in training, ending with a **cooldown**:

| Epochs | Model 1 (seed 42) | Model 2 (seed 7) |
|---|---|---|
| 1-15 | 7e-4 | 7e-4 |
| 16-30 | 7e-4, then 3.5e-4 from epoch 23 | 7e-4, 3.5e-4 from epoch 21, 1.75e-4 for 29-30 |
| 31-35 | 8.75e-5 → 2.2e-5, stopped after epoch 33 (6.6 passes) | 8.75e-5 → 2.2e-5 over epochs 31-35 |

### What we measured during training

| | devmini (200 documents) | dev pieces (`dev.tsv`) |
|---|---|---|
| Cut like | prediction | training |
| Measures | CER | loss |
| Used for | `best.pt` | checking that learning is healthy |

devmini is noisy (about ±0.1), so final choices used the **full dev set** (1,713 documents).

### Averaging and two models

- A snapshot was saved every 2,000 steps (the last 8 kept). Averaging the **weights** of the last few smooths out the last random jumps.
- The same setup was trained twice with different **seeds**, so the two models make somewhat different mistakes.

| Final model | Weights |
|---|---|
| Model 1 | average of its last 2 snapshots (`avg2.pt`) |
| Model 2 | its best devmini snapshot (`best.pt`) |

## 7. Prediction

```text
clean the Franco → cut into pieces → both models + beam 3
   → glue the pieces back → fix the punctuation
```

**Greedy** takes the most likely letter each time. **Beam search** keeps the 3 best sequences so far: each is extended with all 165 symbols, and only the best 3 of all candidates survive. A sequence that reaches the end symbol is set aside as finished.

```text
أ (0.6), then best next 0.5 → 0.6 × 0.5 = 0.30
ا (0.4), then best next 0.9 → 0.4 × 0.9 = 0.36   ← greedy would have missed this
```

Probabilities are multiplied (the code adds logarithms), and the score is divided by the length so short outputs aren't favoured.

**Ensemble:** at every letter the two models' probabilities are averaged, then the letter is chosen.

| | ح | ه |
|---|---|---|
| Model 1 | 0.6 | 0.4 |
| Model 2 | 0.2 | 0.8 |
| Average | 0.4 | **0.6** |

## Results (dev, 1,713 documents)

| Model / setup | CER | WER |
|---|---|---|
| Small Transformer (100k pieces) | 7.41% | 19.92% |
| Big, 1 pass, greedy | 5.39% | 13.76% |
| + 2nd pass, greedy | 4.99% | 12.50% |
| + averaging and beam 3 | 4.83% | 12.21% |
| + 3rd pass | 4.63% | 11.64% |
| Ensemble, 3 passes | 4.58% | 11.53% |
| Ensemble, 5 passes | 4.39% | 10.96% |
| Model 1 alone, 7 passes | 4.34% | 10.83% |
| **Ensemble, 7 passes (final)** | **4.31%** | **10.76%** |

Model 2 alone at 7 passes: 4.40%. Kaggle public score of the final model: 0.02201.

| What helped | Gain in CER points |
|---|---|
| 2nd pass | 0.40 |
| 3rd pass | 0.20 |
| Passes 4-5 | 0.21 |
| Passes 6-7 (cooldown) | 0.08 |
| Beam 3 instead of greedy | about 0.1 (beam 5 added nothing) |
| Ensemble | 0.03 to 0.05 |

At the same small size the Transformer was about equal to the BiLSTM (7.41% against 7.58%). The big model's lead comes from its **size and all the data**.

## Methods we tried on top of the model

The rule was set **before** seeing each result: keep it only if it lowers dev CER by at least 0.02.

Code: [`combine.py`](../src/no2ta/combine.py) (MBR), [`train_lm.py`](../src/no2ta/train_lm.py), [`models/char_lm.py`](../src/no2ta/models/char_lm.py), [`models/fusion.py`](../src/no2ta/models/fusion.py) (language model), [`pieces.py`](../src/no2ta/pieces.py) (balanced cutting).

| Method | Without → with (CER) | Decision |
|---|---|---|
| MBR combination (5-pass models) | 4.3930 → 4.3895 | rejected, only 0.004 better |
| Arabic language model, λ = 0.2 / 0.3 / 0.4 | 4.31 → 4.33 / 4.38 / 4.44 | rejected, worse |
| Beam length setting α above 1 | no change | not used |
| Balanced cutting | 5.81 → 5.77 (161 documents) | **used** |

### MBR (minimum Bayes risk) combination

Three translations of each document (the ensemble, model 1, model 2). For each sentence, pick the candidate with the **fewest total character edits** to the other two. A tie goes to the first file. The correct Arabic is not used.

| Candidate | Sentence | Edits to the others | Total |
|---|---|---|---|
| A (ensemble) | أنا رايح الجامعة | B: 1, C: 0 | **1** (chosen) |
| B (model 1) | أنا رايح الجامعه | A: 1, C: 1 | 2 |
| C (model 2) | أنا رايح الجامعة | A: 0, B: 1 | 1 |

**Why it barely helped:** the three are not independent. The ensemble is made from the other two, so it almost always wins.

### Arabic language model (shallow fusion)

A separate model (10.8M weights, perplexity 3.13) trained only on the Arabic side of the training pieces. At each step: `score = our model + λ × language model`.

- It helped the **small** Transformer (6.88 → 6.70, first 300 dev documents) but hurt the big ensemble.
- **Why:** it learned from the same Arabic our models had already learned from, and it does not see the Franco. Large gains usually need extra Arabic text, which the rules did not allow.
- A first attempt, using the translation model with an empty Franco as the language model, diverged three times.

### Beam length setting α

`final score = sum of log probabilities ÷ length^α`. It decides how outputs of different lengths are compared (it is not the number of beams).

| | Sum of logs | Length | α = 0 | α = 1 | α = 2 |
|---|---|---|---|---|---|
| Short output | -2.0 | 4 | **-2.0** | -0.50 | -0.125 |
| Longer output | -2.4 | 6 | -2.4 | **-0.40** | **-0.067** |

We use α = 1 (the average per letter). Values above 1 changed nothing in a small check (small model, 15 documents).

### Balanced cutting

The hidden test had **no line breaks**, so it had more very long sentences (243 over 384 letters, about 1.4% of its characters).

| Method | A 400-letter sentence becomes |
|---|---|
| Original (fill the first part) | about 384 + 16 |
| Balanced (equal parts) | about 200 + 200 |

The small fragment reaches the model with almost no context. Balanced cutting uses as few parts as needed and cuts at the comma or space nearest each equal point. Sentences under 384 are cut as before, and nothing is retrained.

Tested on dev documents with the line breaks removed, the 161 whose cutting changed:

| Model | Before → after |
|---|---|
| Small Transformer | 11.05% → 10.90% |
| Final ensemble | 5.81% → 5.77% (149 fewer errors) |

On Kaggle it made practically no difference (0.02201 without, 0.02202 with). Both were marked as final submissions.

### Why pieces are limited to 384 characters

99.7% of pieces are 384 characters or shorter, so little is lost. A limit is needed because attention grows with the **square** of the length, all pieces in a batch are padded to the longest, and the early models ran on a laptop GPU. The model itself has no length limit (the position codes work for any length), but it never trained on longer pieces. 384 comes from that measurement; we did not tune it.

## Error analysis

Each prediction is lined up with the correct Arabic letter by letter, and every character error goes into **exactly one** category.

| Reference | Prediction | Category |
|---|---|---|
| أنا | انا | hamza/alef |
| رايح | رايحح | extra letter |
| في البيت | فيالبيت | space |
| رايح | راح | vowel letter |

### Where the final model's errors are (128,737 on dev)

| Category | Share |
|---|---|
| Other: wrong letter | 26.6% |
| Vowel letters (ا و ي ى) | 19.2% |
| Other: missing letter | 15.4% |
| Other: extra letter | 9.3% |
| Hamza/alef | 8.7% |
| Space (words split or joined) | 6.9% |
| Missing text (10+ letters in a row) | 6.2% |
| Everything else | 7.7% |

- Vowel letters are the largest **named** category: Franco writes vowels freely.
- Bigger models shrink every category but keep the same mix. The exception: the BiLSTMs sometimes repeated themselves in a loop; the big Transformers never did.
- The worst 5% of documents hold about 31% of all errors.

### What training passes 4-7 fixed (3-pass → 7-pass ensemble, 8,100 fewer errors)

| Category | Change |
|---|---|
| Wrong letter | -3,094 |
| Vowel letters | -2,160 |
| Missing letter | -1,359 |
| Hamza/alef | -700 |
| Missing text (chunks) | +279 |

More training fixed **spelling**, not **missing chunks**.

### Long documents

CER by length, in quarters from shortest to longest: 3.7%, 2.9%, 3.8%, **5.4%** (over 2,216 characters). Our explanation (not measured): long documents more often have cut-off Franco.

### The most common wrong words

| Kind | Example (reference → ours) | Why |
|---|---|---|
| Inconsistent spelling in the data | ان → إن | writers use both; the model picks the common one |
| Formal Arabic in the reference | التي → اللي | the Franco spells the Egyptian word |
| Real ambiguity | Franco `fi` | it can be either of two words |

## The demo

A Gradio web page: type Franco, pick a model, get the Arabic and the time taken.

```powershell
uv run python demo/app.py
```

Then open http://127.0.0.1:7860. It uses the same path as the submission: clean → cut → model → glue → fix punctuation.

**8 models:** the final ensemble with beam 3 (default) or greedy, the small Transformer, the three feature BiLSTMs, the BiLSTM on all data, and the word lookup.

**Speed on the laptop GPU:** 0.1-0.6 s for a short sentence; 1.8 s (beam 3) or 1.4 s (greedy) for a 1,900-character document.

**Worth showing:** the course's four example sentences on the final model, then on the word BiLSTM. The letter models get them right; the word model breaks two on unseen words.

**Before the discussion:** run it once on the laptop you present from. The model files must be in `checkpoints/` (from `Team_13_Models.zip`, they are not in git). Each model loads the first time it is picked.

## An idea we did not try: CTC

CTC is a loss with no decoder: the encoder writes a symbol or a blank at each input position, then repeats are merged and blanks removed.

On its own it would probably be weaker than our model, because each letter is chosen without seeing the others written. As a **second loss on the encoder** it might have helped. We found it too late to test, so this is a guess, not a result.

## One-paragraph answer for the discussion

"Our final model is a character-level Transformer with 8 encoder and 4 decoder layers, width 512 and 8 heads, about 42 million weights. Self-attention lets every letter see every other letter, and the decoder writes the Arabic one letter at a time, looking at all encoder outputs through cross-attention. We trained it from scratch on 9.3 million pieces for 7 passes, lowering the learning rate at the end, trained it twice with different seeds, and at prediction average the two models' probabilities with beam search of size 3. It reaches 4.31% CER on dev."
