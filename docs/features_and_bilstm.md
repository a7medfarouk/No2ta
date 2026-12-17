# Feature extraction and the BiLSTM

Study notes for the discussion. Values in the small worked examples are **made up** to show the calculation.

---

## Where the code is

| Topic | File | Main functions |
|---|---|---|
| The three representations | [`features.py`](../src/no2ta/features.py) | `source_embedding`, `OneHot`, `Learned` |
| Vocabularies and word splitting | [`vocab.py`](../src/no2ta/vocab.py) | `CharVocab`, `WordVocab`, `word_tokens` |
| Turning pieces into ID batches | [`data.py`](../src/no2ta/data.py) | `TextEncoder`, `PieceData` |
| The BiLSTM with attention | [`models/lstm_attn.py`](../src/no2ta/models/lstm_attn.py) | `LSTMAttn`, `encode`, `forward`, `greedy`, `_step_logits` |
| Training loop, loss, learning rate, building the letter lists | [`train.py`](../src/no2ta/train.py) | `main`, `lr_at`, `char_vocabs` |
| Prediction with a trained model | [`decode.py`](../src/no2ta/decode.py), [`predict.py`](../src/no2ta/predict.py) | `NeuralTranslator`, `translate_documents` |
| CER, WER, exact match | [`metrics.py`](../src/no2ta/metrics.py) | – |
| Word lookup baseline | [`models/baselines.py`](../src/no2ta/models/baselines.py) | `WordLookup` |
| All results | [`results/results.csv`](../results/results.csv) | – |
| Tests | [`tests/test_vocab.py`](../tests/test_vocab.py), [`tests/test_lstm.py`](../tests/test_lstm.py) | – |

---

# Part 1: Feature extraction

How the Franco is turned into numbers: **build a vocabulary → turn each unit into an ID → turn each ID into a vector.** The Arabic output is always letters.

## The three representations

| | One-hot letters (R1) | Learned letters (R2) | Words (R3) |
|---|---|---|---|
| Unit | a letter | a letter | a word |
| Vector | all zeros except one 1 | 128 numbers | 128 numbers |
| Vector size | 191 | 128 | 128 |
| Learned? | no, a fixed table | yes | yes |
| Vocabulary | 191 | 191 | up to 50,000 |

One-hot example with a tiny vocabulary of 6, for a letter with ID 3: `[0, 0, 0, 1, 0, 0]`.

## Vocabularies

Four special symbols in every vocabulary: padding, start, end, unknown.

| Vocabulary | Counted on | Rule | Size |
|---|---|---|---|
| Franco letters | `train_2m_1` (1.86M pieces) | seen at least 20 times | 191 |
| Arabic letters | `train_2m_1` | seen at least 20 times | 165 |
| Franco words | the run's own data, `train_100k` | seen at least twice, 50,000 most common | up to 50,000 |

- The letter lists are built **once** and reused by every run, so all models use the same IDs.
- The word list comes from the data the model trains on, because a word it never sees would have an untrained vector.
- The threshold of 20 was not tuned.

## How words are split

The Franco is **lowercased** (only inside this representation), and each punctuation mark becomes its own token:

`Ana 3ayez el Meeting, bokra?` → `ana` `3ayez` `el` `meeting` `,` `bokra` `?`

## Unknown letters and words

- Anything outside the vocabulary becomes `<unk>`, which has its own trained vector.
- A rare Arabic character in the target becomes `<unk>` too. If the model predicts `<unk>`, nothing is written.
- **Words:** `<unk>` is common and hides the whole word, so the model often leaves it out.
- **Letters:** `<unk>` is very rare, so the cost is tiny. A new word is still spelled with known letters.

## The fair comparison

Same BiLSTM, same data (`train_100k`), same settings and seed. **Only the representation changes.**

| Representation | Weights | CER | WER | Exact match |
|---|---|---|---|---|
| One-hot letters | 4.07M | 8.38% | 22.08% | 0.06% |
| **Learned letters** | **3.97M** | **7.57%** | **19.00%** | 0.06% |
| Words | 10.3M | 46.06% | 57.12% | 0.00% |

- **Words fail:** Franco spelling varies so much that new words keep appearing. In the EDA, 27% of words fell outside a 50k vocabulary. In the error analysis, 28% of the word model's errors are chunks of missing text.
- **Learned beats one-hot:** probably because similar letters (`e`/`i`, capital/small) can get similar vectors. This reason was not tested.
- **The word model has more weights** because its table holds 50,000 vectors instead of 191.
- **All later models use learned letters.**

**Context is not a separate feature.** The model reads the whole piece, so it can tell the `3` in `3ayez` from a number.

---

# Part 2: The BiLSTM with attention

It reads the Franco letters, then writes the Arabic one letter at a time, looking back at the Franco as it writes.

## Overview

```text
Franco letters (length N)
  → embedding                      N × 128
  → ENCODER layer 1 (both ways)    N × 512
  → ENCODER layer 2 (both ways)    N × 512   ← attention looks here
      final states → bridge → decoder's starting (h, c)
  → DECODER: 2-layer LSTM (256)
  → attention → combine → scores for 165 Arabic symbols
```

## Settings and size

| Setting | Value |
|---|---|
| Embedding size | 128 |
| Hidden size | 256 |
| Encoder layers | 2, bidirectional |
| Decoder layers | 2, forward only |
| Attention | Luong, "general" |
| Dropout | 0.2 |

| Part | Weights |
|---|---|
| Encoder | 2,367,488 |
| Decoder LSTM | 921,600 |
| Combine layer | 196,864 |
| Two bridges | 262,656 |
| Attention key layer | 131,072 |
| Embeddings (Franco + Arabic) | 45,568 |
| Output layer | 42,405 |
| **Total** | **3,967,653** |

**2** is how many layers are stacked; **256** is how wide each one is. The decoder only goes forward because the letters ahead don't exist yet.

## Inside one LSTM step

The **state** has two parts, 256 numbers each:

| Part | What it is |
|---|---|
| **c** (cell state) | the memory, carried from step to step |
| **h** (hidden state) | what is shown at this step, taken from c |

| Gate | Decides |
|---|---|
| Forget | how much of the old memory to keep |
| Input | how much of the new letter to add |
| Output | how much of the memory to show as h |

```text
gate = sigmoid( weights × [current input, previous h] )   → between 0 and 1, for each slot
1. gates look at the input and the previous h
2. c is updated
3. h is read from the new c
```

- The **weights are the same** at every position; the **values** in the gates and memory change.
- The memory is **one** vector that keeps being overwritten. What is saved for every position is **h**.
- Nobody tells the model what to keep: backpropagation adjusts the gate weights to reduce the loss.
- Keeping c mostly unchanged unless a gate edits it lets information last over many letters ("long short-term memory").

## The encoder

It reads the **whole piece** (at most 384 characters) before the decoder writes anything.

**Layer 1**
1. **Forward sweep** (positions 1 → N): its own memory and weights, writes 256 numbers per position.
2. **Backward sweep** (N → 1): separate memory and weights, writes 256 per position.
3. **Join** the two at each position: N × 512.

**Layer 2** does the same, but reads layer 1's N × 512 (not the letters), so each item it reads already carries context from both sides. It makes a **new** N × 512 table.

At position 3 of `3ayez`:

| Direction | Has read |
|---|---|
| Forward | `3ay` |
| Backward | `zey` |

**What the encoder passes on**

| What | Used for |
|---|---|
| Layer 2's N × 512 table | attention, at every output letter |
| Layer 2's two final states | starting the decoder, once |

The final states are the forward one (after the **last** letter) and the backward one (after the **first** letter):

```text
forward h (256) + backward h (256) → bridge_h → decoder h (256)
forward c (256) + backward c (256) → bridge_c → decoder c (256)
```

Both decoder layers start with the same copy.

## The decoder

One step writes one Arabic letter:

```text
previous letter (128) + previous (h, c)
      ↓ decoder LSTM
   new h (256)                 "what am I looking for now?"
      ↓ attention over all encoder h
   context (512)               "the relevant part of the Franco"
      ↓ combine [h, context] → 256  (with tanh)
      ↓ output layer → 165 scores → softmax → next letter
```

- At the first step, the previous letter is the start symbol `<s>` and the state comes from the bridge.
- The context is **not** fed back into the LSTM (no "input feeding").
- It stops when it predicts the end symbol (or at a length limit of twice the input plus 10).

## Attention (Luong, "general")

1. Each encoder h (512) is turned into a **key** (256) by a learned layer, once.
2. **Score:** dot product of the decoder's h with each key.
3. **Softmax:** scores become weights that add up to 1. Padding is blocked.
4. **Context:** weighted average of the encoder h vectors.

Example with 3 numbers instead of 256, state `[1, 0, 2]`:

| Franco letter | Key | Calculation | Score | Weight |
|---|---|---|---|---|
| `3` | [2, 1, 1.5] | 1×2 + 0×1 + 2×1.5 | 5 | 0.94 |
| `a` | [1, 2, 0.5] | 1×1 + 0×2 + 2×0.5 | 2 | 0.05 |
| `y` | [0, 1, 0.5] | 1×0 + 0×1 + 2×0.5 | 1 | 0.02 |

(The weights add to 1.01 because of rounding.)

- It depends on the decoder's **state**, not on its position number: Franco and Arabic don't line up (`3ayez` is 5 letters, عايز is 4).
- It doesn't pick one position; it weighs **all** of them.
- We did not plot our attention weights.

**The output layer** works the same way: each of the 165 symbols has its own 256 weights and a bias, its score is a dot product, and softmax turns the scores into probabilities.

## Luong vs Bahdanau

| | Luong "general" (ours) | Bahdanau (2014) |
|---|---|---|
| Score | dot product: state · (W × h) | small network: v · tanh(W·state + U·h) |
| When | after the decoder LSTM, new state | before it, previous state |
| Context goes | into picking the letter | into the LSTM as input |

Luong is simpler and cheaper, and lets training run all decoder steps at once. We did not try Bahdanau.

## Training and prediction

| Setting | Value |
|---|---|
| Loss | cross-entropy, label smoothing 0.1 |
| Optimizer | AdamW, weight decay 0.01 |
| Gradient clipping | 1.0 |
| Learning rate | peak 0.001, 1,000 warm-up steps, then slowly down |
| Batch | about 12,000 letters |
| Stopping | best CER on devmini, early stopping |

| Term | Meaning |
|---|---|
| Teacher forcing | in training, the decoder is given the **true** previous letter |
| Greedy | at prediction, it uses its **own** previous letter and takes the most likely next one |
| Label smoothing | the model is not asked to be 100% sure of the right letter, which reduces overconfidence |
| Gradient clipping | caps very large updates, so training stays stable |

### Batch size

The batch is fixed by **number of letters**, not number of pieces: a batch holds as many pieces as fit while **longest piece × number of pieces** stays under the budget (`PieceData.batches` in [`data.py`](../src/no2ta/data.py)). One batch is one **step**: forward pass, loss, one weight update.

| Model | Budget (letters) | Pieces per batch (average, estimated from the logs) | Hardware |
|---|---|---|---|
| BiLSTM | 12,000 | about 125 | laptop GPU |
| Small Transformer | 12,000 | about 125 | laptop GPU |
| Big Transformer | 48,000 | about 475 | Colab A100 (about 18 GB) |

All pieces in a batch are padded to the longest one:

| Longest piece in the batch | Pieces that fit in 12,000 |
|---|---|
| 50 letters | 240 |
| 300 letters | 40 |

This keeps memory use steady. Pieces of similar length are grouped together, so little is wasted on padding.

### Dropout

In training, a random share of the **values passing through the model** (not the weights) is set to 0, different ones at every step, and the rest are scaled up slightly. The model can't rely on any single signal, so it overfits less. It is **off** for dev and prediction.

| Model | Dropout |
|---|---|
| BiLSTM | 0.2 |
| Transformer | 0.1 |

In the BiLSTM it is applied to both embeddings, between LSTM layers and before the output layer.

### Why the training loss is much higher than the dev loss

| | Training loss | Dev loss |
|---|---|---|
| Label smoothing (0.1) | on | off |
| Dropout | on | off |

With label smoothing, the target is about 90% on the correct letter and the rest spread over all symbols. A perfect model then still has a loss of about **0.83**, not 0.

| Model (end of training) | Train loss | Dev loss |
|---|---|---|
| BiLSTM, all data | 0.96 | 0.22 |
| Big Transformer (model 1) | 0.89 | 0.14 |

So compare each loss only with itself over time.

**Why label smoothing:** it stops the model from being overconfident, which suits data where the same word is spelled in more than one way (انت / إنت). We did not train without it, so its effect was not measured.

## Results

| Run | CER | WER |
|---|---|---|
| BiLSTM, learned letters, 100k pieces | 7.57% | 19.00% |
| BiLSTM, learned letters, all data (1 pass) | 6.17% | 15.64% |

(Word lookup baseline: 14.08% CER.)

The BiLSTM seemed limited by its **size**: its training loss stopped falling (about 0.965, where label smoothing alone allows about 0.83). That is why we moved to the Transformer.

## One-paragraph answer for the discussion

"A 2-layer bidirectional LSTM encoder reads the whole Franco piece, giving 512 numbers per letter. Its final states, through a small bridge, start a 2-layer LSTM decoder with hidden size 256. The decoder writes one Arabic letter at a time, and at each step Luong attention scores every Franco position and takes a weighted average, which is combined with the decoder state to choose the letter."
