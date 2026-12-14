# No2ta

**Franco (Arabizi) → Egyptian Arabic script, letter by letter.**
No2ta takes Egyptian Arabic written in Latin letters and digits (`ana 3ayza aroo7 el gam3a`) and writes it in
Arabic script (أنا عايزة أروح الجامعة). Course project for NLP, Fall 2026, Cairo University.
Only the provided training data is used: no external data, no pretrained models.

## Results

The final model is an **ensemble of two 42M-parameter letter Transformers, decoded with beam search (beam 3)**.
CER = character error rate, WER = word error rate, both on whole documents (lower is better).

| Model | Input feature | Dev CER | Dev WER |
|---|---|---|---|
| Word lookup (baseline) | words | 14.08% | 20.13% |
| BiLSTM + attention, 100k pieces | words | 46.06% | 57.12% |
| BiLSTM + attention, 100k pieces | one-hot letters | 8.38% | 22.08% |
| BiLSTM + attention, 100k pieces | learned letters | 7.57% | 19.00% |
| Small Transformer (6.5M), 100k pieces | learned letters | 7.41% | 19.90% |
| BiLSTM + attention, all data | learned letters | 6.17% | 15.64% |
| Big Transformer (42M), model 1 | learned letters | 4.63% | 11.64% |
| **Ensemble of model 1 + model 2 (final)** | learned letters | **4.58%** | **11.53%** |

On the held-out internal test set the final model scores **CER 4.54%, WER 11.38%**.
Every number is in [`results/results.csv`](results/results.csv); the full story (data, features, models,
error analysis) is in the report: [`report/latex/`](report/latex/) (source) and the compiled PDF in [`report/`](report/).

## Setup

Needs [uv](https://docs.astral.sh/uv/) and, for reasonable speed, an NVIDIA GPU.

```
git clone https://github.com/a7medfarouk/No2ta.git
cd No2ta
uv sync
```

On Windows and Linux `uv sync` installs PyTorch with CUDA 13.2 (needs a recent NVIDIA driver).
Check the GPU is seen: `uv run python -c "import torch; print(torch.cuda.is_available())"`.

### Files that are not in git

Data, model weights and predictions are **not** in this repository (`data/`, `checkpoints/`,
`predictions/` and `*.pt` are gitignored). Team members get them from the team's shared Drive folder
`no2ta/`. Unzip every zip **into the repo root** so the paths line up.

| What | From the shared `no2ta/` folder | Where it goes | Needed for |
|---|---|---|---|
| Processed data | `no2ta_data.zip` | repo root (creates `data/processed/...`) | training, scoring |
| Current answer keys | the 3 files in `test_like_v2/` | copy **over** `data/processed/test_like/` | scoring (the zip has the old keys) |
| Final model 1 | `runs/tf_big_p3/avg2.pt` | `checkpoints/final/model1.pt` | prediction, demo |
| Final model 2 | `runs/tf_big2/avg4.pt` | `checkpoints/final/model2.pt` | prediction, demo |
| Earlier models | `no2ta_laptop_models.zip` (top level of `no2ta/`) | repo root (creates `checkpoints/...`, `predictions/...`) | demo (all models), comparisons |
| Final predictions | `runs/final_scores/` | `predictions/` | error analysis without re-predicting |

To rebuild the data from the raw file instead, put it at `data/raw/dataset.csv` and run
`uv run python -m no2ta.split all` (a few minutes; it writes `data/processed/`).

## Usage

All commands run from the repo root.

**Translate** a CSV with columns `ID, Franco` into a CSV with `ID, Egyptian`:
```
# final model: the ensemble (two paths joined by a comma), beam 3
uv run python -m no2ta.predict --model checkpoints/final/model1.pt,checkpoints/final/model2.pt --beam 3 --input X.csv --output Y.csv

# faster: one model, greedy
uv run python -m no2ta.predict --model checkpoints/final/model1.pt --input X.csv --output Y.csv
```
Measured on an RTX 3060 for 200 development documents: ensemble + beam 3 took 155 s,
model 1 + beam 3 took 84 s, model 1 greedy took 30 s. On a CPU it is much slower.

**Score** predictions against an answer key (CER, WER, exact match):
```
uv run python -m no2ta.metrics --pred Y.csv --ref data/processed/test_like/test_internal.csv
```

**Error analysis** (error categories, CER by length, common wrong words):
```
uv run python -m no2ta.error_analysis --pred ensemble=predictions/dev_ensemble.csv
```
Repeat `--pred name=path` for several models. It writes `results/error_analysis.csv`,
`results/error_confusions.csv` and, per model, `predictions/error_examples_<name>.txt`.

**Demo** (Gradio web app; Franco in, Arabic out, pick any model):
```
uv run python demo/app.py
```
Then open http://127.0.0.1:7860. The ensemble is the default. Every model is listed; picking one whose file
is not in `checkpoints/` shows an error naming the missing file (see the table above for where to get it).

**Train** (the big model; settings used for the final models):
```
uv run python -m no2ta.train --model transformer --size big --data slices --epochs 15 --max-tokens 48000 \
    --lr 7e-4 --warmup 1000 --eval-every 500 --patience 40 --save-every 2000 --keep 8 --seed 42 --out RUN_DIR
uv run python -m no2ta.average --run RUN_DIR --last 2        # averages the last 2 snapshots -> RUN_DIR/avg2.pt
```
`--resume` continues a run. The big model needs about 18 GB of GPU memory at `--max-tokens 48000`
(we trained it on a Colab A100 with [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb));
on an 8 GB GPU use `--max-tokens 12000`. Smaller models: `--model lstm --repr {onehot,char,word}`,
or `--model transformer --size small`, with `--data train_100k`. Keep `--out` outside OneDrive.

**Tests:** `uv run pytest` · **Report figures:** `uv run python scripts/make_figures.py`

## Test day

The hidden test comes one day before delivery.

1. Save the TAs' file as `hidden_test.csv`.
2. Predict with the final model:
   ```
   uv run python -m no2ta.predict --model checkpoints/final/model1.pt,checkpoints/final/model2.pt --beam 3 --input hidden_test.csv --output submission.csv
   ```
3. Check it; it must print `OK ... ready to send`:
   ```
   uv run python -m no2ta.check_submission --input hidden_test.csv --submission submission.csv
   ```
4. Match the platform's format exactly (column names as in its sample file), submit early once to confirm
   multi-line answers are read correctly, then submit the final file.

On Colab, run the setup cells and then only the **test-day cell** at the end of the notebook.
Never use "Run all" on test day: it would start training again.

## Repository map

| Path | What it holds |
|---|---|
| `src/no2ta/normalize.py` | light cleaning (only what a model could never predict) |
| `src/no2ta/special.py` | the TA rules for the hidden test: digits, punctuation, answer keys |
| `src/no2ta/split.py` | split by document into train / dev / test, then cut into pieces |
| `src/no2ta/pieces.py` | cut documents into aligned pieces, and glue predictions back |
| `src/no2ta/vocab.py`, `features.py` | text ↔ IDs; the three input features (one-hot letters, learned letters, words) |
| `src/no2ta/data.py` | batches by token budget |
| `src/no2ta/models/` | `baselines.py` (word lookup), `lstm_attn.py` (BiLSTM + attention), `transformer.py`, `ensemble.py` |
| `src/no2ta/train.py` | training loop |
| `src/no2ta/average.py` | checkpoint averaging |
| `src/no2ta/decode.py` | greedy and beam-search decoding |
| `src/no2ta/predict.py` | documents in, documents out, for any model |
| `src/no2ta/metrics.py` | CER, WER, exact match |
| `src/no2ta/error_analysis.py` | error categories and examples |
| `src/no2ta/check_submission.py` | checks a submission file before sending |
| `demo/app.py` | Gradio demo |
| `tests/` | unit tests |
| `notebooks/` | data exploration and the Colab training / test-day notebook |
| `scripts/` | data checks and the report figures |
| `results/` | every model's scores and the error-analysis tables (numbers only) |
| `report/` | the report (LaTeX source, figures, training logs, compiled PDF) |
| `CLAUDE.md` | the team's running notes: project state, decisions, all results |
