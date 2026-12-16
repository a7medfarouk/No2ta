# No2ta — project state and context (as of 2026-12-16)

Franco (Arabizi) → Egyptian Arabic, character level. Cairo University NLP course, Fall 2026, team of 4.
Teams are ranked by **CER** on a hidden test given **one day before delivery (week 13)**.
Course requires: ≥3 feature representations, ≥2 models, error analysis, a Gradio demo, a report.
No external data, no pretrained models.

## How to work with us (rules for Claude)
- **Agree the plan first; don't write or run code until we say "start".** Don't overengineer.
- Explain simply. Keep measured facts separate from estimates/assumptions.
- Commit messages: one simple line. We normally commit and push ourselves unless we ask.
- Data never goes into git (`data/`, `predictions/`, `checkpoints/` are gitignored). Don't publish dataset text.
- Decide by measurement, with the decision rule set **before** seeing results; don't move goalposts.

## Final result (the model to use)
**Ensemble of two big Transformers after 7 passes + beam 3 + TA punctuation rule.**
- Model 1: `runs/tf_big_p7/avg2.pt` (seed 42) = `checkpoints/final/model1.pt`
- Model 2: `runs/tf_big2_p7/best.pt` (seed 7) = `checkpoints/final/model2.pt`
- **clean dev: CER 4.31%, WER 10.76%** (not re-scored on test_internal). Kaggle public **0.02201**;
  with `--cut balanced` 0.02202. Both marked final on Kaggle (competition closed 2026-12-16).
- Model 1 alone 4.34%, model 2 alone 4.40%. The old 3-pass ensemble: dev 4.58%, test_internal 4.54%.

## All results (clean dev = 1,713 whole docs; CER / WER)
| Model / setup | CER | WER |
|---|---|---|
| Word lookup (baseline) | 14.08% | 20.15% |
| BiLSTM + **words** (train_100k) | 46.06% | 57.12% |
| BiLSTM + **one-hot letters** (train_100k) | 8.38% | 22.10% |
| BiLSTM + **learned letters** (train_100k) | 7.58% | 19.02% |
| BiLSTM learned letters, all data (5 slices) | 6.17% | 15.65% |
| Small Transformer 6.5M (train_100k) | 7.41% | 19.92% |
| Big Transformer 42M, 1 pass, greedy | 5.39% | 13.76% |
| + 2nd pass (greedy) | 4.99% | 12.50% |
| + avg2 + beam 3 (test_internal 4.81%) | 4.83% | 12.21% |
| + 3rd pass (new punctuation keys) | 4.63% | 11.64% |
| Model 2 alone (avg4, beam 3) | 4.71% | 11.82% |
| Ensemble model 1 + model 2, beam 3 (3 passes) | 4.58% | 11.53% |
| Ensemble, 5 passes | 4.39% | 10.96% |
| Model 1, 7 passes (avg2, beam 3) | 4.34% | 10.83% |
| **Ensemble, 7 passes (final)** | **4.31%** | **10.76%** |

Gains on the big model: 2nd pass −0.40, 3rd pass −0.20, beam 3 ≈ −0.1 (beam 5 adds nothing),
averaging last 2 copies ≈ −0.07 (older copies help less or hurt), ensemble −0.05.

## Key findings (for the report)
- **Broken documents** (Franco and Arabic with different line counts; mostly the Franco is cut off)
  were 5.15 of the old 10.00 CER points. Removed from dev/test keys (hidden test won't have them).
- Other preprocessing issues are negligible; cutting/gluing documents costs 0.00.
- Features: learned letter embeddings best; words fail (unseen words). Final model uses learned letters (TA Q10 allows).
- BiLSTM is capacity-limited (train loss stuck ~0.965 vs label-smoothing floor ~0.83).
- At equal small size, Transformer ≈ BiLSTM (7.41 vs 7.58); the big model's lead = size + all data.
- Train loss looks much higher than dev loss because of label smoothing (0.1) and dropout — normal.
- Devmini (200 docs) is only for watching training: it is easier and noisy (±0.1); final numbers are on full dev/test_internal.
- Remaining errors: word spelling choices (hamza, multi-word), ambiguity; estimated floor ~0.5–1 point.
- Loops: a very repetitive long input can make the model loop; the checker warns about it.

## TA FAQ (answered 2026) — implemented
- Arabic side: Arabic script only (transliterated English like ميتينج exists); no Arabic in Franco.
- Tashkeel and tatweel appear as in training. We strip tatweel (≈0.01 pt, accepted).
- Complete documents; spaces and `\n` count in CER — documents are rebuilt exactly.
- Digits → Arabic-Indic; commas in numbers → `،` (1,250,000 → ١،٢٥٠،٠٠٠); decimal point stays `.`.
- `% , ; ?` → `٪ ، ؛ ؟`; quotes unchanged; no letter normalization (ا/أ/إ/آ, ي/ى, ة/ه kept).
- Rule `special.to_test_punctuation()`: last step of `make_test_like` (answer keys) and applied to every
  prediction in `predict.translate_documents`. Training pieces deliberately keep the data's own mix.
- Still unknown: submission format (column names), CER corpus-level vs per-row, test size, platform (probably Kaggle).

## Data
- Raw: `data/raw/dataset.csv` (ID, Franco, Egyptian). Built by `python -m no2ta.split all` (~14 min).
- `data/processed/pieces/train_2m_{1..5}.tsv`: 5 random slices ≈1.86M pieces each (9.31M total); one slice = one "epoch"; 5 epochs = one pass. `train_100k.tsv` ⊂ slice 1. `pieces/{dev,devmini,test_internal}.tsv`: pieces for dev loss.
- `data/processed/test_like/{dev,test_internal,devmini}.csv`: **answer keys** (whole docs, ID/Franco/Egyptian), 1,713 / 1,698 / 200 docs (devmini = first 200 of dev). Updated with TA punctuation on 2026-12-12; old copies in `test_like_before_punct/` and `test_like_full/`.
- Fingerprints of the pieces: `pieces.sha256` (in the data zip).

## Code map (`src/no2ta/`)
normalize.py (cleaning) · special.py (TA rules, answer keys, punctuation) · pieces.py (cut/glue) · split.py (build data) ·
vocab.py, data.py (batching) · models/{baselines,lstm_attn,transformer,ensemble}.py · train.py · decode.py (NeuralTranslator) ·
predict.py · metrics.py · average.py (checkpoint averaging) · check_submission.py. Tests: `uv run pytest` (95 pass).

## Commands
```
uv run python -m no2ta.train --model transformer --size big --data slices --epochs 15 --max-tokens 48000 \
    --lr 7e-4 --warmup 1000 --eval-every 500 --patience 40 --save-every 2000 --keep 8 --seed 42 --out RUN_DIR [--resume]
uv run python -m no2ta.average --run RUN_DIR --last 2                      # -> RUN_DIR/avg2.pt
uv run python -m no2ta.predict --model A.pt,B.pt --beam 3 --input X.csv --output Y.csv   # comma = ensemble
uv run python -m no2ta.metrics --pred Y.csv --ref data/processed/test_like/test_internal.csv
uv run python -m no2ta.check_submission --input hidden_test.csv --submission submission.csv
```
Big model needs ~18 GB at 48k-token batches (Colab A100); on an 8 GB laptop use `--max-tokens 12000`.

## Colab / Google Drive (owner's Drive, `My Drive/no2ta/`)
- `no2ta_data.zip` (processed data, old keys) · `test_like_v2/` (the 3 new answer keys)
- `runs/tf_big` (model 1 up to pass 2) · `runs/tf_big_p3` (model 1 pass 3) · `runs/tf_big2` (model 2) · `runs/final_scores/` (all final predictions + score JSONs)
- Notebook: `notebooks/colab_train.ipynb` (open from GitHub in Colab). Ends with **test-day cells** — never "Run all" on test day (it would restart training).
- ~49.7 Colab compute units left (A100 ≈ 13.1 units/hour); test day needs ~5.

## Test day (rehearsed)
1. Upload the TAs' file to Drive as `no2ta/hidden_test.csv` (or use the laptop).
2. Colab: run settings, Drive, code cells, then the test-day cell (ensemble, beam 3) → `no2ta/submission.csv`, then the checker must print `OK ... ready to send`.
3. Laptop fallback: same `predict` + `check_submission` commands with the two model files (~40–60 min estimated).
4. If Kaggle: match `sample_submission.csv` columns exactly; submit early to confirm it parses multi-line answers; pick the final submission.

## Done
Data pipeline + clean keys · 3 features · lookup, BiLSTM, Transformer (small/big) · KV-cache greedy, beam search,
checkpoint averaging, ensemble · 7 passes with LR cooldown · final model · TA punctuation rule · test-day path +
checker · competition submitted · tried: MBR (`combine.py`), LM shallow fusion (`char_lm.py`, `fusion.py`,
`train_lm.py`), balanced cutting (`--cut balanced`, used), beam `--alpha` · error analysis on the final model ·
demo on the final models · README · report updated (`report/latex`, new section `08b_tried.tex`) · walkthrough.

## Left
1. Report: team names, workload table, demo screenshot (`figures/demo.png`); compile with XeLaTeX and check table widths.
2. Optional: final ensemble on test_internal; pass 5–7 `log.csv` files into `report/runs/` for the curve figure.
3. Make the GitHub repo private; upload deliverables to Classroom; laptop cleanup (`lm_train.tsv`, failed LM runs).
