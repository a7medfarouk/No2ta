# No2ta — project state and context (as of 2026-12-16)

Franco (Arabizi) → Egyptian Arabic, character level. Cairo University NLP course, Fall 2026, team of 4:
Abdelrahman Ahmed Ragab, Abdelrahman Mostafa Radwan, Ahmed Mohamed Farouk, Mohamed Raed Sayed.
**State: finished.** Kaggle competition closed 2026-12-16; report written (`report/No2ta__Final__Report.pdf`);
what remains is the discussion (each member's understanding is graded).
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
- Model 1: `runs/tf_big_p7/avg2.pt` (seed 42; cooldown stopped after epoch 33 = 6.6 passes) = `checkpoints/final/model1.pt`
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

Gains on the big model: 2nd pass −0.40, 3rd pass −0.20, passes 4–5 −0.21, passes 6–7 (LR cooldown) −0.08,
beam 3 ≈ −0.1 (beam 5 adds nothing), averaging ≈ −0.07 at 3 passes (little after the cooldown), ensemble −0.03 to −0.05.

Tried and rejected (rule: ≥0.02 better on dev): MBR of 3 outputs −0.004; LM shallow fusion (10.8M letter LM,
perplexity 3.13) +0.02/+0.06/+0.13 at λ 0.2/0.3/0.4 on the ensemble (helped the small model −0.14/−0.18);
beam length α > 1 no change. Used: balanced cutting (5.81 → 5.77 on the 161 long-sentence dev docs).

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
- The hidden test was a Kaggle in-class competition: 5,668 docs, columns ID/Franco → ID/Egyptian, no line breaks.
  Kaggle's score is about half our dev CER and moved in the same order every time.

## Data
- Raw: `data/raw/dataset.csv` (ID, Franco, Egyptian). Built by `python -m no2ta.split all` (~14 min).
- `data/processed/pieces/train_2m_{1..5}.tsv`: 5 random slices ≈1.86M pieces each (9.31M total); one slice = one "epoch"; 5 epochs = one pass. `train_100k.tsv` ⊂ slice 1. `pieces/{dev,devmini,test_internal}.tsv`: pieces for dev loss.
- `data/processed/test_like/{dev,test_internal,devmini}.csv`: **answer keys** (whole docs, ID/Franco/Egyptian), 1,713 / 1,698 / 200 docs (devmini = first 200 of dev). Updated with TA punctuation on 2026-12-12; old copies in `test_like_before_punct/` and `test_like_full/`.
- Fingerprints of the pieces: `pieces.sha256` (in the data zip).

## Code map (`src/no2ta/`)
normalize.py (cleaning) · special.py (TA rules, answer keys, punctuation) · pieces.py (cut/glue) · split.py (build data) ·
vocab.py, data.py (batching) · models/{baselines,lstm_attn,transformer,ensemble,char_lm,fusion}.py · train.py ·
decode.py (NeuralTranslator) · predict.py (`--cut balanced`, `--alpha`, `--lm`) · metrics.py · average.py ·
error_analysis.py · combine.py (MBR) · train_lm.py · check_submission.py. Tests: `uv run pytest` (95 pass).
Other folders: `demo/app.py` (Gradio) · `scripts/make_figures.py` · `report/latex` (XeLaTeX) · `report/runs/*/log.csv` ·
`results/` (results.csv, error_analysis.csv) · `docs/` (walkthrough.md for the discussion, EDA brief, plans).

## Commands
```
uv run python -m no2ta.train --model transformer --size big --data slices --epochs 15 --max-tokens 48000 \
    --lr 7e-4 --warmup 1000 --eval-every 500 --patience 40 --save-every 2000 --keep 8 --seed 42 --out RUN_DIR [--resume]
uv run python -m no2ta.average --run RUN_DIR --last 2                      # -> RUN_DIR/avg2.pt
uv run python -m no2ta.predict --model A.pt,B.pt --beam 3 --input X.csv --output Y.csv   # comma = ensemble
uv run python -m no2ta.metrics --pred Y.csv --ref data/processed/test_like/test_internal.csv
uv run python -m no2ta.check_submission --input hidden_test.csv --submission submission.csv
uv run python -m no2ta.error_analysis --pred NAME=predictions/X.csv          # updates results/ by run name
uv run python scripts/make_figures.py                                          # report figures
uv run python demo/app.py                                                      # demo at http://127.0.0.1:7860
```
Big model needs ~18 GB at 48k-token batches (Colab A100); on an 8 GB laptop use `--max-tokens 12000`.

## Colab / Google Drive (owner's Drive, `My Drive/no2ta/`)
- `no2ta_data.zip` (processed data, old keys) · `test_like_v2/` (the 3 current answer keys) · `test.csv` (hidden test input)
- `runs/tf_big_p7`, `runs/tf_big2_p7` (final models; the p7 `log.csv` files hold the whole training history) ·
  earlier `runs/tf_big`, `tf_big_p3`, `tf_big2`, `tf_big_p5/p6`, `tf_big2_p5/p6`
- `runs/final_scores_p5/`: pass 5–7 scores, `dev_ens_final.csv`, `submission_ens_final.csv`, `submission_ens_final_balanced.csv`
- `runs/final_scores/`: the 3-pass predictions · `lm/lm.pt`: the letter LM
- Notebooks in `notebooks/` (open from GitHub in Colab).

## Done
Everything: data pipeline + clean keys · 3 features · lookup, BiLSTM, small/big Transformer · beam search, averaging,
ensemble · 7 passes with LR cooldown · tried methods · competition (finals marked) · error analysis · demo on the
final models · README · report with cover page and workload · walkthrough.

## Left (optional)
- Make the GitHub repo private (the report's cover page has student codes); upload deliverables to Classroom.
- Laptop cleanup: `data/processed/pieces/lm_train.tsv` (~1 GB), failed LM runs in `C:\no2ta_runs` (`lm`, `lm2`, `charlm_smoke`).
