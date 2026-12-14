# No2ta report (LaTeX)

## Compile

The report uses Arabic text, so it needs **XeLaTeX** and the **Amiri** font (both on Overleaf).

- **Overleaf:** upload this whole folder (`main.tex`, `sections/`, `figures/`), then
  Menu → Compiler → **XeLaTeX**, and recompile.
- **Locally** (TeX Live or MiKTeX with the Amiri font): `xelatex main.tex` twice (for the table of contents).

## Layout

- `main.tex`: preamble, title, the order of the sections.
- `sections/NN_*.tex`: one file per section, so teammates can edit in parallel.
- `figures/*.pdf`: made by `uv run python scripts/make_figures.py` from
  `results/*.csv` and `report/runs/*/log.csv`. Re-run it if those change; don't edit the figures by hand.
  The `.png` copies are only previews.

Helpers: `\ar{...}` for Arabic, `\fr{...}` for Franco, `\todo{...}` for red placeholders.

## Still to fill in (search for `\todo`)

- team member names (`main.tex`, `\author`)
- the workload division (`sections/10_workload.tex`)
- a demo screenshot: save it as `figures/demo.png`, then in `sections/09_system_demo.tex`
  uncomment the `\includegraphics` line and delete the placeholder box

## Rules

- Every number comes from `results/results.csv`, `results/error_analysis.csv`, the run logs or
  `CLAUDE.md`. Estimates are labelled as estimates.
- No dataset text: examples are the project document's sentences and single common words.
