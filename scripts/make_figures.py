"""Make the report's figures (PDF) from the committed results and training logs.

    uv run python scripts/make_figures.py      # -> report/latex/figures/*.pdf

Inputs (all in git, no dataset text): results/results.csv, results/error_analysis.csv,
report/runs/<run>/log.csv.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "latex" / "figures"
RUNS = ROOT / "report" / "runs"

# validated categorical palette (fixed order), text inks, recessive grid
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=150)   # quick preview; the report uses the PDF
    plt.close(fig)
    print("->", OUT / f"{name}.pdf")


def features(res: pd.DataFrame) -> None:
    """Feature experiment: same BiLSTM, same 100k pieces, only the input representation changes."""
    runs = [("lstm_onehot", "One-hot letters"), ("lstm_char", "Learned letters"), ("lstm_word", "Words")]
    dev = res[res.eval_set == "dev"].set_index("run")
    x = np.arange(len(runs))
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    for i, (col, label) in enumerate([("cer_pct", "CER"), ("wer_pct", "WER")]):
        vals = [dev.loc[r, col] for r, _ in runs]
        bars = ax.bar(x + (i - 0.5) * 0.36, vals, 0.34, color=C[i], label=label, edgecolor="white", linewidth=1)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2, color=INK)
    ax.set_xticks(x, [label for _, label in runs])
    ax.set_ylabel("Error rate on clean dev (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "features")


def models(res: pd.DataFrame) -> None:
    """Dev CER of every model, best at the top."""
    names = {"lookup": "Word lookup", "lstm_word": "BiLSTM, words (100k)", "lstm_onehot": "BiLSTM, one-hot (100k)",
             "lstm_char": "BiLSTM, learned letters (100k)", "tf_small": "Small Transformer (100k)",
             "lstm_char_full": "BiLSTM, learned letters (all data)", "model2_avg4": "Big Transformer, model 2 (3 passes)",
             "model1_avg2": "Big Transformer, model 1 (3 passes)", "ensemble": "Ensemble (3 passes)",
             "model2_p7": "Big Transformer, model 2 (7 passes)", "model1_p7": "Big Transformer, model 1 (7 passes)",
             "ensemble_p7": "Ensemble (7 passes, final)"}
    dev = res[(res.eval_set == "dev") & res.run.isin(names)].sort_values("cer_pct", ascending=False)
    cap = 16   # the words BiLSTM (46%) is cut at the axis end, its value printed
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    y = np.arange(len(dev))
    colors = [C[1] if r == "ensemble_p7" else C[0] for r in dev.run]
    ax.barh(y, dev.cer_pct.clip(upper=cap), 0.62, color=colors, edgecolor="white", linewidth=1)
    for yi, v in zip(y, dev.cer_pct):
        ax.text(min(v, cap) + 0.2, yi, f"{v:.2f}" + ("  (bar cut)" if v > cap else ""),
                va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [names[r] for r in dev.run])
    ax.set_xlim(0, cap + 3.5)
    ax.set_xticks(range(0, cap + 1, 2))
    ax.set_xlabel("CER on clean dev (%)")
    ax.grid(axis="y", visible=False)
    save(fig, "models")


def curves_small() -> None:
    """Training curves of the train_100k runs (devmini CER checked during training)."""
    runs = [("lstm_onehot", "BiLSTM, one-hot"), ("lstm_char", "BiLSTM, learned letters"),
            ("lstm_word", "BiLSTM, words"), ("tf_small", "Small Transformer")]
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    for i, (run, label) in enumerate(runs):
        log = pd.read_csv(RUNS / run / "log.csv")
        ax.plot(log.step / 1000, 100 * log.cer, color=C[i], label=label)
    ax.set_yscale("log")
    ax.set_yticks([8, 10, 15, 20, 30, 50], ["8", "10", "15", "20", "30", "50"])
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("devmini CER (%, log scale)")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "curves_small")


def curves_big() -> None:
    """The two big Transformers over all 7 passes: devmini CER and dev loss (two panels, one axis each).
    The pass-7 logs hold the whole history (each pass continued a copy of the previous run)."""
    runs = [("tf_big_p7", "Model 1 (seed 42)"), ("tf_big2_p7", "Model 2 (seed 7)")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for i, (run, label) in enumerate(runs):
        log = pd.read_csv(RUNS / run / "log.csv")
        axes[0].plot(log.step / 1000, 100 * log.cer, color=C[i], label=label)
        axes[1].plot(log.step / 1000, log.dev_loss, color=C[i], label=label)
    log = pd.read_csv(RUNS / "tf_big2_p7" / "log.csv")
    passes = [log.step[log.epoch == e].min() / 1000 for e in (6, 11, 16, 21, 26, 31)]   # 5 slices = 1 pass
    for ax in axes:
        for p in passes:
            ax.axvline(p, color=INK2, linewidth=0.6, linestyle=(0, (3, 3)))
        ax.set_xlabel("Training steps (thousands)")
    axes[0].set_ylim(3.8, 8)
    axes[0].set_ylabel("devmini CER (%)")
    axes[1].set_ylim(0.14, 0.25)
    axes[1].set_ylabel("dev loss")
    for ax in axes:
        top = ax.get_ylim()[1]
        for p, t in zip([0, *passes], [f"p{i}" for i in range(1, 8)]):
            ax.text(p + 1.5, top, t, fontsize=6.5, color=INK2, va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "curves_big")


def error_categories(err: pd.DataFrame) -> None:
    """CER points per error category (category share x CER), three models."""
    groups = {
        "Vowel letters (alef, waw, ya)": ["vowel letters"],
        "Other wrong letter": ["other: wrong letter"],
        "Other missing / extra letter": ["other: missing letter", "other: extra letter"],
        "Hamza / alef forms": ["alef/hamza"],
        "Spaces (split / join)": ["space"],
        "Missing / extra text chunk": ["missing text", "extra text"],
        "Line breaks": ["line break"],
        "Alef maqsura, ta marbuta, digits, marks": ["ya/alef maqsura", "ta marbuta", "digits", "diacritics", "punctuation"],
    }
    runs = [("lstm_char", "BiLSTM (100k)"), ("lstm_char_full", "BiLSTM (all data)"), ("ensemble_p7", "Ensemble (final)")]
    err = err.set_index("run")
    y = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, (run, label) in enumerate(runs):
        r = err.loc[run]
        vals = [r.cer_pct * sum(r[f"{c} %"] for c in cats) / 100 for cats in groups.values()]
        ax.barh(y + (i - 1) * 0.27, vals, 0.25, color=C[i], label=label, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y, list(groups))
    ax.invert_yaxis()
    ax.set_xlabel("CER points on clean dev (category share × CER)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "error_categories")


def by_length(err: pd.DataFrame) -> None:
    runs = [("lstm_char", "BiLSTM (100k)"), ("lstm_char_full", "BiLSTM (all data)"), ("ensemble_p7", "Ensemble (final)")]
    err = err.set_index("run")
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    for i, (run, label) in enumerate(runs):
        vals = [err.loc[run, f"cer_len_q{q}_pct"] for q in range(1, 5)]
        bars = ax.bar(x + (i - 1) * 0.27, vals, 0.25, color=C[i], label=label, edgecolor="white", linewidth=0.8)
        if run == "ensemble_p7":
            ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2, color=INK)
    ax.set_xticks(x, ["shortest\n(≤1,132)", "2nd\n(≤1,572)", "3rd\n(≤2,216)", "longest\n(≤4,671)"])
    ax.set_xlabel("Document length quarter (reference characters)")
    ax.set_ylabel("CER (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.15))
    save(fig, "by_length")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(ROOT / "results" / "results.csv")
    err = pd.read_csv(ROOT / "results" / "error_analysis.csv")
    features(res)
    models(res)
    curves_small()
    curves_big()
    error_categories(err)
    by_length(err)


if __name__ == "__main__":
    main()
