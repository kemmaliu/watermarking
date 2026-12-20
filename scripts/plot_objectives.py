"""h=2 comparison of training objectives, and data scaling -> results/objectives_h2.png, results/data_scaling.png

    python scripts/plot_objectives.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path("results")
INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a64", "#e4e3dd", "#fcfcfb"
# (run, sweep column, symbol, color, marker, label); color follows the objective across figures
OBJECTIVES = [
    ("stat_h2", "lambda", "λ", "#2a78d6", "o", "CE + λ·L_stat"),
    ("soft_h2", "beta", "β", "#eb6834", "s", "soft, forward KL"),
    ("soft_rev_h2", "beta", "β", "#1baf7a", "D", "soft, reverse KL"),
    ("soft_a05_h2", "beta", "β", "#eda100", "^", "soft fwd + CE (α=0.5)"),
    ("soft_lr1e4_h2", "beta", "β", "#e87ba4", "v", "soft fwd, lr 1e-4"),
]
DATA = [2000, 8000, 32000]
LAMBDA_COLORS = {0.0: "#2a78d6", 0.3: "#eb6834"}


def style(ax, title, xlabel, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.set_title(title, fontsize=9, color=INK, loc="left")


OBJECTIVES_8K = [
    ("data8000_h2", "lambda", "λ", "#2a78d6", "o", "CE + λ·L_stat"),
    ("softrev_data8000_h2", "beta", "β", "#1baf7a", "D", "soft, reverse KL"),
    ("softrev_ce0.25_data8000_h2", "beta", "β", "#eda100", "^", "reverse KL + CE, α=0.25"),
    ("softrev_ce0.5_data8000_h2", "beta", "β", "#e87ba4", "v", "reverse KL + CE, α=0.5"),
    ("softrev_ce0.75_data8000_h2", "beta", "β", "#008300", "P", "reverse KL + CE, α=0.75"),
]


def objectives(runs=OBJECTIVES, out_name="objectives_h2.png", subtitle="h = 2, 2000 training texts"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor=SURFACE)
    panels = [("heldout_expected_z", "Watermark: held-out expected z", False),
              ("teacher_ppl", "Quality: teacher perplexity of samples (log)", True),
              ("rep3_rate", "Repetition: 3-gram rate of samples", False)]
    base = None
    for run, col, sym, color, marker, label in runs:
        p = R / run / "results.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        base = df[df["control"] == "student_base"].iloc[0]
        s = df[df[col].notna()].sort_values(col)
        for ax, (key, _, _) in zip(axes, panels):
            ax.plot(s["heldout_kl_to_teacher"], s[key], color=color, linewidth=2, marker=marker, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
            last = s.iloc[-1]
            if (col == "beta" and "rev" not in run) or run == "soft_h2" or "ce0.25" in run or "ce0.75" in run:
                continue
            ax.annotate(f"{label.split(',')[0] if col == 'lambda' else label} {sym}={last[col]:g}",
                        (last["heldout_kl_to_teacher"], last[key]), fontsize=6.5, color=INK,
                        xytext=(4, 3), textcoords="offset points")
    ref = R / "data32000_h2" / "results.csv"
    if "8k" in out_name and ref.exists():
        r = pd.read_csv(ref)
        r = r[r["lambda"] == 0].iloc[0]
        for ax, (key, _, _) in zip(axes, panels):
            ax.scatter([r["heldout_kl_to_teacher"]], [r[key]], color=INK, marker="*", s=90, zorder=3,
                       label="plain distillation, 32k texts")
    for ax, (key, title, logy) in zip(axes, panels):
        ax.scatter([base["heldout_kl_to_teacher"]], [base[key]], color=MUTED, marker="X", s=40, zorder=3,
                   label="base student (untrained)")
        if key == "teacher_ppl":
            ax.axhline(24.1, color=MUTED, linestyle=":", linewidth=1.2, label="plain teacher text")
            ax.set_yscale("log")
        if key == "rep3_rate":
            ax.axhline(0.018, color=MUTED, linestyle=":", linewidth=1.2, label="plain teacher text")
        style(ax, title, "held-out KL(student ‖ teacher)  (distortion →)")
    axes[0].legend(fontsize=7, frameon=False, labelcolor=INK)
    fig.suptitle(f"{subtitle}: each line sweeps its objective's strength knob", fontsize=9,
                 color=MUTED, x=0.01, ha="left")
    fig.tight_layout()
    out = R / out_name
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


def data_scaling():
    rows = []
    for n in DATA:
        p = R / f"data{n}_h2" / "results.csv"
        if p.exists():
            df = pd.read_csv(p)
            rows.append(df[df["lambda"].notna()].assign(n_train=n))
    if not rows:
        return
    df = pd.concat(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), facecolor=SURFACE)
    for lam, color in LAMBDA_COLORS.items():
        s = df[df["lambda"] == lam].sort_values("n_train")
        for ax, key in zip(axes, ("detect_rate", "heldout_expected_z", "rep3_rate")):
            ax.plot(s["n_train"], s[key], color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"λ={lam:g}")
        axes[1].plot(s["n_train"], s["train_expected_z"], color=color, linewidth=1.5, linestyle="--",
                     label=f"λ={lam:g}, training text")
    for ax, title in zip(axes, ("Detection rate of student samples (p < 0.01)",
                                "Expected z: held-out (solid) vs training text (dashed)",
                                "3-gram repetition rate")):
        ax.set_xscale("log")
        ax.set_xticks(DATA)
        ax.set_xticklabels([f"{n // 1000}k" for n in DATA])
        style(ax, title, "teacher texts the student trains on (h = 2)")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, handlelength=3)
    axes[0].set_ylim(0, 1.02)
    fig.tight_layout()
    out = R / "data_scaling.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    objectives()
    objectives(OBJECTIVES_8K, "objectives_h2_8k.png", "h = 2, 8000 training texts")
    data_scaling()
