"""Watermark strength vs distortion for the two objectives: results/{soft,stat}_h{2,3} -> results/tradeoff.png

    python scripts/plot_tradeoff.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HS = [2, 3]
RUNS = {"stat": ("lambda", "λ", "#2a78d6", "CE + λ·L_stat"), "soft": ("beta", "β", "#eb6834", "soft labels, tilt β")}
INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a64", "#e4e3dd", "#fcfcfb"


def style(ax, title, xlabel):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    ax.set_title(title, fontsize=9, color=INK, loc="left")


def main():
    fig, axes = plt.subplots(2, len(HS), figsize=(10, 7), facecolor=SURFACE)
    for c, h in enumerate(HS):
        for kind, (col, sym, color, label) in RUNS.items():
            df = pd.read_csv(Path("results") / f"{kind}_h{h}" / "results.csv")
            s = df[df[col].notna()].sort_values(col)
            for r, ykey in enumerate(("heldout_expected_z", "teacher_ppl")):
                ax = axes[r, c]
                ax.plot(s["heldout_kl_to_teacher"], s[ykey], color=color, linewidth=2, marker="o", markersize=6,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
                for _, row in s.iloc[[0, -1]].iterrows():
                    ax.annotate(f"{sym}={row[col]:g}", (row["heldout_kl_to_teacher"], row[ykey]), fontsize=7,
                                color=MUTED, xytext=(5, 4), textcoords="offset points")
            base = df[df["control"] == "student_base"].iloc[0]
        for r, ykey in enumerate(("heldout_expected_z", "teacher_ppl")):
            axes[r, c].scatter([base["heldout_kl_to_teacher"]], [base[ykey]], color=MUTED, marker="s", s=30,
                               zorder=3, label="base student (untrained)")
        style(axes[0, c], f"h={h}: held-out expected z (higher = more watermark)", "held-out KL(student ‖ teacher)")
        style(axes[1, c], f"h={h}: teacher perplexity of student samples (log)", "held-out KL(student ‖ teacher)")
        axes[1, c].set_yscale("log")
        axes[1, c].axhline(24.1, color=MUTED, linestyle=":", linewidth=1.2, label="plain teacher text")
    for ax in axes.flat:
        ax.legend(fontsize=7, frameon=False, labelcolor=INK)
    fig.tight_layout()
    out = Path("results") / "tradeoff.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
