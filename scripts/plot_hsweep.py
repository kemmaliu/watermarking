"""Summary figure for the context-width sweep: results/<prefix>_h{1..4} -> results/<prefix>_summary.png

    python scripts/plot_hsweep.py [prefix]      # default prefix: hsweep
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HS = [1, 2, 3, 4]
LAM_COLORS = {0.0: "#2a78d6", 0.6: "#eb6834"}
INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a64", "#e4e3dd", "#fcfcfb"


def load(prefix):
    rows = []
    for h in HS:
        df = pd.read_csv(Path("results") / f"{prefix}_h{h}" / "results.csv")
        df["h"] = h
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def style(ax, title):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xticks(HS)
    ax.set_xlabel("hash context width h", fontsize=8, color=MUTED)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_facecolor(SURFACE)


def line(ax, x, y, color, ls="-", label=None):
    ax.plot(x, y, color=color, linestyle=ls, linewidth=2, marker="o", markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)


def control(df, name, col):
    return df[df["control"] == name].sort_values("h")[col].to_numpy()


def main(prefix="hsweep"):
    df = load(prefix)
    students = df[df["lambda"].notna()]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), facecolor=SURFACE)

    ax = axes[0]
    for lam, c in LAM_COLORS.items():
        s = students[students["lambda"] == lam].sort_values("h")
        line(ax, s["h"], s["detect_rate"], c, label=f"student λ={lam:g}")
    ax.plot(HS, control(df, "student_base", "detect_rate"), color=MUTED, linestyle=":", linewidth=1.2,
            label="base student")
    ax.set_ylim(0, 1.02)
    style(ax, "Detection rate of student samples (p < 0.01)")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, handlelength=3.5)

    ax = axes[1]
    for lam, c in LAM_COLORS.items():
        s = students[students["lambda"] == lam].sort_values("h")
        line(ax, s["h"], s["train_expected_z"], c, ls="--", label=f"λ={lam:g}, training text")
        line(ax, s["h"], s["heldout_expected_z"], c, label=f"λ={lam:g}, held-out text")
    ax.set_yscale("log")
    style(ax, "Expected watermark z, teacher-forced (log scale)")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, handlelength=3.5)

    ax = axes[2]
    for lam, c in LAM_COLORS.items():
        s = students[students["lambda"] == lam].sort_values("h")
        line(ax, s["h"], s["rep3_rate"], c, label=f"student λ={lam:g}")
    ax.plot(HS, control(df, "teacher_watermarked", "rep3_rate"), color=MUTED, linestyle="--",
            linewidth=1.2, label="watermarked teacher")
    ax.plot(HS, control(df, "teacher_plain", "rep3_rate"), color=MUTED, linestyle=":", linewidth=1.2,
            label="plain teacher")
    ax.set_ylim(0, None)
    style(ax, "3-gram repetition rate")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, handlelength=3.5)

    fig.tight_layout()
    out = Path("results") / f"{prefix}_summary.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
