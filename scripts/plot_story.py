"""Summary figures of what we've learned so far -> results/story/*.png

    python scripts/plot_story.py

1. teacher_looping   early results were inflated by a looping teacher; fixing it halves transfer
2. inheritance_grid  inherited watermark vs training data, per hash context width h (3 keys each)
3. objectives        watermark strength vs text-quality cost for every training method (h = 2)
4. detectors         Li et al.'s optimal score vs Aaronson's score on every trained student
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results")
OUT = R / "story"
INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a64", "#e4e3dd", "#fcfcfb"
H_COLORS = {1: "#86b6ef", 2: "#3987e5", 3: "#1c5cab", 4: "#0d366b"}  # ordinal: darker = larger h
NORMAL_REP = 0.019  # 3-gram repetition of plain teacher text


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


def save(fig, name, headline):
    fig.suptitle(headline, fontsize=10, color=INK, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {OUT / name}")


def line(ax, x, y, color, label=None, marker="o", **kw):
    ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor=SURFACE,
            markeredgewidth=1.2, label=label, **kw)


def student(path, col, value):
    d = pd.read_csv(path)
    return d[(d[col] - value).abs() < 1e-9].iloc[0]


def control(path, name):
    d = pd.read_csv(path)
    return d[d["control"] == name].iloc[0]


# ---- 1. the looping teacher ------------------------------------------------------------------
def teacher_looping():
    hs = [1, 2, 3, 4]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE)
    for prefix, color, label in (("hsweep", "#eb6834", "original teacher (loops)"),
                                 ("hsweep_skip", "#2a78d6", "fixed teacher (no loops)")):
        rep = [control(R / f"{prefix}_h{h}" / "results.csv", "teacher_watermarked")["rep3_rate"] for h in hs]
        det = [student(R / f"{prefix}_h{h}" / "results.csv", "lambda", 0.0)["detect_rate"] for h in hs]
        line(axes[0], hs, rep, color, label)
        line(axes[1], hs, det, color, label)
    axes[0].axhline(NORMAL_REP, color=MUTED, linestyle=":", linewidth=1.2, label="normal text")
    style(axes[0], "Repetition in the watermarked teacher's own text", "hash context width h",
          "3-gram repetition rate")
    style(axes[1], "Student detection rate (plain distillation, 2,000 texts)", "hash context width h",
          "fraction of student texts detected")
    for ax in axes:
        ax.set_xticks(hs)
        ax.legend(fontsize=7, frameon=False, labelcolor=INK)
    save(fig, "1_teacher_looping.png",
         "1. Early results were inflated: the watermarked teacher looped, and the student copied the loops")


# ---- 2. the main grid ------------------------------------------------------------------------
def grid_frame():
    rows = []
    for h in (1, 2, 3, 4):
        for n in (2000, 8000, 32000):
            for r in (0, 1, 2):
                p = R / f"grid_h{h}_n{n}_r{r}"
                if not (p / "results.csv").exists():
                    continue
                s = student(p / "results.csv", "lambda", 0.0)
                rs = pd.read_csv(p / "rescore.csv")
                rs = rs[rs["source"] == "lambda=0"].set_index("score")
                rows.append(dict(h=h, n=n, r=r, z=s["heldout_expected_z"], ztr=s["train_expected_z"],
                                 det=rs.loc["opt_0.001", "detect_rate"], rep=s["rep3_rate"]))
    return pd.DataFrame(rows)


def inheritance_grid():
    df = grid_frame()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), facecolor=SURFACE)
    for h, color in H_COLORS.items():
        g = df[df["h"] == h].groupby("n")
        n = np.array(sorted(df["n"].unique()))
        for ax, key in ((axes[0], "z"), (axes[1], "det")):
            mean, lo, hi = g[key].mean(), g[key].min(), g[key].max()
            ax.fill_between(n, lo, hi, color=color, alpha=0.18, linewidth=0)
            line(ax, n, mean, color, f"h = {h}")
        frac = (g["z"].mean() / g["ztr"].mean()).clip(lower=0)
        line(axes[2], n, frac, color, f"h = {h}")
        axes[0].annotate(f"h = {h}", (n[-1], g["z"].mean().iloc[-1]), xytext=(6, 0), textcoords="offset points",
                         fontsize=8, color=INK, va="center")
    # sqrt(n) guide through the h = 1 starting point
    n = np.array([2000, 32000])
    z0 = df[(df["h"] == 1) & (df["n"] == 2000)]["z"].mean()
    axes[0].plot(n, z0 * np.sqrt(n / 2000), color=MUTED, linestyle="--", linewidth=1, label="grows like √(data)")
    axes[0].set_yscale("log")
    style(axes[0], "Inherited watermark strength (held-out z, log scale)", "teacher texts the student trains on")
    style(axes[1], "Detection rate of student texts (Li et al. optimal score)", "teacher texts the student trains on")
    style(axes[2], "How much of it generalizes (held-out ÷ training-text z)", "teacher texts the student trains on")
    axes[1].set_ylim(0, 1.02)
    axes[2].set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([2000, 8000, 32000])
        ax.set_xticklabels(["2k", "8k", "32k"])
        ax.minorticks_off()
        ax.legend(fontsize=7, frameon=False, labelcolor=INK)
    save(fig, "2_inheritance_grid.png",
         "2. More data steadily strengthens the inherited watermark; larger h needs much more data "
         "(plain distillation, shaded = range over 3 keys)")


# ---- 3. methods: watermark vs quality cost ---------------------------------------------------
def objectives():
    fig, ax = plt.subplots(figsize=(9.5, 6), facecolor=SURFACE)
    det = lambda run, src: pd.read_csv(R / run / "rescore.csv").set_index(["source", "score"]).loc[
        (src, "opt_0.001"), "detect_rate"]

    # plain distillation at 2k / 8k / 32k (grid, mean over keys)
    df = grid_frame()
    g = df[df["h"] == 2].groupby("n")[["rep", "det"]].mean()
    line(ax, g["rep"], g["det"], "#2a78d6", "plain distillation (2k → 8k → 32k texts)")
    for n, row in g.iterrows():
        ax.annotate(f"{n // 1000}k", (row["rep"], row["det"]), xytext=(-14, 4), textcoords="offset points",
                    fontsize=7, color=INK)

    def sweep(run, col, values, color, label, marker, tag=None):
        d = pd.read_csv(R / run / "results.csv")
        d = d[d[col].isin(values)].sort_values(col)
        src = [f"{col}={v:g}" for v in d[col]]
        y = [det(run, s) for s in src]
        line(ax, d["rep3_rate"], y, color, label, marker=marker)
        if tag:
            last = d.iloc[-1]
            ax.annotate(tag, (last["rep3_rate"], y[-1]), xytext=(6, -3), textcoords="offset points", fontsize=7,
                        color=INK)

    sweep("stat_h2", "lambda", [0.3, 0.6, 0.9], "#eb6834", "original key-aware loss (CE + λ·stat), 2k", "s",
          "λ = 0.9")
    sweep("soft_h2", "beta", [0.25, 0.5, 0.75, 1.0], "#e87ba4", "soft labels, forward KL, 2k", "v")
    sweep("softrev_data8000_h2", "beta", [0.5, 1.0, 1.5, 2.0, 3.0], "#1baf7a", "soft labels, reverse KL, 8k", "D",
          "β = 3")
    sweep("softrev_ce0.75_data8000_h2", "beta", [1.5, 2.0, 3.0], "#eda100", "reverse KL + CE (α = 0.75), 8k", "^")
    sweep("softrev_ce0.75_data32000_h2", "beta", [0.5, 1.0, 1.5, 3.0], "#008300",
          "reverse KL + CE (α = 0.75), 32k", "P", "β = 3")
    ax.axvspan(0.012, 0.03, color=GRID, alpha=0.6, linewidth=0, label="normal-text repetition")
    ax.set_xscale("log")
    ax.set_xlim(0.012, 0.9)
    ax.set_ylim(0, 1.02)
    style(ax, "Each point is one trained student (h = 2). Up = more watermark, right = more repetitive text",
          "3-gram repetition rate of the student's text (log scale)",
          "detection rate (Li et al. optimal score)")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="lower right")
    save(fig, "3_objectives.png",
         "3. Key-aware training adds watermark but usually makes text more repetitive;\n"
         "    reverse KL + CE with more data gets the most watermark for the least repetition")


# ---- 4. detectors ----------------------------------------------------------------------------
def detectors():
    pts = []
    for p in sorted(R.glob("*/rescore.csv")):
        rs = pd.read_csv(p)
        rs = rs[rs["source"].str.startswith(("lambda=", "beta="))]
        for src, g in rs.groupby("source"):
            s = g.set_index("score")["detect_rate"]
            kind = "plain distillation" if src == "lambda=0" else "key-aware training"
            pts.append(dict(run=p.parent.name, src=src, ars=s["ars"], opt=s["opt_0.001"], kind=kind))
    df = pd.DataFrame(pts)
    fig, ax = plt.subplots(figsize=(6.2, 6), facecolor=SURFACE)
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="equal detection")
    for kind, color in (("plain distillation", "#2a78d6"), ("key-aware training", "#eb6834")):
        s = df[df["kind"] == kind]
        ax.scatter(s["ars"], s["opt"], s=22, color=color, edgecolor=SURFACE, linewidth=0.6, alpha=0.85,
                   label=f"{kind} ({len(s)} students)")
    lines = []
    for kind in ("plain distillation", "key-aware training"):
        s = df[(df["kind"] == kind) & ((df["ars"] >= 0.1) | (df["opt"] >= 0.1))]  # skip students neither detects
        lines.append(f"{kind}: better for {(s['opt'] > s['ars']).mean():.0%} of {len(s)} detectable "
                     f"students,\n    average {100 * (s['opt'] - s['ars']).mean():+.1f} points")
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, fontsize=7.5, color=INK, va="top")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    style(ax, "Detection rate of each trained student under two scores", "Aaronson's score −log(1−Y)",
          "Li et al.'s optimal score (Δ = 0.001)")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="lower right")
    save(fig, "4_detectors.png", "4. Li et al.'s optimal score finds more watermark after plain distillation;\n"
         "    after key-aware training it depends on the method")


if __name__ == "__main__":
    teacher_looping()
    inheritance_grid()
    objectives()
    detectors()
