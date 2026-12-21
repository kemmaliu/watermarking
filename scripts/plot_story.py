"""Summary figures -> results/story/*.png      (python scripts/plot_story.py)

Each figure is meant to be readable on its own by an ML reader who hasn't seen the project: the
caption under the plots states the setup, defines every metric and parameter, and gives the values
used. No interpretive statements. Caption values are checked against the runs' config.yaml files:
if a run in a figure disagrees with its caption, the script raises instead of plotting. Legends that
list parameter values are built from the values actually plotted.

1_teacher_repeat_skipping   teacher repetition and student detection vs h, with / without repeat-skipping
2_inheritance_vs_data       held-out z, detection and held-out/training ratio vs training-set size, per h
3_training_objectives       detection vs repetition for every trained student (h = 2), one panel per n
4_detection_scores          detection under Li et al.'s score vs Aaronson's score, every trained student
"""
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

R = Path("results")
OUT = R / "story"
INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a64", "#e4e3dd", "#fcfcfb"
REF_RED = "#d03b3b"  # reference lines for normal (unwatermarked) text
H_COLORS = {1: "#86b6ef", 2: "#3987e5", 3: "#1c5cab", 4: "#0d366b"}  # ordinal: darker = larger h
KEYS = {0: 15485863, 1: 32452843, 2: 49979687}
CAPTION_PT = 7.3

# ---- caption text -------------------------------------------------------------------------------
SETUP = ("Setup. Teacher: SmolLM2-360M. Student: SmolLM2-135M (pretrained), fine-tuned on teacher text. Prompts: "
         "first 50 tokens of C4 (realnewslike) documents. The teacher writes 128-token continuations at temperature 1 "
         "using the Gumbel-max watermark: at each position every vocabulary token w gets a pseudo-random number "
         "U_w in (0,1) from a hash of the secret key and the previous h tokens, and the teacher emits argmax_w "
         "U_w^(1/p_w), where p is its next-token distribution. Student training: 4 epochs, batch 8 sequences, AdamW, "
         "learning rate 2e-5, cosine schedule with 5% warmup. Evaluation: the student samples (temperature 1, no key, "
         "no top-k/top-p) one 128-token continuation for each of 200 held-out prompts.")
REPEAT_SKIP = ("Repeat-skipping: if the h-token context at a position already occurred earlier in the same "
               "continuation, the teacher samples that token normally from p instead of using the watermark rule.")
DEF_DETECT = ("Detection rate: fraction of the 200 student texts with p-value < 0.01. Each written token gets the score "
              "−log(1 − Y) (Aaronson), where Y = U of the written token; the p-value is the probability that text "
              "written without the key has a total score at least this large (repeated (context, token) pairs counted once).")
DEF_Z = ("Expected z: z(w) = −log(1 − U_w) − 1 has mean 0 and standard deviation 1 for tokens chosen without the key. "
         "Expected z = Σ_w p_student(w | context)·z(w), averaged over the positions of teacher texts that the student "
         "reads (only the first occurrence of each h-token context in a text is counted). Held-out: 200 teacher texts "
         "the student never trained on. Training-text: 200 of the texts it trained on. 0 = no preference for the "
         "key's tokens.")
DEF_REP = "3-gram repetition: fraction of 3-token sequences in a text that already appeared earlier in the same text."
DEF_OBJ = ("Objectives (CE = cross-entropy on the teacher's tokens). Plain distillation: CE only. λ objective: "
           "(1−λ)·CE + λ·L_stat, where L_stat = (student's mean expected z on a training text − mean z of the teacher's "
           "tokens in it)², averaged over the batch. Tilted soft labels: α·CE + (1−α)·KL, with target "
           "q_β(w) ∝ p_teacher(w)·exp(β·z(w)), the teacher's next-token distribution re-weighted toward tokens the key "
           "favours (β = 0: the unwatermarked teacher distribution). Forward KL = KL(q_β ‖ student); reverse KL = "
           "KL(student ‖ q_β).")


def cfg(run):
    return yaml.safe_load((R / run / "config.yaml").read_text())


def get(c, dotted):
    for k in dotted.split("."):
        c = (c or {}).get(k)
    return c


def check(runs, **expected):
    """Every run's config must match `expected` (dotted keys written with '__'); raises on mismatch."""
    for run in runs:
        c = cfg(run)
        for key, want in expected.items():
            got = get(c, key.replace("__", "."))
            if key == "watermark__skip_repeated_context":
                got = bool(got)
            if isinstance(want, float):
                ok = got is not None and abs(float(got) - want) < 1e-12
            else:
                ok = got == want
            if not ok:
                raise ValueError(f"{run}: {key} = {got!r}, caption says {want!r}")


def shared_setup_check(runs):
    check(runs, teacher__model="HuggingFaceTB/SmolLM2-360M", student__model="HuggingFaceTB/SmolLM2-135M",
          prompts__subset="realnewslike", prompts__prompt_tokens=50, prompts__n_eval=200,
          generation__max_new_tokens=128, generation__temperature=1.0, train__epochs=4, train__batch_size=8,
          train__grad_accum=1, train__warmup_frac=0.05, train__lr=2e-5, eval__alpha=0.01, eval__diag_samples=200)


def caption(fig, paragraphs, width_in, height_in):
    """Wrap and place the caption under the plots; returns the bottom margin (figure fraction) it needs."""
    chars = int(width_in * 16.5)
    lines = []
    for p in paragraphs:
        lines += textwrap.wrap(p, chars) + [""]
    lines = lines[:-1]
    fig.text(0.01, 0.008, "\n".join(lines), fontsize=CAPTION_PT, color=INK, va="bottom", ha="left",
             linespacing=1.3)
    return (len(lines) * CAPTION_PT * 1.3 + 26) / (height_in * 72)


# ---- plotting helpers ---------------------------------------------------------------------------
def style(ax, title, xlabel, ylabel):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=INK)
    ax.set_ylabel(ylabel, fontsize=8, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")


def line(ax, x, y, color, label=None, marker="o", **kw):
    ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor=SURFACE,
            markeredgewidth=1.2, label=label, **kw)


def save(fig, name, bottom):
    fig.tight_layout(rect=(0, bottom, 1, 1))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {OUT / name}")


def results(run):
    return pd.read_csv(R / run / "results.csv")


def student(run, col, value):
    d = results(run)
    return d[(d[col] - value).abs() < 1e-9].iloc[0]


def control(run, name):
    d = results(run)
    return d[d["control"] == name].iloc[0]


def fmt(vals):
    return ", ".join(f"{v:g}" for v in vals)


# ---- 1. teacher repeat-skipping ------------------------------------------------------------------
def fig1():
    hs = [1, 2, 3, 4]
    old, new = [f"hsweep_h{h}" for h in hs], [f"hsweep_skip_h{h}" for h in hs]
    shared_setup_check(old + new)
    check(old + new, prompts__split="validation", prompts__n_train=2000, watermark__key=KEYS[0])
    check(old, watermark__skip_repeated_context=False)
    check(new, watermark__skip_repeated_context=True)
    for runs in (old, new):
        for h, run in zip(hs, runs):
            assert cfg(run)["watermark"]["context_width"] == h, run
            assert cfg(run)["train"].get("objective", "stat") == "stat", run  # λ = 0 below = plain distillation

    W, H = 11, 6.8
    fig, axes = plt.subplots(1, 2, figsize=(W, H), facecolor=SURFACE)
    for runs, color, label in ((old, MUTED, "watermarked teacher, no repeat-skipping"),
                               (new, "#2a78d6", "watermarked teacher, with repeat-skipping")):
        line(axes[0], hs, [control(r, "teacher_watermarked")["rep3_rate"] for r in runs], color, label)
    for runs, color, label in ((old, MUTED, "student of teacher without repeat-skipping"),
                               (new, "#2a78d6", "student of teacher with repeat-skipping")):
        line(axes[1], hs, [student(r, "lambda", 0.0)["detect_rate"] for r in runs], color, label)
    axes[0].plot(hs, [control(r, "teacher_plain")["rep3_rate"] for r in new], color=REF_RED, linestyle=":",
                 linewidth=1.8, label="teacher without watermark")
    axes[1].plot(hs, [control(r, "teacher_plain")["detect_rate"] for r in new], color=REF_RED, linestyle=":",
                 linewidth=1.8, label="teacher without watermark (false-positive rate)")
    style(axes[0], "(a) Teacher text on 200 held-out prompts", "hash context width h (tokens)",
          "3-gram repetition rate")
    style(axes[1], "(b) Student text after plain distillation on 2,000 teacher texts", "hash context width h (tokens)",
          "detection rate (p < 0.01)")
    for ax in axes:
        ax.set_xticks(hs)
        ax.legend(fontsize=7, frameon=False, labelcolor=INK)
    bottom = caption(fig, [
        SETUP,
        f"This figure. {REPEAT_SKIP} Without it, a repeated context always yields the same token. Prompts from the C4 "
        f"validation split; watermark key {KEYS[0]}; plain distillation (CE only) on 2,000 teacher texts; one run per "
        "point.",
        DEF_DETECT + " " + DEF_REP,
    ], W, H)
    save(fig, "1_teacher_repeat_skipping.png", bottom)


# ---- 2. inheritance vs data, per h ----------------------------------------------------------------
NS = (2000, 8000, 32000)


def fig2():
    runs = {(h, n, r): f"grid_h{h}_n{n}_r{r}" for h in (1, 2, 3, 4) for n in NS for r in (0, 1, 2)}
    shared_setup_check(runs.values())
    check(runs.values(), prompts__split="train", watermark__skip_repeated_context=True, lambdas=[0.0])
    for (h, n, r), run in runs.items():
        c = cfg(run)
        assert (c["watermark"]["context_width"], c["prompts"]["n_train"], c["watermark"]["key"], c["seed"],
                c["train"]["data_seed"], c["train"].get("objective", "stat")) == (h, n, KEYS[r], r, r, "stat"), run
    rows = []
    for (h, n, r), run in runs.items():
        s = student(run, "lambda", 0.0)
        rows.append(dict(h=h, n=n, r=r, z=s["heldout_expected_z"], ztr=s["train_expected_z"], det=s["detect_rate"]))
    df = pd.DataFrame(rows)
    teacher_z = np.mean([control(run, "student_base")["heldout_teacher_z"] for run in runs.values()])
    neg = df[df["z"] <= 0]
    neg_note = "" if neg.empty else " (" + "; ".join(
        f"h = {r.h}, n = {r.n:,}, key {KEYS[r.r]}: {r.z:.4f}" for r in neg.itertuples()) + ")"

    W, H = 15, 7.0
    fig, axes = plt.subplots(1, 3, figsize=(W, H), facecolor=SURFACE)
    n = np.array(NS)
    for h, color in H_COLORS.items():
        g = df[df["h"] == h].groupby("n")
        slope = np.polyfit(np.log(n), np.log(g["z"].mean().values), 1)[0]
        for ax, key, label in ((axes[0], "z", f"h = {h} (fitted slope {slope:.2f})"), (axes[1], "det", f"h = {h}")):
            ax.fill_between(n, g[key].min(), g[key].max(), color=color, alpha=0.18, linewidth=0)
            line(ax, n, g[key].mean(), color, label)
        line(axes[2], n, g["z"].mean() / g["ztr"].mean(), color, f"h = {h}")
    axes[0].plot(n, df[(df.h == 1) & (df.n == 2000)]["z"].mean() * np.sqrt(n / n[0]), color=MUTED, linestyle="--",
                 linewidth=1, label="reference line with slope 0.5")
    axes[0].set_yscale("log")
    axes[1].axhline(0.01, color=REF_RED, linestyle=":", linewidth=1.8, label="test level α = 0.01")
    axes[1].set_ylim(0, 1.02)
    axes[2].set_ylim(0, 1.02)
    xl = "number of teacher texts the student trains on, n (log scale)"
    style(axes[0], "(a) Held-out expected z (log-log)", xl, "held-out expected z")
    style(axes[1], "(b) Detection rate of student texts", xl, "detection rate (p < 0.01)")
    style(axes[2], "(c) Held-out ÷ training-text expected z", xl, "held-out expected z / training-text expected z")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels(["2,000", "8,000", "32,000"])
        ax.minorticks_off()
        ax.legend(fontsize=7, frameon=False, labelcolor=INK)
    bottom = caption(fig, [
        SETUP,
        f"This figure. Plain distillation (CE only). {REPEAT_SKIP} Prompts from the C4 train split. For each (h, n): "
        f"3 runs with different watermark keys ({KEYS[0]}, {KEYS[1]}, {KEYS[2]}; random seeds 0, 1, 2). Lines: mean "
        "over the 3 runs; shading: min to max. Fitted slope: least-squares slope of log(mean held-out expected z) "
        "against log n. Optimizer steps = 4 epochs × n / 8, so larger n also means more steps. Watermarked teacher "
        f"text: average z of its own tokens ≈ {teacher_z:.2f}, detection rate 1.0. In (a), values ≤ 0 cannot be "
        f"shown on the log scale{neg_note}.",
        DEF_DETECT,
        DEF_Z,
    ], W, H)
    save(fig, "2_inheritance_vs_data.png", bottom)


# ---- 3. training objectives -------------------------------------------------------------------------
# (run, sweep column, values plotted, color, marker, series name, expected objective, alpha, soft_kl)
PANELS = {
    2000: [("stat_h2", "lambda", [0.0], "#2a78d6", "o", "plain distillation", "stat", None, None),
           ("stat_h2", "lambda", [0.3, 0.6, 0.9], "#eb6834", "s", "λ objective", "stat", None, None),
           ("soft_h2", "beta", "all", "#e87ba4", "v", "forward KL, α = 0", "soft", 0.0, "forward"),
           ("soft_a05_h2", "beta", "all", "#eda100", "^", "forward KL, α = 0.5", "soft", 0.5, "forward"),
           ("soft_rev_h2", "beta", "all", "#1baf7a", "D", "reverse KL, α = 0", "soft", 0.0, "reverse")],
    8000: [("data8000_h2", "lambda", [0.0], "#2a78d6", "o", "plain distillation", "stat", None, None),
           ("data8000_h2", "lambda", [0.3], "#eb6834", "s", "λ objective", "stat", None, None),
           ("softrev_data8000_h2", "beta", "all", "#1baf7a", "D", "reverse KL, α = 0", "soft", 0.0, "reverse"),
           ("softrev_ce0.25_data8000_h2", "beta", "all", "#eda100", "^", "reverse KL, α = 0.25", "soft", 0.25,
            "reverse"),
           ("softrev_ce0.5_data8000_h2", "beta", "all", "#e87ba4", "v", "reverse KL, α = 0.5", "soft", 0.5, "reverse"),
           ("softrev_ce0.75_data8000_h2", "beta", "all", "#008300", "P", "reverse KL, α = 0.75", "soft", 0.75,
            "reverse")],
    32000: [("data32000_h2", "lambda", [0.0], "#2a78d6", "o", "plain distillation", "stat", None, None),
            ("data32000_h2", "lambda", [0.3], "#eb6834", "s", "λ objective", "stat", None, None),
            ("softrev_ce0.75_data32000_h2", "beta", "all", "#008300", "P", "reverse KL, α = 0.75", "soft", 0.75,
             "reverse")],
}


def fig3():
    for n, series in PANELS.items():
        runs = sorted({s[0] for s in series})
        shared_setup_check(runs)
        check(runs, prompts__n_train=n, prompts__split="validation" if n == 2000 else "train",
              watermark__context_width=2, watermark__key=KEYS[0], watermark__skip_repeated_context=True)
        for run, col, values, _, _, _, objective, alpha, kl in series:
            t = cfg(run)["train"]
            assert t.get("objective", "stat") == objective, run
            if objective == "soft":
                assert abs(t["alpha"] - alpha) < 1e-12 and t.get("soft_kl", "forward") == kl, run
            if values != "all":
                assert set(values) <= set(results(run)[col].dropna()), (run, values)

    W, H = 17, 9.4
    fig, axes = plt.subplots(1, 3, figsize=(W, H), facecolor=SURFACE, sharey=True)
    for ax, (n, series) in zip(axes, PANELS.items()):
        for run, col, values, color, marker, name, *_ in series:
            d = results(run)
            d = d[d[col].notna()]
            if values != "all":
                d = d[d[col].isin(values)]
            d = d.sort_values(col)
            sym = "β" if col == "beta" else "λ"
            label = name if name == "plain distillation" else f"{name}, {sym} = {fmt(d[col])}"
            line(ax, d["rep3_rate"], d["detect_rate"], color, label, marker=marker)
            if len(d) > 1:
                for i in (0, len(d) - 1):
                    ax.annotate(f"{sym}={d[col].iloc[i]:g}", (d["rep3_rate"].iloc[i], d["detect_rate"].iloc[i]),
                                xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=INK)
        ax.axvline(control(series[0][0], "teacher_plain")["rep3_rate"], color=REF_RED, linestyle=":", linewidth=1.8,
                   label="teacher without watermark")
        ax.set_xscale("log")
        ax.set_xlim(0.004, 0.9)
        ax.set_ylim(0, 1.02)
        split = "validation" if n == 2000 else "train"
        style(ax, f"({'abc'[list(PANELS).index(n)]}) n = {n:,} teacher texts (C4 {split} split)",
              "3-gram repetition rate of student text (log scale)", "detection rate (p < 0.01)")
        leg = ax.legend(fontsize=6.5, frameon=True, labelcolor=INK, loc="upper left", framealpha=1)
        leg.get_frame().set_facecolor(SURFACE)
        leg.get_frame().set_edgecolor(GRID)
    bottom = caption(fig, [
        SETUP,
        f"This figure. Hash context width h = 2, watermark key {KEYS[0]}, random seed 0. {REPEAT_SKIP} Each point is "
        "one trained student (one run). Points on a line differ only in the parameter listed in the legend, connected "
        "in increasing order; the first and last values are labelled on the plot. The watermarked teacher's own text "
        "has 3-gram repetition ≈ 0.02 and detection rate 1.0.",
        DEF_OBJ,
        DEF_DETECT + " " + DEF_REP,
    ], W, H)
    save(fig, "3_training_objectives.png", bottom)


# ---- 4. detection scores ------------------------------------------------------------------------------
def fig4():
    pts = []
    for p in sorted(R.glob("*/rescore.csv")):
        rs = pd.read_csv(p)
        rs = rs[rs["source"].str.startswith(("lambda=", "beta="))]
        for src, g in rs.groupby("source"):
            s = g.set_index("score")["detect_rate"]
            kind = "plain distillation" if src == "lambda=0" else "λ objective or tilted soft labels"
            pts.append(dict(run=p.parent.name, ars=s["ars"], opt=s["opt_0.001"], kind=kind))
    df = pd.DataFrame(pts)
    shown = ({f"hsweep_h{h}" for h in range(1, 5)} | {f"hsweep_skip_h{h}" for h in range(1, 5)}
             | {f"grid_h{h}_n{n}_r{r}" for h in range(1, 5) for n in NS for r in range(3)}
             | {s[0] for series in PANELS.values() for s in series})
    extra = set(df["run"]) - shown
    expected_extra = {"stat_h3", "soft_h3", "soft_lr1e4_h2", "data2000_h2", "smol_mid", "smol_h4"}
    assert extra == expected_extra, f"caption lists {sorted(expected_extra)}, data has {sorted(extra)}"
    W, H = 7.6, 10.4
    fig, ax = plt.subplots(figsize=(W, H), facecolor=SURFACE)
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="y = x")
    summary = []
    for kind, color in (("plain distillation", "#2a78d6"), ("λ objective or tilted soft labels", "#eb6834")):
        s = df[df["kind"] == kind]
        ax.scatter(s["ars"], s["opt"], s=22, color=color, edgecolor=SURFACE, linewidth=0.6, alpha=0.85,
                   label=f"{kind} ({len(s)} students)")
        m = s[(s["ars"] >= 0.1) | (s["opt"] >= 0.1)]
        summary.append(f"{kind}: {(m['opt'] > m['ars']).sum()} of {len(m)} above y = x, mean difference "
                       f"(Li et al. − Aaronson) {100 * (m['opt'] - m['ars']).mean():+.1f} percentage points")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    style(ax, "Detection rate (p < 0.01) of each trained student", "Aaronson score: −log(1 − Y)",
          "Li et al. (2025) score, Δ = 0.001")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="lower right")
    bottom = caption(fig, [
        f"Each point is one trained student ({len(df)} students from {df['run'].nunique()} runs): all runs in "
        "figures 1–3, plus 6 runs not shown there: the λ objective (λ = 0, 0.3, 0.6, 0.9) and forward-KL soft labels "
        "(α = 0, β = 0–1) at h = 3 with 2,000 texts; forward-KL soft labels with learning rate 1e-4 (h = 2, 2,000 "
        "texts, β = 0, 0.5); plain distillation and λ = 0.3 with 2,000 texts from the C4 train split (h = 2); and two "
        "early runs (h = 2 and h = 4, λ = 0, 0.3, 0.6, 0.9) whose teacher did not use repeat-skipping and whose "
        "training settings were not recorded. Both axes: fraction of the student's 200 texts "
        "with p-value < 0.01. Y = the key's number U for each written token; Y ~ Uniform(0,1) for text written "
        "without the key. Aaronson score: −log(1 − Y). Li et al. score (for Δ < 0.5): log(Y^(Δ/(1−Δ)) + "
        "Y^((1−Δ)/Δ)), the score that Li, Ruan, Wang, Long & Su (2025) derive as optimal when every next-token "
        "distribution has largest probability at most 1 − Δ. p-values use the exact distribution of the summed score "
        "for text written without the key (Gamma tail for Aaronson; exact numerical convolution for Li et al.).",
        "Among students with detection rate ≥ 0.1 under at least one score: " + "; ".join(summary) + ".",
    ], W, H)
    save(fig, "4_detection_scores.png", bottom)


if __name__ == "__main__":
    for old in OUT.glob("*.png"):
        old.unlink()
    fig1()
    fig2()
    fig3()
    fig4()
