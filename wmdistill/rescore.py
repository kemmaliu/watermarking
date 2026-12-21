"""Re-score saved samples with other detection rules (Gumbel-max only). No models needed.

Following Li, Ruan, Wang, Long & Su (2024, "A Statistical Framework of Watermarks for LLMs"),
detection uses the pivot Y_t = U_{t, w_t} (the key's uniform for the emitted token; Uniform(0,1)
under H0) and a score function h: reject H0 when sum_t h(Y_t) is large.

    ars        h(y) = -log(1 - y)            Aaronson; what `detect` uses
    log        h(y) = log y
    opt_<Δ>    h(y) = log(⌊1/(1-Δ)⌋ y^{Δ/(1-Δ)} + y^{Δ'/(1-Δ')}),  Δ' = (1-Δ)⌊1/(1-Δ)⌋
               the paper's optimal rule against Δ-regular next-token distributions (Thm 3.2)

p-values: exact Gamma tails for ars / log. For opt, the paper's normal approximation of the null is
badly miscalibrated at ~100 tokens (h is very skewed for small Δ: ~0 almost always, occasionally
large), so we use the exact null of sum_t h(Y_t) instead: the distribution of h(Y) over the 2^23 key
values, binned with h rounded up (so p-values are conservative) and convolved n times by FFT.
Positions are the ones `detect` scores, so `ars` reproduces the pipeline's own metrics.

Writes to the run dir: rescore.csv (one row per source x score) and pivot_hist.json/.png
(histogram of the pooled pivots per source: uniform under H0, piled toward 1 under the teacher).
"""
import json
import math

import numpy as np
import torch

from .common import check_run_config, key_vocab_size, read_jsonl, run_dir, sweep_axis
from .generation import scored_positions
from .watermarks import make_watermark

DELTAS = (0.001, 0.01, 0.1, 0.3)
N_BINS = 20


def h_opt(y, delta):
    k = math.floor(1 / (1 - delta))
    dt = (1 - delta) * k
    a, b = delta / (1 - delta), dt / (1 - dt)
    # log(k y^a + y^b) computed in log space (y^b underflows for small delta)
    return np.logaddexp(math.log(k) + a * np.log(y), b * np.log(y))


SCORES = {"ars": lambda y: -np.log1p(-y), "log": np.log,
          **{f"opt_{d:g}": (lambda y, d=d: h_opt(y, d)) for d in DELTAS}}


def null_moments(h):
    """Exact mean/std of h(Y) under H0: the key's uniforms take the 2^23 values (k + 1/2) / 2^23."""
    y = (np.arange(1 << 23, dtype=np.float64) + 0.5) / (1 << 23)
    v = h(y)
    return float(v.mean()), float(v.std())


class ExactNull:
    """P(sum of n i.i.d. h(Y) >= T) under H0, h rounded up to a grid of `bins` steps (conservative)."""

    def __init__(self, h, bins=2048):
        v = h((np.arange(1 << 23, dtype=np.float64) + 0.5) / (1 << 23))
        self.lo, self.w = float(v.min()), float(v.max() - v.min()) / bins
        k = np.clip(np.ceil((v - self.lo) / self.w), 0, bins).astype(np.int64)
        self.pmf = np.bincount(k, minlength=bins + 1) / len(v)
        self.tails = {}

    def tail(self, n, T):
        if n not in self.tails:
            size = n * (len(self.pmf) - 1) + 1
            L = 1 << (size - 1).bit_length()
            dist = np.fft.irfft(np.fft.rfft(self.pmf, L) ** n, L)[:size]
            self.tails[n] = np.cumsum(np.clip(dist, 0, None)[::-1])[::-1]  # tails[k] = P(K >= k)
        t = self.tails[n]
        k = math.ceil((T - n * self.lo) / self.w - 1e-9)
        return 1.0 if k <= 0 else 0.0 if k >= len(t) else float(min(t[k], 1.0))


def _pvalue(score, T, n, mu, sd, exact=None):
    if n == 0:
        return 1.0
    if score == "ars":  # sum of Exp(1)
        return float(torch.special.gammaincc(torch.tensor(float(n), dtype=torch.float64),
                                             torch.tensor(T, dtype=torch.float64)))
    if score == "log":  # -sum log Y ~ Gamma(n, 1); large sum log Y <=> small Gamma
        return float(torch.special.gammainc(torch.tensor(float(n), dtype=torch.float64),
                                            torch.tensor(-T, dtype=torch.float64)))
    return exact[score].tail(n, T)


def pivots(wm, sample):
    seeds, toks = scored_positions(wm, sample["prompt"], sample["completion"])
    return wm.keys.token_uniforms(seeds, toks).double().numpy()


def rescore_samples(wm, samples, alpha, moments, exact):
    """Per-score detection metrics for one list of samples, plus the pooled pivots."""
    ys = [pivots(wm, s) for s in samples]
    pooled = np.concatenate(ys) if ys else np.zeros(0)
    rows = {}
    for name, h in SCORES.items():
        mu, sd = moments[name]
        pv, zt = [], []
        for y in ys:
            T, n = float(h(y).sum()), len(y)
            pv.append(_pvalue(name, T, n, mu, sd, exact))
            zt.append((T / max(n, 1) - mu) / sd)
        z_pool = (float(h(pooled).mean()) - mu) / sd if len(pooled) else 0.0
        rows[name] = {"detect_rate": float(np.mean(np.array(pv) < alpha)), "median_pvalue": float(np.median(pv)),
                      "mean_z_per_token": float(np.mean(zt)), "pooled_z_per_token": z_pool,
                      # weak-signal approximation of the per-token Type II error exponent
                      "efficiency": 0.5 * z_pool ** 2 * np.sign(z_pool)}
    return rows, pooled


def _sources(cfg, wm_name):
    d = run_dir(cfg)
    out = [(c, d / f) for c, f in (("teacher_watermarked", f"teacher_{wm_name}_eval.jsonl"),
                                   ("teacher_plain", "teacher_plain_eval.jsonl"),
                                   ("student_base", "student_base_eval.jsonl"))]
    # Students are found on disk, not from the config's sweep list: a run dir's config.yaml records the
    # first submission, and later re-submissions with more values add student dirs it doesn't list.
    col, prefix, _ = sweep_axis(cfg)
    found = []
    for p in (d / "students" / wm_name).glob(f"{prefix}_*/samples.jsonl"):
        found.append((float(p.parent.name[len(prefix) + 1:]), p))
    out += [(f"{col}={v:g}", p) for v, p in sorted(found)]
    return [(name, p) for name, p in out if p.exists()]


def rescore(cfg):
    import pandas as pd

    check_run_config(cfg)
    d = run_dir(cfg)
    if "gumbel" not in cfg["watermarks"]:
        print("rescore: only the gumbel watermark is supported; nothing to do")
        return
    wm = make_watermark("gumbel", cfg, key_vocab_size(cfg))
    moments = {name: null_moments(h) for name, h in SCORES.items()}
    exact = {name: ExactNull(h) for name, h in SCORES.items() if name.startswith("opt")}
    rows, hists = [], {}
    edges = np.linspace(0, 1, N_BINS + 1)
    for source, path in _sources(cfg, "gumbel"):
        per_score, pooled = rescore_samples(wm, read_jsonl(path), cfg["eval"]["alpha"], moments, exact)
        for name, m in per_score.items():
            rows.append({"source": source, "score": name, **m})
        counts, _ = np.histogram(pooled, edges)
        hists[source] = {"density": (counts / max(len(pooled), 1) * N_BINS).tolist(), "n": int(len(pooled))}
        print(f"  {source}: {len(pooled)} pivots")
    df = pd.DataFrame(rows)
    df.to_csv(d / "rescore.csv", index=False)
    (d / "pivot_hist.json").write_text(json.dumps({"edges": edges.tolist(), "sources": hists}, indent=1))
    print(df.pivot(index="source", columns="score", values="detect_rate").to_string(float_format=lambda x: f"{x:.3f}"))
    plot_pivot_hist(d / "pivot_hist.json", d / "pivot_hist.png")


def plot_pivot_hist(json_path, png_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID, SURFACE = "#1a1a19", "#6b6a64", "#e4e3dd", "#fcfcfb"
    SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    data = json.loads(open(json_path).read())
    centers = (np.array(data["edges"][:-1]) + np.array(data["edges"][1:])) / 2
    src = data["sources"]
    students = [s for s in src if s not in ("teacher_watermarked", "teacher_plain", "student_base")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
    panels = [(axes[0], ["teacher_watermarked", "teacher_plain"], "Teacher: pivot Y = U(emitted token)"),
              (axes[1], ["student_base"] + students, "Students: pivot Y (zoomed)")]
    for ax, names, title in panels:
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle="--", label="uniform (H0)")
        i = 0
        for name in names:
            if name not in src:
                continue
            if name in ("teacher_plain", "student_base"):
                style = dict(color=MUTED, linestyle=":", linewidth=1.5)
            else:
                style = dict(color=SERIES[i % len(SERIES)], linewidth=2, marker="o", markersize=4,
                             markeredgecolor=SURFACE)
                i += 1
            dens = np.array(src[name]["density"], dtype=float)
            dens[dens == 0] = np.nan  # empty bins: gaps, not drops to -inf on the log axis
            ax.plot(centers, dens, label=name, **style)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xlabel("Y", fontsize=8, color=MUTED)
        ax.set_ylabel("density", fontsize=8, color=MUTED)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, handlelength=3)
    axes[0].set_yscale("log")
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, facecolor=SURFACE)
    print(f"wrote {png_path}")
