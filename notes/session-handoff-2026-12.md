# Watermark distillation: session handoff (Dec 17–21, 2026)

This document hands off a working session with Claude Code on the `wmdistill` repo
(github.com/kemmaliu/watermarking). The goal was to re-learn the codebase, run experiments on FASRC,
and plan a **senior thesis (due March 11, 2027)** plus a possible ICML / COLM / NeurIPS submission.

It contains: (1) how the code works, written to rebuild understanding; (2) what was run, what was
found, and what was fixed; (3) the conceptual explanations I asked for during the session; (4) the
cluster workflow and its gotchas; (5) current state and next steps.

---

## 0. TL;DR

- **Question:** a teacher LM writes Gumbel-watermarked text with a secret key, and a smaller
  student is fine-tuned on that text. When the student samples **without the key**, does its text
  still carry the watermark? Can a key-aware training loss make it carry more?
- **Main findings so far** (SmolLM2-360M teacher → SmolLM2-135M student, C4 prompts, single seed so far):
  1. **Learnability vs hash context width h.** Transfer collapses as h grows (held-out z ≈ 0.26 →
     0.10 → 0.034 → 0.0001 for h = 1..4 at 2k texts). At h=4, over 90% of what the student learns is
     memorization of its training texts.
  2. **Data is the biggest lever.** At h=2, plain distillation (λ=0) gives detection 12% → 34.5% → **76%**
     for 2k → 8k → 32k training texts (83.5% with the paper's detector), z ∝ √n, with **no quality cost**
     (repetition ~0.019).
  3. **Detection (advisor's paper).** The optimal score h*_Δ (Δ=0.001) of Li, Ruan, Wang, Long & Su is
     the best detector for almost every student (+7 to +14 points over Aaronson's rule). Only students
     trained hard toward Aaronson's score (λ objective, large λ) are better detected by Aaronson's rule,
     so the simple "detect with the training score" idea holds only partly.
  4. **Objectives.** The λ loss gains watermark by **looping**; forward-KL soft labels **hedge**
     (perplexity up to ~600); pure reverse KL is clean for β ≤ 1 but **collapses** at larger β.
     **Reverse KL + CE** (α·CE + (1−α)·KL(student ‖ tilted teacher)) is the best key-aware objective:
     at 8k texts, α=0.75 β=3 matches plain distillation at **32k** (z ≈ 0.42) with 4× less data, at a
     repetition cost (0.18) that shrinks as β drops. So key-aware training **substitutes for data**.
  5. **Regularity:** on held-out z vs held-out KL(student ‖ teacher), all objectives (and plain 32k)
     lie near one line. Objectives differ in data efficiency and in the repetition cost KL doesn't see.
  6. **Methodological catches:** (a) the teacher looped at small h, which inflated early results, and
     was fixed; (b) the held-out diagnostic had a copying bias, which was fixed; (c) the paper's
     normal-approximation threshold is badly miscalibrated at ~128 tokens, and was replaced with an
     exact null; (d) changing `seed` alone gives near-identical replicates (Gumbel decoding is
     deterministic given key + prompt), so **replicates vary the watermark key**.
- **Thesis scope:** the thesis should equal **2–3 papers' worth of results** by March 11. Everything
  above is **Paper 1**. Candidates for Papers 2 and 3 are in §7.
- **In flight (overnight Dec 21):** `scripts/overnight_20261221.sh` (§6).
- **Next:** collect the overnight runs; meet the advisor; pick Papers 2/3; Llama scale-up debug.

---

## 1. How the code works (layered, from scratch)

### Layer 0: the question
The teacher writes watermarked text with key K, the student trains on it, then the student generates
normally without K. Is its text still detectable with K?

### Layer 1: the Gumbel watermark (`wmdistill/keys.py`, `wmdistill/watermarks.py`)
At each step the teacher has probabilities `p_w` over the ~49k-token vocabulary.
1. **Seed:** hash(key, previous h tokens) → `seed_t` (`KeyStream.seeds_at_step`). Same key and same
   context always give the same seed.
2. **Randomness:** from the seed, each token w gets a pseudo-random uniform `U_w` (`vocab_uniforms`).
   The integer hashing is bit-identical on CPU, CUDA and MPS.
3. **Decode:** pick `argmax_w U_w^(1/p_w)`. Averaged over keys this picks w with probability p_w
   ("distortion-free"), but for a given key it leans toward high-U tokens.
4. **Detect:** recompute the seeds, score each token `−log(1−U)` (Exp(1) under H0), sum, and turn the
   sum into a Gamma p-value. Repeated (context, token) pairs are scored once.
- Toy example: the context is "the cat", p("sat")=0.6, p("ran")=0.3. The key gives "ran" U=0.99, so the
  watermark picks "ran", and the detector sees a suspiciously high U.
- **Side effect:** with small h, a repeated context gives the same choice again, and the text loops
  (fixed later; see §2).
- The inverse-transform watermark (Kuditipudi et al.) is also implemented. It transfers much worse,
  and our detector for it is the less efficient difference score.

### Layer 2: the pipeline (`wmdistill/stages.py`, run as `python -m wmdistill <stage> --config ...`)
| stage | does | writes (under `<output_dir>/<exp_name>/`) |
|---|---|---|
| `prepare` | C4 prompts (50 tokens) for train/eval, on the login node (needs internet) | `prompts.jsonl`, `config.yaml` |
| `teacher` | watermarked train/eval text; controls: teacher wm / teacher plain / untrained student | `teacher_*.jsonl`, `controls.json` |
| `student` | train one (watermark, λ or β), sample without key, evaluate | `students/<wm>/{lam,beta}_<v>/{metrics.json,samples.jsonl,train_log.jsonl,config.yaml}` |
| `aggregate` | table + plot | `results.csv`, `lambda_sweep.png` / `beta_sweep.png` |
| `rescore` | alternative detectors on saved samples (CPU only) | `rescore.csv`, `pivot_hist.{json,png}` |

- Configs stack: `configs/default.yaml` has every option, other configs `inherit:` it, and CLI
  overrides like `watermark.context_width=4` come last.
- Every stage skips work whose output already exists, so stages can be resumed.
- **Safety added this session:** the first stage writes `config.yaml` into the run dir. Later stages
  refuse to reuse cached data made under different watermark / model / prompt / generation settings
  (`check_run_config`). Use a new `exp_name` for new settings.

### Layer 3: the training objectives (`wmdistill/train.py`)
- **`objective: stat`** (original): `L = (1−λ)·CE + λ·L_stat`. CE is ordinary next-token loss on the
  teacher's watermarked tokens (the hard labels). `L_stat` pushes the student's expected watermark
  score per sequence toward the teacher text's score. Sweeps `lambdas`.
- **`objective: soft`** (added this session): `L = α·CE + (1−α)·KL(...)` against the **tilted
  teacher** `q_β(w) ∝ p_teacher(w)·exp(β·z_t(w))`. Sweeps `betas`, and the teacher model runs during
  training. `train.soft_kl: forward | reverse` picks KL(q‖p) or KL(p‖q).

### Layer 4: metrics
- `detect_rate`: fraction of samples with p < 0.01. Controls should sit near 0.01; the watermarked
  teacher should be about 1.0.
- `mean_z_per_token`: watermark strength of the student's own samples (0 = none).
- `rep3_rate`: fraction of repeated 3-grams within a text (~0.02 for normal text).
- `mean_scored_tokens`: tokens the detector counts after dedup (looping text has fewer).
- `teacher_ppl`: perplexity of samples under the teacher. **Low is not automatically good:**
  repetitive text has low perplexity. Very high means drifting nonsense.
- **Added diagnostics** (teacher-forced on teacher text; only the first occurrence of each seed per
  text is scored):
  - `train_expected_z`: Σ_w p_student(w)·z(w) on texts the student trained on.
  - `heldout_expected_z`: the same on unseen teacher texts. **The gap between the two = memorization.**
  - `heldout_kl_to_teacher`: KL(student ‖ teacher) on held-out contexts (distortion).
  - Caveat: teacher-forced metrics can't see errors compounding during free generation; judge
    quality on samples too.

---

## 2. Experiment log

All runs use Gumbel, a 2000-text training set unless noted, `train.epochs=4`, 200 eval prompts, single seed.

### 2.1 Early runs (before this session): `smol_mid` (h=2), `smol_h4` (h=4)
- smol_mid: λ=0 → 25.5% detection; λ=0.6 → 77%. **But** repetition rose to 0.71, and the watermarked
  teacher itself looped (rep3 0.32 vs 0.014 plain).
- smol_h4: ~0% transfer at any λ, while the λ loss still degraded the text.
- These runs predate config recording. Their h was recovered by re-detecting the teacher text under
  h=2 vs h=4.

### 2.2 h sweep with the looping teacher (`hsweep_h1..4`)
- Transfer falls steeply with h. At h=4, train vs held-out expected z = 0.034 vs 0.002 (memorization).
- **Bug caught:** the untrained base student scored held-out z = 0.106 (should be ~0). Cause: in-text
  **copying**. A repeated context repeats its seed, and any LM copies the token it saw last time.
  Fix: score only the first occurrence of each seed. After the fix the base student scores −0.002.

### 2.3 Fixed teacher (`watermark.skip_repeated_context: true`, now the default), `hsweep_skip_h1..4`
- Fix: the teacher watermarks a context only the first time it appears in a text and samples
  normally on repeats. The teacher's repetition went 0.32 → 0.022 (h=2), and its perplexity went
  9.5 → 23 (≈ plain), still 100% detected.
- λ=0 detection: 33.5% / 8.5% / 1% / ~0% (h=1..4), about half the looping-teacher values.
  Held-out z: 0.26 / 0.10 / 0.034 / 0.0001. **The steep h effect survives.**
- λ=0.6 still gains watermark by student looping (rep3 0.64 / 0.48 / 0.31).
- Figure: `results/hsweep_skip_summary.png` (old version: `hsweep_summary.png`).

### 2.4 Re-scoring with the advisor paper's detectors (`rescore.csv` per run)
- λ=0 students: `opt_0.001` beats `ars`: h=1 46% vs 33.5%; h=2 14.5% vs 8.5%; smol_mid λ=0.3 72% vs 51.5%.
- Students trained toward `h_ars` (larger λ) are best detected by `ars` (h=2 λ=0.6: 32% vs 14%;
  smol_mid λ=0.9: 56.5% vs 9.5%), consistent with "detect with the score you trained with".
- The paper's normal-approximation threshold flagged 9.25% of random 128-token texts at α=0.05 for
  Δ=0.001. It was replaced with an exact FFT null over the 2²³ key values; all rules are now
  calibrated at 4.3–4.8%.

### 2.5 Objectives at h=2 and h=3 (`stat_h*`, `soft_h*`, `soft_rev_h2`, `soft_a05_h2`, `soft_lr1e4_h2`)
- **Forward-KL soft:** less watermark than λ at every distortion level. Teacher perplexity 71 at β=0
  and ~600 at β=1 (made-up words, semantic drift).
  - α=0.5 (adding CE back) only partly helps (64 → 158).
  - Learning rate 1e-4 doesn't help (76), so the problem is forward KL itself, not under-training.
- **Reverse-KL soft:** lowest distortion of any student (KL 0.37–0.42, below the untrained base),
  teacher perplexity 22–30 (≈ teacher), repetition 0.026 → 0.088 as β goes 0 → 1, held-out z up to
  0.09, detection 9% (`ars`) / 13.5% (`opt_0.001`) at β=1.
- **λ objective:** most raw watermark (z ≈ 0.25), but only by looping.
- Figures: `results/objectives_h2.png`, `results/tradeoff.png`.

### 2.6 Data scaling at h=2 (`data2000_h2`, `data8000_h2`; `data32000_h2` done, not yet collected)
- Uses the C4 *train* split (validation is too small for 32k); the 2k run replicates the earlier ones.
- λ=0: detection 12% → 34.5%, held-out z 0.098 → 0.219, repetition ~0.02 at both sizes.
- λ=0.3: 51% → 96.5%, z 0.254 → 0.677, but repetition ~0.32.
- The memorization gap shrinks with more data.
- Figure: `results/data_scaling.png`.

### 2.7 32k data and reverse KL at 8k (`data32000_h2`, `softrev_data8000_h2`)
- **Plain distillation keeps scaling:** at λ=0, detection goes 12% → 34.5% → **76%** (2k/8k/32k; 83.5%
  with `opt_0.001`). Held-out z 0.098 → 0.219 → 0.433 (about ×2 per ×4 data, i.e. ∝ √n). Repetition
  stays ~0.019, and teacher perplexity stays ≈ the base student's. The memorization gap stays small.
  Held-out KL to the plain teacher grows (0.52 → 0.87): inheriting the key tilt *is* a deviation from
  the plain teacher.
- λ=0.3 at 32k: 98.5% detection, but repetition 0.22 and teacher perplexity 60.
- **Reverse KL at 8k, β 0.5 → 3:** z 0.047 → 0.41, detection 3% → 61%, but repetition 0.04 → 0.44 and
  teacher perplexity 29 → 7. That's the predicted mode collapse at large β. On teacher-forced KL it's
  about 2× more efficient than λ=0 at equal z (β=1.5: z 0.21 at KL 0.55 vs λ=0: 0.22 at 0.66), but it
  costs repetition that KL doesn't capture.
- **Takeaway so far:** the cleanest route to a strong inherited watermark at this scale is **plain
  distillation with more data**. Key-aware objectives buy watermark per unit of data at a quality cost.
  Reverse KL is clean only for β ≤ 1.
- Figures: `results/data_scaling.png`, `results/objectives_h2_8k.png`.

### 2.8 Reverse KL + CE at 8k (`softrev_ce{0.25,0.5,0.75}_data8000_h2`, β ∈ {1.5, 2, 3})
- Adding the hard-label CE term to reverse KL beats pure reverse KL on **both** watermark and repetition
  at every β (β=3: α=0.5 gives z 0.54 / rep 0.28 vs pure reverse z 0.41 / rep 0.44).
- α=0.75, β=1.5: detection 46% (57.5% `opt_0.001`), rep 0.057, teacher perplexity 37. Beats plain 8k
  (34.5% / 48%, rep 0.019) at mild repetition cost.
- α=0.75, β=3: z 0.42 ≈ plain distillation at **32k** (0.43), with 4× less data, but rep 0.18.
- α=0.25–0.5, β=2–3: detection 71–87.5% (87–92.5% with `opt_0.001`), rep 0.19–0.41.
- `opt_0.001` is the best detector for all CE + reverse students (e.g. 92.5% vs 78.5% `ars`). The simple
  "detect with the training score" prediction does not hold for mixed objectives. Revisit the theory.
- **Regularity:** on the z vs held-out-KL plot, all objectives (and plain 32k) lie near one line. Teacher-
  forced distortion buys about the same watermark whatever the objective; objectives differ in data
  efficiency and in the repetition cost KL doesn't see. Check with seeds.
- Revised takeaway: key-aware training (reverse KL + CE) **substitutes for data** (about 4× here), at a
  repetition cost that shrinks as α → 1. Next: reverse KL + CE at 32k.

---

## 3. Explanations from the session (my questions, answered)

### 3.1 "Isn't distillation hard labels plus soft labels? Why does our loss have no soft labels?"
Standard KD (Hinton) is `α·CE(hard) + (1−α)·T²·KL(teacher_T ‖ student_T)`. Our original CE term **is**
the hard-label term (the teacher's sampled watermarked tokens), and `L_stat` isn't a label term at all.
There are no soft labels because:
- Part 1 follows *sampling-based* distillation (Gu et al. 2024): the student only gets text.
- More fundamentally, **the watermarked teacher has no useful soft labels.** Gumbel decoding is
  deterministic given the key, so its next-token distribution is one-hot, identical to the hard label.
  The plain teacher's soft labels carry no watermark.
- Softening the watermark decision with a temperature, `q_τ ∝ exp((log p + g)/τ)` with g the key's
  Gumbel noise, gives one-hot at τ→0 and `p·e^g` at τ=1: the **teacher tilted toward the key**. Our
  `q_β ∝ p·e^{βz}` is the same idea with the detector's own score z, which makes it the KL-optimal tilt
  for that detector.
- Framing: *distortion-free watermarks have no soft labels; we construct them.*

### 3.2 The advisor's paper and why the student is "a different kind of signal"
Li, Ruan, Wang, Long & Su, *A Statistical Framework of Watermarks for LLMs: Pivot, Detection
Efficiency and Optimal Rules* (arXiv 2404.01245; Annals of Statistics 2025; NeurIPS 2025 poster).
- **Pivot** `Y_t = U_{t,w_t}` is Uniform(0,1) under H0. Detectors take the form `Σ h(Y_t) > threshold`.
  Efficiency is the large-deviation rate of the miss probability. The Δ-regular class is "no token has
  probability above 1−Δ".
- **Optimal Gumbel score:** `h*_Δ(r) = log(⌊1/(1−Δ)⌋ r^{Δ/(1−Δ)} + r^{Δ̃/(1−Δ̃)})`. Aaronson's
  `−log(1−r)` (what we use) is suboptimal.
- **Their H1** is text *from the watermarked decoder*, a strong signal whose shape (a mixture of Betas)
  is fixed by p. **A distilled student's H1 differs** in:
  - **strength:** weak, close to uniform;
  - **shape:** set by training, ≈ `e^{β·h_train(y)}` for a tilted student;
  - **where:** patchy, only in contexts it learned.
  So their optimal rule needn't be optimal for students. That's an open question in their framework.
- **Weak-signal regime:** efficiency ≈ `(E₁h − E₀h)²/(2·Var₀h)`, about ½(mean z per token)². The best
  h matches the shape of the distortion, i.e. *detect with the score you trained with*. This is a
  candidate theorem, not yet proven.
- Possible link: the same group has a follow-up on detection under human edits (a mixture alternative),
  similar to our patchy signal. Verify before citing.
- **Thesis framing to try:** *Li et al. characterize optimal detection for text from the watermarked
  decoder; we study watermarks inherited through distillation, where the pivot's alternative is a
  weak, learned, patchy perturbation of uniform. We characterize it, derive matching detection rules,
  and design the training objective that maximizes inherited detection efficiency at a given
  distortion.*

### 3.3 What re-scoring is and why
Detection has two parts: **the evidence** (`Y_t` for each token, fixed by text and key) and **how it's
added up** (`h`). Re-scoring keeps the evidence and changes `h`:
- `ars` rewards very high Y;
- `log` rewards the absence of low Y;
- `opt_Δ` is the paper's compromise.

Purpose: tell "the student didn't inherit" apart from "the detector can't see it", cheaply (no GPU,
no retraining), and test the co-design prediction.

### 3.4 Forward vs reverse KL, mathematically
- **Which mistakes cost the most:**
  - forward `Σ q log(q/p)`: weighted by q; infinite cost if p→0 where q>0. *Zero-avoiding*: must
    cover everything the target likes, and spreading out is cheap.
  - reverse `Σ p log(p/q)`: weighted by p; infinite cost if p>0 where q→0, free to ignore tokens.
    *Zero-forcing*, mode-seeking.
- **Gradients w.r.t. student logit s_w:**
  - forward `p_w − q_w`: if the key boosts an implausible token to q=0.3 while p=0.001, the push is
    ≈0.3, a strong shove into the tail.
  - reverse `p_w·[log(p_w/q_w) − KL]`: scaled by p_w=0.001, almost nothing. It only reshuffles mass
    among tokens the student already finds plausible.
- **Key-blind student** (K contexts that look the same but have different key-tilted targets):
  - forward KL's optimum is the **arithmetic mean** of the targets (OR), i.e. teacher plus K random
    tail spikes (heavy-tailed for Gumbel at β≈1). That's hedging: perplexity up, made-up words.
  - reverse KL's optimum is the **geometric mean**, ∝ exp(mean log q_k) (AND). Each spike shifts log-prob
    by only βz/K and averages out, so the student stays near the teacher.
  - A unit test reproduces this: entropy 2.43 (forward) vs 2.00 (reverse) vs 1.97 (teacher).
- **Reverse KL's own failure:** at large β, q concentrates on few tokens, and zero-forcing narrows p
  until it repeats (rep3 already 0.088 at β=1). The running β up to 3 job tests this.

### 3.5 Smaller things I asked about
- **`ls $WMD_OUTPUT_DIR` / `sacct` "not found" on my laptop:** `!` commands run locally. Cluster
  commands must run in an SSH session on FASRC (2FA, so Claude can't log in).
- **`ValueError: not enough values to unpack`:** a multi-line paste joined `\` + spaces into an empty
  argument. Paste commands as one line.
- **`sacct: Too wide of a date range`:** FASRC limits the window; use `--starttime now-1days`.
- **Login-node Python stuck:** heavy GPU-style work (full-vocab scores) on the throttled login-node
  CPU. Use jobs, or `salloc -p gpu_test --gres=gpu:1 -c 4 --mem 16G -t 30 -A sur_lab`.
- **squeue states:** `PD` pending (`Priority` = waiting your turn, `Resources` = next in line,
  `Dependency` = waiting on another job, `JobArrayTaskLimit` = the 4-at-a-time throttle), `R` running,
  `CG` completing (cleanup; says nothing about success, so check `sacct -j <id>`).
- **Tokenizer "indexing errors" warning in `prepare`:** whole C4 documents get tokenized but only the
  first 50 tokens are kept. Harmless.
- **The other LLM's concern** (stale `metrics.json` after the dedup fix): already handled, because the
  student dirs were moved aside and every student retrained (held-out z dropped 0.134 → 0.002).

---

## 4. Cluster workflow (FASRC)

```bash
ssh kemmaliu@login.rc.fas.harvard.edu
cd ~/watermarking && git pull && source slurm/env.sh      # ALWAYS first in a new session
# submit a sweep (prepare on login node → teacher → student array (4 at a time) → aggregate)
bash slurm/submit_sweep.sh configs/default.yaml exp_name=NAME watermark.context_width=2 'watermarks=[gumbel]' ...
squeue -u $USER
sacct -u $USER --starttime now-1days --format=JobID%18,JobName%12,State,ExitCode,Elapsed
# after it finishes: rescore, copy into the repo, push
python -m wmdistill rescore --config $WMD_OUTPUT_DIR/NAME/config.yaml
mkdir -p results/NAME && cp $WMD_OUTPUT_DIR/NAME/{results.csv,controls.json,config.yaml,rescore.csv,pivot_hist.json,pivot_hist.png} $WMD_OUTPUT_DIR/NAME/*_sweep.png results/NAME/
git pull && git add results && git commit -m "..." && git push
```
- Outputs live at `/n/netscratch/sur_lab/Everyone/kemmaliu/wmdistill_runs/<exp_name>/`.
- Typical times (SmolLM): teacher 2–15 min (2k–32k texts with `generation.batch_size=128`); student
  2.5–4 min (stat), 3.5 min (soft), 6–8 min (8k texts).
- Jobs run whatever code is in the repo **when they start**. Pulling while jobs are pending is safe
  as long as the changes are backward compatible.
- Use a new `exp_name` whenever data-defining settings change (the config check enforces this).

### Scripts (preferred over pasting long commands)
- `bash scripts/collect.sh 'grid_*' 'softrev_ce*'` re-scores and copies every finished run matching
  the patterns into `results/`, skipping unfinished ones. Then `git add results && git commit && git push`.
- Batch submissions go in a dated script (e.g. `scripts/overnight_20261221.sh`), run detached:
  `nohup bash scripts/<name>.sh > <name>.log 2>&1 &`, monitored with `tail -f <name>.log`.
- Re-submitting an existing `exp_name` with the **full** value list (e.g. all βs) skips finished values
  and reuses cached teacher data. Passing only the new values would make aggregate overwrite
  `results.csv` with just those.
- Run `collect.sh` as a job on the non-preemptible `shared` partition:
  `sbatch -p shared -A sur_lab -c 4 --mem 8G -t 3:00:00 -o collect_%j.log --wrap "bash scripts/collect.sh '<pattern>'"`.
  (`serial_requeue` jobs can be preempted.) Only collect once `squeue` is empty: runs that already had a
  `results.csv` from an earlier round look "finished".
- Summary figures: `python scripts/plot_story.py` → `results/story/1..4_*.png`. Captions state setup,
  metric definitions and parameter values, checked against each run's `config.yaml`. No interpretive text
  in figures (user preference).
- **Replicates:** vary `watermark.key`, `seed` and `train.data_seed` together (keys used: 15485863,
  32452843, 49979687).

### Useful submit recipes
```bash
# λ objective sweep
... train.epochs=4 'lambdas=[0.0,0.3,0.6,0.9]'
# soft objective, reverse KL
... train.objective=soft train.soft_kl=reverse 'betas=[0.0,0.25,0.5,0.75,1.0]' train.epochs=4
# more data (validation split too small beyond ~10k)
... prompts.split=train prompts.n_train=8000 generation.batch_size=128
```

---

## 5. Code changes made this session (all on `main`)
| commit | change |
|---|---|
| d71de36 | record `config.yaml`, refuse mismatched cache; `expected_score` train/held-out diagnostic |
| 6370d5b | diagnostic scores only the first occurrence of each seed (copying bias) |
| 360691a | teacher `skip_repeated_context` (no loops); seeded a flaky test |
| 9653adc | soft-label objective (tilted teacher), β sweep axis, `heldout_kl_to_teacher` |
| 406f913 | `rescore` stage: ars / log / opt_Δ with exact nulls; pivot histograms |
| 8e906ea | `train.soft_kl=reverse` |
| figures | `scripts/plot_hsweep.py [prefix]`, `scripts/plot_tradeoff.py`, `scripts/plot_objectives.py` (→ `objectives_h2.png`, `objectives_h2_8k.png`, `data_scaling.png`) |
| 5346611 | `scripts/overnight_20261221.sh`, `scripts/collect.sh` |

Tests: `python -m pytest -p no:cov tests -k "not mps"` (28 pass). One MPS-only test is flaky by
design (float cumsum in inverse-transform *sampling* only; detection is unaffected).

---

## 6. Current state and next steps

**Collected:** everything through §2.8.

**Submitted overnight (Dec 21), `scripts/overnight_20261221.sh`, ~39 sweeps:**
1. `softrev_ce0.75_data8000_h2`: β ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3} (1.5/2/3 already done). Looks
   for a **"free" watermark**: z above plain 8k (0.22) with repetition ≈ 0.02. β=0 is the no-tilt control
   (CE + reverse KL to the plain teacher).
2. `softrev_ce0.5_data8000_h2`: same β list.
3. `softrev_ce0.75_data32000_h2`: β ∈ {0, 0.5, 1, 1.5, 3}. Do the objective and data stack?
4. `grid_h{1..4}_n{2000,8000,32000}_r{0,1,2}`: plain distillation (λ=0), 3 watermark keys. Paper 1's
   main figure: inheritance vs h × data with error bars, and whether larger h is "needs more data"
   (e.g. z ∝ √n with an h-dependent constant) or truly unlearnable.

To collect: `bash scripts/collect.sh 'grid_*' 'softrev_ce*'`, then commit + push. Figures still to
make: grid plot (z and detection vs n per h, mean ± range over keys) and the updated 8k objectives plot.

**Next (proposed):**
1. **Advisor meeting** with the figures. Questions:
   - Is Part 1 (trainer has the key) enough for the thesis, or should it include Part 2 (key unknown,
     detecting unauthorized distillation)?
   - What's the most convincing scenario where the distiller has the key (e.g. an open-weight student
     carrying the watermark)?
   - Novelty of the soft-label / tilting / co-design framing; related work to read.
   - Theory depth expected: is the weak-alternative optimal-detector result needed?
   - Compute and scale: is SmolLM enough for the thesis, and is Llama 8B→1B needed for a paper?
   - Quality metrics (MAUVE, LLM judge), number of seeds.
   - Venue and timeline: COLM ~March or NeurIPS ~May (check dates); co-authorship.
   - Include KGW as a distortionary reference?
2. **Replicates:** the overnight grid covers plain distillation. Add key replicates for the best
   reverse KL + CE setting once chosen.
3. **Reverse KL + CE at h=3** (and h=4 with 32k): does key-aware training help where plain
   distillation fails?
4. **Theory:** formalize the weak-alternative efficiency (pivot density 1 + π·ε·s(y)); revise the
   "best detector = training score" claim given that `opt_0.001` wins for mixed objectives; the KL
   frontier (tilting is KL-optimal) as a reference curve on the strength-vs-distortion plot (step 2b,
   not yet built).
5. **Quality metrics** beyond teacher perplexity and repetition.
6. **Scale:** Llama 3.1 8B → 3.2 1B (`configs/cluster.yaml`; an early test collapsed and needs a
   small debug run first).

**Caveats to keep in mind:** single seed everywhere; small models; teacher-forced diagnostics don't
capture generation drift; the theory is a sketch.

---

## 7. Thesis structure and paper ideas (Dec 21)

The thesis should equal **2–3 papers** (~100 pages because of longer phrasing, not padding).

**Paper 1 (everything in this document):** learnability of inherited watermarks (h, data,
memorization), their optimal detection (advisor's framework: weak, patchy alternative), and
key-aware objectives (tilted soft labels; λ loops, forward KL hedges, reverse KL collapses; reverse
KL + CE substitutes for data).

**Candidates for Papers 2 and 3** (to discuss with the advisor):
1. **Model-level tests for "was this model trained on my watermarked outputs?"** *(recommended for
   Paper 2)*. Test the suspect *model* through its next-token probabilities (`Σ_w p(w)·z(w)`, already
   implemented as `expected_score`) instead of its text. Probably far more powerful (text detectors
   found nothing at h=4).
   - Statistical content: a pivot/null for the model-level statistic, an optimal test in Li et al.'s
     style, query complexity vs h and data, black-box (top-k) vs gray-box (full logits).
   - Threat model: an unauthorized distiller is exactly a λ=0 student.
   - Position against Sander et al., "Watermarking Makes Language Models Radioactive" (NeurIPS 2024).
   - Fold in: how much watermarked data (fraction ρ) makes a model detectable.
2. **Designing watermarks for (or against) inheritance** *(recommended for Paper 3)*.
   - Inheritance is controlled by how often key contexts repeat, so key schemes can set it on purpose:
     coarse/semantic context hashing for open-weight models that *should* carry the watermark, or
     effectively unlearnable keys against spoofing.
   - Trade-off theory: inheritability vs detection efficiency vs security.
   - Compare Gumbel, inverse transform, KGW, and possibly SynthID-Text.
   - Needs new key schemes in `keys.py`.
3. **Dose-response for watermarked training data** (fraction ρ of watermarked text). Overlaps with
   Sander et al., so better as a section of Paper 2.
4. Weaker: robustness/removal (further fine-tuning, paraphrase); spoofing via inherited watermarks;
   a standalone learnability theory (probably fits in Paper 1).

**Rough timeline:** experiments and theory mostly done by **mid-February**, writing from then until
March 11.
