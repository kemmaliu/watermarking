import numpy as np
import pytest
import torch

from wmdistill.generation import detect
from wmdistill.keys import KeyStream
from wmdistill.train import stat_loss
from wmdistill.watermarks import GumbelWatermark, InverseTransformWatermark

V = 50
WMS = [GumbelWatermark, InverseTransformWatermark]


def make(cls, scheme="context"):
    return cls(KeyStream(key=1234, vocab_size=V, scheme=scheme, context_width=2))


def test_uniforms_in_open_interval_and_roughly_uniform():
    k = KeyStream(7, 1000)
    u = k.vocab_uniforms(torch.arange(200))
    assert u.min() > 0 and u.max() < 1
    assert abs(u.mean().item() - 0.5) < 0.01
    assert torch.allclose(k.token_uniforms(torch.arange(200)[:, None], torch.tensor([[3, 999]])),
                          u[:, [3, 999]])


def test_extreme_uniforms_stay_below_one():
    from wmdistill.keys import _to_unit

    u = _to_unit(torch.tensor([0, 0xFFFFFFFF]))
    assert u[0] > 0 and u[1] < 1 and torch.isfinite(-torch.log1p(-u)).all()


def test_generation_and_training_seeds_agree():
    for scheme in ("context", "position"):
        k = KeyStream(7, V, scheme=scheme, context_width=3)
        ids = torch.randint(0, V, (2, 12))
        P = 5
        full = k.seeds_for_sequences(ids, torch.tensor([P, P]))
        for j in range(P, 12):
            assert torch.equal(k.seeds_at_step(ids[:, :j], j - P), full[:, j])


@pytest.mark.parametrize("cls", WMS)
def test_sampling_is_distortion_free(cls):
    """Marginal over keys of the watermarked token equals p."""
    wm = make(cls)
    p = torch.softmax(torch.randn(V) * 2, -1)
    n = 40000
    toks = wm.sample(p.log().expand(n, V), torch.arange(n))
    freq = torch.bincount(toks, minlength=V).float() / n
    assert (freq - p).abs().max() < 0.015


@pytest.mark.parametrize("cls", WMS)
def test_token_scores_match_score_vectors(cls):
    wm = make(cls)
    seeds, toks = torch.arange(30), torch.randint(0, V, (30,))
    assert torch.allclose(wm.token_scores(seeds, toks),
                          wm.score_vectors(seeds).gather(-1, toks[:, None]).squeeze(-1), atol=1e-6)


@pytest.mark.parametrize("cls", WMS)
def test_null_pvalues_uniform_and_watermark_detected(cls):
    # Calibration under the context scheme (with the position scheme every null sample shares one
    # key sequence, so the null is conditional on it -- negligible at real vocab sizes, not at V=50).
    wm = make(cls)
    rng = np.random.default_rng(0)
    null_p, wm_p = [], []
    for _ in range(2000):
        prompt = [int(x) for x in rng.integers(0, V, 3)]
        null_p.append(detect(wm, prompt, rng.integers(0, V, 40).tolist())["pvalue"])
    logits = torch.randn(V, generator=torch.Generator().manual_seed(0)) * 0.5  # high entropy -> strong signal
    for _ in range(20):
        prompt, comp = [int(x) for x in rng.integers(0, V, 3)], []
        ids = torch.tensor([prompt])
        for t in range(40):
            tok = wm.sample(logits[None], wm.keys.seeds_at_step(ids, t))
            ids = torch.cat([ids, tok[:, None]], 1)
            comp.append(int(tok))
        wm_p.append(detect(wm, prompt, comp)["pvalue"])
    assert 0.035 < np.mean(np.array(null_p) < 0.05) < 0.065
    assert np.median(wm_p) < 1e-4 and max(wm_p) < 0.05


@pytest.mark.parametrize("cls", WMS)
def test_stat_loss_gradient_pushes_toward_high_score_tokens(cls):
    wm = make(cls)
    seeds = torch.arange(64)
    logits = torch.zeros(64, V, requires_grad=True)
    targets = torch.zeros(64, dtype=torch.long)
    loss, _ = stat_loss(logits, seeds, targets, torch.zeros(64, dtype=torch.long), 1, wm, mode="max", chunk=16)
    loss.backward()
    z = wm.standardized_score_vectors(seeds)
    # descending the loss raises logits of high-score tokens
    corr = torch.corrcoef(torch.stack([(-logits.grad).flatten(), z.flatten()]))[0, 1]
    assert corr > 0.9


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
@pytest.mark.parametrize("cls", WMS)
def test_keys_bit_identical_on_mps(cls):
    """Regression: MPS int64 division runs in fp32 and silently changed the key."""
    wm = cls(KeyStream(15485863, 50257))
    seeds = torch.arange(32) * 7919 + 4_000_000_000
    logits = torch.randn(32, 50257)
    toks = torch.randint(0, 50257, (32,))
    m = torch.device("mps")
    assert torch.equal(wm.keys.vocab_hashes(seeds), wm.keys.vocab_hashes(seeds.to(m)).cpu())
    assert torch.equal(wm.sample(logits, seeds), wm.sample(logits.to(m), seeds.to(m)).cpu())
    assert torch.allclose(wm.score_vectors(seeds), wm.score_vectors(seeds.to(m)).cpu())
    assert torch.allclose(wm.token_scores(seeds, toks), wm.token_scores(seeds.to(m), toks.to(m)).cpu())


class _KeyAwareLM(torch.nn.Module):
    """Fake LM whose next-token logits are scale * z_t(w) under the key (scale 0 = uniform)."""

    def __init__(self, wm, scale):
        super().__init__()
        self.wm, self.scale, self.dummy = wm, scale, torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask=None):
        from types import SimpleNamespace

        # seed for the token after position j = seeds_for_sequences of ids extended by one slot
        ext = torch.nn.functional.pad(input_ids, (0, 1))
        seeds = self.wm.keys.seeds_for_sequences(ext, torch.zeros(len(ext), dtype=torch.long))[:, 1:]
        return SimpleNamespace(logits=self.scale * self.wm.standardized_score_vectors(seeds))


@pytest.mark.parametrize("cls", WMS)
def test_expected_score_separates_key_aware_from_uniform(cls):
    from wmdistill.train import expected_score

    wm = make(cls)
    g = torch.Generator().manual_seed(0)
    samples = [{"prompt": torch.randint(0, V, (5,), generator=g).tolist(),
                "completion": torch.randint(0, V, (40,), generator=g).tolist()} for _ in range(16)]
    uniform = expected_score(_KeyAwareLM(wm, 0.0), samples, wm, pad_id=0, batch_size=4, device="cpu")
    oracle = expected_score(_KeyAwareLM(wm, 10.0), samples, wm, pad_id=0, batch_size=4, device="cpu")
    assert abs(uniform["expected_z"]) < 0.1
    assert oracle["expected_z"] > 1.0
    assert abs(uniform["realized_z"]) < 0.3  # random text carries no watermark
    assert uniform["realized_z"] == oracle["realized_z"]


def test_check_run_config_rejects_changed_data_settings(tmp_path):
    from wmdistill.common import check_run_config, load_config

    cfg = load_config("configs/default.yaml", [f"output_dir={tmp_path}", "exp_name=x"])
    check_run_config(cfg)  # fresh dir: records config.yaml
    assert (tmp_path / "x" / "config.yaml").exists()
    check_run_config(dict(cfg, train={**cfg["train"], "lr": 1.0}))  # training knobs may differ
    check_run_config(dict(cfg, generation={**cfg["generation"], "batch_size": 1}))
    with pytest.raises(RuntimeError, match="watermark"):
        check_run_config(dict(cfg, watermark={**cfg["watermark"], "context_width": 4}))


def test_expected_score_dedup_removes_in_context_copying():
    """A model that copies what followed the same context earlier scores high only on repeats."""
    from types import SimpleNamespace

    from wmdistill.train import expected_score

    wm = make(GumbelWatermark)

    class Copier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(()))

        def forward(self, input_ids, attention_mask=None):
            B, L = input_ids.shape
            logits = torch.zeros(B, L, V)
            for b in range(B):
                for j in range(1, L - 1):
                    ctx = input_ids[b, j - 1: j + 1].tolist()
                    for k in range(1, j):  # earlier occurrence of the same 2-token context
                        if input_ids[b, k - 1: k + 1].tolist() == ctx:
                            logits[b, j, input_ids[b, k + 1]] = 20.0
            return SimpleNamespace(logits=logits)

    # Watermarked completion that loops: its repeated contexts reuse their high-score tokens.
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, V, (5,), generator=g).tolist()
    ids = torch.tensor([prompt])
    for t in range(60):
        seed = wm.keys.seeds_at_step(ids, t)
        nxt = wm.sample(torch.zeros(1, V), seed) if t % 12 < 6 else ids[:, -6 + 0:][:, :1].flatten()
        ids = torch.cat([ids, nxt.view(1, 1)], 1)
    samples = [{"prompt": prompt, "completion": ids[0, 5:].tolist()}]
    raw = expected_score(Copier(), samples, wm, 0, 1, "cpu", dedup=False)
    ded = expected_score(Copier(), samples, wm, 0, 1, "cpu", dedup=True)
    assert raw["expected_z"] > ded["expected_z"] + 0.2
    assert abs(ded["expected_z"]) < 0.3


@pytest.mark.parametrize("skip", [False, True])
def test_watermark_processor_skip_repeated_context(skip):
    """At a context already used in the completion, skip_repeated falls back to plain sampling."""
    from wmdistill.generation import WatermarkProcessor

    wm, B = make(GumbelWatermark), 400
    proc = WatermarkProcessor(wm, temperature=1.0, skip_repeated=skip)
    scores = torch.zeros(B, V)  # uniform: plain sampling rarely hits the watermark's token
    first = proc(torch.tensor([[7, 3, 4]] * B), scores.clone()).argmax(-1)
    other = proc(torch.tensor([[7, 3, 4, 9]] * B), scores.clone()).argmax(-1)  # new context: watermarked
    again = proc(torch.tensor([[7, 3, 4, 9, 3, 4]] * B), scores.clone()).argmax(-1)  # context (3, 4) again
    assert (first == first[0]).all() and (other == other[0]).all()
    same = (again == first).float().mean().item()
    assert same == 1.0 if not skip else same < 0.2


def test_soft_loss_zero_when_student_matches_teacher_at_beta0():
    from wmdistill.train import soft_loss

    wm, n = make(GumbelWatermark), 32
    logits = torch.randn(n, V, generator=torch.Generator().manual_seed(0))
    loss, _ = soft_loss(logits.clone(), logits, torch.arange(n), wm, beta=0.0, chunk=8)
    assert abs(float(loss)) < 1e-5


@pytest.mark.parametrize("cls", WMS)
def test_tilted_target_raises_expected_score_with_beta(cls):
    from wmdistill.train import soft_loss

    wm, n = make(cls), 64
    t = torch.randn(n, V, generator=torch.Generator().manual_seed(0))
    tz = [soft_loss(t.clone(), t, torch.arange(n), wm, beta=b)[1]["target_z"] for b in (0.0, 0.5, 1.0, 2.0)]
    assert abs(tz[0]) < 0.3 and all(a < b for a, b in zip(tz, tz[1:]))


@pytest.mark.parametrize("cls", WMS)
def test_soft_loss_gradient_pushes_toward_high_score_tokens(cls):
    from wmdistill.train import soft_loss

    wm, n = make(cls), 64
    s_logits = torch.zeros(n, V, requires_grad=True)
    loss, _ = soft_loss(s_logits, torch.zeros(n, V), torch.arange(n), wm, beta=1.0, chunk=16)
    loss.backward()
    z = wm.standardized_score_vectors(torch.arange(n))
    # uniform student: -grad = q_beta - 1/V, monotone in z (exponentially, so rank- not linearly-correlated)
    assert torch.equal((-s_logits.grad).argsort(-1), z.argsort(-1))


def test_tilt_beats_mixing_toward_best_token_at_equal_kl():
    """Exponential tilting maximizes E_q[z] at fixed KL(q || p); check against p mixed with argmax z."""
    from wmdistill.train import tilted_log_target

    wm = make(GumbelWatermark)
    g = torch.Generator().manual_seed(1)
    for seed in range(5):
        t_logits = torch.randn(1, V, generator=g)
        p = torch.softmax(t_logits, -1)[0]
        log_q, z = tilted_log_target(t_logits, torch.tensor([seed]), wm, beta=0.7)
        q, z = log_q.exp()[0], z[0]
        kl_q = float((q * (log_q[0] - p.log())).sum())
        best = torch.nn.functional.one_hot(z.argmax(), V).float()
        lo, hi = 0.0, 1.0
        for _ in range(60):  # bisect the mixture weight that matches the tilt's KL
            eps = (lo + hi) / 2
            m = (1 - eps) * p + eps * best
            lo, hi = (eps, hi) if float((m * (m.log() - p.log())).sum()) < kl_q else (lo, eps)
        m = (1 - lo) * p + lo * best
        assert float((q * z).sum()) >= float((m * z).sum()) - 1e-4


def _random_samples(n, length, seed=0):
    rng = np.random.default_rng(seed)
    return [{"prompt": rng.integers(0, 50000, 5).tolist(), "completion": rng.integers(0, 50000, length).tolist()}
            for _ in range(n)]


def test_rescore_ars_reproduces_detect():
    from wmdistill.rescore import SCORES, ExactNull, null_moments, rescore_samples

    wm = GumbelWatermark(KeyStream(key=1234, vocab_size=50257))
    samples = _random_samples(5, 30)
    for s in samples:  # make some watermarked so p-values span a range
        ids = torch.tensor([s["prompt"]])
        for t in range(10):
            ids = torch.cat([ids, wm.sample(torch.zeros(1, 50257), wm.keys.seeds_at_step(ids, t))[:, None]], 1)
        s["completion"] = ids[0, 5:].tolist() + s["completion"]
    moments = {k: null_moments(h) for k, h in SCORES.items()}
    exact = {k: ExactNull(h) for k, h in SCORES.items() if k.startswith("opt")}
    rows, _ = rescore_samples(wm, samples, 0.05, moments, exact)
    det = [detect(wm, s["prompt"], s["completion"]) for s in samples]
    # detect sums float32 scores, rescore float64
    assert abs(rows["ars"]["mean_z_per_token"] - np.mean([d["z_per_token"] for d in det])) < 1e-4
    assert abs(rows["ars"]["median_pvalue"] / np.median([d["pvalue"] for d in det]) - 1) < 1e-3


def test_rescore_null_moments():
    from wmdistill.rescore import SCORES, null_moments

    for name, (mu, sd) in (("ars", (1, 1)), ("log", (-1, 1))):
        m, s = null_moments(SCORES[name])
        assert abs(m - mu) < 1e-4 and abs(s - sd) < 1e-3


def test_rescore_null_calibration():
    """Random text (independent of the key) is flagged at about alpha by every score."""
    from wmdistill.rescore import SCORES, ExactNull, null_moments, rescore_samples

    wm = GumbelWatermark(KeyStream(key=99, vocab_size=50257))
    moments = {k: null_moments(h) for k, h in SCORES.items()}
    exact = {k: ExactNull(h) for k, h in SCORES.items() if k.startswith("opt")}
    rows, pooled = rescore_samples(wm, _random_samples(2000, 128, seed=1), 0.05, moments, exact)
    assert abs(pooled.mean() - 0.5) < 0.005
    for name, m in rows.items():
        assert 0.03 < m["detect_rate"] < 0.075, (name, m["detect_rate"])


def test_reverse_soft_loss_zero_at_match_and_pushes_toward_high_score_tokens():
    from wmdistill.train import soft_loss, tilted_log_target

    wm, n = make(GumbelWatermark), 64
    seeds = torch.arange(n)
    t_logits = torch.randn(n, V, generator=torch.Generator().manual_seed(0))
    log_q, _ = tilted_log_target(t_logits, seeds, wm, 0.5)
    loss, _ = soft_loss(log_q.clone(), t_logits, seeds, wm, beta=0.5, reverse=True)
    assert abs(float(loss)) < 1e-5  # student already equals the tilted target
    s_logits = torch.zeros(n, V, requires_grad=True)
    soft_loss(s_logits, torch.zeros(n, V), seeds, wm, beta=1.0, chunk=16, reverse=True)[0].backward()
    # uniform student: -grad ∝ log q - mean, monotone in z
    assert torch.equal((-s_logits.grad).argsort(-1), wm.standardized_score_vectors(seeds).argsort(-1))


def test_reverse_kl_is_mode_seeking():
    """A student that can't see the key: one shared distribution must fit targets tilted toward
    different (key-dependent) tokens at each position. Forward KL hedges across all of them
    (higher entropy); reverse KL concentrates on the shared teacher mode."""
    from wmdistill.train import soft_loss

    wm, n = make(GumbelWatermark), 64
    seeds = torch.arange(n)
    t_logits = (torch.randn(V, generator=torch.Generator().manual_seed(2)) * 2).expand(n, V)
    ent = {}
    for rev in (False, True):
        shared = torch.zeros(V, requires_grad=True)
        opt = torch.optim.Adam([shared], lr=0.05)
        for _ in range(400):
            opt.zero_grad()
            soft_loss(shared.expand(n, V), t_logits, seeds, wm, beta=1.0, reverse=rev)[0].backward()
            opt.step()
        p = torch.softmax(shared.detach(), -1)
        ent[rev] = float(-(p * p.log()).sum())
    teacher_ent = float(-(torch.softmax(t_logits[0], -1) * torch.log_softmax(t_logits[0], -1)).sum())
    assert ent[False] > teacher_ent + 0.1  # forward KL: entropy inflated above the teacher's
    assert ent[True] < ent[False] - 0.1


def test_rescore_finds_students_not_in_config_sweep_list(tmp_path):
    """Re-submitting a run with more betas adds student dirs the run's config.yaml doesn't list."""
    from wmdistill.common import load_config, run_dir, student_dir
    from wmdistill.rescore import _sources

    cfg = load_config("configs/default.yaml", [f"output_dir={tmp_path}", "exp_name=x", "train.objective=soft",
                                               "betas=[1.5]"])
    for v in (0.0, 0.25, 1.5):
        d = student_dir(cfg, "gumbel", v)
        d.mkdir(parents=True)
        (d / "samples.jsonl").write_text("")
    (run_dir(cfg) / "teacher_plain_eval.jsonl").write_text("")
    names = [n for n, _ in _sources(cfg, "gumbel")]
    assert names == ["teacher_plain", "beta=0", "beta=0.25", "beta=1.5"]
