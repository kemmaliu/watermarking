"""Student training: (1 - lam) * CE + lam * L_stat, with the watermark key available.

L_stat works on the standardized per-token score z_t(w) = (s_t(w) - mu0) / sigma0 so that the
test statistic is T_std(Y) = sum_t z_t(Y_t). For each training sequence (a teacher watermarked
sample, key known) we form the student's differentiable expected per-token score

    E_seq = mean_t  sum_w p_student(w | y_<t) z_t(w)

and compare it with the realized per-token score of the teacher's tokens R_seq = mean_t z_t(Y_t):

    mode "match": L_stat = mean_seq (E_seq - R_seq)^2      (match T(Y)/n of the teacher text)
    mode "max":   L_stat = -mean_seq E_seq                 (push the statistic up)

Objective "soft" (train.objective=soft) replaces this with Hinton-style hard + soft labels:

    L = alpha * CE  +  (1 - alpha) * mean_t KL(q_beta,t || p_student,t),   q_beta ∝ p_teacher * exp(beta z_t)

(train.soft_kl=reverse uses KL(p_student || q_beta) instead; see soft_loss.)

The watermarked teacher's own soft label is one-hot (decoding is deterministic given the key), and
the plain teacher's carries no watermark; q_beta interpolates (beta = 0: plain distillation).
The train log's "stat" field holds the KL term in this mode.
"""
import json
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .watermarks import Watermark


def collate(samples, pad_id, train_on_prompt=False):
    seqs = [s["prompt"] + s["completion"] for s in samples]
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    attn = torch.zeros(len(seqs), L, dtype=torch.long)
    loss_mask = torch.zeros(len(seqs), L, dtype=torch.bool)
    for b, (s, q) in enumerate(zip(samples, seqs)):
        ids[b, : len(q)] = torch.tensor(q)
        attn[b, : len(q)] = 1
        loss_mask[b, (0 if train_on_prompt else len(s["prompt"])): len(q)] = True
    loss_mask[:, 0] = False  # nothing predicts position 0
    prompt_lens = torch.tensor([len(s["prompt"]) for s in samples])
    return ids, attn, loss_mask, prompt_lens


def completion_mask(loss_mask, prompt_lens):
    """[B, L-1] mask over next-token targets that are completion tokens (the watermarked ones)."""
    L = loss_mask.shape[1]
    pos = torch.arange(1, L, device=loss_mask.device)[None, :]
    return loss_mask[:, 1:] & (pos >= prompt_lens.to(loss_mask.device)[:, None])


def _expected_and_realized(logits, seeds, targets, wm: Watermark):
    z = wm.standardized_score_vectors(seeds)  # [n, V], constant w.r.t. parameters
    expected = (torch.softmax(logits.float(), dim=-1) * z).sum(-1)
    realized = z.gather(-1, targets[:, None]).squeeze(-1)
    return expected, realized


def stat_loss(logits, seeds, targets, seq_idx, n_seq, wm: Watermark, mode="match", chunk=256):
    """logits/seeds/targets: flattened over the scored positions; seq_idx maps rows to sequences.

    Computed in checkpointed chunks so the [n, V] score matrix is never held for the whole batch.
    """
    E, R = [], []
    for s in range(0, logits.shape[0], chunk):
        e, r = checkpoint(_expected_and_realized, logits[s: s + chunk], seeds[s: s + chunk],
                          targets[s: s + chunk], wm, use_reentrant=False)
        E.append(e)
        R.append(r.detach())
    E, R = torch.cat(E), torch.cat(R)
    counts = torch.bincount(seq_idx, minlength=n_seq).clamp(min=1).float()
    E_seq = torch.zeros(n_seq, device=E.device).index_add(0, seq_idx, E) / counts
    R_seq = torch.zeros(n_seq, device=R.device).index_add(0, seq_idx, R) / counts
    if mode == "match":
        loss = ((E_seq - R_seq) ** 2).mean()
    elif mode == "max":
        loss = -E_seq.mean()
    else:
        raise ValueError(f"unknown stat loss mode {mode!r}")
    return loss, {"student_z": float(E_seq.mean()), "teacher_z": float(R_seq.mean())}


def tilted_log_target(t_logits, seeds, wm: Watermark, beta):
    """log q_beta with q_beta(w) ∝ p_teacher(w) exp(beta z_t(w)): the teacher's soft labels tilted toward
    the key. Among distributions within a given KL of p_teacher it has the highest expected z."""
    z = wm.standardized_score_vectors(seeds)
    return torch.log_softmax(torch.log_softmax(t_logits.float(), -1) + beta * z, -1), z


def _tilted_kl(s_logits, t_logits, seeds, wm: Watermark, beta, reverse=False):
    log_q, z = tilted_log_target(t_logits, seeds, wm, beta)
    log_p = torch.log_softmax(s_logits.float(), -1)
    q, p = log_q.exp(), log_p.exp()
    kl = (p * (log_p - log_q)).sum(-1) if reverse else (q * (log_q - log_p)).sum(-1)
    return kl, (q * z).sum(-1), (p * z).sum(-1)


def soft_loss(s_logits, t_logits, seeds, wm: Watermark, beta, chunk=256, reverse=False):
    """mean_t KL over flattened completion positions (checkpointed chunks).

    forward: KL(q_beta || p_student), mass-covering: a student that can't tell which tokens the key
             favors spreads probability over all of them (entropy up, text drifts).
    reverse: KL(p_student || q_beta), mode-seeking: the student may ignore target mass it can't
             model (as argued for generative distillation in MiniLLM, Gu et al. 2024).
    """
    KL, TZ, SZ = [], [], []
    for s in range(0, s_logits.shape[0], chunk):
        kl, tz, sz = checkpoint(_tilted_kl, s_logits[s: s + chunk], t_logits[s: s + chunk],
                                seeds[s: s + chunk], wm, beta, reverse, use_reentrant=False)
        KL.append(kl)
        TZ.append(tz.detach())
        SZ.append(sz.detach())
    KL, TZ, SZ = torch.cat(KL), torch.cat(TZ), torch.cat(SZ)
    return KL.mean(), {"target_z": float(TZ.mean()), "student_z": float(SZ.mean())}


def first_seed_mask(seeds, mask):
    """mask & (seed not seen at an earlier masked position of the same row)."""
    keep = mask.clone()
    for b in range(mask.shape[0]):
        seen = set()
        for j in mask[b].nonzero().flatten().tolist():
            s = int(seeds[b, j])
            keep[b, j] = s not in seen
            seen.add(s)
    return keep


@torch.no_grad()
def expected_score(model, samples, wm: Watermark, pad_id, batch_size, device, chunk=256, dedup=True,
                   ref_model=None):
    """Teacher-forced diagnostic on watermarked text, averaged over completion tokens:

        expected_z = mean_t sum_w p_model(w | y_<t) z_t(w)   how much the model favors the key's tokens
        realized_z = mean_t z_t(Y_t)                         score of the text itself
        kl_to_ref  = mean_t KL(p_model || p_ref)             distortion vs ref_model (if given)

    On training text, expected_z > 0 can come from memorizing those sequences. On held-out teacher
    text it measures whether the model learned the key's preferences in contexts it never saw.

    dedup: with context-hashed seeds, a context repeated within a text repeats its seed, and any LM
    can copy the token that followed it last time, which scores high without knowing the key.
    So only the first occurrence of each seed in a text is scored.
    """
    was_training = model.training
    model.eval()
    E, R, K, n = 0.0, 0.0, 0.0, 0
    for i in range(0, len(samples), batch_size):
        ids, attn, mask, plens = (x.to(device) for x in collate(samples[i: i + batch_size], pad_id))
        logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1, :wm.vocab_size]
        comp = completion_mask(mask, plens)
        all_seeds = wm.keys.seeds_for_sequences(ids, plens)[:, 1:]
        if dedup and wm.keys.scheme == "context":
            comp = first_seed_mask(all_seeds.cpu(), comp.cpu()).to(comp.device)
        seeds = all_seeds[comp]
        flat, targets = logits[comp], ids[:, 1:][comp]
        if ref_model is not None:
            ref = ref_model(input_ids=ids, attention_mask=attn).logits[:, :-1, :wm.vocab_size][comp]
        for s in range(0, flat.shape[0], chunk):
            e, r = _expected_and_realized(flat[s: s + chunk], seeds[s: s + chunk], targets[s: s + chunk], wm)
            E, R = E + float(e.sum()), R + float(r.sum())
            if ref_model is not None:
                log_p = torch.log_softmax(flat[s: s + chunk].float(), -1)
                log_r = torch.log_softmax(ref[s: s + chunk].float(), -1)
                K += float((log_p.exp() * (log_p - log_r)).sum())
        n += flat.shape[0]
    model.train(was_training)
    out = {"expected_z": E / max(n, 1), "realized_z": R / max(n, 1)}
    if ref_model is not None:
        out["kl_to_ref"] = K / max(n, 1)
    return out


def train_student(student, tok, samples, wm: Watermark, lam: float, tcfg: dict, device, log_path=None,
                  beta=None, teacher=None, temperature=1.0):
    """objective "stat": (1 - lam) CE + lam L_stat.
    objective "soft": alpha CE + (1 - alpha) KL(q_beta || p_student), q_beta from `teacher` (see soft_loss)."""
    soft = tcfg.get("objective", "stat") == "soft"
    if soft and (teacher is None or beta is None):
        raise ValueError("objective=soft needs the teacher model and beta")
    alpha = float(tcfg.get("alpha", 0.0))
    soft_kl = tcfg.get("soft_kl", "forward")
    if soft_kl not in ("forward", "reverse"):
        raise ValueError(f"unknown train.soft_kl {soft_kl!r}")
    student.train()
    if tcfg.get("gradient_checkpointing"):
        student.gradient_checkpointing_enable()
    V = wm.vocab_size
    bs, accum = min(tcfg["batch_size"], len(samples)), tcfg.get("grad_accum", 1)
    steps_per_epoch = math.ceil(len(samples) / (bs * accum))
    total = tcfg.get("max_steps") or steps_per_epoch * tcfg["epochs"]
    opt = torch.optim.AdamW(student.parameters(), lr=float(tcfg["lr"]),
                            weight_decay=tcfg.get("weight_decay", 0.0))
    from transformers import get_cosine_schedule_with_warmup

    sched = get_cosine_schedule_with_warmup(opt, int(tcfg.get("warmup_frac", 0.05) * total), total)
    amp = device.type == "cuda" and tcfg.get("amp", "bf16") == "bf16"
    g = torch.Generator().manual_seed(tcfg.get("data_seed", 0))
    log_f = open(log_path, "w") if log_path else None
    step, micro, t0 = 0, 0, time.time()
    while step < total:
        order = torch.randperm(len(samples), generator=g).tolist()
        for i in range(0, len(order) - bs + 1, bs):
            ids, attn, mask, plens = (x.to(device) for x in collate(
                [samples[j] for j in order[i: i + bs]], tok.pad_token_id, tcfg.get("train_on_prompt", False)))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = student(input_ids=ids, attention_mask=attn).logits[:, :-1, :V]
            tgt_mask = mask[:, 1:]  # logits[:, j] predicts ids[:, j + 1]
            flat_logits, targets = logits[tgt_mask], ids[:, 1:][tgt_mask]
            ce = F.cross_entropy(flat_logits.float(), targets)

            # Stat loss only on completion tokens (prompt tokens were not watermarked).
            comp_mask = completion_mask(mask, plens)
            seeds = wm.keys.seeds_for_sequences(ids, plens)[:, 1:][comp_mask]
            seq_idx = torch.arange(ids.shape[0], device=device)[:, None].expand_as(comp_mask)[comp_mask]
            want_log = (step % tcfg.get("log_every", 10) == 0) and micro % accum == 0
            if soft:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    t_logits = teacher(input_ids=ids, attention_mask=attn).logits[:, :-1, :V]
                ls, info = soft_loss(logits[comp_mask] / temperature, t_logits[comp_mask] / temperature, seeds,
                                     wm, beta, tcfg.get("stat_chunk", 256), reverse=soft_kl == "reverse")
                del t_logits
            elif lam > 0:
                ls, info = stat_loss(logits[comp_mask], seeds, ids[:, 1:][comp_mask], seq_idx, ids.shape[0],
                                     wm, tcfg.get("stat_loss", "match"), tcfg.get("stat_chunk", 256))
            elif want_log:
                with torch.no_grad():
                    ls, info = stat_loss(logits[comp_mask], seeds, ids[:, 1:][comp_mask], seq_idx,
                                         ids.shape[0], wm, tcfg.get("stat_loss", "match"),
                                         tcfg.get("stat_chunk", 256))
            else:
                ls, info = torch.zeros((), device=device), {}
            if soft:
                loss = alpha * ce + (1 - alpha) * ls
            else:
                loss = (1 - lam) * ce + lam * ls if lam > 0 else ce
            (loss / accum).backward()
            micro += 1
            if want_log:
                rec = {"step": step, "ce": float(ce), "stat": float(ls), "loss": float(loss),
                       "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1), **info}
                print("  " + json.dumps(rec), flush=True)
                if log_f:
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), tcfg.get("max_grad_norm", 1.0))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step >= total:
                    break
    if log_f:
        log_f.close()
    if tcfg.get("gradient_checkpointing"):
        student.gradient_checkpointing_disable()
    student.eval()
    del opt
    return student
