#!/bin/bash
# Overnight batch, Dec 21 2026. Run ON THE LOGIN NODE from the repo root, detached so it survives logout:
#   nohup bash scripts/overnight_20261221.sh > overnight_20261221.log 2>&1 &
# Each submit_sweep call runs `prepare` here (streams C4 prompts), then queues teacher -> students -> aggregate.
# A failed submission is logged and skipped; the rest still go in.
cd "$(dirname "$0")/.." || exit 1
source slurm/env.sh

DEF=configs/default.yaml
COMMON=(watermark.context_width=2 'watermarks=[gumbel]' train.epochs=4 prompts.split=train generation.batch_size=128)
KEYS=(15485863 32452843 49979687)   # replicate r uses KEYS[r]; key 15485863 is the one used so far

submit() {
  echo "=== $(date +%H:%M:%S) submitting $*"
  bash slurm/submit_sweep.sh "$DEF" "$@" || echo "!!! submission failed: $*"
}

# 1-2. Reverse KL + CE at 8k, full beta range (existing dirs; finished betas are skipped).
for a in 0.75 0.5; do
  submit exp_name=softrev_ce${a}_data8000_h2 "${COMMON[@]}" prompts.n_train=8000 \
    train.objective=soft train.soft_kl=reverse train.alpha=$a 'betas=[0.0,0.25,0.5,0.75,1.0,1.5,2.0,3.0]'
done

# 3. Reverse KL + CE at 32k: do the objective and data stack?
submit exp_name=softrev_ce0.75_data32000_h2 "${COMMON[@]}" prompts.n_train=32000 \
  train.objective=soft train.soft_kl=reverse train.alpha=0.75 'betas=[0.0,0.5,1.0,1.5,3.0]'

# 4. Replicated grid, plain distillation (lambda=0): h x data x key.
for r in 0 1 2; do
  for h in 1 2 3 4; do
    for n in 2000 8000 32000; do
      submit exp_name=grid_h${h}_n${n}_r${r} watermark.context_width=$h 'watermarks=[gumbel]' train.epochs=4 \
        prompts.split=train generation.batch_size=128 prompts.n_train=$n 'lambdas=[0.0]' \
        watermark.key=${KEYS[$r]} seed=$r train.data_seed=$r
    done
  done
done

echo "=== $(date +%H:%M:%S) all submissions done"
