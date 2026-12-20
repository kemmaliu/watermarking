#!/bin/bash
# Rescore finished runs and copy their outputs into results/<exp_name>/. Run on the login node, repo root.
#   bash scripts/collect.sh 'grid_*' 'softrev_ce*'      # shell-style patterns over run names
# Runs without results.csv (unfinished) are skipped; rerunning is safe.
cd "$(dirname "$0")/.." || exit 1
source slurm/env.sh
[ $# -gt 0 ] || { echo "usage: bash scripts/collect.sh 'pattern' [...]"; exit 1; }
n=0
for pat in "$@"; do
  for d in $WMD_OUTPUT_DIR/$pat; do
    e=$(basename "$d")
    [ -f "$d/results.csv" ] || { echo "skip $e (not finished)"; continue; }
    python -m wmdistill rescore --config "$d/config.yaml" > /dev/null || { echo "rescore failed: $e"; continue; }
    mkdir -p results/$e
    cp "$d"/{results.csv,controls.json,config.yaml,rescore.csv,pivot_hist.json,pivot_hist.png} results/$e/
    cp "$d"/*_sweep.png results/$e/ 2>/dev/null
    echo "collected $e"; n=$((n + 1))
  done
done
echo "$n runs collected. Next: git pull && git add results && git commit -m 'Add results' && git push"
