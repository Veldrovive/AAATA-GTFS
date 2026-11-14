#!/usr/bin/env bash
# E029 third amendment, added after the first amendment's results: accel0 (acceleration factors starting at 1)
# was the best run on validation and test, so repeat it with sampler seed 1 (accel0_s1), and combine it with
# early-aware stops (both0: --accel-steps 8 --accel-start-ftps2 0 --early-dwell, sampler seed 0).
# Usage: bash amend3.sh DATA_PATH   (after amend2.sh; cores 40-47)
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E029-particle-stops-signals
O=$E/runs
DATA=$1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
common="--data-path $DATA --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 \
  --val-dates 20261104,20261107 --shape-id shp-4-55 --max-trips 60 --particles 200 --iters 100 --burn-in 50 \
  --shards 4 --max-step-ft 3000 --ll-particles 1000 --ll-repeats 3 --train-ll-trips 20 \
  --forecast-particles 500 --forecast-samples 200 --init-speeds observed --init-sigma-ft 45 --fixed-sigma-ft 45 \
  --accel-steps 8 --accel-start-ftps2 0"
echo "$(date) start: accel0_s1, both0"
taskset -c 40-43 uv run scripts/particle_study.py real $common --sampler-seed 1 --out $O/accel0_s1 > $O/accel0_s1.log 2>&1 &
p1=$!
taskset -c 44-47 uv run scripts/particle_study.py real $common --early-dwell --out $O/both0 > $O/both0.log 2>&1 &
p2=$!
wait $p1 $p2
echo "$(date) amendment 3 done"
