#!/usr/bin/env bash
# E029 amendment (written after the first pair's SAEM finished, before any test score was seen):
# the acceleration factors fell from their start and were still 0.68 at a = 7, so try a longer zone
# (K = 16) and the neutral start (every factor 1, K = 8). Same settings as run.sh otherwise.
# Usage: bash amend.sh DATA_PATH   (after run.sh; cores 40-47)
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E029-particle-stops-signals
O=$E/runs
DATA=$1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
common="--data-path $DATA --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 \
  --val-dates 20261104,20261107 --shape-id shp-4-55 --max-trips 60 --particles 200 --iters 100 --burn-in 50 \
  --shards 4 --max-step-ft 3000 --ll-particles 1000 --ll-repeats 3 --train-ll-trips 20 \
  --forecast-particles 500 --forecast-samples 200 --init-speeds observed --init-sigma-ft 45 --fixed-sigma-ft 45"
echo "$(date) start: accel16, accel0"
taskset -c 40-43 uv run scripts/particle_study.py real $common --accel-steps 16 --out $O/accel16 > $O/accel16.log 2>&1 &
p1=$!
taskset -c 44-47 uv run scripts/particle_study.py real $common --accel-steps 8 --accel-start-ftps2 0 --out $O/accel0 \
  > $O/accel0.log 2>&1 &
p2=$!
wait $p1 $p2
echo "$(date) amendment done"
