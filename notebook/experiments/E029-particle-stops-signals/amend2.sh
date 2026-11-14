#!/usr/bin/env bash
# E029 second amendment, added after run.sh's results: repeat base, accel, early and both with sampler seed 1
# (the same data, split and starting values), to see how much of their differences is SAEM's Monte Carlo.
# Usage: bash amend2.sh DATA_PATH   (after amend.sh; cores 40-47)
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
  --sampler-seed 1"
declare -A VARIANT=([base]="" [accel]="--accel-steps 8" [early]="--early-dwell" [both]="--accel-steps 8 --early-dwell")
for pair in "base early" "both accel"; do
  set -- $pair
  echo "$(date) start: $1_s1, $2_s1"
  taskset -c 40-43 uv run scripts/particle_study.py real $common ${VARIANT[$1]} --out $O/$1_s1 > $O/$1_s1.log 2>&1 &
  p1=$!
  taskset -c 44-47 uv run scripts/particle_study.py real $common ${VARIANT[$2]} --out $O/$2_s1 > $O/$2_s1.log 2>&1 &
  p2=$!
  wait $p1 $p2
done
echo "$(date) amendment 2 done"
