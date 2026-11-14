#!/usr/bin/env bash
# E029: stop and signal variants of the particle model on route 4 (shp-4-55), CPU only.
# Usage: bash run.sh DATA_PATH   (cores 40-47: two runs of 4 host devices at a time)
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E029-particle-stops-signals
O=$E/runs
DATA=$1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
mkdir -p $O
CORES=(40-43 44-47)

# E027's real protocol: E019's data range and split, 60 training trips, every test trip, σ held at 45 ft.
common="--data-path $DATA --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 \
  --val-dates 20261104,20261107 --shape-id shp-4-55 --max-trips 60 --particles 200 --iters 100 --burn-in 50 \
  --shards 4 --max-step-ft 3000 --ll-particles 1000 --ll-repeats 3 --train-ll-trips 20 \
  --forecast-particles 500 --forecast-samples 200 --init-speeds observed --init-sigma-ft 45 --fixed-sigma-ft 45"
declare -A VARIANT=(
  [base]=""
  [accel]="--accel-steps 8"
  [early]="--early-dwell"
  [both]="--accel-steps 8 --early-dwell"
)

run_pair() {  # run_pair NAME1 NAME2: two runs side by side
  local i=0 pids=()
  for v in "$@"; do
    echo "$(date) start: $v"
    taskset -c ${CORES[$i]} uv run scripts/particle_study.py real $common ${VARIANT[$v]} --out $O/$v \
      > $O/$v.log 2>&1 &
    pids+=($!)
    i=$((i + 1))
  done
  wait "${pids[@]}"
  echo "$(date) done: $*"
}

run_pair base accel
run_pair early both
echo "$(date) all done"
