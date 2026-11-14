#!/usr/bin/env bash
# E028: observation-model variants of the particle model on route 4 (shp-4-55), CPU only.
# Usage: bash run.sh DATA_PATH   (from anywhere; cores 32-39, two runs of 4 host devices at a time)
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E028-observation-model
O=$E/runs
DATA=$1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" XLA_FLAGS=--xla_force_host_platform_device_count=4
mkdir -p $O

common="--data-path $DATA --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 \
  --val-dates 20261104,20261107 --shape-id shp-4-55 --max-trips 60 --particles 200 --iters 100 --burn-in 50 \
  --shards 4 --max-step-ft 3000 --ll-particles 1000 --ll-repeats 3 --train-ll-trips 20 \
  --forecast-particles 500 --forecast-samples 200 --init-speeds observed --init-sigma-ft 45"
prior="--sigma-prior-ft 30 --sigma-prior-weight 500"
# Two lanes of 4 cores, each running its runs in turn: plain-model runs on one, held-fix runs on the other.
lane() {  # lane CORES "name|flags" ...
  local cores=$1
  shift
  for job in "$@"; do
    local name=${job%%|*} flags=${job#*|}
    echo "$(date) start: $name"
    taskset -c $cores uv run scripts/particle_study.py real $common $flags --out $O/$name > $O/$name.log 2>&1
    echo "$(date) done: $name (exit $?)"
  done
}
lane 32-35 "plain-s45|--fixed-sigma-ft 45" "plain-free|" "t-free|--obs-nu 4" "prior-free|$prior" &
lane 36-39 "held-s45|--fixed-sigma-ft 45 --held-fixes" "held-free|--held-fixes" "held-t-free|--held-fixes --obs-nu 4" \
  "held-prior-free|--held-fixes $prior" &
wait
echo "$(date) all done"
