#!/usr/bin/env bash
# E027, amendment: the AR(1) variants again, now with z's path redrawn by FFBS between sweeps
# (`ParticleFamily.ar_gibbs`, on by default). Same settings as run.sh's real runs.
# Usage: bash run2.sh DATA_PATH   (cores 16-31, four runs of 4 host devices at once)
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E027-persistent-speed
O=$E/runs
DATA=$1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
CORES=(16-19 20-23 24-27 28-31)
common="--data-path $DATA --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 \
  --val-dates 20261104,20261107 --shape-id shp-4-55 --max-trips 60 --particles 200 --iters 100 --burn-in 50 \
  --shards 4 --max-step-ft 3000 --ll-particles 1000 --ll-repeats 3 --train-ll-trips 20 \
  --forecast-particles 500 --forecast-samples 200 --init-speeds observed --init-sigma-ft 45"
declare -A SPEED=(
  [ar]="--speed-ar-tau 0.25 --speed-ar-rho 0.99"
  [both]="--speed-trip-tau 0.15 --speed-ar-tau 0.2 --speed-ar-rho 0.99"
)
i=0
pids=()
for sig in s45 free; do
  for v in ar both; do
    fix=""; [ $sig = s45 ] && fix="--fixed-sigma-ft 45"
    name=real/$v-$sig-ffbs
    echo "$(date) start: $name"
    taskset -c ${CORES[$i]} uv run scripts/particle_study.py real $common $fix ${SPEED[$v]} --out $O/$name \
      > $O/$name.log 2>&1 &
    pids+=($!)
    i=$((i + 1))
  done
done
wait "${pids[@]}"
echo "$(date) all done"
