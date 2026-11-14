#!/usr/bin/env bash
# E027: persistent speed variants of the particle model, simulated and real (route 4, shp-4-55), CPU only.
# Usage: bash run.sh DATA_PATH   (from anywhere; cores 16-31, four runs of 4 host devices at a time)
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E027-persistent-speed
O=$E/runs
DATA=$1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
mkdir -p $O/sim $O/real
CORES=(16-19 20-23 24-27 28-31)

# Run jobs four at a time, one per block of 4 cores.
batch() {  # batch "name|command" ...
  local i=0 pids=()
  for job in "$@"; do
    local name=${job%%|*} cmd=${job#*|}
    echo "$(date) start: $name"
    taskset -c ${CORES[$((i % 4))]} bash -c "$cmd" > $O/$name.log 2>&1 &
    pids+=($!)
    i=$((i + 1))
    if [ $((i % 4)) -eq 0 ]; then wait "${pids[@]}"; pids=(); fi
  done
  wait "${pids[@]}" 2>/dev/null
  echo "$(date) batch done"
}

# 1. Simulated: trips with a per-trip factor (sd 0.4) or an AR(1) deviation (ρ 0.99, τ 0.3), σ_s 0.4, σ 45 ft held.
sim=()
for data in trip ar; do
  for fit in plain trip ar both; do
    sim+=("sim/$data-$fit|uv run $E/sim.py --data $data --fit $fit --trips 40 --particles 200 --iters 60 --shards 4 --out $O/sim/$data-$fit.npz")
  done
done
batch "${sim[@]}"

# 2. Real: shp-4-55, E019 / E024's data and split, 60 training trips, every test trip.
common="--data-path $DATA --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 \
  --val-dates 20261104,20261107 --shape-id shp-4-55 --max-trips 60 --particles 200 --iters 100 --burn-in 50 \
  --shards 4 --max-step-ft 3000 --ll-particles 1000 --ll-repeats 3 --train-ll-trips 20 \
  --forecast-particles 500 --forecast-samples 200 --init-speeds observed --init-sigma-ft 45"
declare -A SPEED=(
  [plain]=""
  [trip]="--speed-trip-tau 0.2"
  [ar]="--speed-ar-tau 0.25 --speed-ar-rho 0.99"
  [both]="--speed-trip-tau 0.15 --speed-ar-tau 0.2 --speed-ar-rho 0.99"
)
real=()
for sig in s45 free; do
  for v in plain trip ar both; do
    fix=""; [ $sig = s45 ] && fix="--fixed-sigma-ft 45"
    real+=("real/$v-$sig|uv run scripts/particle_study.py real $common $fix ${SPEED[$v]} --out $O/real/$v-$sig")
  done
done
batch "${real[@]}"
echo "$(date) all done"
