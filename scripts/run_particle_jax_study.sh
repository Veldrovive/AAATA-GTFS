#!/usr/bin/env bash
# The particle model's study on the JAX backend (tasks/particle-model.md, "JAX study";
# tasks/particle-jax.md). Run from the repo root, one phase at a time:
#
#   scripts/run_particle_jax_study.sh cpu      OUT   # small fits: JAX on host CPU devices, two lanes
#   GPU=6 scripts/run_particle_jax_study.sh gpu  OUT # large fits (≳ 1.5 × 10⁴ lanes) on one GPU
#   GPU=6 SHAPE=shp-4-55 scripts/run_particle_jax_study.sh real OUT   # a real shape, multi-start
#   scripts/run_particle_jax_study.sh discrete OUT # optional: the discrete model (E4) on seeds 0–4
#
# CPU jobs run in two lanes in parallel, each pinned with taskset and splitting the trips over
# one host device per core: CPUS_A (default 81-88, SHARDS_A 8) and CPUS_B (89-94, SHARDS_B 6).
# GPU jobs run one at a time on GPU $GPU (must be set; check it's free first, and install the
# `gpu` extra: tasks/particle-jax.md), pinned to GPU_CPUS (default 95-96). Every process gets
# JAX_PLATFORMS (cpu, or cuda with CUDA_VISIBLE_DEVICES=$GPU) and XLA_PYTHON_CLIENT_PREALLOCATE=false.
# Each job writes OUT/<name>/ and OUT/<name>.log; finished jobs (summary.json) are skipped.
set -euo pipefail
PHASE=${1:?phase: cpu, gpu, real or discrete}
O=${2:-particle_jax_study}
ITERS=${ITERS:-400}
BURN=${BURN:-200}
CPUS_A=${CPUS_A:-81-88}; SHARDS_A=${SHARDS_A:-8}
CPUS_B=${CPUS_B:-89-94}; SHARDS_B=${SHARDS_B:-6}
GPU_CPUS=${GPU_CPUS:-95-96}
DATA=${DATA:-data}
mkdir -p "$O"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# run_job NAME CPUS DEVICE SHARDS ARGS...
run_job() {
  local name=$1 cpus=$2 device=$3 shards=$4; shift 4
  if [ -f "$O/$name/summary.json" ]; then echo "skip $name"; return 0; fi
  echo "start $name $(date +%T) (cpus $cpus, $device)"
  local env=(JAX_PLATFORMS=cpu)
  if [ "$device" = gpu ]; then env=(JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES="${GPU:?set GPU}"); fi
  if env "${env[@]}" taskset -c "$cpus" uv run scripts/particle_study.py "$@" --backend jax --device "$device" \
      --shards "$shards" --threads 1 --out "$O/$name" < /dev/null > "$O/$name.log" 2>&1; then
    echo "done  $name $(date +%T)"
  else
    echo "FAIL  $name (see $O/$name.log)"
  fi
}

# lane CPUS SHARDS: run the job lines on stdin ("name args...") one after another.
lane() {
  local cpus=$1 shards=$2 name args
  while read -r name args; do
    [ -z "$name" ] && continue
    # shellcheck disable=SC2086
    run_job "$name" "$cpus" cpu "$shards" $args
  done
}

rec="recovery --iters $ITERS --burn-in $BURN --particles 100 --ll-particles 5000 --ll-repeats 10 --eval-trips 100 --trips 40 --test-trips 20"
case $PHASE in
cpu)
  # 40-trip fits (4k lanes): ten truths, the 8 mi route, tight noise, four chains on seed 0.
  lane "$CPUS_A" "$SHARDS_A" <<EOF &
seed0 $rec --seed 0
seed2 $rec --seed 2
seed4 $rec --seed 4
seed6 $rec --seed 6
seed8 $rec --seed 8
len8_seed0 $rec --seed 0 --length-mi 8 --max-horizon 1800 --eval-trips 50
sigma5_seed1 $rec --seed 1 --sigma-ft 5
chain1_seed0 recovery --seed 0 --sampler-seed 101 --iters $ITERS --burn-in $BURN --particles 100 --trips 40 --no-eval
chain3_seed0 recovery --seed 0 --sampler-seed 103 --iters $ITERS --burn-in $BURN --particles 100 --trips 40 --no-eval
EOF
  lane "$CPUS_B" "$SHARDS_B" <<EOF &
seed1 $rec --seed 1
seed3 $rec --seed 3
seed5 $rec --seed 5
seed7 $rec --seed 7
seed9 $rec --seed 9
sigma5_seed0 $rec --seed 0 --sigma-ft 5
sigma5_seed2 $rec --seed 2 --sigma-ft 5
chain2_seed0 recovery --seed 0 --sampler-seed 102 --iters $ITERS --burn-in $BURN --particles 100 --trips 40 --no-eval
chain4_seed0 recovery --seed 0 --sampler-seed 104 --iters $ITERS --burn-in $BURN --particles 100 --trips 40 --no-eval
EOF
  wait ;;
gpu)
  # 16k–32k lanes: more trips, and the 8 mi route with 160.
  while read -r name args; do
    [ -z "$name" ] && continue
    # shellcheck disable=SC2086
    run_job "$name" "$GPU_CPUS" gpu 1 $args
  done <<EOF
seed0_n160 $rec --seed 0 --trips 160
seed1_n160 $rec --seed 1 --trips 160
seed2_n160 $rec --seed 2 --trips 160
seed0_n320 $rec --seed 0 --trips 320
seed1_n320 $rec --seed 1 --trips 320
len8_seed0_n160 $rec --seed 0 --length-mi 8 --trips 160 --max-horizon 1800 --eval-trips 50
EOF
  ;;
real)
  # One shape, 14 days, up to 150 training trips; K starts chosen on 30 validation trips,
  # reported on 30 test trips. Trips are reconstructed once (or LOAD_TRIPS=all_trips.pkl).
  SHAPE=${SHAPE:?set SHAPE, e.g. shp-4-55}
  K=${STARTS:-4}
  N=${REAL_PARTICLES:-1000}
  name=real_${SHAPE}
  d="$O/$name"
  common=(real --data-path "$DATA" --shape-id "$SHAPE" --days 14 --max-trips 150 --test-trips 30 --val-trips 30
          --starts "$K" --iters "${REAL_ITERS:-$ITERS}" --burn-in "${REAL_BURN:-$BURN}" --particles "$N"
          --ll-particles "${REAL_LL_PARTICLES:-5000}" --ll-repeats 3)
  mkdir -p "$d"
  if [ -n "${LOAD_TRIPS:-}" ]; then cp "$LOAD_TRIPS" "$d/all_trips.pkl"; fi
  if [ ! -f "$d/all_trips.pkl" ]; then
    run_job "${name}_prepare" "$GPU_CPUS" cpu 1 real --data-path "$DATA" --shape-id "$SHAPE" --days 14 --prepare-only
    mv "$O/${name}_prepare/all_trips.pkl" "$d/all_trips.pkl"
  fi
  for i in $(seq 0 $((K - 1))); do
    if [ -f "$d/start$i/fit.pkl" ]; then echo "skip ${name} start $i"; continue; fi
    echo "start ${name} start $i $(date +%T)"
    JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" taskset -c "$GPU_CPUS" uv run scripts/particle_study.py \
      "${common[@]}" --load-trips "$d/all_trips.pkl" --only-start "$i" --backend jax --device gpu --threads 1 \
      --out "$d" > "$d.start$i.log" 2>&1 || { echo "FAIL ${name} start $i (see $d.start$i.log)"; exit 1; }
  done
  JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES="$GPU" taskset -c "$GPU_CPUS" uv run scripts/particle_study.py \
    "${common[@]}" --load-trips "$d/all_trips.pkl" --backend jax --device gpu --threads 1 --out "$d" > "$d.log" 2>&1 \
    && echo "done  $name $(date +%T)" || echo "FAIL  $name (see $d.log)" ;;
discrete)
  # E4: the discrete model by L-BFGS on seeds 0–4's trips (11–17 min each), evaluating the saved fits.
  for s in 0 1 2 3 4; do
    if [ ! -f "$O/seed$s/params.npz" ]; then echo "skip discrete_seed$s (no seed$s fit)"; continue; fi
    echo "discrete_seed$s $rec --seed $s --fitted $O/seed$s/params.npz --discrete --discrete-iter 400"
  done | lane "$CPUS_A" "$SHARDS_A" ;;
*) echo "unknown phase $PHASE"; exit 2 ;;
esac
echo "$PHASE done: $O"
