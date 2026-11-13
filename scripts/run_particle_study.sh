#!/usr/bin/env bash
# The particle model's study (tasks/particle-model.md). Run from the repo root, one phase at a time:
#
#   scripts/run_particle_study.sh sim OUT            # simulated fits on host CPU devices
#   SHAPE=shp-4-55 scripts/run_particle_study.sh real OUT   # one real shape, several starts
#
# CPU (the default): jobs run in lanes, one after another within a lane, lanes in parallel.
# LANES lists each lane's cores and devices as CPUS:SHARDS (default "0-7:8": one lane of 8
# cores, the trips split over 8 host devices, one thread each), e.g. LANES="0-7:8 8-13:6".
# GPU only by explicit choice: DEVICE=gpu GPU=<id> runs every job on that one GPU, one at a
# time, pinned to GPU_CPUS (default 0-1). Check the GPU is free first (AGENTS.md, "GPU use")
# and install the `gpu` extra. GPU pays off from ~1.5 × 10⁴ lanes (trips × particles).
#
# Each job writes OUT/<name>/ and OUT/<name>.log; finished jobs (summary.json) are skipped,
# so rerun after a failure. ITERS / BURN set the SAEM length (default 400 / 200).
# real: DATA (default data), SHAPE, START / END (ISO, local; default all the data), VAL_DATES
# (YYYYMMDD,…; the starts are chosen on them), STARTS (default 4), REAL_PARTICLES (default 1000),
# MAX_TRIPS (training trips, default 150: paths take 24 bytes per trip × particle × second).
# Use the same --start / --end / --seed / --val-dates as the grid fit to compare with, so the
# test trips are the same.
set -euo pipefail
PHASE=${1:?phase: sim or real}
O=${2:-particle_study}
ITERS=${ITERS:-400}
BURN=${BURN:-200}
DEVICE=${DEVICE:-cpu}
LANES=${LANES:-0-7:8}
GPU_CPUS=${GPU_CPUS:-0-1}
mkdir -p "$O"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# run_job NAME CPUS SHARDS ARGS...
run_job() {
  local name=$1 cpus=$2 shards=$3; shift 3
  if [ -f "$O/$name/summary.json" ]; then echo "skip $name"; return 0; fi
  echo "start $name $(date +%T) ($DEVICE, cpus $cpus)"
  local env=(JAX_PLATFORMS=cpu)
  if [ "$DEVICE" = gpu ]; then env=(JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES="${GPU:?set GPU (a free one)}"); fi
  if env "${env[@]}" taskset -c "$cpus" uv run scripts/particle_study.py "$@" --device "$DEVICE" --shards "$shards" \
      --out "$O/$name" < /dev/null > "$O/$name.log" 2>&1; then
    echo "done  $name $(date +%T)"
  else
    echo "FAIL  $name (see $O/$name.log)"
  fi
}

# run_all: the job lines on stdin ("name args..."), over the lanes (or one at a time on the GPU).
run_all() {
  local jobs=() name args
  while read -r name args; do [ -n "$name" ] && jobs+=("$name $args"); done
  if [ "$DEVICE" = gpu ]; then
    for job in "${jobs[@]}"; do
      # shellcheck disable=SC2086
      run_job ${job%% *} "$GPU_CPUS" 1 ${job#* }
    done
    return
  fi
  local lanes=($LANES) i
  for i in "${!lanes[@]}"; do
    (
      local cpus=${lanes[$i]%%:*} shards=${lanes[$i]##*:} j
      for ((j = i; j < ${#jobs[@]}; j += ${#lanes[@]})); do
        # shellcheck disable=SC2086
        run_job ${jobs[$j]%% *} "$cpus" "$shards" ${jobs[$j]#* }
      done
    ) &
  done
  wait
}

rec="recovery --iters $ITERS --burn-in $BURN"
case $PHASE in
sim)
  # Ten truths at 40 trips, more trips, the 8 mi route, tight noise, four chains on seed 0.
  run_all <<EOT
seed0 $rec --seed 0
seed1 $rec --seed 1
seed2 $rec --seed 2
seed3 $rec --seed 3
seed4 $rec --seed 4
seed5 $rec --seed 5
seed6 $rec --seed 6
seed7 $rec --seed 7
seed8 $rec --seed 8
seed9 $rec --seed 9
len8_seed0 $rec --seed 0 --length-mi 8 --max-horizon 1800 --eval-trips 50
sigma5_seed0 $rec --seed 0 --sigma-ft 5
sigma5_seed1 $rec --seed 1 --sigma-ft 5
sigma5_seed2 $rec --seed 2 --sigma-ft 5
chain1_seed0 $rec --seed 0 --sampler-seed 101 --no-eval
chain2_seed0 $rec --seed 0 --sampler-seed 102 --no-eval
chain3_seed0 $rec --seed 0 --sampler-seed 103 --no-eval
chain4_seed0 $rec --seed 0 --sampler-seed 104 --no-eval
seed0_n160 $rec --seed 0 --trips 160
seed1_n160 $rec --seed 1 --trips 160
seed0_n320 $rec --seed 0 --trips 320
EOT
  ;;
real)
  SHAPE=${SHAPE:?set SHAPE, e.g. shp-4-55}
  range=()
  if [ -n "${START:-}" ]; then range+=(--start "$START"); fi
  if [ -n "${END:-}" ]; then range+=(--end "$END"); fi
  if [ -n "${VAL_DATES:-}" ]; then range+=(--val-dates "$VAL_DATES"); fi
  run_all <<EOT
real_${SHAPE} real --data-path ${DATA:-data} --shape-id $SHAPE ${range[*]:-} --max-trips ${MAX_TRIPS:-150} --starts ${STARTS:-4} --iters $ITERS --burn-in $BURN --particles ${REAL_PARTICLES:-1000}
EOT
  ;;
*) echo "unknown phase $PHASE"; exit 2 ;;
esac
echo "$PHASE done: $O"
