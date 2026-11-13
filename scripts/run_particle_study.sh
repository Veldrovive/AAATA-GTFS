#!/usr/bin/env bash
# Scaled-up runs of the particle model (tasks/particle-model.md, "Results" and
# "Next"). Run from the repo root:
#
#   JOBS=16 THREADS=1 scripts/run_particle_study.sh [out dir, default particle_study]
#
# PGAS-SAEM on the CPU is bound by per-step overhead, not arithmetic, so extra
# torch threads don't help: run many single-thread jobs (JOBS × THREADS ≤ the
# cores you may use). Each step writes <out>/<name>/ and <out>/<name>.log;
# finished steps (their summary.json exists) are skipped, so rerun after a failure.
# DATA is the collected data directory for the real-data fits.
set -euo pipefail
O=${1:-particle_study}
JOBS=${JOBS:-8}
THREADS=${THREADS:-1}
ITERS=${ITERS:-400}
BURN=${BURN:-200}
DATA=${DATA:-data}
mkdir -p "$O"

run_all() {
  grep -v '^\s*$' | xargs -P "$JOBS" -L 1 bash -c '
    name=$1; shift 1
    if [ -f "$O/$name/summary.json" ]; then echo "skip $name"; exit 0; fi
    echo "start $name $(date +%T)"
    if OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS uv run scripts/particle_study.py "$@" \
        --threads "$THREADS" --out "$O/$name" > "$O/$name.log" 2>&1; then
      echo "done  $name $(date +%T)"
    else
      echo "FAIL  $name (see $O/$name.log)"
    fi' _
}
export O THREADS

rec="recovery --iters $ITERS --burn-in $BURN --particles 100 --ll-particles 5000 --ll-repeats 10 --eval-trips 100"
# 1. Recovery, held-out likelihood and forecasts: ten truths at 40 trips (the first five
#    with the discrete model too), more trips, the 8 mi route, tight noise.
run_all <<EOF
seed0 $rec --seed 0 --discrete --discrete-iter 400
seed1 $rec --seed 1 --discrete --discrete-iter 400
seed2 $rec --seed 2 --discrete --discrete-iter 400
seed3 $rec --seed 3 --discrete --discrete-iter 400
seed4 $rec --seed 4 --discrete --discrete-iter 400
seed5 $rec --seed 5
seed6 $rec --seed 6
seed7 $rec --seed 7
seed8 $rec --seed 8
seed9 $rec --seed 9
seed0_n160 $rec --seed 0 --trips 160
seed1_n160 $rec --seed 1 --trips 160
seed2_n160 $rec --seed 2 --trips 160
seed0_n320 $rec --seed 0 --trips 320
seed1_n320 $rec --seed 1 --trips 320
len8_seed0 $rec --seed 0 --length-mi 8 --max-horizon 1800 --eval-trips 50
len8_seed0_n160 $rec --seed 0 --length-mi 8 --trips 160 --max-horizon 1800 --eval-trips 50
sigma5_seed0 $rec --seed 0 --sigma-ft 5
sigma5_seed1 $rec --seed 1 --sigma-ft 5
sigma5_seed2 $rec --seed 2 --sigma-ft 5
EOF

# 2. Several chains on the same data (does p_hold land in different modes?).
run_all <<EOF
chain1_seed0 recovery --seed 0 --sampler-seed 101 --iters $ITERS --burn-in $BURN --particles 100 --no-eval
chain2_seed0 recovery --seed 0 --sampler-seed 102 --iters $ITERS --burn-in $BURN --particles 100 --no-eval
chain3_seed0 recovery --seed 0 --sampler-seed 103 --iters $ITERS --burn-in $BURN --particles 100 --no-eval
chain4_seed0 recovery --seed 0 --sampler-seed 104 --iters $ITERS --burn-in $BURN --particles 100 --no-eval
EOF

# 3. Real data (route 4's main shape; read tasks/particle-model.md, E5, first).
run_all <<EOF
real_route4 real --data-path $DATA --iters 300 --burn-in 150 --particles 100 --days 14 --max-trips 150
EOF
echo "all done: $O"
