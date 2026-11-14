#!/usr/bin/env bash
# E031: routes 4 and 104 sharing the network, the overnight keepers combined, σ free (GPU).
# Usage: bash run.sh GPU VARIANT DATA_PATH [EXTRA...] (from the repository root)
#   VARIANT: combined | trip | notod | e026 (rescore E026's chosen fit) | score:<run>:<start> (score a start)
set -u
E=notebook/experiments/E031-particle-network-combined
R=$E/runs
mkdir -p $R
GPU=$1; VARIANT=$2; DATA=$3; shift 3
export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
CORES=0-15; [ "$GPU" = 1 ] && CORES=32-47
data="--data-path $DATA --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 --val-dates 20261104,20261107"
net="--routes 4,104 --max-trips 150 --init-speeds observed --max-step-ft 3000"
fit="--particles 500 --iters 400 --burn-in 200 --seed-starts 3 --start-sigmas 45 --select-by crps"
score="--ll-particles 4000 --ll-repeats 2 --val-ll-particles 4000 --forecast-particles 500 --forecast-samples 200 --max-horizon 900"
parts="--accel-steps 8 --tod-offsets --obs-nu 4"
case $VARIANT in
  combined) extra="$fit $parts" ;;
  trip) extra="$fit $parts --speed-trip-tau 0.2" ;;
  notod) extra="$fit --accel-steps 8 --obs-nu 4" ;;
  e026) extra="--score-only --init notebook/experiments/E026-particle-network-fixed-sigma/runs/net/params.npz --particles 500" ;;
  score:*) IFS=: read -r _ run start <<< "$VARIANT"
           extra="--score-only --init $R/$run/start$start.npz --particles 500 $(cat $R/$run.parts)"
           VARIANT=${run}_start$start ;;
  *) echo "unknown variant $VARIANT"; exit 2 ;;
esac
case $VARIANT in combined|trip|notod) echo "${extra#$fit }" > $R/$VARIANT.parts ;; esac
taskset -c $CORES uv run scripts/particle_study.py network --device gpu $data $net $score $extra "$@" \
  --out $R/$VARIANT > $R/$VARIANT.log 2>&1
exit $?
