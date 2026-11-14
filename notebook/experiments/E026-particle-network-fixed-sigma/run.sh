#!/usr/bin/env bash
# E026: E025 (routes 4 and 104, parameters shared through the street network) with the
# observation noise σ held at 45 ft. Usage: bash run.sh GPU DATA_PATH (from the repository root).
set -u
E=notebook/experiments/E026-particle-network-fixed-sigma
R=$E/runs
mkdir -p $R
export CUDA_VISIBLE_DEVICES=$1 XLA_PYTHON_CLIENT_PREALLOCATE=false
data="--data-path $2 --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 --val-dates 20261104,20261107"
fit="--routes 4,104 --max-trips 150 --particles 500 --iters 400 --burn-in 200 --starts 3 --start-sigmas 45 --fixed-sigma-ft 45 --init-speeds observed --max-step-ft 3000"
score="--ll-particles 2000 --ll-repeats 3 --forecast-particles 500 --forecast-samples 200 --max-horizon 900"
taskset -c 0-15 uv run scripts/particle_study.py network --device gpu $data $fit $score --out $R/net > $R/net.log 2>&1
exit $?
