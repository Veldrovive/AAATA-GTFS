#!/usr/bin/env bash
# E018: the E017 recipe (all routes, network) on two weeks of data. Usage:
# bash run.sh GPU [DATA_PATH] (from the repo root).
set -u
E=notebook/experiments/E018-all-routes-two-weeks
R=$E/runs
mkdir -p $R
data="--start 2026-10-25T19:00 --end 2026-11-08T06:20 --data-path ${2:-data}"
recipe="--trim-terminals --queue --soft-holds --start-min-mph 8"
fit="--adam-iters 600 --batch-size 32 --adam-shapes 4 --max-iter 20 --lbfgs-chunk 20 --max-cell-seconds 1.2e8 --max-gpu-gb 20"
export CUDA_VISIBLE_DEVICES=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run scripts/fit_network.py --routes all $data $recipe $fit --device cuda:0 --out $R/net > $R/net.log 2>&1
exit $?  # the fit's status, so a failure shows
