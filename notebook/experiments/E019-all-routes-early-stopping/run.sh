#!/usr/bin/env bash
# E019: all routes, two weeks, optimisers stopped on validation-day forecast error. Usage:
# bash run.sh GPU [DATA_PATH] (from the repo root).
set -u
E=notebook/experiments/E019-all-routes-early-stopping
R=$E/runs
mkdir -p $R
data="--start 2026-10-25T19:00 --end 2026-11-08T06:20 --data-path ${2:-data}"
recipe="--trim-terminals --queue --soft-holds --start-min-mph 8"
fit="--adam-iters 2000 --batch-size 32 --adam-shapes 4 --max-iter 30 --lbfgs-chunk 20 --max-cell-seconds 1.2e8 --max-gpu-gb 20"
val="--val-dates 20261104,20261107 --val-trips 500 --val-every 100 --val-horizon 600 --patience 3 --min-improvement 0.002 --lr-halvings 2"
export CUDA_VISIBLE_DEVICES=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run scripts/fit_network.py --routes all $data $recipe $fit $val --wandb-name E019-2 --device cuda:0 --out $R/net > $R/net.log 2>&1
exit $?  # the fit's status, so a failure shows
