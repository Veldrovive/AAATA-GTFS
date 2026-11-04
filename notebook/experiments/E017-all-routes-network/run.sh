#!/usr/bin/env bash
# E017: parameters shared through the street network, all routes, all days. Usage:
# bash run.sh GPU [DATA_PATH] (from the repo root).
set -u
E=notebook/experiments/E017-all-routes-network
R=$E/runs
mkdir -p $R
data="--start 2026-10-25T19:00 --end 2026-11-01T12:20 --data-path ${2:-data}"
recipe="--trim-terminals --queue --soft-holds --start-min-mph 8"
fit="--adam-iters 600 --batch-size 32 --adam-shapes 4 --max-iter 15 --lbfgs-chunk 20 --max-cell-seconds 1.5e8 --max-gpu-gb 20"
export CUDA_VISIBLE_DEVICES=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run scripts/fit_network.py --routes all $data $recipe $fit --device cuda:0 --out $R/net > $R/net.log 2>&1
exit $?  # the fit's status, so a failure shows
