#!/usr/bin/env bash
# E015: the E009/E014 recipe on route 22 (shp-22-04), every day of data (Sun 10-25 evening
# to Sun 11-01 noon, weekend included, no split by day). On a shared GPU with the memory
# capped. Usage: bash run.sh GPU [DATA_PATH]  (from the repo root).
set -u
E=notebook/experiments/E015-route-22-all-days
R=$E/runs
mkdir -p $R
data="--start 2026-10-25T19:00 --end 2026-11-01T12:20 --data-path ${2:-data}"
recipe="--trim-terminals --queue --soft-holds --start-min-mph 8"
fit="--adam-iters 300 --batch-size 16 --max-iter 100 --lbfgs-chunk 20 --max-gpu-gb 20"
export CUDA_VISIBLE_DEVICES=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run scripts/fit_shape.py --shape-id shp-22-04 $data $recipe $fit --device cuda:0 --out $R/shp-22-04-best.npz > $R/shp-22-04-best.log 2>&1
