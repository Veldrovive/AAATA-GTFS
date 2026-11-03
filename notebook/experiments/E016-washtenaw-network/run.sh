#!/usr/bin/env bash
# E016: the first fit with parameters shared through the street network (P002): routes 4
# and 104 (Washtenaw), all days, the E009/E014 recipe. Usage: bash run.sh GPU [DATA_PATH]
# (from the repo root).
set -u
E=notebook/experiments/E016-washtenaw-network
R=$E/runs
mkdir -p $R
data="--start 2026-10-25T19:00 --end 2026-11-01T12:20 --data-path ${2:-data}"
recipe="--trim-terminals --queue --soft-holds --start-min-mph 8"
fit="--adam-iters 300 --batch-size 16 --max-iter 60 --lbfgs-chunk 20 --max-gpu-gb 20"
export CUDA_VISIBLE_DEVICES=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run scripts/fit_network.py --routes 4,104 $data $recipe $fit --device cuda:0 --out $R/net > $R/net.log 2>&1
