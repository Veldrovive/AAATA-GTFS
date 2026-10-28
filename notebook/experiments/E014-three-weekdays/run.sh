#!/usr/bin/env bash
# E014: the E009 recipe on route 4 with three weekdays of data (Mon-Wed, 10-26 to 10-28),
# stop-closure detours kept. Also scores E009's fitted parameters on the same held-out trips
# (--init, no iterations). Usage: bash run.sh GPU_55 GPU_06  (from the repo root).
set -u
E=notebook/experiments/E014-three-weekdays
R=$E/runs
E9=notebook/experiments/E009-route-4-best-recipe/runs
mkdir -p $R
data="--start 2026-10-25T19:00 --end 2026-10-28T12:20"
recipe="--trim-terminals --queue --soft-holds --start-min-mph 8"
fit="--adam-iters 300 --batch-size 16 --max-iter 100 --lbfgs-chunk 40"
gpus=("$@")
shapes=(shp-4-55 shp-4-06)
for i in 0 1; do
  sh=${shapes[$i]}
  (
    export CUDA_VISIBLE_DEVICES=${gpus[$i]}
    uv run scripts/fit_shape.py --shape-id $sh $data $recipe $fit --device cuda:0 --out $R/$sh-best.npz > $R/$sh-best.log 2>&1
    uv run scripts/fit_shape.py --shape-id $sh $data $recipe --init $E9/$sh-best.npz --adam-iters 0 --max-iter 0 --device cuda:0 --out $R/$sh-e009-params.npz > $R/$sh-e009-params.log 2>&1
  ) &
done
wait
