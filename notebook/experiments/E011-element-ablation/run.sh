#!/usr/bin/env bash
# E011: segments + queue (E010 B) with one kind of element added back, and repeat fits
# with a different Adam seed. Usage: bash run.sh GPU [GPU ...]  (from the repo root);
# the runs are dealt out round-robin, each GPU running its share one after another.
set -u
R=notebook/experiments/E011-element-ablation/runs
mkdir -p $R
common="--trim-terminals --queue --start-min-mph 8 --adam-iters 300 --batch-size 16 --max-iter 100 --device cuda:0"
runs=(
  "shp-4-55-stops        --shape-id shp-4-55 --elements stops --no-holds"
  "shp-4-55-stops-holds  --shape-id shp-4-55 --elements stops --soft-holds"
  "shp-4-55-lights       --shape-id shp-4-55 --elements lights"
  "shp-4-06-stops        --shape-id shp-4-06 --elements stops --no-holds"
  "shp-4-06-stops-holds  --shape-id shp-4-06 --elements stops --soft-holds"
  "shp-4-06-lights       --shape-id shp-4-06 --elements lights"
  "shp-4-55-none-fs1     --shape-id shp-4-55 --elements none --fit-seed 1"
  "shp-4-55-all-fs1      --shape-id shp-4-55 --soft-holds --fit-seed 1"
)
gpus=("$@")
for g in "${!gpus[@]}"; do
  (
    for i in "${!runs[@]}"; do
      [ $((i % ${#gpus[@]})) -eq "$g" ] || continue
      set -- ${runs[$i]}; name=$1; shift
      CUDA_VISIBLE_DEVICES=${gpus[$g]} uv run scripts/fit_shape.py "$@" $common --out $R/$name.npz > $R/$name.log 2>&1
    done
  ) &
done
wait
