#!/usr/bin/env bash
# E021 part B: one variant. Usage: bash run_b.sh VARIANT GPU MAX_GPU_GB (from this folder).
# Each run: 6 routes (4, 104, 22, 25, 28, 43), warm-started from E019.
set -u
V=$1; GPU=$2; CAP=$3
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--routes 4,104,22,25,28,43 --device cuda:0 --max-gpu-gb $CAP --max-cost 6e7"
case $V in
  reference)  args="--variant baseline --extras-steps 0 --joint-steps 0" ;;
  baseline)   args="--variant baseline --extras-steps 0 --joint-steps 150" ;;
  group_exit) args="--variant group_exit --extras-steps 40 --joint-steps 150" ;;
  sigma2)     args="--variant sigma2 --extras-steps 40 --joint-steps 150" ;;
  regime2)    args="--variant regime2 --extras-steps 40 --joint-steps 120" ;;
  trip3)      args="--variant trip3 --extras-steps 40 --joint-steps 80" ;;
  k5)         args="--variant k5 --max-advance 5 --extras-steps 0 --joint-steps 150" ;;
  *) echo "unknown variant"; exit 1 ;;
esac
uv run fit_variant.py $args $common --out runs/$V > runs/$V.log 2>&1
exit $?
