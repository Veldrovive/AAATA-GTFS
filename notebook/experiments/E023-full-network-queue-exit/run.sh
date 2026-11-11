#!/usr/bin/env bash
# E023: E021's per-group queue exit on all routes, with its controls, then the comparison and
# the test-set confirmation. Usage: bash run.sh GPU (from anywhere). Exit status: the worst step's.
set -u
O=$(cd "$(dirname "$0")" && pwd)/runs
cd "$(dirname "$0")/../E021-speed-dispersion"
mkdir -p "$O"
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--routes all --device cuda:0 --max-gpu-gb 20 --max-cost 1.2e8"
worst=0
step() { "$@"; s=$?; [ $s -gt $worst ] && worst=$s; echo "$(date) finished: $* (status $s)"; }
step sh -c "uv run fit_variant.py --variant baseline --extras-steps 0 --joint-steps 0 $common --out $O/reference > $O/reference.log 2>&1"
step sh -c "uv run fit_variant.py --variant baseline --extras-steps 0 --joint-steps 150 $common --out $O/baseline > $O/baseline.log 2>&1"
step sh -c "uv run fit_variant.py --variant group_exit --extras-steps 40 --joint-steps 150 $common --out $O/group_exit > $O/group_exit.log 2>&1"
step sh -c "uv run compare.py $O/reference $O/baseline $O/group_exit --half report --json $O/compare_val.json > $O/compare_val.log 2>&1"
step sh -c "uv run score_test.py --device cuda:0 --max-gpu-gb 20 --routes all --runs-dir $O reference baseline group_exit > $O/test.log 2>&1"
step sh -c "uv run compare.py $O/test/reference $O/test/baseline $O/test/group_exit --half all --json $O/test/compare.json > $O/test/compare.log 2>&1"
exit $worst
