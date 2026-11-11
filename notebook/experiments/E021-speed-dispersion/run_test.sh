#!/usr/bin/env bash
# E021: the one test-set confirmation (reference, baseline, per-group queue exit), then the comparison.
# Usage: bash run_test.sh GPU (from anywhere). Ends by printing "driver exited with status N".
set -u
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run score_test.py --device cuda:0 --max-gpu-gb 20 reference baseline group_exit > runs/test.log 2>&1
status=$?
if [ $status -eq 0 ]; then
  uv run compare.py runs/test/reference runs/test/baseline runs/test/group_exit --half all \
      --json runs/test/compare.json > runs/test/compare.log 2>&1
  status=$?
fi
echo "driver exited with status $status"
exit $status
