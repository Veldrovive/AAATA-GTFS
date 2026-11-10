#!/usr/bin/env bash
# E020: the single test-set confirmation, then its paired comparison. Usage: bash drive_test.sh GPU
# Use a GPU with no other processes and at least 20 GB free. Ends with "driver exited with status N".
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E020-time-of-day-offsets
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run python $E/test_confirm.py cuda:0 > $E/runs/test_confirm.log 2>&1
status=$?
if [ $status -eq 0 ]; then
  uv run python $E/paired.py --test > $E/runs/paired_test.log 2>&1
  status=$?
fi
echo "driver exited with status $status" | tee -a $E/runs/test_confirm.log
