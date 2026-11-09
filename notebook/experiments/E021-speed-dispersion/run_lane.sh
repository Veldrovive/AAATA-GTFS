#!/usr/bin/env bash
# E021 part B: run variants one after another. Usage (from this folder):
#   bash run_lane.sh GPU MAX_GPU_GB VARIANT...
set -u
GPU=$1; CAP=$2; shift 2
for v in "$@"; do
  bash run_b.sh "$v" "$GPU" "$CAP"
done
