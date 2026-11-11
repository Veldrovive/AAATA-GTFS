#!/usr/bin/env bash
# E020: score the ladder options not yet done, one after another. Usage: bash restart.sh GPU
# Run it in a window of the AAATA tmux session (see RESTART.md). The 7 options that finished
# before the pause are in runs/ladder.log; each option here saves its own glm_<option>_01.npz.
set -u
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log=notebook/experiments/E020-time-of-day-offsets/runs/ladder_resume.log
for opt in group_1e2 group_1e3 group_1e4 group_1e5 route_group_1e2 route_group_1e3 route_group_1e4 \
           poi_1e2 poi_1e3 poi_1e4 rbf_1e2 rbf_1e3 rbf_1e4 spline_route_group; do
  uv run python notebook/experiments/E020-time-of-day-offsets/run_options.py cuda:0 "$opt" >> "$log" 2>&1
done
