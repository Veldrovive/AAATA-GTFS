#!/usr/bin/env bash
# E021 part B: rerun the variants, two lanes side by side on one GPU (9.5 GB each).
# Usage: bash restart.sh GPU. Run it in a window of the AAATA tmux session (see RESTART.md).
# baseline and k5 were stopped part-way and start again from the beginning.
set -u
cd "$(dirname "$0")"
bash run_lane.sh "$1" 9.5 baseline group_exit sigma2 &
bash run_lane.sh "$1" 9.5 k5 regime2 trip3 &
wait
