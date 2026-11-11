#!/usr/bin/env bash
# Overnight 2026-11-10 on one GPU, one job at a time: E021's test-set confirmation, E022, E023.
# Usage (from the repo root, in a window of the AAATA tmux session): bash notebook/overnight-2026-11-10.sh GPU
# Ends by printing "overnight exited with status N" (the worst job's status); one job failing
# doesn't stop the next.
set -u
GPU=$1
X=notebook/experiments
log=notebook/overnight-2026-11-10.log
worst=0
job() { echo "$(date) start: $1" | tee -a $log; shift; "$@"; s=$?; [ $s -gt $worst ] && worst=$s
        echo "$(date) end (status $s)" | tee -a $log; }
job "E021 test-set confirmation" bash $X/E021-speed-dispersion/run_test.sh "$GPU"
job "E022 forward in time" sh -c "CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python $X/E022-forward-in-time/forward.py cuda:0 > $X/E022-forward-in-time/runs/forward.log 2>&1"
job "E023 full-network queue exit" bash $X/E023-full-network-queue-exit/run.sh "$GPU"
echo "overnight exited with status $worst" | tee -a $log
