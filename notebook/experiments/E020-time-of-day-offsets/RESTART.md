# Restarting E020 (paused 2026-11-09 for GPU space)

Stopped on purpose at 7 of 21 ladder options; nothing failed. Results so far are in
`runs/ladder.log` and `runs/ceiling.log`. Branch `worktree-agent-a1c7b0b7ce090a2b0`, worktree
`.claude/worktrees/agent-a1c7b0b7ce090a2b0`. The `.npz` files in `runs/` are on disk, uncommitted.

1. Find a free GPU (`nvidia-smi`), then, from this worktree's root:
   `tmux new-window -t AAATA: -n E020-resume 'bash notebook/experiments/E020-time-of-day-offsets/restart.sh <GPU>; exec bash'`
   This scores the 14 remaining options, about 5–6 min each (about 1.5 h), appending to
   `runs/ladder_resume.log`. It needs E019's `runs/net/best.pt`, in the
   `bridge-cse_01GiPBNFWcVWPV34ChjGzLtv` worktree, and the trip cache in `data/cache/trips/`.
2. Then, still to do: the mode and κ comparison on the best structures
   (`run_options.py cuda:0 <option> --mode queue|half --kappa <k> --out _<tag>`), the real fit
   with `fit_offsets.py` (committed, never run; logs to W&B), one test-set confirmation of the
   option recommended (test set untouched so far), the README results and index row, and
   `uv run pyrefly check` / `uv run pytest`.
3. Long jobs go one at a time on the GPU, each in a new window of the `AAATA` tmux session.
