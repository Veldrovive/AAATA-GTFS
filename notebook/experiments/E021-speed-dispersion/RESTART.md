# Restarting E021 (paused 2026-11-09 for GPU space)

Stopped on purpose during part B; nothing failed. Part A (diagnostics) has run: its results are in
`runs/diagnostics.log` and `runs/diagnostics2.log`, and the README's Results section is still empty; `reference` of part B is finished (`runs/reference/`); `baseline` and `k5`
were stopped part-way, at about joint steps 20 and 50 of 150. Branch
`worktree-agent-ac72e5457a6074e06`, worktree `.claude/worktrees/agent-ac72e5457a6074e06`.
The `.npz` files in `runs/` are on disk, uncommitted.

1. Find a free GPU (`nvidia-smi`), then, from this folder:
   `tmux new-window -t AAATA: -n E021-resume 'bash restart.sh <GPU>; exec bash'`
   It reruns baseline, k5, group_exit, sigma2, regime2 and trip3 on routes 4, 104, 22, 25, 28
   and 43, warm-started from E019's `runs/net/best.pt` (`bridge-cse_01GiPBNFWcVWPV34ChjGzLtv`
   worktree). Each writes `runs/<variant>.log` and `runs/<variant>/`.
2. Then compare with the reference using `compare.py`, fill in the README's results and
   conclusions and the index row, and run `uv run pyrefly check` / `uv run pytest`. Test set
   untouched so far.
