# E015: The E009 recipe on route 22, all days

- **Date:** 2026-11-02
- **Status:** running
- **Commit:** (the retry's; filled in after the run, from a clean worktree; code as 7d24da7)
- **Data:** 2026-10-25 19:25 to 2026-11-01 12:17 (local), collector data pushed from `dirk`
  2026-11-01 12:18 and pulled 2026-11-02 21:26 (sha256 607b4aef…); passed as
  `--start 2026-10-25T19:00 --end 2026-11-01T12:20`. `shp-22-04`: 169 trajectories over
  eight service dates (3 / 29 / 28 / 29 / 26 / 26 / 19 / 9 on Sun 10-25 … Sun 11-01), before
  trimming.
- **Machine:** shared 8 × H100 machine, GPU 7 only (another process there uses ~5 GB and
  varies), our memory capped at 20 GB.

## Question
Does the recipe that works on route 4 (trimmed, queue, soft holds, Adam then L-BFGS) fit a
second route, and what does it learn there? This is the first fit that pools every day,
weekend included, with no day-of-week or time-of-day term (deliberately: that comes later,
P001).

## Why only `shp-22-04`
Route 22's other direction, `shp-22-01` (193 trip instances), runs BusTime's Nixon detour
(`trip_modifications_501321`, 121 trips announced in GTFS-RT this week), which moves the
bus off the static shape, so reconstruction drops it (`detoured`); the undetoured rest
mostly drive the detour unannounced (see the AGENTS.md gotcha) and leave 1 trajectory.
Fitting that direction needs a layout on the detour's RT shape.

## Hypothesis
- Parameters of the same kind as route 4's: σ 10–30 ft, a queue entered on a few % of
  moving steps for ~30 s, P(hold | early) ≈ 1 at the first timepoint and low mid-route,
  P(red) ≈ 0.
- Held-out log-likelihood about route 4's (−6.8 to −7.0 per observation): the one-step
  behaviour is local.
- Long-horizon forecasts overconfident (80% coverage below 0.8 at 600 s): pooling weekend
  and weekday trips adds between-trip variation the model can't represent (E012–E013),
  on top of the rush hour.

## Setup
The E014 recipe with all the data, on `shp-22-04`. Changes for the shared GPU: L-BFGS
chunks of 20 trips (was 40; ~0.6 GB per trip, so ~12 GB), and a new `--max-gpu-gb 20`
(`torch.cuda.set_per_process_memory_fraction`), so we fail with out-of-memory rather than
crowd the other process; the log now ends with peak GPU memory. Split: random 25% of trips,
seed 0, not by day.

```bash
bash notebook/experiments/E015-route-22-all-days/run.sh 7
```

which runs

```bash
CUDA_VISIBLE_DEVICES=7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run scripts/fit_shape.py --shape-id shp-22-04 --start 2026-10-25T19:00 --end 2026-11-01T12:20 \
  --trim-terminals --queue --soft-holds --start-min-mph 8 \
  --adam-iters 300 --batch-size 16 --max-iter 100 --lbfgs-chunk 20 --max-gpu-gb 20 \
  --device cuda:0 --out runs/shp-22-04-best.npz
```

## Results
Launched 2026-11-02 21:45 on GPU 7 and stopped within a minute, before any output (empty log),
because another user took the GPU (a ~46 GB process appeared). Nothing was fitted. To retry,
rerun `run.sh` on a free GPU; the commit and data range above still apply.

Retried 2026-11-03 on GPU 7 once it was free again (same command and data range).
## Conclusions
