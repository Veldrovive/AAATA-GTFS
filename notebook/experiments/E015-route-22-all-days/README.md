# E015: The E009 recipe on route 22, all days

- **Date:** 2026-11-02
- **Status:** done
- **Commit:** cd1528d (clean worktree; log says `code: cd1528d`; code as 7d24da7)
- **Data:** 2026-10-25 19:25 to 2026-11-01 12:17 (local), collector data pushed from `dirk`
  2026-11-01 12:18 and pulled 2026-11-02 21:26 (sha256 607b4aef…); passed as
  `--start 2026-10-25T19:00 --end 2026-11-01T12:20`. `shp-22-04`: 169 trajectories over
  eight service dates (3 / 29 / 28 / 29 / 26 / 26 / 19 / 9 on Sun 10-25 … Sun 11-01), before
  trimming. Split: 127 training / 42 held-out trips (held out 1 / 9 / 4 / 9 / 8 / 5 / 3 / 3
  by day, so 6 weekend trips).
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
First attempt: launched 2026-11-02 21:45 on GPU 7 and stopped within a minute, before any
output, because another user took the GPU. Nothing was fitted.

Retry, 2026-11-03 10:10–11:45 on GPU 7 (same command and data range): Adam 300 steps in
27 min, then 102 L-BFGS evaluations in 90 min (~37 s each, 7 chunks of 20 trips). **Peak
GPU memory 7.4 GB allocated, 8.2 GB reserved** (cap 20 GB), next to another process's
5–17 GB. `shp-22-04`: 1,666 cells, 47 segments, 33 stops, 13 lights.

| | train | held-out |
|---|---|---|
| start | −7.903 | −7.823 |
| fitted | −6.820 | **−6.839** |

Held-out forecasts (42 trips): CRPS 258 / 651 / 869 / 852 ft at 60 / 300 / 600 / 900 s,
80% coverage 0.78–0.85 at every horizon; constant speed (15.5 mph) 582 / 1,439 / 1,969 /
1,968 ft.

Fitted parameters, unlike route 4's:
- **σ 67.7 ft** (route 4: 9–30), outliers 0.28%.
- **The queue is almost unused:** entered on 0.2% of moving steps (median over segments;
  route 4: 1.5–2.8%), mean 25 s; a few segments 3–9%.
- **Segment speeds are all-or-nothing:** median 29 mph, but 6 of 47 segments at the 51 mph
  cap (3 cells/s) and two at 3–5 mph.
- **Lights and stops carry the waits:** P(red) median 0.37 (route 4: ~0), two lights at
  0.95–1.0, wait | red 24 s; P(stop) median 0.66, dwell 15 s.
- P(hold | early) 1.0 / 0.29 / 0.84 / 0.46 / 0.37 at the five timepoints (first ≈ 1, as on
  route 4).

## Conclusions
- **The recipe carries over to a second route for prediction:** held-out −6.84 per
  observation (route 4: −6.76 / −7.02), long-horizon CRPS 2.3× better than constant speed,
  and calibrated (0.80 coverage at 600 s), even pooling weekend and weekday trips. The
  hypothesis of overconfidence was wrong here: route 22 (Plymouth Rd, Pontiac Trail, Dhu
  Varren) has less rush-hour variation than Washtenaw, or the large σ absorbs it.
- **But its parameters aren't physical:** top-speed segments, a large σ and an unused
  queue are E010's segments-only pattern, with lights and stops standing in for the queue.
  Probably another local optimum (hypothesis 6) rather than a different road; untested.
- Next, if route 22 matters on its own: refit with another `--fit-seed`, or warm-start
  from a segments + queue fit (`--elements none`, then `--init`), and compare likelihood and
  parameters. P002's network fit will meet the same optima, so its starting values and
  warm starts matter.
- `shp-22-01` (the other direction) needs the detour as a layout (P002 step 7).
- A fit this size (127 trips, 42,000 ft) needs only ~8 GB with `--lbfgs-chunk 20` and
  batches of 16, well under the 0.6 GB per trip estimate (which was for unchunked fits).
