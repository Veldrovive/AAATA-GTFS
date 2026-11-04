# E017: Parameters shared through the street network, all routes

- **Date:** 2026-11-03
- **Status:** running
- **Commit:** (filled in after the run; from a clean worktree)
- **Data:** as E016: 2026-10-25 19:16 to 2026-11-01 12:17 (local), the database pulled
  2026-11-02 (sha256 607b4aef…; the remote had nothing newer on 11-03); passed as
  `--start 2026-10-25T19:00 --end 2026-11-01T12:20`. All 87 static shapes; 75 with at
  least 8 usable trajectories (static geometry, usual stop list, trimmed): 9,647 trips,
  ~7,200 for training, 461,320 observations.
- **Machine:** shared 8 × H100 machine, GPU 7, memory capped at 20 GB.

## Question
E016 fitted routes 4 and 104 with fully shared parameters: route 4's stop waits went into
the shared queue (P(stop) ≈ 0.05), and the express 104, which skips those stops, inherited
them (forecasts ~1,200 ft behind at 10 min). With every route in one network, many
stretches are shared by routes that stop at different stops. Does more data move stop
waits into each route's own stop rows, and fix 104?

## Setup
`scripts/fit_network.py --routes all`, the E016 recipe and network settings (25 ft nodes,
30 ft / 45° matching, groups between stops, lights and junctions). The network: 2,337
parameter groups, 538 lights, 1,472 (stop, route) rows. Same data range and seed as E016,
so routes 4 and 104 have **the same held-out trips** and their scores compare directly.

Scaled for ~11× E016's trips: Adam draws each minibatch from 4 shapes (in proportion to
their observations) with 8 trips each (`--adam-shapes 4 --batch-size 32`, new; a step is 4
forward passes instead of one per shape touched), 600 steps; then only 15 L-BFGS
evaluations (~35 min each, estimated from E016). Adam's parameters are saved before
L-BFGS (`after_adam.pt`). Estimated ~3 h Adam, ~9 h L-BFGS, ~2 h forecasts.

**First attempt (794a5ef) ran out of memory** after 60 Adam steps (22:42–23:02; minibatch
log-likelihood −8.19 → −7.04 / −7.15): an Adam step summed four shapes' likelihoods and
ran one backward pass, holding all four graphs, and route 6's shapes (~2,900 cells, hour-long
trips) took it past our 20 GB cap (18.6 GiB; the GPU had 55 GB free, so nobody else was
affected). Log in `runs/failed/`. Fixed for the retry: Adam runs forward / backward per
shape, accumulating the gradient, and both Adam and L-BFGS cut each shape's trips into
batches of at most `--max-cell-seconds` cells × seconds (route 6, 8 trips, measured 7.0 GB
at ~8.6e7: ~80 bytes each). The retry uses `--max-cell-seconds 1.5e8` (~12 GB).

```bash
bash notebook/experiments/E017-all-routes-network/run.sh 7
```

which runs

```bash
CUDA_VISIBLE_DEVICES=7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run scripts/fit_network.py --routes all --start 2026-10-25T19:00 --end 2026-11-01T12:20 \
  --trim-terminals --queue --soft-holds --start-min-mph 8 \
  --adam-iters 600 --batch-size 32 --adam-shapes 4 --max-iter 15 --lbfgs-chunk 20 \
  --max-cell-seconds 1.5e8 --max-gpu-gb 20 \
  --device cuda:0 --out runs/net
```

## Hypothesis
- The user's: more data fixes the stop attribution. Where routes that stop at different
  stops share a stretch, the shared queue can't explain waits only one route makes, so
  they must go to that route's stop rows: P(stop) on route 4 rises well above E016's
  0.05, and route 104's forecast bias at 10 min shrinks from −1,200 ft.
- Mine: partly. On Washtenaw, the routes 104 shares with (4, and 3, 65, 66, 67 in parts)
  are all locals stopping at mostly the same stops, so the queue there still carries
  stop waits: 104's bias shrinks but stays large (−500 to −1,000 ft at 10 min). Route 4's
  held-out log-likelihood within ±0.02 of E016's (−6.81 / −7.00).
- It may not converge in 15 L-BFGS evaluations; Adam's minibatch noise with 2,337 groups
  could leave rarely-driven groups near their starting values.

## Results
## Conclusions
