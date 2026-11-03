# E016: Parameters shared through the street network, routes 4 and 104

- **Date:** 2026-11-03
- **Status:** running
- **Commit:** (filled in after the run; from a clean worktree)
- **Data:** 2026-10-25 19:16 to 2026-11-01 12:17 (local), the database pulled 2026-11-02
  (sha256 607b4aef…, as E015); passed as `--start 2026-10-25T19:00 --end 2026-11-01T12:20`.
  Trajectories on the static shapes with their usual stop lists: `shp-4-55` 427,
  `shp-4-06` 359, `shp-104-52` 82, `shp-104-02` 6 (left out: `--min-trips 8`; the
  others are dropped by reconstruction, as detoured or off route), before trimming.
- **Machine:** shared 8 × H100 machine, GPU 7, memory capped at 20 GB.

## Question
Does the bus position model fit with its parameters shared through the street network
(P002) instead of per shape: one set of movement / queue-entry parameters per network
stretch, one per light node, stop parameters per (stop, route)? This is the first test:
does it run, converge, and give sensible parameters and held-out scores on Washtenaw,
where routes 4 and 104 share ~14 mi of road?

## Setup
New code (P002 steps 2–5): `model.network.network_layouts`, `model.network_params`,
`scripts/fit_network.py`. The network: static 18b3288bc4f1, routes 4 and 104, nodes every
25 ft, 30 ft / 45° matching (the user's choice from the maps). Each shape keeps its own
25 ft cells along its own geometry, so the chain is the per-shape model's; what changes is
which parameters are the same. Parameter groups are the stretches between stop nodes,
light nodes and junctions (no maximum length), so route 4's shapes get boundaries at
104's stops too (81 / 84 segments instead of ~71). Starting values are the per-shape ones
(`starting_params`) averaged per row, weighted by training trips.

Recipe as E014/E015 (trimmed, queue, soft holds, Adam 300 × 16 then L-BFGS), but L-BFGS
capped at 60 evaluations (~650 training trips: ~5× E015's per evaluation). Split per shape
exactly as `fit_shape.py` (random 25%, seed 0), so per-shape fits on the same data can be
compared trip for trip later.

```bash
bash notebook/experiments/E016-washtenaw-network/run.sh 7
```

which runs

```bash
CUDA_VISIBLE_DEVICES=7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run scripts/fit_network.py --routes 4,104 --start 2026-10-25T19:00 --end 2026-11-01T12:20 \
  --trim-terminals --queue --soft-holds --start-min-mph 8 \
  --adam-iters 300 --batch-size 16 --max-iter 60 --lbfgs-chunk 20 --max-gpu-gb 20 \
  --device cuda:0 --out runs/net
```

## Hypothesis
- It runs and converges within 60 L-BFGS evaluations, in about 8 GB of GPU memory (chunks
  of 20 trips, as E015).
- Route 4's held-out log-likelihood and forecasts are about E014's per-shape fits
  (−6.76 / −7.02; CRPS ~900–1,200 ft at 600 s): route 4 has most of the trips on the
  shared stretches, so sharing changes little for it.
- Route 104 (82 trips, an express that skips most of route 4's stops) gets parameters
  from route 4's trips on the shared stretches; its fit should look like route 4's there,
  with its own stop and hold parameters.
- Parameters of the same kind as route 4's per-shape fits (σ 10–30 ft, a used queue,
  P(red) small) unless the fit finds E015's other optimum (large σ, queue unused).

## Results
## Conclusions
