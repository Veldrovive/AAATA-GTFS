# E016: Parameters shared through the street network, routes 4 and 104

- **Date:** 2026-11-03
- **Status:** done
- **Commit:** 1f63373 (clean worktree; log says `code: 1f63373`)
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
Ran 2026-11-03 15:16–21:20 on GPU 7: Adam 300 × 16 in 75 min (~15 s per step: a
minibatch's shapes run one after another), then 61 L-BFGS evaluations in 4.4 h (~4.4 min
each), forecasts ~9 min. **Peak GPU memory 12.8 GB allocated, 16.0 GB reserved** (cap 20).
Split: `shp-4-55` 320 / 107, `shp-4-06` 269 / 90, `shp-104-52` 62 / 20 (training / held
out). The network: 202 parameter groups (median 352 ft), 84 lights, 83 (stop, route) rows;
`shp-104-52` drives 93% of its length (38,878 of 41,785 ft) on groups route 4 shares.

L-BFGS hadn't quite converged at the cap: −6.8288 → −6.8100 (training), still gaining
~0.0001 per evaluation at the end.

| mean log-likelihood per observation | train | held-out |
|---|---|---|
| all shapes, start → fitted | −8.382 → −6.810 | −8.437 → **−6.837** |
| `shp-4-55` | −6.798 | **−6.812** |
| `shp-4-06` | −6.947 | **−6.996** |
| `shp-104-52` | −6.359 | **−6.343** |

Held-out forecasts, CRPS at 60 / 300 / 600 / 900 s (ft), 80% coverage at 600 s, and the
median's bias at 300 / 600 / 900 s (forecast − observed; rescored from the saved fit with
`model_scores`, same numbers):

| | fitted | coverage | bias | constant speed |
|---|---|---|---|---|
| `shp-4-55` | 334 / 850 / 1,210 / 1,301 | 0.80 | −192 / −258 / −118 (first 30 held-out trips) | 657 / 1,934 / 2,570 / 2,377 |
| `shp-4-06` | 350 / 846 / 1,135 / 1,250 | 0.82 | | 625 / 1,670 / 1,988 / 2,001 |
| `shp-104-52` | 311 / 866 / 1,387 / 1,747 | **0.59** | **−578 / −1,203 / −1,696** | 765 / 2,449 / 4,142 / 4,957 |

Shared parameters: σ 9.7 ft, outliers 0.77%, queue entered on 2.9–3.6% of moving steps
(median over a shape's segments) for 27 s on average. Segment speeds median 32–34 mph;
1 / 5 / 0 segments at the 51 mph cap and 1 / 1 / 2 below 5 mph (`shp-4-55` / `shp-4-06` /
`shp-104-52`). P(red) median 0.03, P(stop) median 0.04–0.05 on route 4 (0.15 on 104):
the queue carries the waits, as in E014. P(hold | early): route 4 0.99 at the first
timepoint then 0.02–0.51; route 104 0.03 at its first, 0.05–0.77 after.

## Conclusions
- **Fitting through the network works**: it runs, the likelihood rises as in per-shape
  fits, parameters are of route 4's per-shape kind (σ ~10 ft, a used queue, few
  unphysical segments; not E015's optimum), in 13 GB. 650 trips over three shapes take
  ~6 h for 60 L-BFGS evaluations, not converged: a bigger network needs fewer
  evaluations, minibatch-only fitting, or more GPUs.
- **Route 4 looks like its per-shape fits** (held out −6.81 / −7.00 against E014's
  −6.76 / −7.02 on other days and trips; CRPS at 600 s 1,210 / 1,135 against 1,204 / 881).
  Not comparable trip for trip: per-shape fits on this data and split are the baseline
  still to run.
- **Fully shared parameters fail for the express.** Route 104 inherits route 4's pace on
  93% of its path and its forecasts fall behind the bus by ~1,200 ft at 10 min (most of
  its CRPS), with intervals far too narrow (0.59 coverage). Route 4 stops at stops 104
  skips, and the fit puts those waits in the shared queue (P(stop) ≈ 0.05), not in
  route 4's own stop rows, so 104 waits where it doesn't stop. This is P002's open
  question ("fully shared, or a shared base with per-route offsets?") answered for an
  express: sharing needs per-route terms, or waits that the model can't move into
  shared parameters.
- Next: (1) per-shape fits of the three shapes on the same data and split (the baseline);
  (2) per-route offsets on movement and queue entry, shrunk to 0 (P002 option); and/or
  (3) restrict sharing to routes of one kind (locals). Discuss with the user first.
