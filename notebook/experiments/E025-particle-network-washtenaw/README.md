# E025: The particle model on Washtenaw (routes 4 and 104), parameters shared through the network

- **Date:** 2026-11-12
- **Status:** stopped (by the user, 2026-11-12 ~23:30, GPUs needed); not finished
- **Commit:** 5e104e0 (clean; the log's `code:` line)
- **Data:** as E019 / E023: `--start 2026-10-25T19:00 --end 2026-11-08T06:20` (local), the main
  database (`data/`); E019's split (`--seed 0 --holdout 0.25`, validation days 11-04 and 11-07).
  The per-shape trips, trimming and split are `fit_network.py`'s: checked on this data, the
  validation and test lists of all four shapes are E019's trip for trip (`shp-4-55` 97 / 216,
  `shp-4-06` 81 / 197, `shp-104-02` 0 / 3, `shp-104-52` 12 / 38), and the training lists are
  E019's first 150 (fewer where there are fewer: 10 and 101 for route 104).
- **Machine:** shared 8 × H100, GPU 5 only; 16 host cores.

## Question
The particle model (P003) has been fitted one shape at a time; the grid model fits every route
on one street network, pooling each stretch's trips (P002, E016–E023). With the particle
model's parameters shared the same way (`aaata_gtfs.model.particle.network`, decided with the
user 2026-11-12: speed and queue entry per network parameter group, light parameters per light
node, dwell / P(stop) / P(hold) per (stop node, route), σ, ε, queue exit r, τ and s_Q global),
does a fit of routes 4 and 104 work — sensible shared parameters, and per-shape test scores
comparable with E019 / E023 and better than constant speed — and give a model of these four
shapes to look at in the visualiser?

Routes 4 and 104 because they share the most road of any pair: on the network of all routes,
104's shapes drive 77% (`shp-104-02`) and 93% (`shp-104-52`) of their length on route 4's
edges, and route 4's 77–87% on 104's (`Network.shared_fraction` and per-route shares; the next
most shared routes with route 4 are 66 and 67 at ~20%). It is also E016's case, where fully
shared grid parameters failed the express 104 (route 4's stop waits went into the shared
queue entry).

## Hypothesis
Written after the timing runs below (30 / 25 SAEM iterations from σ 25 ft), before the run.

- **It fits and the sharing is visible:** route 4's and 104's shapes share most groups and
  every light on Washtenaw; on shared stretches 104's effective speeds are route 4's.
- **σ drifts up from its 25 ft start**, as in the timing runs (25 → 53–58 ft within 30
  iterations, ε 0.4 → 0.1 after the first iterations) and in E024's single-shape starts: we
  expect the high-σ basin (σ 50–80 ft) whichever of the three starts; the starts differ in
  queue and speed values, not σ. (E024 studies the start dependence; this run doesn't.)
- **Test scores:** worse log-likelihood than E019 / E023 on every shape (the timing runs had
  −7.47 / −7.34 on route 4's shapes against E019's −6.98 / −7.01), by 0.2–0.5 per observation;
  forecasts 25–40% better than constant speed at 300–900 s, within ±20% of E019's CRPS, with
  80% intervals under-covering (0.6–0.75).
- **104-52** forecasts run behind (negative bias at 300–900 s) as in E016: its trips are
  scored on segments whose speed and queue entry are mostly learnt from route 4's ~2.5×
  as many trips, which stop at every stop; per-(stop, route) dwells take only part of that.
- Holds: route 4's P(hold) higher at timepoints than elsewhere (E019: 0.4–0.95 at its five
  timepoints); route 104's stops are all timepoints. `Q` medians 100–250 ft.

## Setup
New code (this commit and the one before): `ParticleLayout.boundaries` (plain changes of speed
law between elements, so a shape's element segments can be cut where its network group
changes, as `network_layouts` cuts the grid layouts; the simulator, filters and statistics use
the **speed segment**, element segment plus boundaries passed; tested against the simulator and
Monte Carlo ancestor weights, and both tests fail if the filters ignore boundaries);
`particle/network.py` (layouts on the network with row maps; `gather` / `scatter`;
`network_saem`: each shape's conditional filter per iteration, the statistics summed into the
shared rows before the closed-form M-step, so pseudo-counts are per shared row; starting
speeds observed per group, as `fit_network.py` starts); `particle_study.py network`.

Choices the brief left open (closest to P002):
- Boundaries within 25 ft of an element, a shape's end or another boundary are dropped (the
  grid drops those within two cells); each speed segment takes the group covering most of it.
- `Q` is clipped at each shape's own previous element (a shape's own layout), and the clipped
  statistics are summed into the light's row like any other; holds use each trip's schedule.
- A shape's elements sit at its path's stop and light node distances (as `network_layouts`).
- Starting values: σ 25 ft, ε 0.01 (fitted), each group's observed mean speed between pings
  ≥ 8 mph (E019's `--start-min-mph 8`), the rest uninformed; three starts
  (`saem.start_values` with `--start-sigmas 25`: start 0 as is, start 1 long rare queued stops
  (r 0.1, a 0.02) and speeds × log-normal(0, 0.2), start 2 speeds × log-normal(0, 0.2)),
  chosen by validation log-likelihood pooled over the shapes.
- Step cap: `--max-step-ft 3000`, doubled per shape and retried whenever a step needs more
  crossing passes (E024 found fitted step laws widen until 3,000 ft overflows; the cap only
  bounds the passes, so the result is unchanged; a cap of 10,000 ft from the start made each
  iteration many times slower here).

Sizes, from timing runs on GPU 5 (scratch): 150 training trips per shape at most (411 in all),
N 500: 6.9 s per iteration (N 200: 5.8 s; filters are ~95% of it); 400 iterations (200
burn-in) per start, so ~45 min per start and ~2.5 h with the scoring (validation 1 min per
start; test likelihood and forecasts ~4 min).

```bash
tmux new-window -t AAATA: -n E025 'bash notebook/experiments/E025-particle-network-washtenaw/run.sh 5 /scratch4/home/adempst/projects/AAATA-GTFS/data'
```

Reference scores on the same test trips (E019 = E023's `reference`; E023's best, `group_exit`,
from E023's per-trip test scores; CRPS in ft at 60 / 300 / 600 / 900 s, 80% coverage):

| shape | E019 log-lik | E019 CRPS | E019 coverage | E023 log-lik | E023 CRPS | constant speed CRPS |
|---|---|---|---|---|---|---|
| shp-4-55 | −6.978 | 309 / 774 / 1,126 / 1,312 | 0.77 / 0.79 / 0.80 / 0.79 | −6.926 | 301 / 765 / 1,111 / 1,298 | 643 / 1,927 / 2,622 / 2,510 |
| shp-4-06 | −7.007 | 320 / 714 / 928 / 1,017 | 0.78 / 0.77 / 0.70 / 0.61 | −6.968 | 314 / 716 / 949 / 1,050 | 600 / 1,589 / 1,856 / 1,889 |
| shp-104-02 (3 trips) | −7.472 | 423 / 861 / 1,030 / 1,224 | 0.71 / 0.76 / 0.75 / 0.61 | −7.431 | 423 / 829 / 946 / 1,051 | 906 / 2,050 / 1,632 / 1,551 |
| shp-104-52 | −6.694 | 290 / 731 / 997 / 1,090 | 0.63 / 0.61 / 0.61 / 0.61 | −6.505 | 258 / 719 / 1,060 / 1,207 | 736 / 2,374 / 3,796 / 4,367 |

(The grid fits pool all 79 shapes and train on every training trip; this fit has two routes
and at most 150 training trips per shape.)

## Results
Launched 2026-11-12 23:08 on GPU 5 (tmux `AAATA:E025`) from 5e104e0; **stopped at ~23:38 by the
user** (the GPUs were needed by a labmate). Data preparation took 12 min (the database had
changed since the timing runs, so the trip cache missed). Start 0 reached SAEM iteration
~120 of 400 (all burn-in); no start finished, so **nothing was saved but `runs/net.log`**
(no `start*.npz`, no shared fit, no per-shape scores, nothing for the visualiser).

What the log shows (start 0: σ 25 ft, observed group speeds, uninformed queue):

| iter | s / iter | ESS/N | σ ft | ε | r | widest step law, 1e-6 quantile |
|---|---|---|---|---|---|---|
| 1 | 57 (compiling) | 0.49 | 30.6 | 0.408 | 0.51 | 516 ft |
| 40 | 7.8 | 0.34 | 57.3 | 0.087 | 0.23 | 99,000 ft |
| 60 | 7.8 | 0.22 | 28.7 | 0.008 | 0.033 | 98,000 ft |
| 80 | 7.8 | 0.20 | 18.2 | 0.009 | 0.038 | 1.3e7 ft |
| 100 | 7.8 | 0.17 | 11.1 | 0.010 | 0.044 | 6.5e8 ft |
| 120 | 32.8 | 0.15 | 6.6 | 0.013 | 0.047 | 3.8e9 ft |

- Unlike the 25–30-iteration timing runs (σ rising to 53–58 ft), σ turned around after
  iteration ~40 and fell towards the low-σ basin and below it (6.6 ft by iteration 120, still
  falling), with ε ≈ 1% and long, rare queued stops (r ≈ 0.04: ~25 s queues). This is E024's
  single-shape `s10u` path (σ down to its 1 ft floor) again, now with shared parameters.
- At the same time some groups' step laws widened without bound (1e-6 quantile of a step
  from 500 ft to 3.8 × 10⁹ ft): the step cap was doubled on `shp-4-55`, `shp-4-06` and
  `shp-104-52` (3,000 → 6,000 → 12,000 ft on `shp-4-06`), and each doubling makes the masked
  GPU step slower (7.8 → 32.8 s per iteration at 12,000 ft). The groups concerned weren't
  identified before the stop (rarely visited, short groups are the suspects: the step spread's
  pseudo-count is one observation per row).

## Conclusions
Not reached; the fit was stopped before any start finished. What remains:

1. Run E025 to the end (`run.sh`, ~2.5–3 h on one GPU at the measured speeds, more if caps
   keep doubling), or first decide what to do about the two pathologies above, which will
   affect any particle fit (E024 sees them too): σ collapsing below the GPS noise, and step
   laws on a few rows widening without bound (perhaps a floor on σ and a stronger prior or a
   cap on the step spread; a model decision for the user).
2. Then the per-shape comparison with E019 / E023 (`compare.py`), the sanity checks it prints,
   and the visualiser check on this run (`viz_app.py --models-dir .../runs`; tested end to end
   on a short scratch fit of the same four shapes).
