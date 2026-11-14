# P003: The particle model against the grid model

- **Status:** in progress. First experiment E024 (start dependence on `shp-4-55`) stopped
  after 2 of 8 starts: both reached a degenerate σ → 1 ft optimum that beats E019 on test
  likelihood but forecasts worse. Needs a decision (σ floor / prior, bounded steps, or
  choosing starts on CRPS) before the rest of E024 and the comparison below.
  E028 (2026-11-14, CPU, 60 trips): the observation model. Held fixes (exact repeats) and a σ
  prior don't help forecasts; Student-t errors slightly; σ-free fits match E019 from 5 min
  ahead; recommendation: σ free (t errors optional), starts chosen by validation CRPS.
- **E030 (2026-11-14, the speed law, CPU):** with σ held at 45 ft, regimes per segment visit,
  time-of-day offsets and empirical-Bayes shrinkage of the step laws (optional parts, all
  exact); only the time-of-day offsets help beyond chain noise (CRPS 600 / 900 s −3.5 to −6.5% /
  −6 to −8%), none stops the step spreads widening. Single chains need repeating to compare.
- **E031 (2026-11-14, GPUs 0/1, routes 4 and 104 on the network):** the four overnight branches
  merged (all parts exact, any combination; `test_particle_combined.py`). Acceleration +
  time-of-day offsets + Student-t errors with σ free: σ collapsed to 1 ft in every seed; test
  likelihood above E026, CRPS worse on 3 of 4 shapes; the per-trip factor worse still. Pending a
  decision: hold σ at 45 ft (E026) or floor it, then rerun the combination with seeds chosen by CRPS.
- **Design, implementation and earlier results:** [tasks/particle-model.md](../../tasks/particle-model.md).

## Why

The particle model is a continuous-position version of the bus position model, fitted by
PGAS-SAEM, so it can hold model features a grid makes expensive. Several of them are this
notebook's hypotheses:

- a queued state (hypothesis 1), here with a per-segment entry probability and a mean
  queued stop;
- **probabilistic holds at every stop** (hypothesis 3), not only at timepoints;
- **a queue position `Q` per light** (hypothesis 4: buses wait 100–300 ft upstream of the
  OSM node), waited at for a red, log-normal per light;
- terminal layovers trimmed with the same stage (hypothesis 2), and several starts chosen
  on validation days, since its fixed points depend on the start too (hypothesis 6).

Its earlier real-data fits (route 4, `shp-4-55`, tasks/particle-model.md "History") looked
promising (σ 32 ft; forecasts 35–40% better than constant speed) but were not from clean
commits and used their own split and scoring, so they can't be compared with E0xx. They are
not experiments here.

## Next experiment: the same test trips as E019 / E023

`particle_study.py real` prepares a shape's trips and splits them exactly as
`fit_shape.py` / `fit_network.py` do (`particle.data.real_trips`, `split_trips`), and
scores the test split the same way (held-out log-likelihood per observation; CRPS, median
error and 80% coverage at the observed ping nearest each horizon; constant speed). So with
E019's data range, seed and validation days, its test trips per shape are E019's
(checked 2026-11-12 on the real data: `real_trips` + `split_trips` reproduce E019's
`network_fit.npz` train / validation / test lists for `shp-4-55` (552 / 97 / 216) and
`shp-4-06` (511 / 81 / 197) trip for trip, in order; the run also saves its ids).

- **Question:** on route 4's two shapes, does the particle model beat E019 and E023 (the
  network grid fits) on the same held-out trips, in likelihood and in forecasts at
  60–900 s, and is it better calibrated?
- **Setup (to write up as E0xx from a clean commit):**

  ```bash
  for shape in shp-4-55 shp-4-06; do
    uv run scripts/particle_study.py real --data-path data --shape-id $shape \
        --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 \
        --val-dates 20261104,20261107 --max-trips 150 --starts 4 --iters 400 --burn-in 200 \
        --particles 1000 --device gpu --out notebook/experiments/E0xx-.../runs/$shape > .../runs/$shape.log 2>&1
  done
  ```

  (or `scripts/run_particle_study.sh real`). `--max-trips 150` cuts only the training set
  (~550 trips per shape otherwise, whose paths would need ~50 GB at N = 1,000): 1.5 × 10⁵
  lanes, ~15 GB and ~2 s per iteration on one H100 by the benchmarks, so ~1 h for four
  starts. Check the GPU is free and set `CUDA_VISIBLE_DEVICES` first. With N = 100 it runs
  on 8 CPU devices instead (`--shards 8`).
- **Compare** per shape with E019's and E023's test scores (their logs print them per
  shape): log-likelihood per observation, CRPS / median error / coverage at 60, 300, 600
  and 900 s. Note that the grid fits pool every route (P002) and the particle model is
  fitted to one shape.

## Questions for the user before running

- ~~The particle model is per shape; the main line pools stretches across routes (P002).
  Share its parameters across shapes too (and how), or compare per shape first?~~ Decided
  2026-11-12: share them P002-style (speed / queue entry per network group, lights per light
  node, stops per (stop node, route), the rest global). Implemented (`particle.network`,
  `particle_study.py network`); first fit **E025** (routes 4 and 104, the four shapes on the
  same test trips as E019), which the visualiser shows shape by shape. The per-shape start
  dependence is E024.
- Deferred until after this comparison (decided 2026-11-12): a per-trip speed factor, a
  per-stop stop position, a dwell that depends on being early. Tried on CPU in **E029** (2026-11-14):
  - A per-stop stop position is not needed: the AVL snaps stopped buses to the stop.
  - Early-aware dwells find a real effect at the main timepoint but give no score gain.
  - Added from the literature: acceleration from standstill, a small consistent gain at 1–5 min.
  - Particle fits on 60 trips vary between sampler seeds as much as between these variants, so
    compare over ≥ 3 seeds.
  per-stop stop position, a dwell that depends on being early. **E027** (2026-11-14) implemented and tested the
  per-trip speed factor and an AR(1) speed deviation (`--speed-trip-tau`, `--speed-ar-*`): the
  trip factor helps the likelihood a little but forecasts slow at long horizons; the AR(1)
  needs a better sampler / parameterisation before it can be fitted (see E027's conclusions:
  a decision for the user).
- GPU time for the real fits, or N = 100 on CPU devices first?
