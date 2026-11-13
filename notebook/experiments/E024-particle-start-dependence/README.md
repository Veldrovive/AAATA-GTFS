# E024: The particle model on route 4: how much do fits depend on their start and settings?

- **Date:** 2026-11-12
- **Status:** planned
- **Commit:** (filled in at launch)
- **Data:** as E019 / E023: E019's database snapshot (`data/snapshots/20261108/`),
  `--start 2026-10-25T19:00 --end 2026-11-08T06:20` (local); E019's split (`--seed 0
  --holdout 0.25`, validation days 11-04 and 11-07). `shp-4-55`: 865 trips after trimming,
  552 training (150 used), 97 validation, 216 test (17,391 observations), exactly E019's
  lists; `shp-4-06`: 511 / 81 / 197.
- **Machine:** shared 8 × H100, GPU 4 only, runs in series; 16 host cores.

## Question
The particle model (plan P003, `aaata_gtfs.model.particle`, PGAS-SAEM) landed on very different
fixed points on route 4 depending on its start (tasks/particle-model.md, "History": σ 150 ft
from the old model, 96 / 70 ft from uninformed starts, 57 / 32 ft from a warm start at
σ 25 ft, held-out likelihood improving as σ fell), but those runs had their own split and
scoring and no clean commit. Before trusting particle fits: how do the fitted parameters and
the scores depend on the starting values, and on the fitting settings (particles, SAEM
length, number of training trips)? Which parameters differ between starts by more than Monte
Carlo noise? Does choosing the start on validation days also choose the best on test? Is the
low-σ basin reached from uninformed starts? And how does the best particle fit compare with
E019 / E023 (the network grid fits) and constant speed on the same test trips?

## Hypothesis
Written before the experiment's runs, but after the timing runs below (one of which ran 40
SAEM iterations from the uninformed start: σ rising 50 → 110 ft and still rising, test −7.31
per observation, CRPS 600 s 1,112 ft).

- **Start dependence is real, not Monte Carlo noise.** Starts end in at least two basins: a
  high-σ one (σ ≈ 70–110 ft, short frequent queue stops, wide step laws) from uninformed and
  high-σ starts, and a low-σ one (σ ≈ 25–40 ft, long rare queued stops) from low-σ starts,
  most surely from the informed one (observed speeds, long queues). σ, ε, queue r / a and the
  step spreads differ between basins by far more than between sampler seeds; effective speeds,
  the hold probabilities at timepoints and the Q medians differ much less.
- The low-σ basin is **not** reached from σ 50+ uninformed starts in 400 iterations (as in the
  history), maybe from σ 10–25 uninformed.
- Validation log-likelihood ranks the starts as test does (both whole days or random trips
  of the same two weeks; differences between basins of ~0.1–0.3 per observation, Monte Carlo
  sd < 0.01), so the validation choice is the test's best or within noise of it.
- Forecasts depend on the start much less than likelihood (as in the history: 35–40% better
  than constant speed whichever basin; E019 hypothesis 15: forecasts plateau before
  likelihood).
- Against E019 / E023 on the same trips (`shp-4-55` test −6.978 per observation; CRPS
  309 / 774 / 1,126 / 1,312 ft at 60 / 300 / 600 / 900 s; coverage 0.77–0.80): the best
  particle fit is within ±0.1 per observation of E019 and within ±10% in CRPS, with 80%
  intervals under-covering (0.71–0.77, as in the history: no persistent per-trip speed). The
  grid fits pool every route (P002) and train on all 552 trips; the particle model one shape
  and 150.
- Settings: N 100 → 300 → 1,000 changes the fixed point a little (better mixing at larger
  N); 1,000 iterations changes little over 400 once the burn-in has settled; all 552 training
  trips instead of 150 moves parameters less than the starts do and test scores by < 0.02.

## Setup
Code changes (this commit): `particle_study.py real` scores **every** start on everything —
training (the first 150 training trips), validation and test log-likelihood per observation,
test forecasts — and saves each start's θ, starting values, θ traces and per-trip test scores
in `start<i>.npz` (`forecast.trip_scores`, for paired comparisons by trip); only validation
chooses between `--starts`. New starting-value options `--init-sigma-ft`, `--init-queue long`
(r 0.1, a 0.02), `--init-speeds observed|perturbed` (`saem.observed_speed_start`: each
segment's mean moving speed from the pings, as the grid model's `observed_segment_speeds`
with `--start-min-mph 8`; or a seeded log-normal factor, sd 0.3); `--train-ll-trips`,
`--save-path` (off: no path dumps). The progress line now prints the 1e-6 upper quantile of
the widest segment's one-second step.

**Step cap.** With the default `--max-step-ft 300`, both timing runs stopped with
`CrossingCapExceeded` (iterations 19 and 10, at 300 and 600 ft): the fitted step laws widen
on some segments (segment 44, after the light at 23,964 ft: log sd 0.95, median step 71 ft,
i.e. a 1e-6 quantile beyond 6,000 ft by iteration 40), so a few of ~10⁹ draws per iteration
cross more elements than the passes allow. First launched with `--max-step-ft 3000` (10 crossing passes
instead of 4; 1.86 s per iteration instead of 1.37); it doesn't change the model, only how
many elements one step may pass. The unphysical tail itself is a finding to report.

**Amendment after the first launch (commit 57a1b56, 22:20).** The first start, s10u,
overflowed the 3,000 ft cap at about iteration 70 (`runs/failed/s10u-cap3000.log`; σ had
fallen 10 → 7 ft, ESS/N 0.08), so the series was stopped (s25u killed after 30 s,
`runs/failed/`). A check run (scratch, not kept: s10u's flags, `--max-step-ft 10000`, 120
iterations, all burn-in) went on to **σ 1.6 ft and still falling**, ESS/N 0.07, a widest-step
1e-6 quantile of 16,500 ft, and test log-likelihood −6.78 per observation (bootstrap sd 0.02;
mean and pooled estimates 0.09 apart, so the estimator is struggling) with *worse* forecasts
(CRPS 438 / 1,218 / 1,383 ft at 60 / 600 / 900 s). That looks like a degenerate SAEM fixed
point: σ → 0 with paths threading the pings exactly, the step laws widening to make that
possible (a continuous position can hit a ping exactly; the grid model's 25 ft cells can't).
The hypotheses above were committed before this was seen and are left as they were; add:
*low-σ starts may run into this degenerate basin, where validation likelihood rewards a fit
that forecasts worse.* Relaunched with **`--max-step-ft 10000`** (25 passes, 3.0 s per
iteration, ~24 min per run with scoring); a fit that still overflows saves its θ traces up
to the crash (`crashed_0.npz`) and is reported as such. To stay within ~8 h of GPU time,
**`shp-4-06` is cut** and the Monte Carlo refits are the best start and s50u with sampler
seed 1 (one each).

Each start is a separate process with the same settings (one start per run; the sampler
seed is the same, 0, unless `--sampler-seed`), so a crash loses one start. Starts on
`shp-4-55`, N 1,000, 400 SAEM iterations (200 burn-in), 150 training trips:

| name | initial σ | other starting values |
|---|---|---|
| s10u | 10 | uninformed (`uninformed_params`: 25 mph, r 0.5, a 0.1, every probability ½) |
| s25u | 25 | uninformed |
| s50u | 50 | uninformed (exactly `uninformed_params`) |
| s100u | 100 | uninformed |
| s150u | 150 | uninformed |
| s50pert | 50 | uninformed, segment speeds × log-normal(0, 0.3) |
| s25obs | 25 | observed segment speeds, long rare queued stops |
| s150obs | 150 | observed segment speeds, long rare queued stops |

Then (`run.sh`): the best start by validation (`choose.py`, never test) refitted with sampler
seed 1, and `s50u` with seed 1 (Monte Carlo spread); from the best start, N 100 and 300,
1,000 iterations (500 burn-in), and all training trips (552, N 1,000; may not fit in
memory). (`shp-4-06` from four starts was planned and cut; see the amendment.) Estimated
~6.5 h of GPU time.

Comparison with E019 / E023 per shape and per trip: E023's per-trip test scores
(`runs/test/*/val_scores.npz`, kept in the E023 worktree, not committed; shapes 0 and 1 are
`shp-4-55` and `shp-4-06`) give each run's per-shape scores at 60 / 300 / 600 / 900 s on the
same trips, for paired bootstraps by trip.

```bash
tmux new-window -t AAATA: -n E024 'bash notebook/experiments/E024-particle-start-dependence/run.sh /scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108 2>&1 | tee notebook/experiments/E024-particle-start-dependence/runs/run.log'
```

Timing runs before this commit (scratch, not kept): 20 / 30 / 40 iterations on `shp-4-55`
with N 1,000 and 150 trips (the two overflows above; then 1.86 s per iteration at the
3,000 ft cap, 13.6 s for the first; likelihoods 77 s, forecasts 32 s per start; 17 GB of
GPU memory).

## Results

## Conclusions
