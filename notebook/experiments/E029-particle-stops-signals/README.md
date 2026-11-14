# E029: Stops, dwells, holds and signals in the particle model: acceleration losses and early-aware dwells

- **Date:** 2026-11-14
- **Status:** planned
- **Commit:** the commit that adds this entry (each log's `code:` line)
- **Data:** the same as E019, E024 and E027. Snapshot `data/snapshots/20261108/`, `--start 2026-10-25T19:00
  --end 2026-11-08T06:20` (local). E019's split: `--seed 0 --holdout 0.25`, validation days 11-04 and
  11-07. `shp-4-55` only (865 trips after trimming): the first **60** of E019's training trips, all 97
  validation trips and all **216 test** trips. E027 uses exactly this protocol, so per-trip scores
  pair with E019, E023, E024 and E027.
- **Machine:** CPU only (no GPU), cores 40–47 (`taskset`), two runs of 4 host devices at a time.

## Question
The literature on bus dwells, holding and signals is summarised in tasks/particle-model.md, "Stops,
dwells, holds and signals". Two optional parts follow from it, and each nests the plain model:

- **A. Acceleration from standstill.** The first K = 8 one-second steps after a dwell, hold, red or
  queue get their own speed factors. They start at a constant 4 ft/s² from rest to 30 ft/s and are
  fitted from there.
- **C. Early-aware stops.** Arrivals before the scheduled departure get their own P(dwell) and dwell
  law. This is the user's "dwell that depends on being early", the hold vs long-dwell confusion.

On real route-4 trips, with σ held at 45 ft as in E026 and E027:

- Do the parts fit physically plausible values?
- Does A narrow the segments' step spreads?
- Do they change held-out log-likelihood, forecast CRPS at 60, 300, 600 and 900 s, and 80% coverage,
  compared with the plain model on the same trips, and against E019?

Two candidates were dropped before running:

- **A per-stop stop position.** Our data show stopped buses snapped to the stop (median offset 0 ft),
  with a second fixed point at a few stops, not a shift.
- **Signal coordination.** It is not tractable exactly in this design.

## Hypotheses
Written before the real runs. The tests and a 4-iteration smoke run had been done, and so had the
simulated SAEM checks, which showed A's factors are weakly identified.

- **A.** The factors stay close to their constant-acceleration start (within ~0.2 in log). Simulated
  trips with denser pings didn't identify them, and 30 s pings won't. Because the first seconds after
  a standstill are now slow, mean dwells at stops get shorter by 1–4 s, and red waits and queued
  stops shrink a little. The segments' step spreads drop a little (median σ_s −0.02 to −0.06), but A
  doesn't stop the widening: that comes from persistent speed (E027). Held-out log-likelihood changes
  by at most ±0.02 per observation. CRPS improves slightly at 60 s (−1 to −4%), from origins at stops
  and lights, and doesn't change at 300–900 s (±2%).
- **C.** At timepoints, early arrivals dwell longer and more often than late ones (p_stop_early >
  p_stop), because some of what the plain model calls holds or long dwells is done by early buses.
  `p_hold` at timepoints falls a little. Away from timepoints early and late are similar (within the
  pseudo-counts). Log-likelihood +0.00 to +0.01. CRPS within ±2% at every horizon, with the gain, if
  any, at at-stop origins.
- **Both** ≈ A + C.
- **Against E019** (309 / 774 / 1,126 / 1,312 ft): none of the variants closes the gap. They are
  about as far from E019 as the plain model, which also trains on 60 trips of one shape against
  E019's 552 of every route.

## Setup
Code (this commit):

- `ParticleParams.accel_log_factor`, and `p_stop_early`, `dwell_mu_early`, `dwell_sigma_early`.
- Changed for them: the simulator, the JAX step and departure hazards, the ancestor weights, the
  statistics and their Gibbs draws, the M-step (`stats.segment_laws`), the network's row maps, and
  `particle_study.py real`'s `--accel-steps`, `--accel-start-ftps2`, `--early-dwell` and
  `--test-trips` options.
- The forecasts now report a breakdown by origin (`at_stop`, `light_queue`, `moving`), and progress
  lines and summaries now report step-spread quantiles and the widest-step tail.
- Tests: `tests/test_particle_stops.py`. tasks/particle-model.md gives the definitions, how each part
  stays exact, and the tests and their power checks.

Runs (`run.sh`): `particle_study.py real` with E027's settings: N 200, 100 SAEM iterations (50
burn-in), observed segment speeds as the start, σ held at 45 ft, a 3,000 ft step cap (doubled if
needed), held-out likelihood with 1,000 particles × 3, and forecasts with 500 particles × 200
samples. There are four runs: `base` (the plain model), `accel` (`--accel-steps 8`), `early`
(`--early-dwell`) and `both`. `compare.py` makes the table and paired bootstraps over test trips.

```bash
tmux new-window -t AAATA: -n E029 'bash notebook/experiments/E029-particle-stops-signals/run.sh /scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108'
uv run notebook/experiments/E029-particle-stops-signals/compare.py > notebook/experiments/E029-particle-stops-signals/runs/compare.txt
```

The agent's sandbox could not open a tmux window, so the runs were launched with `setsid nohup bash
run.sh ...` (log: `runs/run.log`).

**Amendment (01:15, after the first pair's SAEM had finished, before any test score was seen).**
In `accel`, the factors *fell* from their constant-acceleration start, to 0.05, 0.14, …, 0.68 at
a = 7, and the step spreads came out narrower than base's (median 0.56 against 0.59, p90 0.66
against 0.76). So the 8 s zone looks too short, and the data do move the factors. `amend.sh` adds
two runs after `run.sh`, with the same settings otherwise:

- `accel16`: K = 16, the constant-acceleration start.
- `accel0`: K = 8, every factor starting at 1, to test whether the data move them from neutral too.

Hypotheses for these two: `accel16`'s factors reach ~1 by a ≈ 12–16, and its spreads are about as
narrow as `accel`'s. `accel0` ends between neutral and `accel` (a weak pull, as in the simulated
check).

**Second amendment (01:50, after `run.sh`'s four results).** Two of the results came out against
the hypotheses:

- `early`: worse test log-likelihood (−0.08) but better CRPS (−17 to −29 ft).
- `both`: −0.28 per observation and +26 to +37 ft CRPS, with ε at 0.076. That looks like a bad SAEM
  fixed point rather than a property of the model.

Each variant ran a single SAEM chain, so `amend2.sh` repeats base, accel, early and both with
`--sampler-seed 1` (`*_s1`), to show how much of the differences is SAEM's Monte Carlo. This was
added after seeing the results, so these are replications, not new hypotheses.

**Third amendment (02:15, after the first amendment's results).** `accel0` (factors starting at
1) was the best run on both validation and test. `amend3.sh` adds two runs:

- `accel0_s1`: `accel0` again with sampler seed 1.
- `both0`: `accel0`'s settings with `--early-dwell`.

Timing from the smoke run (scratch): 2.3 s per SAEM iteration on 8 devices, so about 4–5 s on 4. With
likelihoods and forecasts that is ~40–50 min per run, ~1.5–2 h in all.

## Results

## Conclusions
