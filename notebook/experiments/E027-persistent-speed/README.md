# E027: A persistent speed state in the particle model (per-trip factor, AR(1) deviation)

- **Date:** 2026-11-13
- **Status:** planned
- **Commit:** (the commit that adds this entry; the logs' `code:` line)
- **Data:** E019 / E024's: the snapshot `data/snapshots/20261108/`, `--start 2026-10-25T19:00
  --end 2026-11-08T06:20` (local), E019's split (`--seed 0 --holdout 0.25`, validation days
  11-04 and 11-07). `shp-4-55` only: 865 trips after trimming; the first **60** of E019's
  training list (E024 used 150), all 97 validation and all **216 test** trips (E019's, in
  E024's order, so per-trip scores pair with E019 / E023 / E024). Simulated part: trips
  simulated on `shp-4-55`'s layout.
- **Machine:** CPU only (no GPU), cores 16–31 (`taskset`), four runs of 4 host devices at once.

## Question
Every real particle fit so far (E024–E026) let the one-second step spread `σ_s` widen without
bound (1e-6 step quantiles of 4,000–40,000 ft), and with σ free, σ fell to its 1 ft floor.
A diagnosis (2026-11-13, scratch; tasks/particle-model.md, "Persistent speed") traced the
widening to speed variation that persists over time, which iid one-second steps can only
mimic with a huge `σ_s`: real 30-s mean speeds have a CV of ~0.25 within 2,000 ft stretches,
iid steps at `σ_s` 0.4 give ~0.08. Does a **persistent speed state** — (a) a per-trip log
speed factor `u ~ N(0, τ_u²)`, (b) an AR(1) log speed deviation `z_t` (ρ per second, sd
`τ_z`), (c) both — keep `σ_s` physical, give sane step tails, keep σ away from its floor
when free, and improve held-out likelihood and forecasts (CRPS, 80% coverage, which
under-covers at 0.71–0.77) against the plain model and E019?

## Hypotheses
Written before any of the runs below (after the unit tests and two 4-iteration timing runs).

- **Simulated** (σ_s 0.4 truth, σ held at 45 ft, 40 trips, 60 iterations): on data with a
  per-trip factor (sd 0.4) the **plain** model's step spread drifts (90th percentile of `σ_s`
  over segments > 0.6, widest 1e-6 step > 3,000 ft by iteration 60, as the diagnosis'
  `s_trip4`); **trip**, **ar** and **both** keep the 90th percentile < 0.6 (trip and both
  nearest 0.4, with τ_u ≈ 0.3–0.45); on AR data (ρ 0.99, τ 0.3) **ar** and **both** recover
  ρ ≈ 0.98–0.995 and τ_z ≈ 0.2–0.35, **trip** only partly removes the drift (a trip factor
  can't follow changes within a trip) and plain drifts.
- **Real, σ held at 45 ft:** plain drifts as in E026 (90th percentile of `σ_s` > 0.7, tails
  > 3,000 ft); the variants keep `σ_s`'s median ≤ 0.5 and its 90th percentile ≤ 0.65, tails
  < 2,000 ft. **AR fits better than trip** (speed changes along the trip: congested stretches,
  the diagnosis' per-interval factor fitted the displacements well), with ρ ≈ 0.98–0.995 per
  second (correlation 0.55–0.85 over a 30 s ping interval) and τ_z ≈ 0.25–0.35; τ_u ≈
  0.1–0.25 (part of the variation is per trip); **both** ≈ ar, slightly better. Queue
  parameters change: fewer, longer queued stops (a ↓, r ↓), since slow stretches no longer
  need short queues.
- **Real, σ free (start 45 ft):** plain falls towards the σ floor (as E024); the variants keep
  σ ≥ 20 ft (the persistent state explains the 30-s displacements without threading pings).
- **Held-out log-likelihood** (test, per observation): variants better than plain by
  0.05–0.2 at σ 45 (fixed σ, so differences are the dynamics); ar / both best.
- **Forecasts** (test, E019's targets): variants' CRPS 5–15% below plain's at 300–900 s and
  80% coverage up from ~0.75 to 0.78–0.82 (ar / both); within ±10% of E019's CRPS
  (309 / 774 / 1,126 / 1,312 ft at 60 / 300 / 600 / 900 s), though trained on 60 trips of
  one shape against E019's 552 of every route. At 60 s little changes.
- The EM for (ρ, τ_z) moves slowly (complete-data information per second, observed only per
  ping; on the unit test's mile, from ρ 0.9 it stayed put), so 100 iterations from ρ 0.99 /
  τ_z 0.25 may not have converged: report the traces' slopes.

## Setup
Code (this commit): `ParticleParams.speed_trip_tau` (per-trip factor) and `speed_ar_rho`,
`speed_ar_tau` (AR(1)), each off at 0 (the plain model, unchanged draw for draw); the
simulator, the JAX step (z moves first every second, then the step's log-normal is around
`mu_s + u + z_t`), the ancestor weights (the AR(1) density, the move weighed with the
reference's new `z`; `u` must equal the reference's), the conditional filter's per-trip `u`
(fixed in the filter, redrawn by an exact Gibbs step given the path between sweeps:
`stats.draw_trip_speed`), the statistics (segment laws from residuals, censored steps drawn
around the shifted mean, `Σu²`, AR(1) moments) and M-step (τ_u closed form, (ρ, τ_z) by a
profile likelihood over ρ), the forecasts and the visualiser's states. Tests:
`tests/test_particle_speed.py` (simulator against the spec; step against the simulator, with a
power check; `log_ancestor` against Monte Carlo transitions, with three broken models; Geweke's
joint test with the Gibbs step, with two broken ones; the AR(1) M-step against a grid; SAEM
recovery of τ_u and of ρ, τ_z). `saem` now doubles the step cap on `CrossingCapExceeded`, as
`network_saem` does. `particle_study.py`: `--speed-trip-tau`, `--speed-ar-tau`,
`--speed-ar-rho` (starting values; turn the parts on), `--test-trips`, and step-spread
quantiles, tails and the speed parts in the progress lines, summaries and traces.

Runs (`run.sh`): 1. `sim.py` for data {trip, ar} × fits {plain, trip, ar, both}; 2.
`particle_study.py real` on `shp-4-55` for {plain, trip, ar, both} × {σ held at 45 ft, σ free
from 45}: N 200, 100 SAEM iterations (50 burn-in), observed segment speeds as the start,
step cap 3,000 ft (doubled as needed), held-out likelihood with 1,000 particles × 3, forecasts
500 particles × 200 samples. Starting values of the speed parts: trip τ_u 0.2; ar ρ 0.99,
τ_z 0.25; both τ_u 0.15, ρ 0.99, τ_z 0.2. Then `compare.py`: tables, traces and paired
bootstraps over test trips against E019 / E023 (E023's per-trip scores, as E024's
`analyse.py`) and E024's s25u.

```bash
bash notebook/experiments/E027-persistent-speed/run.sh /scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108
uv run notebook/experiments/E027-persistent-speed/compare.py > notebook/experiments/E027-persistent-speed/runs/compare.txt
```

Timing (scratch, dirty tree): 4.0 s per SAEM iteration for 60 trips × N 200 on 4 host devices;
held-out likelihood ~1 s per trip; forecasts ~4 s per test trip. ~30 min per real run, ~1.5 h
in all.

**Amendment (2026-11-14 ~01:30, after the first runs; commit of this text).** The first AR(1)
fits (below) came out *worse* in likelihood than the plain model they nest (−7.31 against
−7.04 per observation on 40 test trips at N = 16,000, `diag_ll.py`), with τ_z ≈ 0.5–0.85 and
ρ ≈ 0.998–0.999, which suggests SAEM's paths of `z` weren't posterior draws: with ρ near 1 a
reference's `z` is compatible with few particles' (the AR(1) innovation sd is ~0.03), so the
conditional filter barely moves its slow component (`diag_mix.py`: each trip's mean `z` keeps
a correlation ~0.8 with its first sweep's after 20 sweeps, even at ρ 0.95; not conclusive on
its own, since the posterior of a trip's mean `z` may simply be tight). Added: an exact Gibbs
block redrawing each trip's whole `z` path given the path's log steps (forward filtering,
backward sampling of the linear Gaussian state space; `stats.draw_ar_speed`,
`ParticleFamily.ar_gibbs`, on by default), Geweke-tested (with the old weights broken it no
longer sees the dropped AR(1) density, since FFBS repairs `z`'s joins; that check now runs
without it, and a broken FFBS (twice the sd) is caught). Also ported `particle-base`'s
64230b4 (steps too short to move `x` in float64 censored, not `log 0`); no run here had hit
it (no `divide by zero` in any log). Then `run2.sh`: the four AR runs again (ar / both × σ held
/ free), otherwise identical. Hypothesis for them: with `z` mixing, SAEM's τ_z falls to
~0.25–0.35 and held-out likelihood at least matches plain's; if instead the fits stay at
τ_z ≈ 0.5 and below plain, the AR(1) form itself is wrong for these data (e.g. it absorbs dwell
and hold time it shouldn't).

```bash
bash notebook/experiments/E027-persistent-speed/run2.sh /scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108
taskset -c 16-31 uv run notebook/experiments/E027-persistent-speed/diag_ll.py --trips 40 > runs/diag_ll.txt   # (first runs)
taskset -c 16-31 uv run notebook/experiments/E027-persistent-speed/diag_mix.py --run ar-s45 --sweeps 20 > runs/diag_mix.txt
```

## Results

## Conclusions
