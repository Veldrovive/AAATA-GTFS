# E027: A persistent speed state in the particle model (per-trip factor, AR(1) deviation)

- **Date:** 2026-11-13
- **Status:** done (2026-11-14)
- **Commit:** c0c7e8e (`run.sh`: simulated and first real runs, clean); c681621 (`run2.sh`, the FFBS amendment, clean); the diagnostics from c681621 / 9197458 (`code:` lines in `runs/diag_*.txt`)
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
taskset -c 16-31 uv run notebook/experiments/E027-persistent-speed/diag_profile.py --run ar-s45-ffbs --trips 40 > runs/diag_profile.txt   # (after run2)
```

## Results
All runs finished; no `divide by zero` / NaN in any log; no step-cap doubling was needed in the
real fits. Tables: `runs/compare.txt` (`compare.py`), logs and `params.npz` / `start0.npz` per run
in `runs/real/`, simulated traces in `runs/sim/*.npz`.

**Simulated** (truth σ_s = 0.4 everywhere, σ held at 45 ft, 40 trips, N 200, 60 iterations all
burn-in; step-sd quantiles over the 73 speed segments at iteration 60):

| data | fit | σ_s median | σ_s 90% | σ_s max | widest step 1e-6 | τ_u | ρ | τ_z |
|---|---|---|---|---|---|---|---|---|
| trip (τ_u 0.4) | plain | 0.592 | **0.740** | 0.971 | 3,183 ft | | | |
| | trip | 0.467 | 0.640 | 0.736 | 868 | **0.444** | | |
| | ar | 0.478 | 0.582 | 0.614 | 649 | | 0.9987 | 0.522 |
| | both | 0.465 | 0.588 | 1.088 | 2,905 | 0.277 | 0.9965 | 0.331 |
| ar (ρ 0.99, τ 0.3) | plain | 0.561 | **0.756** | 0.999 | 3,211 | | | |
| | trip | 0.552 | 0.701 | 1.075 | 5,159 | 0.166 | | |
| | ar | 0.443 | 0.576 | 1.016 | 2,432 | | **0.9947** | **0.277** |
| | both | 0.503 | 0.630 | 1.031 | 5,025 | 0.118 | 0.9950 | 0.283 |

The plain model drifts on persistent-speed data as the diagnosis said (90th percentile 0.65 →
0.74–0.76 over 60 iterations, still rising); a matching variant keeps it at 0.58–0.64 and
recovers its parameters (τ_u 0.44 for 0.4; ρ 0.995, τ_z 0.28 for 0.99, 0.3); a slow AR(1)
stands in for a trip factor (ρ 0.9987, τ_z 0.52). The median stays ~0.05–0.1 above the truth
(slow descent from the uninformed 0.5) and single short segments still widen in every fit.

**Real, `shp-4-55`** (60 training trips, N 200, 100 iterations, 216 test trips, E019's
targets). Held-out log-likelihood with 1,000 particles × 3 (see the bias below):

| run | σ ft | σ_s median / 90% | widest step | τ_u | ρ | τ_z | r | eff. mph | test ll | CRPS 60 / 300 / 600 / 900 s | coverage 60 / 300 / 600 / 900 | bias 600 / 900 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain, σ 45 | 45 | 0.59 / 0.76 | 2,341 | | | | 0.13 | 26.2 | −7.155 | 371 / 820 / 1,155 / 1,316 | 0.72 / 0.72 / 0.73 / 0.74 | +61 / +214 |
| trip, σ 45 | 45 | 0.56 / 0.70 | 2,830 | 0.36 | | | 0.10 | 18.9 | **−7.112** | 342 / 833 / 1,237 / 1,461 | 0.71 / 0.70 / 0.70 / 0.73 | −321 / −491 |
| ar, σ 45 | 45 | 0.50 / 0.62 | 3,622 | | 0.9977 | 0.53 | 0.26 | 20.1 | −7.413 | 340 / 844 / 1,314 / 1,598 | 0.70 / 0.76 / 0.80 / 0.83 | −1,125 / −1,559 |
| both, σ 45 | 45 | 0.51 / 0.62 | 10,297 | 0.21 | 0.9984 | 0.49 | 0.22 | 18.7 | −7.354 | 339 / 848 / 1,317 / 1,628 | 0.70 / 0.74 / 0.78 / 0.80 | −1,113 / −1,604 |
| ar + FFBS, σ 45 | 45 | 0.47 / 0.62 | 1,012 | | 0.9985 | 0.65 | 0.24 | 19.8 | −7.383 | 354 / 867 / 1,332 / 1,591 | 0.71 / 0.79 / 0.83 / 0.88 | −1,037 / −1,453 |
| both + FFBS, σ 45 | 45 | 0.50 / 0.63 | 1,682 | 0.20 | 0.9980 | 0.45 | 0.23 | 20.0 | −7.378 | 344 / 840 / 1,271 / 1,532 | 0.70 / 0.75 / 0.79 / 0.82 | −943 / −1,345 |
| plain, σ free | 138 | 0.57 / 0.75 | 5,341 | | | | 0.54 | 32.2 | −7.308 | 328 / 776 / 1,123 / 1,295 | 0.73 / 0.72 / 0.73 / 0.73 | +262 / +487 |
| trip, σ free | 133 | 0.50 / 0.71 | 2,329 | 0.39 | | | 0.47 | 23.7 | −7.326 | 331 / 802 / 1,191 / 1,410 | 0.70 / 0.70 / 0.71 / 0.74 | −266 / −404 |
| ar, σ free | 104 | 0.49 / 0.61 | 6,299 | | 0.9991 | 0.85 | 0.34 | 21.3 | −7.255 | 351 / 876 / 1,389 / 1,710 | 0.71 / 0.77 / 0.82 / 0.86 | −1,202 / −1,718 |
| both, σ free | 118 | 0.47 / 0.63 | 5,949 | 0.20 | 0.9992 | 0.71 | 0.35 | 20.7 | −7.251 | 337 / 851 / 1,361 / 1,692 | 0.70 / 0.75 / 0.79 / 0.83 | −1,211 / −1,760 |
| ar + FFBS, σ free | 103 | 0.47 / 0.57 | 1,250 | | 0.9992 | 0.90 | 0.33 | 20.9 | −7.247 | 330 / 862 / 1,364 / 1,691 | 0.71 / 0.78 / 0.83 / 0.88 | −1,117 / −1,619 |
| both + FFBS, σ free | 113 | 0.46 / 0.60 | 1,798 | 0.18 | 0.9990 | 0.66 | 0.37 | 20.9 | −7.276 | 335 / 846 / 1,338 / 1,638 | 0.70 / 0.75 / 0.79 / 0.83 | −1,131 / −1,595 |
| E019 (same trips) | | | | | | | | | −6.978 | 309 / 774 / 1,126 / 1,312 | 0.77 / 0.79 / 0.80 / 0.79 | |

Paired over test trips (95% bootstrap): trip − plain at σ 45: log-lik +0.044 [+0.009, +0.077],
CRPS −29 [−91, +6] / +12 / +82 [+3, +148] / +146 [+44, +242] ft; ar − plain at σ 45: log-lik
−0.258 [−0.31, −0.21], CRPS +159 / +282 ft at 600 / 900 s; plain-free − E019: CRPS +20 / +1 /
−2 / −17 [−35, 0] ft (σ-free plain forecasts as well as E019 at 300–900 s on 60 trips of one
shape), log-lik −0.33. Every particle fit's log-likelihood is below E019's (but see the bias).

**Diagnostics.** (1) *The held-out estimates are biased low at N = 1,000* (`diag_ll.txt`, 40
test trips): plain σ 45 −7.147 → −7.046 → −7.038 at N 1,000 / 4,000 / 16,000; trip −7.039 →
−6.996; ar −7.364 → −7.308. Rankings hold (at 16,000: trip −6.996 > plain −7.038 > both −7.257
> ar −7.308), but every number above is ~0.1 per observation too low, more for the AR fits.
(2) *The AR(1) fits are not likelihood maxima* (`diag_profile.txt`, ar + FFBS σ 45 at its
fitted θ, 40 training trips, N 4,000): varying only τ_z gives −7.396 / −7.291 / −7.283 /
**−7.273 (fitted 0.65)** / −7.224 (0.81), and only ρ: −7.182 at 0.99, −7.193 at 0.995 against
−7.273 at the fitted 0.9985. SAEM's fixed point has a clearly non-zero gradient (lower ρ,
larger τ_z), so the E-step isn't sampling the posterior well enough: with ρ ≈ 0.998 the
per-second AR(1) innovation sd is ~0.03, a reference's `z` is compatible with few particles,
and `z` given the path is pinned by ~10³ one-second log steps (posterior sd ~0.02), so neither
PGAS nor the added FFBS block moves the slow part of `z` (and the positions with it) much per
sweep; EM's ρ then drifts up, which makes it worse. The FFBS amendment changed nothing material.
(3) Mixing (`diag_mix.txt`): each trip's mean `z` keeps a correlation ~0.8 with its first
sweep's value after 20 sweeps, even at ρ 0.95.

## Conclusions
- **Hypotheses.** Simulated: as predicted (plain drifts, matching variants hold σ_s's 90th
  percentile ≤ 0.64 and recover τ_u, ρ, τ_z), except that the 90th percentile stays above 0.6
  for the trip fit and single short segments still widen. Real: **not as predicted.** The
  variants lower the bulk of σ_s (median 0.59 → 0.47–0.56, 90th percentile 0.76 → 0.57–0.70)
  but not the widest segments (tails 1,000–10,000 ft remain; segment 44 again); σ free goes to
  the high-σ basin (100–140 ft) for every model from 45 ft, not the floor; the AR variants are
  *worse* in held-out likelihood (−0.2 to −0.27 at σ 45), forecast much worse at 600–900 s
  (+120 to +410 ft CRPS) with a large slow bias (−950 to −1,760 ft) and over-cover at long
  horizons (0.83–0.88). The trip factor is the only variant that improves held-out likelihood
  (+0.04 [+0.01, +0.08] at σ 45; −6.996 vs −7.038 at N 16,000), but its long-horizon forecasts
  are worse too (+82 / +146 ft at 600 / 900 s, bias −320 / −490 ft), and 80% coverage didn't
  improve for any variant at 60–300 s (0.70–0.79).
- **The AR(1) variant is exact but its SAEM isn't converging to an MLE on real data**: the
  sampler mixes too slowly in the persistent state (ρ near 1), so EM's fixed point isn't a
  stationary point of the likelihood (profile check). It needs a better sampler or a different
  parameterisation before it can be judged (options, for the user: hold ρ at ~0.99 and fit
  τ_z, or choose (ρ, τ_z) by the bootstrap likelihood rather than EM; a non-centred form in
  which the filter carries standardised innovations; many more particles). Its fits as they
  stand shouldn't go to a GPU.
- **The trip factor** works as designed (exact, mixes, recovers τ_u, improves held-out
  likelihood a little) but shifts time from moving to queueing (effective speed 26 → 19 mph,
  long queues r 0.10) and forecasts slow at long horizons. Before a GPU run, find where that
  bias comes from (it is the same sign for every persistent variant and opposite to plain's).
- The plain σ-free fit (σ ≈ 138 ft) forecasts as well as E019 at 300–900 s on these trips
  (CRPS within 20 ft), from 60 training trips of one shape: the high-σ basin is a reasonable
  forecaster, the σ → 1 ft basin (E024) was not.
- Held-out likelihoods from the bootstrap filter at N = 1,000 are ~0.1 per observation low on
  these trips (more for models with a persistent state): compare models at N ≥ 4,000–16,000, or
  on the same N with that caveat. This applies to E024–E026's numbers too.
