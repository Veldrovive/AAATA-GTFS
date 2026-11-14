# E029: Stops, dwells, holds and signals in the particle model: acceleration losses and early-aware dwells

- **Date:** 2026-11-14
- **Status:** done (2026-11-14 03:33)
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
All runs finished between 00:54 and 03:33 on 2026-11-14, from clean commits (the logs' `code:` lines:
dafd64e, 0bc91fc, 44477ae and c5c1fc1, which differ only in notebook files). None needed a larger step
cap. The test set is all 216 test trips (17,391 observations). `runs/compare.txt` is
`compare.py`'s full output.

**Check.** `base` reproduces E027's `plain-s45` exactly: test −7.1552, CRPS 371 / 820 / 1,155 /
1,316 ft. It is the same model, data, split and seeds, run from a different branch. So the plain
model runs unchanged when the parts are off.

**Sampler seeds matter more than anything else.** The same model with sampler seed 0 and seed 1
differs by 0.33 per observation (base: −7.155 against −7.488) and by 28 ft CRPS at 60 s. The fits
end at different points: base_s1 has ε 0.060 against 0.021, r 0.26 against 0.13, and a 450 s
"dwell" at stop 20 in base against 47 s in base_s1. Single-chain differences of that size between
variants are therefore not evidence. Below, every model has two seeds where possible, and
variants are compared with base *of the same seed* (paired over test trips) as well as on the
seed mean.

| run (seeds 0 / 1) | test log-lik | CRPS 60 s | 300 s | 600 s | 900 s | 80% cover 60 s | step sd p90 | validation log-lik |
|---|---|---|---|---|---|---|---|---|
| E019 (grid, all routes, 552 trips) | −6.978 | 309 | 774 | 1,126 | 1,312 | 0.77 | | |
| base | −7.155 / −7.488 | 371 / 399 | 820 / 838 | 1,155 / 1,161 | 1,316 / 1,317 | 0.72 / 0.71 | 0.76 / 0.72 | −7.172 / −7.541 |
| accel (K 8, 4 ft/s² start) | −7.161 / −7.306 | 370 / 352 | 820 / 808 | 1,154 / 1,160 | 1,313 / 1,332 | 0.71 / 0.70 | 0.66 / 0.69 | −7.162 / −7.323 |
| accel0 (K 8, factors from 1) | **−7.069** / −7.375 | **329** / 389 | **783** / 838 | 1,138 / 1,177 | 1,312 / 1,333 | 0.74 / 0.72 | 0.75 / 0.70 | **−7.071** / −7.424 |
| accel16 (K 16, 4 ft/s²) | −7.255 / – | 384 | 829 | 1,159 | 1,312 | 0.70 | 0.62 | −7.260 |
| early | −7.231 / −7.392 | 347 / 390 | 792 / 831 | 1,138 / 1,169 | 1,312 / 1,328 | 0.72 / 0.71 | 0.80 / 0.78 | −7.243 / −7.466 |
| both (accel + early) | −7.424 / −7.288 | 408 / 385 | 855 / 850 | 1,188 / 1,194 | 1,342 / 1,351 | 0.69 / 0.70 | 0.68 / 0.65 | −7.459 / −7.294 |
| both0 (accel0 + early) | −7.132 / – | 360 | 814 | 1,166 | 1,333 | 0.73 | 0.68 | −7.154 |

Paired over the 216 test trips, variant − base of the same seed (95% bootstrap):

| variant | seed | log-lik | CRPS 60 s | 300 s | 600 s | 900 s |
|---|---|---|---|---|---|---|
| accel | 0 | −0.012 [−0.030, +0.004] | −1 [−6, +5] | −0 | −1 | −3 |
| accel | 1 | **+0.182** [+0.147, +0.220] | **−47** [−99, −9] | −30 [−74, +3] | −1 | +16 |
| accel0 | 0 | **+0.063** [+0.013, +0.096] | **−42** [−104, −5] | **−37** [−88, −7] | −17 [−45, 0] | −4 |
| accel0 | 1 | **+0.121** [+0.093, +0.153] | −10 [−76, +78] | 0 | +17 | +17 |
| early | 0 | −0.080 [−0.100, −0.061] | −24 [−88, +12] | −29 [−82, +1] | −17 | −3 |
| early | 1 | +0.094 [+0.073, +0.121] | −9 | −7 | +8 | +11 |
| both | 0 | −0.278 [−0.322, −0.238] | +37 | +34 | +33 | +26 |
| both | 1 | +0.191 [+0.144, +0.237] | −14 | +12 | +33 [+1, +77] | +34 [+10, +57] |
| both0 | 0 | +0.009 [−0.006, +0.022] | −11 [−28, −2] | −6 | +10 | +17 |

These intervals cover trips only. They don't include the seed-to-seed variation, which is as large
as the effects.

**Acceleration (A).**
- *Factors.* From the 4 ft/s² start the factors fell (they were not stuck, unlike in the
  simulated check). The data want a *slower* start than 4 ft/s². The fitted factors
  (accel, accel_s1, both, both_s1 agree) were 0.05, 0.14, 0.22–0.25, 0.32–0.35, 0.38–0.42,
  0.50–0.52, 0.61–0.70 and 0.68–0.76. With K 16 they kept rising slowly to ~0.8 by a = 13–15. That
  is about 2–3 ft/s², 1.5–2 times slower than the textbook bus and plausible for a loaded bus in
  traffic.
- *From neutral* (accel0, accel0_s1), the factors fell only to 0.52–0.79 and 0.59–0.85, a flat
  profile. This is the weak identification of the simulated check: two different fixed points,
  each internally consistent.
- *The delay moved out of waits.* Compared with base, every accel run has fewer and shorter stops:
  P(stop) median 0.24–0.35 against 0.40–0.44, mean dwell 15–16 s against 19–21 s. It also has fewer
  reds (P(red) median 0.27–0.36 against 0.46–0.53) and fewer queued stops (a 0.024–0.026 against
  0.036–0.052).
- *Step spreads.* The 90th percentile of σ_s fell from 0.72–0.76 to 0.62–0.69 with the physical
  start (0.70–0.75 from neutral), and the median from 0.56–0.59 to 0.54–0.56. The widest-step tails
  did not shrink (2,000–20,000 ft in every run, base included): A takes some slow seconds out of the
  segment laws but doesn't address the widening (E027's persistent speed).
- *Scores.* On log-likelihood, every acceleration run with the plain base's start beats base of
  its seed or ties it: accel +0.18 and −0.01, accel0 +0.06 and +0.12. On the seed means: accel
  −7.233 and accel0 −7.222, against base's −7.322.
  - At 60 s, CRPS improves by 0–47 ft (seed means 361 / 359 against 385); at 300 s by 15–18 ft.
  - At 600–900 s there is no change (±20 ft).
  - Coverage doesn't change (0.70–0.74).
  - By origin, the gain is at `light_queue` origins: base 402 / 463 → accel 381 / 361, accel0 333 /
    457 at 60 s. That is where buses start from standstill.
  - accel16 was worse than accel on one seed (−7.255 against −7.161). A longer zone doesn't help at
    this data size.

**Early-aware stops (C).**
- *The parameters are consistent across seeds and physically sensible at the main timepoint.*
  Stop 20 is the busy timepoint where 291 stationary pings sit. There, early arrivals stop with
  P 0.63 (0.88 in both0) for a mean 70–76 s, and late arrivals with P 0.02–0.03. `p_hold` there is
  0.41–0.55. Without the part, base explains that stop as a 451 s "dwell" with P 0.28 (seed 0) or
  47 s (seed 1).
  - At the four timepoints, early dwells average 32–64 s against 16–20 s late, and P(dwell) is 0.34–0.46
    early against 0.22–0.44 late.
  - At the other 29 stops, early and late are similar (17–19 s against 17–23 s). P(dwell) is
    slightly *lower* early (0.26–0.38 against 0.34–0.48).
  - So "early buses wait longer than the hold explains" is real at timepoints (holding past the
    scheduled time, or a long dwell when early) and absent elsewhere.
- *Scores: no consistent gain.* Log-likelihood −0.08 (seed 0) and +0.09 (seed 1). CRPS at 60 s −24
  and −9 ft, at 600–900 s −17 to +11 ft. The seed means (−7.312; 369 / 812 / 1,154 / 1,320) are
  within noise of base's.
- *With A (both, both0) it is worse than A alone on 3 of 3 runs.* The seed-0 `both` fit drifted to
  ε 0.076 and r 0.32 (−0.28 against base). This is probably a poor fixed point: with four extra
  parameters per stop on 60 trips, the hold, the early dwell, the slow departure and the queue all
  compete for the same waiting time.

**Against E019.** At 600 and 900 s the best particle runs match E019: 1,138 against 1,126 ft, and
1,312 against 1,312 ft. At 60 and 300 s they are 20–90 ft worse (329–408 against 309 ft, 783–855
against 774 ft), and on log-likelihood 0.09–0.5 worse. This is the plain particle model's gap
(E027), trained on 60 trips of one shape against E019's 552 trips of every route.

## Conclusions
- **Acceleration from standstill is the one part worth keeping.**
  - It is physically meaningful: a 2–3 ft/s² start, fitted from a physical starting profile.
  - It moves delay from dwells, reds and queues into the departure.
  - It narrows the step-spread distribution a little.
  - Its log-likelihood is never worse than the plain model's (+0.06 to +0.18 on 3 of 4 runs, a tie
    on the 4th), with a modest gain at 60–300 s forecasts (mostly from origins standing at lights).
  - It does not fix the widening step tails (E027's question), and it does not change forecasts
    beyond 5 min.
  - Its factors are weakly identified: start them physically, not at 1.
- **Early-aware stops** find something real and reproducible at the main timepoint: early buses
  wait ~75 s and late ones don't stop. They remove the plain model's absurd 450 s "dwell". But they
  don't improve held-out scores, and combined with acceleration they hurt. Not recommended as is.
  If wanted, restrict them to timepoints (4 stops, not 33), or model the timepoint wait directly as
  "hold until the scheduled time plus a log-normal slack", which is what stop 20's 70–76 s early
  dwells look like.
- **Per-stop stop position: not needed.** The AVL snaps stopped buses to the stop. **Signal
  coordination: not tractable exactly** in this design. Both are recorded in tasks/particle-model.md.
- **Methodological: SAEM's Monte Carlo dominates these comparisons.** With 60 trips, 100 iterations
  and N 200, two sampler seeds of the same model differ by 0.33 per observation and 28 ft CRPS at 60 s.
  Paired-by-trip intervals are far narrower than that and mislead on single chains. This applies
  to E027's comparisons too. Future variant comparisons need ≥ 3 seeds, or longer SAEM runs with
  averaging, before 0.1-per-observation differences mean anything. Validation log-likelihood tracks
  test log-likelihood closely across seeds (r = 0.99 over these 12 runs), so choosing among seeds or
  starts on validation days works.
- **Next:** keep acceleration (K 8, 4 ft/s² start) in the next real fits, with ≥ 3 seeds and
  validation choice, alongside E027's persistent speed. The two address different things: the
  first seconds after standing still, and persistent speed over minutes.
