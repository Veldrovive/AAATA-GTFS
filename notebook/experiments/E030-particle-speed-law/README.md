# E030: The particle model's speed law: regimes, time of day and shrinkage

- **Date:** 2026-11-14
- **Status:** running (five variants done; sampler-seed repeats running)
- **Commit:** 733f08f (clean; each log's `code:` line) for the five variants; the seed repeats run from the commit that adds the amendment below
- **Data:** E019's database snapshot (`data/snapshots/20261108/`), `--start 2026-10-25T19:00
  --end 2026-11-08T06:20` (local); E019's split (`--seed 0 --holdout 0.25`, validation days
  11-04 and 11-07); `shp-4-55` only, the first 60 training trips (`--max-trips 60`), E019's
  test trips (216).
- **Machine:** shared 112-core machine (load ~200), CPU only: 8 cores (`taskset -c 48-55`),
  8 host devices (`--shards 8`); no GPU.

## Question
With σ held at 45 ft (E026's fix for the σ → 0 collapse of E024 / E025), real fits still widen
some segments' one-second step spread σ_s to ~1–1.2, with 1e-6 step tails of thousands of feet
(diagnosis of 2026-11-13: real 30-s mean speeds on a 2,000 ft stretch have CV ~0.25, iid
log-normal steps at σ_s 0.4 give ~0.08, so EM widens the steps). Which change to the speed law
itself fixes that, and does it forecast better? Three optional parts, each nesting the current
model exactly (tasks/particle-model.md, "The speed law"), chosen from the literature on link
travel times (mixtures of traffic states, hidden congestion states per link, time-of-day
effects, conjugate priors for variances in EM):

- **shrink**: hierarchical (normal-scaled-inverse-χ²) shrinkage of every segment's (μ_s, σ_s)
  towards shared values, strength by empirical Bayes in each M-step (MAP-EM);
- **regimes**: a free / slow regime drawn per segment visit (P(slow) per segment, one shared
  log-speed shift), lasting the visit;
- **tod**: time-of-day offsets of the mean log step (6 bins × weekday / weekend, shared by the
  segments; the particle analogue of E020's global curve).

Against the current model (**baseline**, the same settings) on the same 216 test trips: the
step spreads (median / 90th percentile over segments) and the widest step's 1e-6 tail over
the iterations, the new parameters, the queue parameters, held-out log-likelihood per
observation, CRPS at 60 / 300 / 600 / 900 s and 80% coverage; and E019's scores on these trips
(−6.978; CRPS 309 / 774 / 1,126 / 1,312 ft). Another agent's E027 (per-trip speed factor, AR(1)
log-speed) uses the same protocol, so the scores compare.

## Hypothesis
Written before the runs (after the simulation tests: in simulation the plain model absorbed a
regime mixture with extra queueing, not with σ_s).

- **baseline** reproduces the diagnosis: σ_s median ~0.6–0.8 and some segments above 1 by
  iteration 100, the widest 1e-6 tail in the thousands of feet; ESS/N ~0.3.
- **shrink** does little: with hundreds to thousands of steps per segment, an empirical-Bayes
  prior (ν0 estimated from how much the σ_s differ, likely < 20 pseudo-steps) can't hold a
  segment whose own steps want σ_s 1.2. Same spreads (within 0.05 in median), same tail order
  of magnitude, same scores within Monte Carlo noise. It is the cheap control.
- **regimes** narrows the step spreads (median σ_s down by ≥ 0.1 against baseline, the widest
  tail down by ≥ 10×), with Δ ≈ log 0.4–0.6 and P(slow) ~0.2–0.4 on most segments; queueing a
  little rarer. Held-out log-likelihood up by 0.01–0.05 per observation; CRPS at 60 s a few %
  better (the slow visits are the dispersion the 1-min forecasts miss), unchanged at
  600–900 s (a regime lasts one segment, ~20–60 s; E021's sticky regime in the grid model gave
  no CRPS gain at 5–15 min).
- **tod** leaves the step spreads as baseline's (time of day is between trips, the overdispersion
  is within them), fits rush-hour offsets 0.1–0.4 below midday, and improves CRPS at 600–900 s
  by 3–8% against baseline (E020: 6–9% for the grid network with a GLM-estimated curve),
  nothing at 60 s; log-likelihood up by < 0.01.
- **regimes_tod** (both): the two gains add (they act on different scales), so the best
  scores at every horizon.
- None of them reaches E019's CRPS at 60 s; at 600–900 s the particle baseline is within ~10%
  of E019 and tod may close part of that.

## Setup
Code (this commit): `ParticleParams.tod_offset`, `regime_p`, `regime_shift` (off: `None`),
`State.regime`, the time code in the trip data (`data.tod_code`, `TripBatch.tod`,
`FilterBatch.tod`), the joint step-law M-step and `stats.SpeedPrior`; `saem` doubles the step
cap when a step needs more crossing passes (as `network_saem` does); `particle_study.py real
--regimes --tod-offsets --shrink-steps eb` and progress lines with the step spreads; tests in
`tests/test_particle_speedlaw.py`. Design and tests: tasks/particle-model.md, "The speed law".

Every run: `shp-4-55`, 60 training trips, N 200, 100 SAEM iterations (50 burn-in),
`--init-speeds observed`, σ held at 45 ft, one start, sampler seed 0; scoring as
`particle_study.py real` (bootstrap filter with 2,000 particles × 3 repeats for the
log-likelihood; forecasts from 500 particles, 200 samples, horizons to 900 s), on every test
trip.

```bash
tmux new-window -t AAATA: -n E030 'bash notebook/experiments/E030-particle-speed-law/run.sh /scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108'
```

(`run.sh` runs baseline, shrink, regimes, tod, then regimes_tod (both parts) in turn, each
`taskset -c 48-55` with `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""`; logs and outputs in
`runs/<variant>`.) Timing from a 4-iteration smoke run of the same command (scratch, not kept;
it also built the trip cache, 13 min): 3.8 s per SAEM iteration, 9.5 min of log-likelihoods
(training, validation and test), 6 min of test forecasts: ~23 min per variant.

**Run detached, not in tmux:** this agent's sandbox refused to start tmux windows, so `run.sh` ran
under `setsid nohup` (it finished; nothing was lost).

**Amendment (after the five variants, before looking further):** every variant is one SAEM chain
with sampler seed 0, and the paired differences against baseline at 60–300 s are within ±25 ft
with wide intervals. To see how much of that is the chain itself, baseline and tod are refitted
with sampler seed 1 (same data, split and settings):

```bash
SAMPLER_SEED=1 bash notebook/experiments/E030-particle-speed-law/run.sh /scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108 baseline tod
```

## Results

## Conclusions
