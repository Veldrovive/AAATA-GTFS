# E030: The particle model's speed law: regimes, time of day and shrinkage

- **Date:** 2026-11-14
- **Status:** done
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
Runs 2026-11-14 01:28–03:07 (five variants, commit 733f08f) and 03:08–03:42 (seed repeats, commit
320ce4a), all clean; 2.1–3.3 s per SAEM iteration on 8 host devices, ~23 min per variant with
scoring. Tables: `runs/compare.txt` (`compare.py`), per segment `runs/segments.txt`
(`segments.py`); logs `runs/<variant>.log`, fits `runs/<variant>/`. No step cap was raised (the
3,000 ft cap's crossing passes sufficed).

**Fits at iteration 100** (step spreads over the 73 speed segments; the widest 1e-6 tail of the one-second step):

| variant | σ_s median / p90 / length-weighted | widest tail ft | queue a median / r | ε | P(slow) median, shift | time-of-day offsets (weekday 0–7, 7–9, 9–12, 12–15, 15–18, 18–24 h; weekend …) |
|---|---|---|---|---|---|---|
| baseline | 0.58 / 0.73 / 0.62 | 3,167 | 0.027 / 0.28 | 0.049 | – | – |
| baseline, seed 1 | 0.60 / 0.83 / 0.66 | 10,548 | 0.019 / 0.16 | 0.026 | – | – |
| shrink | 0.66 / 0.66 / 0.66 | 2,087 | 0.049 / 0.23 | 0.047 | – | – |
| regimes | 0.61 / 0.76 / 0.63 | 15,006 | 0.042 / 0.33 | 0.050 | 0.05, −1.15 (×0.32) | – |
| tod | 0.60 / 0.76 / 0.63 | 12,545 | 0.029 / 0.19 | 0.037 | – | +.14 +.04 +.10 −.03 −.07 −.07; 0 +.07 +.14 0 +.20 0 |
| tod, seed 1 | 0.57 / 0.79 / 0.64 | 23,146 | 0.035 / 0.12 | 0.019 | – | +.10 +.02 +.08 −.02 −.06 −.04; 0 +.09 +.06 0 +.25 0 |
| regimes + tod | 0.61 / 0.73 / 0.62 | 4,638 | 0.027 / 0.35 | 0.056 | 0.03, −1.07 (×0.34) | +.16 +.01 +.13 0 −.05 +.01; 0 +.15 +.14 0 +.20 0 |

Over the iterations every variant's p90 of σ_s rises from 0.52 to 0.73–0.83 by iteration 50 and
then stays (`compare.txt`): the widening is there in all of them, and stops when γ falls.

**Test scores** (216 trips, 17,391 observations, E019's test trips; log-likelihood per
observation, mean of 3 bootstrap repeats ± sd):

| model | log-lik test | CRPS 60 / 300 / 600 / 900 s | bias 600 / 900 s | coverage 60 / 300 / 600 / 900 s |
|---|---|---|---|---|
| E019 (grid, all routes) | −6.978 | 309 / 774 / 1,126 / 1,312 | +407 / +681 | 0.77 / – / 0.80 / 0.79 |
| baseline | −7.457 ± 0.007 | 374 / 822 / 1,168 / 1,334 | +303 / +498 | 0.71 / 0.72 / 0.73 / 0.74 |
| baseline, seed 1 | −7.191 ± 0.018 | 340 / 793 / 1,142 / 1,315 | +113 / +275 | 0.72 / 0.71 / 0.72 / 0.73 |
| shrink | −7.399 ± 0.007 | 358 / 807 / 1,153 / 1,323 | +163 / +349 | 0.71 / 0.71 / 0.73 / 0.74 |
| regimes | −7.397 ± 0.001 | 399 / 840 / 1,166 / 1,315 | +173 / +339 | 0.71 / 0.73 / 0.74 / 0.75 |
| tod | −7.311 ± 0.002 | 375 / 796 / **1,093 / 1,223** | +86 / +263 | 0.71 / 0.72 / 0.74 / 0.76 |
| tod, seed 1 | −7.091 ± 0.008 | 356 / 792 / **1,102 / 1,234** | −67 / +77 | 0.72 / 0.72 / 0.74 / 0.76 |
| regimes + tod | −7.437 ± 0.002 | 353 / 790 / **1,092 / 1,223** | +65 / +220 | 0.71 / 0.73 / 0.75 / 0.76 |
| constant speed | | 645 / 1,926 / 2,598 / 2,485 | −79 / −6 | |

Paired over test trips (95% bootstrap):

| comparison | Δ log-lik | Δ CRPS 60 s | 300 s | 600 s | 900 s |
|---|---|---|---|---|---|
| baseline seed 1 − seed 0 (**the chain's own spread**) | +0.266 [+0.224, +0.306] | −34 [−62, −15] | −29 [−64, −6] | −27 [−65, 0] | −18 [−44, +5] |
| shrink − baseline | +0.058 [+0.041, +0.076] | −16 [−42, +1] | −15 [−44, +3] | −15 [−42, +4] | −11 [−26, +3] |
| regimes − baseline | +0.059 [+0.038, +0.083] | +25 [−13, +83] | +18 [−11, +62] | −2 [−22, +24] | −19 [−35, −3] |
| tod − baseline | +0.145 [+0.115, +0.174] | +1 [−25, +45] | −26 [−45, 0] | **−76 [−100, −51]** | **−111 [−145, −77]** |
| tod − baseline, seed 1 | +0.099 [+0.071, +0.128] | +16 [−24, +80] | 0 [−35, +54] | **−40 [−70, −4]** | **−82 [−112, −52]** |
| regimes + tod − baseline | +0.020 [+0.001, +0.042] | −21 [−41, −5] | −32 [−62, −10] | −76 [−115, −42] | −111 [−152, −72] |

What the parts did:

- **The widening isn't one speed law's problem.** The widest tail is on a different segment in
  different chains; the worst, segment 44, is 412 ft between two OSM signals (23,964 and
  24,376 ft) that only 13% of trips have a ping inside; the 30-s speeds across it are ordinary
  (median 50 ft/s), but its fitted *median* step is 90–143 ft/s (60–100 mph): the model passes
  the stretch in a jump to avoid stopping at the second light, an element problem (two signal
  nodes buses treat as one, hypothesis 4) rather than a spread problem. Elsewhere 5–6 of 73
  segments end above σ_s 0.8 whatever the variant; which ones changes between chains
  (`segments.txt`).
- **shrink:** empirical Bayes put ν0 at its upper limit (5.9 × 10¹⁸ pseudo-steps; κ0 1.4, s0
  0.66): one step spread for every segment. At the start every σ_s is 0.5, so the imputed
  steps are equally spread on every segment, EB sees no heterogeneity, and it never develops: a
  pooled-σ fixed point. That removed the > 0.8 segments and the largest tails (2,087 ft) but
  raised the median to 0.66; scores within the chain's own spread.
- **regimes:** not a free / slow mixture but rare crawls: P(slow) ~0.05 per visit at a third of
  the speed. The step spreads didn't narrow (median 0.61, p90 0.76); scores within the chain's
  spread (60 s +25, 900 s −19).
- **tod:** offsets consistent between chains: weekday early morning and late morning ~0.1–0.15
  above the afternoon / evening (15–24 h, the PM peak, −0.04 to −0.07; the 7–9 h peak +0.02 to
  +0.04, below the bins either side of it); weekend daytime +0.06 to +0.25 (thin: weekend bins with no training trips
  stay at 0). Step spreads unchanged. CRPS at 600 / 900 s down by 40–76 / 82–111 ft (−3.5 to
  −6.5% / −6.2 to −8.3%) in both chains, intervals clear of 0; nothing at 60 s; less positive
  bias. On these trips its 600 / 900 s CRPS (1,093–1,102 / 1,223–1,234) is below E019's
  (1,126 / 1,312), its 60 s CRPS still well above (356–375 vs 309).
- **regimes + tod:** the long-horizon gain is tod's; its 60 / 300 s gains (−21 / −32) are the
  size of the chain's own spread.
- **The chains themselves:** two sampler seeds of the same baseline differ by 0.27 per
  observation in test log-likelihood and 20–35 ft of CRPS (seed 1 has rarer, longer queue stops:
  r 0.16 vs 0.28). After 100 iterations (50 of burn-in) SAEM has not settled: every single-chain
  difference smaller than that is noise here, including all the log-likelihood differences.
  80% coverage is 0.71–0.76 in every variant (under-coverage, as before).

## Conclusions
- **None of the three speed-law changes stops the step spreads widening.** The hypothesis that
  regimes per segment visit would replace the wide spreads is rejected: on real data the fit
  uses the regime for rare crawls (P(slow) ~0.05 at ×0.3), not for a fast / slow mixture, and the
  spreads widen as before. With E027's per-trip factor and AR(1) speed (other agent) helping only
  at 1 min, the overdispersion that drives the widening looks local and short (within a segment,
  seconds to tens of seconds), plus element artefacts like segment 44 (signal pairs). Next: look
  at the paths on the widest segments (what the steps of 1,000+ ft explain: missed pings, signal
  pairs, a stop where none is modelled) before more speed-law structure.
- **Empirical-Bayes shrinkage inside SAEM pools everything** (ν0 → ∞) because the imputed
  statistics inherit the start's homogeneity. As a regulariser it's a pooled σ_s; if wanted, fix
  ν0 (`--shrink-nu0`) or estimate the hyperparameters from a separate (not imputed) source.
- **Time-of-day offsets are worth keeping**: the only change bigger than the chain's own spread,
  −3.5 to −6.5% CRPS at 10 min and −6 to −8% at 15 min in both chains, as E020 found for the grid
  model (−6 / −8% for a global curve), with physically sensible offsets (slower afternoon /
  evening on weekdays, faster weekends). Next: fit them on all training trips (60 trips leave
  weekend bins empty) and in the network fit; consider them shared with the grid model's E020
  curve.
- **Single SAEM chains of 100 iterations can't rank models on likelihood**: two seeds differ by
  0.27 per observation. Comparisons of particle variants need several chains (or longer SAEM)
  and paired intervals that include the chain's spread; E027's single-chain numbers carry the
  same caveat.
