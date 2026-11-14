# E028: The particle model's observation model: held fixes, Student-t errors, a prior on σ

- **Date:** 2026-11-14
- **Status:** planned
- **Commit:** (the commit that adds this entry; the logs' `code:` line)
- **Data:** E019 / E024 / E027's: the snapshot `data/snapshots/20261108/`, `--start
  2026-10-25T19:00 --end 2026-11-08T06:20` (local), E019's split (`--seed 0 --holdout 0.25`,
  validation days 11-04 and 11-07). `shp-4-55` only: the first **60** of E019's training list,
  all 97 validation and all **216 test** trips (E019's, in E024's order, so per-trip scores
  pair with E019 / E023 / E024 / E027).
- **Machine:** CPU only (no GPU), cores 32–39 (`taskset`), two runs of 4 host devices at once.

## Question
With σ free, PGAS-SAEM drives the particle model's observation noise to its 1 ft floor on real
data (E024, E025): paths thread the pings, likelihood improves and forecasts get worse. Holding
σ at 45 ft (E026) stops that by fiat. Is the collapse a symptom of a **misspecified observation
model**, and does a better one (from the GPS / AVL and map-matching literature: summary in
tasks/particle-model.md, "Observation model") keep σ at a GPS-plausible value when free and
improve held-out likelihood and forecasts?

What the data show (2026-11-14, scratch: `pings.py` on the 60 training trips' raw distances):
**12.2% of consecutive pings report exactly the same position** (559 of 4,581 pairs; 21% of
the test pings), and almost none differ by a little (|Δy| in (0, 10 ft]: 1.2%). A standing bus's
AVL repeats its fix exactly (as GPS receivers' static hold does); it isn't fresh noise around
the bus. Under iid normal errors every such pair says "σ is tiny" (two independent draws that
agree to the last digit), and a continuous latent position *can* stand exactly at the reported
point while queued or waiting for a red (`Q` is continuous): worth ~3 nats per repeated pair at
σ 1 ft against 45 ft. Separately, 0.6% of pairs jump back 30–730 ft (median 79 ft): heavy tails,
now only the uniform outlier's.

Variants (each optional, off by default, nesting the current model exactly; code in this
commit):

1. **Held fixes** (`--held-fixes`): each ping after a trip's first repeats the previous ping's
   reported position exactly with probability `π_s` if the bus hasn't moved since that ping,
   `π_m` if it has (both fitted); otherwise it is a fresh draw from the usual error model. A
   repeat carries no information about σ.
2. **Student-t errors** (`--obs-nu 4`): the non-outlier error is a t with ν = 4 (fixed; Lange,
   Little & Taylor's default) and scale σ, keeping the uniform outlier; fitted by the exact
   scale-mixture Gibbs step.
3. **A prior on σ** (`--sigma-prior-ft 30 --sigma-prior-weight 500`): 500 pseudo-pings with
   residual 30 ft (an inverse-gamma prior on σ², MAP-SAEM; ~11% of the 4,600 training pings),
   the regularisation remedy for degenerate variance MLEs (Fraley & Raftery 2007; Chung et al.
   2013). 30 ft is a GPS-plausible along-route error (3–10 m receivers plus snapping and
   projection).

## Hypotheses
Written before any of the comparison runs (after the unit tests and one 4-iteration smoke run
of all three together on 10 trips, which showed nothing about the fit).

- **Baselines** (current model): σ free falls towards its floor (as E024; < 10 ft by iteration
  100) with widening step laws (90th percentile of `σ_s` > 0.7, widest-step tail > 3,000 ft);
  σ held at 45 ft stays put but the step spread still widens (E026 / E027's diagnosis).
- **Held fixes, σ free:** σ stays ≥ 20 ft (the repeats were most of the pull), π_s ≈ 0.85–0.95
  (most standing intervals repeat; a few fixes jitter), π_m < 0.01. The step spread still
  widens somewhat (that is E027's persistent speed, not the observation model), so σ may drift
  down slowly but not collapse.
- **Held fixes, held-out scores:** fresh-ping log-likelihood (`log_lik_fresh`, the part over
  pings that aren't repeats: densities in feet under every variant, so comparable) at least as
  good as the baseline's at σ 45, and better than σ free's degenerate fit; forecasts better than
  the σ-free baseline and within ±5% of the σ-45 baseline at 300–900 s, a little better at 60 s
  (filtered positions at stops no longer pulled to the repeated fix). The total log-likelihood
  isn't comparable (a repeat's mass against a density) and is reported only for the record.
- **Student-t alone (σ free):** doesn't stop the collapse (repeats are still read as agreeing
  draws); with held fixes it absorbs the backward jumps, so ε falls (0.01 → < 0.005) and σ is a
  little smaller than with the normal; small or no change in CRPS.
- **Prior on σ (free):** σ settles between its likelihood optimum and 30 ft, pulled by the
  weight (≈ 15–30 ft without held fixes; nearer 30 with them); forecasts like the σ-45 baseline;
  the step spread still widens. A prior only hides the misspecification; held fixes remove it.
- **Against E019** (309 / 774 / 1,126 / 1,312 ft at 60 / 300 / 600 / 900 s; coverage
  0.77–0.80): all variants worse at 60 s (60 training trips of one shape against 552 of every
  route), within ~10–15% at 300–900 s for the best; coverage still under 0.8 (no persistent
  speed: E027).

## Setup
Code (this commit; `aaata_gtfs.model.particle`, tasks/particle-model.md "Observation model"):
`ParticleParams.held_still / held_moved / obs_nu` (0: off); the simulator's `observe`; the
filter's `State.still` (not moved since the last ping; reset by `after_ping`), `log_obs(s, y,
repeat)` with `FilterBatch.repeat`, the held-fix factor of the ancestor weights (the
reference's next ping; `RefAux.next_x / next_obs`), the t's initial draw (inverse CDF by
bisection on `betainc`); the statistics (repeat counts by still / moved, outlier labels and t
scales of fresh pings) and M-step; `Prior.sigma_weight`; `log_lik_fresh` from the filters;
`saem` doubles the step cap on `CrossingCapExceeded` (as `network_saem`). Tests:
`tests/test_particle_obs.py` (simulator against the spec; `log_obs` and the t's initial draw
against scipy; the bootstrap likelihood against a direct no-resampling estimate with numpy
observation densities, power: no reset of `still`; Geweke's joint test with held fixes and t
errors; the held-fix ancestor factor where it isn't common to compatible particles, power:
without it; SAEM recovery of σ, π_s, π_m and of σ under t errors; the σ prior's M-step).
`particle_study.py`: `--held-fixes`, `--obs-nu`, `--sigma-prior-ft`, `--sigma-prior-weight`,
`--test-trips`, step-spread quantiles and tails in progress lines and summaries, and the
fresh-ping log-likelihood.

Runs (`run.sh`): `particle_study.py real` on `shp-4-55`, the same settings as E027's real runs
(N 200, 100 SAEM iterations, 50 burn-in, observed segment speeds and σ 45 ft as the start, step
cap 3,000 ft doubled as needed, likelihood 1,000 particles × 3, forecasts 500 × 200), for
{plain, held} × {σ 45 held, σ free} and, σ free, {t, held + t, prior, held + prior}: eight runs,
two at a time. Then `compare.py`: the table below and paired bootstraps over test trips against
E019 / E023 (E023's per-trip scores, as E024's `analyse.py`).

```bash
tmux new-window -t AAATA: -n E028 'bash notebook/experiments/E028-observation-model/run.sh /scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108 2>&1 | tee notebook/experiments/E028-observation-model/runs/run.log'
uv run notebook/experiments/E028-observation-model/compare.py > notebook/experiments/E028-observation-model/runs/compare.txt
```

**Amendment (2026-11-14 ~02:10, after the first four runs, before the rest).** From σ 45 ft
neither σ-free fit collapsed in 100 iterations: both *rose* (plain 45 → 138 ft, held 45 → 106
ft), E024's high-σ basin (its σ-50 start rose to 130 ft and only began falling after ~140
iterations), so the first hypothesis about the baselines was wrong for this protocol and these
runs can't show whether held fixes stop the collapse. Added (`run2.sh`, after `run.sh`): the
plain and held-fix σ-free fits from **σ 10 ft** (E024's s10u start value; the rest as above),
where E024 collapsed to 1 ft. Hypothesis for them: plain falls below 5 ft; held stays above
15 ft.

```bash
bash notebook/experiments/E028-observation-model/run2.sh /scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108 > notebook/experiments/E028-observation-model/runs/run2.log 2>&1
```

Timing (smoke run, 4 devices, 10 trips × N 50): trip preparation ~10 min the first time (then
cached); E027 measured ~30 min per real run at these settings.

## Results

## Conclusions
