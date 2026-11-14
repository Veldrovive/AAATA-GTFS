# E028: The particle model's observation model: held fixes, Student-t errors, a prior on σ

- **Date:** 2026-11-14
- **Status:** done
- **Commit:** 1c87b42 (`run.sh`'s eight runs), 40ad9ca (`run2.sh`'s two; same model code); clean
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
All ten runs finished (2026-11-14 01:12–03:40; ~24 min each on 4 cores, 4.0–6.2 s per SAEM
iteration). Only plain-free10 needed the step cap raised (3,000 → 6,000 ft at iteration 50, and
in its scoring); the cap only bounds the crossing passes, so the model is unchanged. Code: `run.sh`'s eight from 1c87b42, `run2.sh`'s two from 40ad9ca (the same
model code: 40ad9ca only adds notebook files). Logs, `summary.json`, `params.npz` and
`start0.npz` (θ traces, per-trip test scores) in `runs/<name>/`; `runs/compare.txt`
(`compare.py`), `runs/pings.txt` (`pings.py`), `runs/repeats.txt` (`repeats.py`). One sampler
seed per run: differences of ~20–40 ft CRPS at 60 s between runs are within the paired
intervals' width (below).

**Fitted parameters** (σ ft; one-second step log-sd over segments, median / 90th percentile;
widest step's 1e-6 quantile at the end / largest during the fit; held-fix probabilities):

| run | σ | ε | step sd med / q90 | widest step ft, end / max | π_s | π_m | queue r | eff. mph |
|---|---|---|---|---|---|---|---|---|
| plain-s45 | 45 (held) | 0.021 | 0.59 / 0.76 | 2,341 / 4,938 | – | – | 0.131 | 26.2 |
| held-s45 | 45 (held) | 0.010 | 0.60 / 0.86 | 12,532 / 18,968 | 0.780 | 0.0072 | 0.133 | 27.1 |
| plain-free | 138.4 | 0.011 | 0.57 / 0.75 | 5,341 / 22,822 | – | – | 0.543 | 32.2 |
| held-free | 106.1 | 0.011 | 0.60 / 0.77 | 6,203 / 7,446 | 0.642 | 0.0051 | 0.436 | 32.6 |
| plain-free10 | 34.0 (falling) | 0.008 | 0.60 / 0.80 | 57,836 / 88,073 | – | – | 0.060 | 24.3 |
| held-free10 | 78.9 (flat) | 0.010 | 0.59 / 0.76 | 5,763 / 5,962 | 0.742 | 0.0059 | 0.155 | 29.4 |
| t-free (ν 4) | 93.3 (t scale) | 0.005 | 0.53 / 0.72 | 3,972 / 4,121 | – | – | 0.545 | 31.1 |
| held-t-free | 83.8 (t scale) | 0.001 | 0.54 / 0.73 | 4,576 / 5,100 | 0.651 | 0.0036 | 0.479 | 32.3 |
| prior-free | 55.7 | 0.057 | 0.59 / 0.77 | 13,146 / 63,338 | – | – | 0.323 | 28.4 |
| held-prior-free | 70.5 | 0.013 | 0.58 / 0.82 | 5,854 / 6,419 | 0.697 | 0.0081 | 0.207 | 31.0 |

σ every 10 iterations: plain-free 59 → 119 → 140 → … 138; held-free 59 → 112 → 116 → … 106;
plain-free10 12 → 19 → 25 → 33 → 40 → 41 → 38 → 37 → 36 → 35 (rose, then falling with its
widest step growing to 58,000–88,000 ft: E024's path); held-free10 12 → 23 → 42 → 63 → 76 → 81
→ 80 → 80 → 79 → 79 (flat).

**Held-out scores** (test, 216 trips; log-likelihood per observation over all pings — not
comparable between runs with and without held fixes, a repeat being a mass — and per **fresh**
ping, comparable; CRPS ft and 80% coverage at 60 / 300 / 600 / 900 s):

| run | test ll (all) | test ll fresh | val ll fresh | CRPS | coverage |
|---|---|---|---|---|---|
| plain-s45 | −7.155 | −7.183 | −7.171 | 371 / 820 / 1,155 / 1,316 | 0.72 / 0.72 / 0.73 / 0.74 |
| held-s45 | −6.527 | −7.287 | −7.276 | 423 / 856 / 1,184 / 1,339 | 0.71 / 0.71 / 0.72 / 0.73 |
| plain-free | −7.308 | −7.210 | −7.245 | 328 / 776 / 1,123 / 1,295 | 0.73 / 0.72 / 0.73 / 0.73 |
| held-free | −6.581 | −7.347 | −7.367 | 365 / 813 / 1,151 / 1,315 | 0.72 / 0.71 / 0.72 / 0.71 |
| plain-free10 | −6.975 | **−7.123** | **−7.114** | **322** / 776 / 1,125 / 1,300 | **0.77 / 0.75 / 0.76 / 0.76** |
| held-free10 | −6.522 | −7.280 | −7.262 | 385 / 825 / 1,164 / 1,331 | 0.71 / 0.70 / 0.72 / 0.72 |
| t-free | −7.229 | −7.173 | −7.211 | 324 / **774** / 1,126 / 1,301 | 0.74 / 0.73 / 0.73 / 0.73 |
| held-t-free | −6.500 | −7.259 | −7.291 | 323 / 776 / 1,128 / 1,309 | 0.72 / 0.71 / 0.72 / 0.72 |
| prior-free | −7.467 | −7.333 | −7.384 | 417 / 862 / 1,180 / 1,322 | 0.71 / 0.71 / 0.72 / 0.73 |
| held-prior-free | −6.576 | −7.338 | −7.429 | 386 / 835 / 1,174 / 1,337 | 0.70 / 0.70 / 0.71 / 0.71 |
| E019 (grid, every route, 552 trips) | −6.978 | | | 309 / 774 / 1,126 / 1,312 | 0.77–0.80 |

Monte Carlo sd of the likelihoods (3 bootstrap runs): 0.001–0.02. Paired CRPS differences
(ft, 95% bootstrap over test trips; `compare.txt` has all):

- held − plain, same σ treatment: s45 +52 / +36 / +29 / +23 (600 s interval excludes 0);
  free +37 / +37 / +28 / +20; free10 **+62 / +49 / +39 / +30** (60–600 s exclude 0). With t
  errors: held-t-free vs t-free about −1 / +2 / +2 / +8 (not paired-tested; within noise).
- t-free − plain-free: −5 [−10, −2] / −1 / +3 / +6 [+2, +10].
- prior-free − plain-free: **+89 / +86 / +57 / +27** (all exclude 0); held-prior − held: +20 to
  +23 (all but 60 s exclude 0).
- Against E023's baseline (= E019's recipe, the same trips and targets): plain-free +22 [+15,
  +30] / −8 / −19 [−36, −1] / −35 [−58, −13]; t-free +17 / −10 / −16 / −29 [−50, −8];
  plain-free10 +16 / −8 / −17 / −30. The best particle fits trained on 60 trips of this shape
  match or beat the grid model's all-route fit from 5 min on, and lose ~20 ft at 60 s.

**The data behind the held fixes** (`runs/repeats.txt`): 268 runs of repeats, a median 34 s
(10–90%: 30–126 s). The interval *ending* a run is slow (median 8 ft/s, 0.7% over 40 ft/s;
all intervals: median 15 ft/s, 17% over 40 ft/s), so the repeats are a standing or crawling
bus, not a fix frozen while the bus drove on. Fitted π_s 0.64–0.78 (a third of standing
intervals get a fresh fix), π_m 0.004–0.008.

## Conclusions
Against the hypotheses (written before the runs):

- **Wrong: the baselines didn't collapse in 100 iterations.** From σ 45 ft, σ free *rose* to
  138 ft (E024's high-σ basin); from σ 10 it rose to 41, then started falling (35 ft at 100,
  widest step 58,000 ft and growing): E024's degenerate path, just slower at N 200 and 60
  trips than at N 1,000 and 150. So this experiment can't say whether held fixes prevent the
  1 ft optimum, only that they stop the drift towards it here: held-free10 settled at 79 ft
  with bounded steps.
- **Held fixes are real but make forecasts worse.** The AVL repeats a standing bus's fix
  exactly (12% of pings; the model fits π_s ≈ 0.7, π_m < 0.01), and the held-fix fits are
  exact and well tested, but in every pairing they forecast worse (+20 to +60 ft CRPS, several
  intervals excluding 0) and have a worse fresh-ping likelihood (−0.07 to −0.16). With t errors
  they're neutral. Reading: the plain model treats each repeat as another observation of the
  position, which sharpens the filtered position of a standing bus; the held model only learns
  "still" from it, so its filtered position is as uncertain as one fresh fix at σ 80–110 ft.
  With σ this large (far above GPS error: σ is absorbing the dynamics' misfit, E027's
  diagnosis), the plain model's double counting happens to help. Not adopted.
- **Student-t errors (ν 4) help a little and cleanly:** the best or joint-best fresh-ping
  likelihood among the σ-45-start fits (−7.173 test vs plain −7.210), ε falls from 0.011 to
  0.005 (the backward jumps go to the t's tails, as hypothesised), slightly narrower step laws
  (q90 0.72 vs 0.75), CRPS within ±6 ft of plain (better at 60 s, worse at 900 s, both small).
- **A prior on σ at 30 ft hurts:** σ ends at 56 / 71 ft (the data pull against it), CRPS +27 to
  +89 ft, fresh likelihood −0.12. Pulling σ down is the wrong direction for forecasts; a prior
  or a fixed σ at a GPS-plausible value (E026's 45 ft too: plain-s45 is 40 ft worse at 60 s
  than plain-free) only constrains a σ that isn't GPS noise.
- **No observation variant controls the step spread:** the 90th percentile of σ_s stays
  0.72–0.86 and the widest-step tail 4,000–88,000 ft in every run; that is E027's persistent
  speed.
- **Likelihood and CRPS disagree on choosing fits:** plain-s45 has the second-best validation
  fresh likelihood (−7.171) but CRPS 40–50 ft worse at 60–300 s than plain-free / t-free; the
  degenerate-direction plain-free10 has the best validation likelihood (−7.114) *and* the best
  coverage, with CRPS like t-free's. On these runs, choosing by validation CRPS would pick
  t-free / plain-free10 / plain-free (within ~5 ft), by validation likelihood plain-free10 then
  plain-s45. Choose fits and starts on validation CRPS at the horizons that matter (as E019
  did), with likelihood as a secondary check.

**Recommendation:** keep the plain observation model with σ free (no floor or prior beyond the
1 ft clamp), optionally with Student-t errors (ν 4); don't hold σ at 45 ft (E026) or put a prior
on it; select starts by validation CRPS. Held fixes stay available (`--held-fixes`, off) for a
model whose σ is GPS-sized (e.g. with E027's persistent speed, σ should fall, and then repeats
matter more: worth re-testing on top of it). Next: E027's persistent speed with t errors; and a
longer σ-free run from σ 10 (200+ iterations) with and without held fixes to see whether the
held model's 79 ft is a fixed point and the plain one reaches 1 ft.
