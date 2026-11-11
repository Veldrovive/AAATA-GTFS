# E021: Decoupling the speed mean and variance in a group

- **Date:** 2026-11-09
- **Status:** done (2026-11-10), including the test-set confirmation
- **Commit:** (the commit of this entry; each run's log has its `code:` line)
- **Data:** as E019 (2026-10-25 19:16 to 2026-11-08 06:16 local; the cached trips,
  `--start 2026-10-25T19:00 --end 2026-11-08T06:20`). Validation days 2026-11-04 and 11-07.
- **Reference:** E019's `best.pt` (Adam step 200, CRPS 600 s 1,023 ft; L-BFGS added nothing).
- **Machine:** shared 8 × H100, GPU 2 (cap 20 GB) unless busy.

## Question
Should a group's speed distribution have a variance decoupled from its mean, and if so how?
Part A works out what the model couples and tests it against the data, with E019 fixed.
Part B fits the most promising decoupling options, warm-started from E019, and compares them
with the reference on the same fixed validation trips.

## Hypothesis (written before looking)
1. Per second, mean and variance aren't coupled by the parameterisation: a group has a free
   categorical over 0..3 cells (3 degrees of freedom), so variance can move at a fixed mean
   within the integer-lattice limits `[f(1-f), m(3-m)]`. **So the per-second mean/variance
   parameterisation is not the binding coupling**, and adding a dispersion parameter per
   group would change little by itself.
2. The real coupling is in time. Because per-second advances are independent, the spread of
   distance over a 30 s interval on the road is at most `sqrt(30 m(3-m))` cells (≤ 205 ft),
   and the only correlated part is the queue, whose entry is tied to the group's mean and
   whose exit is global. Elements give more. Therefore the model's one-step predictive
   spread should be about right on average (σ ≈ 30–47 ft and the queue have adapted to
   make it so) but **wrong by speed class**: too narrow on fast road segments and in
   long-horizon forecasts (no persistence), maybe too wide at slow speeds where halts are
   mostly iid.
3. Standardised one-step residuals are positively autocorrelated within a trip (speed
   persistence, ~0.1–0.2 at lag 1, cf. the 0.12 speed correlation noted before E001),
   and the model's forecast variance at 300–900 s is too small relative to realised error.
4. Of the options (Part B), I expect per-group queue exit to add little beyond one-step
   likelihood; a sticky fast/slow regime (×2 compute) to gain one-step and mid-horizon
   likelihood and calibration; a trip-level random speed effect (×C) to give the largest
   long-horizon calibration gain, with CRPS changes small because no point forecast
   information is added. A larger `max_advance` changes little.

## Setup
No production code changes. `prototype.py` (a `ForwardModel` subclass that runs the
production `_step` per speed class) and `test_prototype.py` (exactness against dense
`ReferenceChain`s, on small layouts). `e021lib.py` rebuilds E019's network, trips and split
with E019's own recipe (same cache file) and scores models per forecast and trip for paired
bootstrap over trips. `diagnostics.py` is Part A.

```bash
uv run pytest notebook/experiments/E021-speed-dispersion/test_prototype.py
```

### Part A: diagnostics
```bash
cd notebook/experiments/E021-speed-dispersion
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2 uv run diagnostics.py \
    --device cuda:0 --max-gpu-gb 20 --out runs/diagnostics > runs/diagnostics.log 2>&1
```

The first pass's PIT histogram piles up at low values, which I read as stationary buses being
observed almost exactly while σ is ~47 ft. So a second pass, `diagnostics2.py`, compares on
E019's validation sample the observed and predicted chance of standing still (position change
under 25 ft) and the mean and sd of the speed **given the bus moved at least 100 ft**
(the same conditioning on both sides), by predicted speed; and the spread calibration per group.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2 uv run diagnostics2.py \
    --device cuda:0 --max-gpu-gb 20 --records runs/diagnostics/one_step_records.npz \
    --out runs/diagnostics/conditional.json > runs/diagnostics2.log 2>&1
```

### Part B (specified after seeing Part A's first results, below; run from this commit)

Part A went against my hypothesis 2 (the spread given moving is too *wide*, not too
narrow; σ is ~47 ft while stationary buses repeat their position exactly; see Results).
So I added to the option list a second observation noise for stationary states
(`sigma2`, one parameter): if a single σ is the sink for what the movement can't
express, this frees it. Updated expectation, before any fit: `sigma2` and per-group
queue exit raise one-step log-likelihood with little change to forecasts (the movement
parameters are not touched much); the regime and trip-effect classes raise
long-horizon variance and calibration; a trip effect (a slowdown persisting through
the trip) should fix var_ratio best, at some cost in compute; a larger `max_advance`
changes little because the fitted variance is at 0.3 of what 3 cells already allow.

Fits are on **routes 4, 104, 22, 25, 28, 43** (the same subset for everything, not all 79
shapes, for compute; the reference is rescored on exactly the same trips), warm-started
from E019's `best.pt`: Adam on the new parameters alone (E019 frozen), then on everything
at lr 0.0125. `baseline` runs the second stage with no new parameters, so "more Adam on
this subset" is separated from what a variant adds. Iterates are chosen by CRPS at 600 s on
the *selection* half of the validation trips (odd positions); scores are reported on the
other half (*report*), which no choice looked at, bootstrapped over trips (paired).

```bash
cd notebook/experiments/E021-speed-dispersion
bash run_b.sh reference 2 9.5
bash run_b.sh baseline 2 9.5     # etc: group_exit sigma2 k5 regime2 trip3
uv run compare.py runs/reference runs/baseline runs/group_exit runs/sigma2 runs/k5 runs/regime2 runs/trip3 \
    --json runs/compare.json > runs/compare.log
```

How they ran: I started `reference`, `baseline` and `k5` with `run_lane.sh` as background
jobs (the agent sandbox refused to start them in tmux); the run was then paused for GPU space
(RESTART.md) and the coordinator reran `baseline`, `k5`, `group_exit`, `sigma2`, `regime2` and
`trip3` with `restart.sh` in tmux window `E021-resume`, GPU shared by two lanes at 9.5 GB each.
Their logs say `code: c5e75c1-dirty`: the only uncommitted changes were the rewritten
`runs/baseline.log` and `runs/k5.log` (tracked since the pause commit), not code; `reference`
ran from the clean commit c195af5. Comparisons and parameter checks (CPU):

```bash
uv run compare.py runs/reference runs/baseline runs/group_exit runs/sigma2 runs/k5 runs/regime2 runs/trip3 \
    --json runs/compare.json > runs/compare.log                 # report half, against the reference
uv run compare.py runs/baseline runs/group_exit runs/sigma2 runs/k5 runs/regime2 runs/trip3 \
    --json runs/compare_vs_baseline.json > runs/compare_vs_baseline.log   # against more Adam alone
uv run compare.py ... --half all --json runs/compare_all.json > runs/compare_all.log
uv run plausibility.py > runs/plausibility.log
```

### Test-set confirmation (decided after Part B; committed before running)
One check of the recommended option, per-group queue exit, on the held-out *test* trips of the
same 11 shapes (never used before), with the reference and the baseline:
`bash run_test.sh 1` (window `E021-test`; `score_test.py`, then `compare.py --half all`).
Expected: `group_exit` beats `baseline` on test log-likelihood (interval excluding 0, about
+0.04) and on CRPS at 60 s; at 300–900 s no difference it can resolve.

## Results

### Part A: what the model couples (E019 fixed)

**Per second the mean and variance are not tied.** Each group's advance is a free
categorical over 0–3 cells. Over the 2,337 groups, the fitted per-second variance is a median
0.28 of the most the mean allows (10th–90th percentile 0.21–0.56) and 3.6× the least, so the
optimum is nowhere near the lattice limits. A bigger `max_advance` or a dispersion parameter
per group therefore adds nothing the categorical can't already do (confirmed in Part B, `k5`).

**Over a ping interval it is the queue that makes the spread.** On a plain road (no elements),
the exact 30 s distance from a group's movement and queue has sd median 446 ft (10–90%:
248–556); independent per-second moves alone would give only 103 ft (87–153), at most ~205 ft
for any mean. The queue is the only correlated part, and its exit is global (mean 30 s), so the
spread at 30 s is set by each group's queue *entry*, which also sets its mean slowdown:
**that is the coupling** (one parameter per group for both the stopped share and the spread
it causes), plus a single σ.

**One-step predictive, 86,570 validation-day intervals (all 79 shapes):**
- Overall about calibrated in scale (standardised residual sd 1.05) but very heavy-tailed
  (kurtosis 37), and its *variance* is 1.3× the realised squared error: the spread is too
  wide in the middle of the distribution and too narrow in the tails.
- PIT has a deficit below 0.1 (6.4%) and a pile-up at 0.1–0.2 (14%): stationary buses repeat
  their position, so they fall on the predictive's "not moved" atom, which σ = 47 ft smears.
- By predicted speed, predicted variance of 30 s speed is 1.4–2.7× the observed above 10 mph
  (e.g. 20–25 mph: 200 vs 110 mph²); right at 5–10 mph; at < 5 mph too narrow (z sd 1.47:
  buses predicted queued leave sooner than a geometric 30 s queue says).
- **Given the bus moved ≥ 100 ft**, the speed sd is 8–11 mph observed against 12–17 mph
  predicted at predicted speeds over 10 mph (`diagnostics2`): the moving spread is too
  *wide*, not too narrow (hypothesis 2 was wrong). Standing still is under-predicted where the
  bus is slow: P(moved < 25 ft) 0.55 observed vs 0.28 predicted below 5 mph, 0.21 vs 0.11 at
  5–10 mph. Real movement is more all-or-nothing than the model's (queues entered anywhere,
  geometric 30 s exits, σ smearing the stops).
- Per group (208 with ≥ 100 intervals): realised / predicted variance median 0.89 (5–95%:
  0.11–1.67); 21% of groups below 0.67, 7% above 1.5; the ratio falls with speed (0.99 under
  5 mph, 0.76 at 25–30 mph).
- Standardised residuals of a trip's successive intervals are correlated: 0.11, 0.08, 0.10,
  0.07, 0.05, 0.04 at lags 1, 2, 3, 4, 6, 8 (30–240 s): persistence the chain doesn't have.
- At horizons, on E019's 500-trip validation sample (E019's numbers reproduced exactly:
  log-lik −7.0141, CRPS 325 / 823 / 1,023 / 998 ft), realised squared error / forecast variance
  is 0.84, 1.08, 1.24, 1.39 at 60 / 300 / 600 / 900 s: too wide at a minute, too narrow from
  5 minutes on, yet 80% coverage is 0.76–0.80 throughout (the heavy tails).

So: no per-second coupling to fix; at 30 s the spread is about right on average but the wrong
shape (too wide when moving, too little standing still); at 5–15 min it is too narrow
(persistence, cf. E013's between-trip error).

### Part B: options fitted (routes 4, 104, 22, 25, 28, 43; 11 shapes, 2,907 training trips)

Report half of the validation trips: 230 trips, 12,102 observations, never used to choose an
iterate. CRPS / median absolute error / bias in ft; coverage of the 80% interval.

| model | log-lik | CRPS 60 / 300 / 600 / 900 s | median abs. error | bias | coverage |
|---|---|---|---|---|---|
| E019 reference | −7.028 | 325 / 804 / 1,040 / 1,127 | 465 / 1,118 / 1,437 / 1,556 | +9 / +88 / +295 / +485 | 0.76 / 0.76 / 0.76 / 0.75 |
| baseline (150 more Adam steps) | −7.000 | 322 / 806 / 1,037 / 1,113 | 460 / 1,117 / 1,434 / 1,539 | −13 / −14 / +130 / +279 | 0.76 / 0.77 / 0.77 / 0.77 |
| **group_exit** (queue exit per group) | **−6.958** | **315 / 795 / 1,025 / 1,106** | 449 / 1,115 / 1,422 / 1,534 | −19 / +48 / +184 / +283 | 0.78 / 0.77 / 0.76 / 0.76 |
| sigma2 (σ for stationary states) | −6.992 | 322 / 805 / 1,037 / 1,114 | 460 / 1,118 / 1,436 / 1,545 | −13 / −16 / +96 / +225 | 0.77 / 0.77 / 0.77 / 0.77 |
| k5 (`max_advance` 5) | −6.995 | 322 / 805 / 1,036 / 1,113 | 460 / 1,117 / 1,434 / 1,539 | −13 / −15 / +127 / +277 | 0.76 / 0.77 / 0.77 / 0.77 |
| regime2 (sticky fast / slow, ×2–3 time) | −6.993 | 322 / 813 / 1,047 / 1,123 | 460 / 1,128 / 1,452 / 1,559 | −38 / −119 / −57 / +47 | 0.75 / 0.76 / 0.77 / 0.77 |
| trip3 (per-trip speed effect, untrained) | −7.012 | 323 / 796 / 1,027 / 1,101 | 462 / 1,107 / 1,427 / 1,526 | +2 / +47 / +217 / +382 | 0.76 / 0.77 / 0.77 / 0.77 |

Paired bootstrap over trips (2,000 resamples), difference and 95% interval. **Against the
baseline**, which separates what each option adds from simply training longer on these routes:

| model − baseline | log-lik | CRPS 60 s | 300 s | 600 s | 900 s |
|---|---|---|---|---|---|
| group_exit | **+0.042** [+0.029, +0.054] | **−6.8** [−10.2, −2.8] | −10.8 [−21.9, +0.8] | −11.3 [−31.6, +9.9] | −7.8 [−38.4, +23.1] |
| sigma2 | +0.008 [+0.004, +0.012] | −0.1 [−0.8, +0.7] | −0.3 [−3.9, +3.5] | +0.5 [−5.9, +7.2] | +0.7 [−7.6, +9.7] |
| k5 | +0.004 [+0.003, +0.006] | −0.2 [−0.4, −0.1] | −0.5 [−0.9, −0.1] | −0.3 [−1.0, +0.4] | −0.6 [−1.7, +0.3] |
| regime2 | +0.007 [+0.004, +0.010] | +0.3 [−0.7, +1.3] | +7.1 [+0.3, +13.9] | +10.2 [−5.0, +25.9] | +9.9 [−14.0, +34.4] |
| trip3 | −0.012 [−0.019, −0.004] | +0.6 [−0.9, +1.9] | −9.2 [−18.7, −0.1] | −9.8 [−29.9, +9.1] | −12.1 [−38.6, +13.3] |

Against the E019 reference (`runs/compare.log`): baseline +0.029 [+0.024, +0.034] log-lik,
CRPS −2.5 / +1.3 / −3.8 / −13.2 (only 60 s resolved); group_exit +0.071 [+0.054, +0.087],
CRPS −9.3 [−13.2, −5.0] / −9.5 [−21.0, +2.4] / −15.1 [−37.6, +6.9] / −21.0 [−58.3, +16.3],
coverage +0.018 at 60 s; trip3 +0.017 [+0.012, +0.022], CRPS −1.9 / −7.9 / −13.6 / −25.4
(intervals all just include 0 from 300 s on). On all 454 validation trips (`compare_all.log`)
the ordering is the same. Differences of 10–25 ft at 600–900 s are within the trip-to-trip
noise of this sample (intervals ±20–40 ft).

Parameters (`runs/plausibility.log`, `runs/<variant>.log`):
- **group_exit**: 442 groups moved (those these routes drive; the rest stay at the shared
  value, 33.3 s). Per-group mean queue 23 s median, 13–42 s (5–95%); deviations sd 0.40 on the
  logit scale (prior sd 0.7), range −1.8 to +1.2: shrinkage not binding. Long queues (> 45 s,
  18 groups) go with high entry (median 0.058/s), short ones (< 20 s, 150 groups) with low entry
  (0.009/s); correlation of log duration and log entry 0.33. Share of time queued: median 0.22
  (reference 0.26); moving speeds unchanged (median 29 mph); σ 38 ft (reference 47, baseline 39).
  Plausible: queues are short where they're rare (a car turning, a bus pulling in) and long
  where they're common (lights, congestion).
- **sigma2**: σ moving 62 ft, stationary 35 ft. Not near the few feet a repeated position
  would allow: a stationary bus's *modelled* place (the element's cell, or wherever it queued)
  is off its real place by tens of feet (buses wait 100–300 ft before OSM's light nodes), so
  splitting σ doesn't free the moving spread. Small likelihood gain, no forecast change.
- **k5**: P(4–5 cells) median 0.4%, at most 1.1%, over the groups; scores as the baseline's
  (as Part A predicted).
- **regime2**: a slow regime (tilt −0.47, i.e. ~0.6× moving speed, queue entry logit +0.37)
  23% of the time; mean durations 153 s fast / 46 s slow. Physically plausible, but forecasts
  from 300 s fall further behind (bias −207 ft at 300 s against the reference) and CRPS is no
  better. ~3× the time per Adam step (10,200 s for 160 steps vs 3,200 s for 150).
- **trip3**: Adam on the trip effect only made the selection half worse, so the chosen iterate
  is the *starting* one: E019's parameters untouched plus a per-trip tilt of ±0.3 with prior
  0.11 / 0.79 / 0.11. That alone gives +0.017 log-lik and the best 900 s CRPS against the
  reference, at 3× the cost; whether a fitted trip effect helps is not settled here.

### Test-set confirmation
Run 2026-11-10 20:49–21:46 on GPU 6 (overnight driver, commit `0aad6f7`; `runs/test.log`,
`runs/test/compare.log`), on all 1,119 test trips (57,484 observations) of the 11 shapes.

| | log-lik | CRPS 60 / 300 / 600 / 900 s | bias 600 s | coverage 60 / 600 s |
|---|---|---|---|---|
| reference (E019) | −6.9986 | 310 / 718 / 888 / 900 | +220 | 0.77 / 0.79 |
| baseline (150 more steps) | −6.9703 | 307 / 716 / 885 / 896 | +64 | 0.78 / 0.80 |
| group_exit | −6.9219 | 300 / 709 / 883 / 902 | +126 | 0.79 / 0.80 |

Against the reference (95% bootstrap over trips): baseline +0.028 [+0.026, +0.031] log-lik,
CRPS 60 s −3.0 ft [−3.5, −2.5]; group_exit +0.077 [+0.070, +0.083], CRPS 60 s −10.0 ft
[−11.2, −8.7], 300 s −8.6 [−12.9, −4.2], 600 s −4.4 [−14.2, +4.7], 900 s +1.4 [−14.0, +15.8].
So group_exit over baseline: about +0.049 log-lik and −7 ft CRPS at 60 s, −6.6 ft at 300 s
(differences of the paired estimates; not bootstrapped against each other). As expected:
the gain is in one-step likelihood and short horizons, none at 600–900 s. Its forecast
variance ratio at 900 s is 1.05 (reference 1.22, baseline 1.14): spread closer to right.

## Conclusions
1. **The current model doesn't tie the mean and variance of a group's per-second movement**
   (3 free probabilities; the fit uses a fraction of the variance range). What it ties is the
   *interval-scale* spread to the mean through the queue: one entry probability per group
   with a global exit sets both how often a bus stops and how long, so stop-and-go stretches
   and rare-short-stop stretches must share one stop length.
2. **In the data, the 30 s spread is about right in size but the wrong shape**: too wide when
   the bus moves, too little standing still where it is slow, heavy tails, and σ inflated to
   ~40–47 ft. At 5–15 min the forecast spread is too narrow (residual correlation 0.04–0.11 up
   to 4 min), though 80% coverage stays at 0.76–0.78.
3. **The decoupling worth building is the queue duration per group** (`queue_exit` per
   parameter group, shrunk to a shared value): +0.042 per observation over the same training
   without it, CRPS −7 ft at 60 s (resolved) and −11 ft at 300–600 s (not resolved), plausible
   values, no new state and no extra compute. Per-group dispersion of the advance, a larger
   `max_advance`, and a stationary σ give nothing; a two-regime chain triples the cost and
   doesn't help forecasts.
4. The long-horizon under-dispersion is between-trip / persistent (E013), and a per-trip
   effect is the option that addresses it (+0.017, best CRPS at 900 s, untrained); it costs ×C
   and needs its own fitted test, ideally together with time of day (P001), which explains
   part of the same variance.
5. Next: discuss with the user building per-group queue exit into `chain.py` / `forward.py` /
   `network_params.py` (a per-cell exit already flows through `_kernel`'s `queue_exit_cell`, so
   the forward change is small; `ReferenceChain.queue_by_cell` would take a per-segment exit),
   then refit all routes. Separately, a phase-type queue (short and long stops) and a fitted
   trip effect are the follow-ups if the shape mismatch in (2) matters for arrival prediction.
