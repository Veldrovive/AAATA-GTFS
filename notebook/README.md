# Lab notebook

Every experiment we run (by hand or by an agent) gets an entry here: what we expected,
exactly what ran, what came out, and what we concluded. This file is the summary: the
current state of our hypotheses, then one row per experiment. The details are in
`experiments/<id>-<name>/README.md`, with that experiment's logs and saved fits in its
`runs/` folder.

## How to record an experiment

1. **Before running:** create `experiments/E<NNN>-<short-name>/README.md` from the
   template below, with the question, the hypothesis (what you expect and why), and the
   exact commands. Add its row to the index here (status *planned*). **Commit** the code
   and the entry together, so the run's commit is exactly the code it ran.
2. **Run** from that clean commit. `scripts/fit_shape.py` prints the command, the
   commit (`-dirty` if the tree had changes: don't record such a run as reproducible)
   and the data range at the top of its log, and saves them in its `--out` file. Write
   logs and `--out` files to the experiment's `runs/` folder.
3. **After:** fill in the results and conclusions, update the index row and the
   hypotheses below, and commit (with `runs/`: logs and `.npz` fits are small).

To look at what runs learned, map them against each other and the pings:
`uv run scripts/plot_model_runs.py E009 E010 --serve` (segment speeds, element delays,
scores, and speed / time profiles along each route; see the script's `--help`).

To recover a run: check out its commit, use the same data (the entry gives the range;
pass it as `--start` / `--end`), and rerun its command. Splits are seeded (`--seed`), so
the same data gives the same held-out trips.

Entries E001–E009 were written up afterwards from the logs of the overnight runs of
2026-10-26/27 (before this notebook existed); their commits are the last commit before
each launch, and a few ran with uncommitted edits to `fit_shape.py` (noted).

### Template

```markdown
# E<NNN>: <title>

- **Date:** YYYY-MM-DD
- **Status:** planned | running | done | abandoned
- **Commit:** <hash> (the code that ran)
- **Data:** <first> to <last> (local), <n> trajectories; shapes ...
- **Machine:** ...

## Question
## Hypothesis
## Setup
(what changed since the last experiment and why; exact commands)
## Results
## Conclusions
(what we now believe, and what to try next)
```

## Current hypotheses (2026-11-09, after E019)

What we believe now, and the evidence (experiment ids). Revise this section after
every experiment.

1. **Buses alternate between moving freely and standing still**, within a segment and
   over a 30 s ping interval. A model whose only randomness is independent per-second
   advances can't produce that spread: it has to explain the spread with ~150–200 ft of
   observation noise (E001). A queued state with geometric durations explains it
   (σ ≈ 10 ft, calibrated intervals) and is the largest single gain (E002).
2. **Terminal layovers must be filtered out** before fitting, or they dominate the queue
   duration (E004).
3. **Drivers often don't hold at timepoints when early** (P(hold) 0–0.5 mid-route,
   about 1 at the first stop), so holds must be probabilistic (E005, E006).
4. **Lights are not where OSM puts them**: buses wait 100–300 ft upstream. With a
   per-segment queue, P(red) fits to about 0; approach zones don't change that (E003,
   E009).
5. **Speed has little memory** from one ping interval to the next (correlation 0.12),
   so a persistent speed state isn't needed yet (analysis behind E001–E002).
6. **The likelihood has several local optima.** Minibatch Adam before L-BFGS finds
   better ones than L-BFGS alone (E008); warm starts help nested models (E003).
7. **Held-out sets of ~8 trips are too small to rank models** on long-horizon forecasts
   (E006). We need weeks of data and a held-out split by day.

8. **Given a per-segment queue, stops, lights and holds add nothing to one-step
   (next-ping) likelihood but do improve forecasts minutes ahead** (E010). So rank
   models on both. Which element kind carries that gain is open.
9. **Without a queue, the segment speeds learned aren't physical**: all-or-nothing
   segments at top speed or near standstill (E010 A, and E001's collapsed segments).
10. **Long-horizon forecast error is mostly traffic that varies with time of day,
    mid-route** (E012): crossing times double in the rush hour, in opposite directions
    on the two shapes, and no model knows the time. The "lag from early origins" of
    E010 was this, not holds; mid-route timepoints rarely bind (buses are late).
11. **A trip's recent pace doesn't predict its next 10 minutes** (E013: using it makes
    forecasts worse). Between-trip differences are a third to a half of the error
    variance at 10 min. The candidate fix is exogenous: time of day per segment (plan P001; needs more data).
12. **More trips per shape don't improve the model** (E014): 2.3× the trips (three weekdays)
    gave the same parameters and, on the same 44–49 held-out trips, the same scores as
    E009 (within 0.02 per observation and 1–4% CRPS). The rush-hour slowdowns of E012
    repeat on every weekday (10-26 to 10-28), so they're traffic, not one day's incident.
13. **The recipe carries over to route 22 for prediction, but not always to a physical
    optimum** (E015): held out −6.84, calibrated forecasts with weekends pooled, yet σ 68 ft,
    an unused queue and top-speed segments, with lights holding the waits (as in E010
    without a queue). Starting values and warm starts matter for every new route, and for
    P002's network.
14. **Pooling every route moves stop waits where they belong** (E016, E017): with only
    routes 4 and 104, route 4's stop waits sat in the shared queue and the express 104
    inherited them (forecasts ~1,200 ft behind at 10 min). With all routes, waits only some
    routes make move to their stop rows (P(stop) 0.05 → 0.4), 104's bias halves (−594 ft)
    and long-horizon forecasts improve on every shape compared; but σ grows to ~30 ft and
    one-step likelihood falls. 104 is still behind: per-route terms remain to test.

15. **Forecast error plateaus long before likelihood does** (E019): by Adam step 200 CRPS at
    600 s stops improving and the rest of the fit moves mainly the overall pace (100–200 ft
    of bias at 10 min for 0.0007 per observation of likelihood). Train and validation stay
    within 0.02. With forecasts calibrated but wide, this reads as missing information
    in the model (time of day: E012, E013), not as an optimiser or data limit.
16. **Time of day is worth 6–9% of CRPS at 10 min** (E020): a network-wide daily speed curve gives
    most of it, per-stretch profiles shrunk to it a further 3%; points of interest add nothing.
    Offsets estimated by a Poisson GLM on pace forecast better than ones fitted through the
    likelihood. A day-level effect (a slow Wednesday) remains that time of day can't explain.
17. **The time-of-day gain holds forward in time** (E022): on three days after all the data,
    E019 forecasts as well as on its own test split, and E020's offsets keep about four
    fifths of their gain (−7.2% CRPS at 10 min). Weekend profiles are still thinly informed.
18. **Per-segment queue duration is a real but small gain** (E021, E023): on the whole network
    +0.02 per observation of likelihood and −3 ft CRPS at 60 s over training longer, with a
    better-calibrated spread; it doesn't move forecasts at 5–15 min. Time of day (E020, E022)
    is the bigger lever.

19. **In the particle model, a bus accelerates from standstill over several seconds** (E029): slower first
    steps after dwells, reds and queues (fitted ~2–3 ft/s²) explain part of what was dwell, red and queue
    time, help one-step likelihood and 1–5 min forecasts a little, and leave longer horizons alone. Early
    buses wait ~75 s at route 4's main timepoint, late ones barely stop: a timepoint effect, not a general
    one. **Particle fits on 60 trips vary between sampler seeds as much as between variants**: compare
    variants over ≥ 3 seeds.

The particle model (plan P003) builds hypotheses 1–4 and 6 into one continuous-position
model fitted by PGAS-SAEM. Its first experiment (E024, stopped after 2 of 8 starts) found a
degenerate optimum at σ → 0 (paths threading the pings, unbounded step tails) that wins on
likelihood but forecasts worse than E019 / E023: its likelihood can't choose its starts as is.
E028: TheRide's AVL repeats a standing bus's fix exactly (12% of pings), but modelling that
(held fixes) makes forecasts worse; σ isn't GPS noise but absorbs the dynamics' misfit; on 60
trips of `shp-4-55` (100 iterations, N 200) σ-free fits settled at 80–140 ft and matched E019's
CRPS from 5 min ahead (Student-t errors a little better on likelihood). E030 (σ held at 45 ft)
found time-of-day offsets in the particle model's speed law worth 5–8% of CRPS at 10–15 min, as
E020 did for the grid model (hypotheses 16, 17), while per-visit regimes and shrinkage don't stop
the step spreads widening; single SAEM chains differ by 0.27 per observation, so particle variants
need several chains. E027: a per-trip speed factor gains +0.04 per observation on one shape but
forecasts slow at 10–15 min; an AR(1) speed deviation can't be fitted by SAEM as is. Bootstrap
held-out likelihoods at N 1,000 are ~0.1 per observation low (use N ≥ 4,000).
**E031 (the keepers combined, routes 4 and 104 on the network, 150 trips per shape, 400
iterations): σ free collapses to 1 ft in every seed after all**, with Student-t errors,
acceleration and time-of-day offsets; the collapsed fits beat E026 (σ held at 45 ft) on test
likelihood and lose on CRPS on three of four shapes; the trip factor makes everything worse. So
on full-size fits σ must be held or bounded; which (and whether to choose iterates by CRPS) is a
decision pending with the user. Gaps in the pings (segment 44: the US-23 interchange) drive some
of the widest step laws.

## Plans

Work planned but not started, usually waiting on data or a decision:

- [P002: Segments shared between routes](plans/P002-shared-segments.md) (**next**, decided
  2026-11-03): a directed street network built from the GTFS shapes (nodes at even
  spacing, lights and stops; edges record their routes), parameters on edges and nodes
  with per-route stop behaviour, pooling every route that drives a stretch (E014). The
  base for modelling every route at once.
- [P001: Time of day in the model](plans/P001-time-of-day.md): per-segment rush-hour
  effects (E012–E013), on top of P002's network. Waits for 2–3+ weeks of data, split by day.
- [P003: The particle model against the grid model](plans/P003-particle-model.md) (written
  2026-11-12): a continuous-position model fitted by PGAS-SAEM (tasks/particle-model.md),
  with a queue position per light and holds at every stop. Next: fit it to route 4's shapes
  on E019's data and split and compare on the same test trips with E019 / E023.

## Experiments

Held-out log-likelihood is per observation (higher is better); CRPS in ft at 60 / 600 s
(lower is better). Trimmed and untrimmed held-out sets differ, so compare within one.

| id | date | question | result | status |
|---|---|---|---|---|
| [E001](experiments/E001-first-fits/README.md) | 10-26 | Does the original model fit real trips? | Fits, but σ 145–210 ft, coverage 0.55–0.70; route 4 held out −7.60 / −7.38 | done |
| [E002](experiments/E002-queued-state/README.md) | 10-27 | Does a queued state (stopped in traffic) help? | Yes, on all 5 shapes (+0.3 to +1.0 per observation); σ ≈ 10 ft. 4 cells/s instead of 3: worse optimum | done |
| [E003](experiments/E003-light-approach-zones/README.md) | 10-27 | Do queue zones before lights help? | Only warm-started, slightly (−6.83 vs −6.85); P(red) → 0 | done |
| [E004](experiments/E004-trim-terminals/README.md) | 10-27 | Do terminal layovers distort the fit? | Yes; trimming them is a filtering stage; the queue still lagged until soft holds | done |
| [E005](experiments/E005-soft-holds-and-crawl/README.md) | 10-27 | Probabilistic holds; crawling in queues? | Soft holds: big gain (−7.51 → −6.96 on `shp-25-52`); crawl: nothing | done |
| [E006](experiments/E006-splits-and-route-4/README.md) | 10-27 | Does queue + soft holds hold up across splits and on route 4? | Better held-out likelihood on all 10 splits; forecasts mixed on 25-trip shapes | done |
| [E007](experiments/E007-cell-size/README.md) | 10-27 | 12.5 ft cells instead of 25? | Worse likelihood, same forecasts; probably unconverged | done |
| [E008](experiments/E008-adam-then-lbfgs/README.md) | 10-27 | Minibatch Adam before L-BFGS? | Better optima (−6.80 vs −6.90 held out) | done |
| [E009](experiments/E009-route-4-best-recipe/README.md) | 10-27 | The best recipe on all of route 4 | `shp-4-55` −6.77, CRPS 304 / 1,130; `shp-4-06` −6.93, 323 / 1,065 | done |
| [E010](experiments/E010-segments-only/README.md) | 10-27 | A segments-only baseline: what do stops, lights and holds add? | Segments only: −7.46 / −7.58, σ ~200 ft, implausible speeds. Segments + queue: −6.762 / −6.929, the same as E009, but CRPS at 600 s 1,376 / 1,110 vs E009's 1,130 / 1,065 | done |
| [E011](experiments/E011-element-ablation/README.md) | 10-27 | Which of stops, holds and lights gives E009's long-horizon gain over segments + queue? Is the gap real? | | planned |
| [E012](experiments/E012-forecast-breakdown/README.md) | 10-27 | Where along the route do forecasts go wrong, and where does B lose to E009? | Mid-route (25–50% origins: CRPS 1,600–2,900 ft at 600 s). Rush-hour traffic doubles crossing times there, in opposite directions on the two shapes; no model knows the time | done |
| [E013](experiments/E013-between-trip-error/README.md) | 10-27 | How much of the long-horizon error is between trips; is a trip's pace so far informative? | Between trips: 34–47% of error variance at 600 s, 53–65% at 900 s. Recent pace makes forecasts worse (+3 to +15%): not the fix; time of day is the candidate | done |
| [E014](experiments/E014-three-weekdays/README.md) | 10-28 | The E009 recipe on three weekdays of route 4 (stop-closure detours kept): same parameters? Better than E009's on the same held-out trips? | Same model: on the same held-out trips, `shp-4-55` −6.758 vs E009's −6.767, CRPS 600 s 1,204 vs 1,170; `shp-4-06` −7.022 vs −7.044, 881 vs 886 | done |
| [E015](experiments/E015-route-22-all-days/README.md) | 11-02 | The E009 recipe on route 22 (`shp-22-04`), all days pooled, weekend included: does it carry over? | Predicts well: held out −6.839, CRPS 869 ft at 600 s (constant speed 1,969), calibrated. Parameters unphysical: σ 68 ft, queue unused, 6 segments at 51 mph, lights carry waits (another optimum?) | done |
| [E016](experiments/E016-washtenaw-network/README.md) | 11-03 | First fit with parameters shared through the street network (P002): routes 4 and 104 | Works (13 GB, ~6 h, not converged at 60 L-BFGS). Route 4 like its per-shape fits (held out −6.81 / −7.00, CRPS 600 s 1,210 / 1,135). Express 104 inherits route 4's pace: forecasts −1,200 ft behind at 600 s, coverage 0.59 | done |
| [E017](experiments/E017-all-routes-network/README.md) | 11-03 | All routes in one network: does more data move stop waits out of the shared queue and fix the express 104? | Yes, mostly: P(stop) on route 4 0.05 → 0.4; 104's bias at 600 s −1,203 → −594 ft, CRPS −21%; route 4 CRPS −4–6%. But σ 9.7 → 31.5 ft, held-out log-lik worse (−0.06 to −0.20). All 75 shapes: CRPS 600 s 954 vs constant speed 1,932. 12.5 h, not converged | done |
| [E018](experiments/E018-all-routes-two-weeks/README.md) | 11-08 | The E017 recipe on two weeks of data (10-25 to 11-08): same parameters and scores? | Stopped after Adam (−6.9636) to move to validation-driven stopping (E019) | abandoned |
| [E019](experiments/E019-all-routes-early-stopping/README.md) | 11-08 | Two weeks, all routes, Adam and L-BFGS stopped on validation-day forecast error: how far does each need to go? | Forecasts plateau by Adam step 200 of 1,100 while log-lik keeps rising; L-BFGS adds nothing. Test CRPS 600 s 972 ft vs constant speed 1,983, coverage 0.80, held out −7.007 | done |
| [E020](experiments/E020-time-of-day-offsets/README.md) | 11-09 | How much forecast error do time-of-day, day-type and location covariates recover, and how should they be added (regularized per-hour offsets, kernels, GLMs)? | On E019's validation trips: a global time-of-day curve (offline GLM) −6% / −8% CRPS at 600 / 900 s; adding per-stretch daily profiles shrunk to it (λ 1e4) −9% / −12% (paired vs the global curve −3%, interval excludes 0), log-lik −0.005; points of interest nothing, route terms ≤ 1%; speed vs queue no matter; end-to-end fits gain log-lik (+0.007) but only the global curve's CRPS. Test set (4,894 trips): −9.1% / −12.2% at 600 / 900 s, log-lik −0.0015 | done |
| [E021](experiments/E021-speed-dispersion/README.md) | 11-09 | Should a group's speed distribution have a variance decoupled from its mean, and how? | Per second they aren't tied; over 30 s the queue ties stop frequency and length (global exit). Spread right in size but wrong shape (too wide moving, too little standing still); too narrow at 5–15 min. On 6 routes, per-group queue exit: +0.042 log-lik over the same training, CRPS 60 s −7 ft; stationary σ, `max_advance` 5, two regimes: nothing Test (1,119 trips): group_exit +0.077 log-lik vs E019 (baseline +0.028), CRPS 60 s −10 ft (baseline −3), nothing at 600–900 s | done |
| [E022](experiments/E022-forward-in-time/README.md) | 11-10 | How well do E019 and E020's time-of-day offsets forecast days entirely after their data (11-08 to 11-10)? | E019 as good as on its test split (CRPS 600 s 958); E020's offsets −7.2% / −9.9% at 600 / 900 s (test split −9.1% / −12.2%), per-segment profiles −2.9% over the global curve (Sunday ~−1%) | done |
| [E023](experiments/E023-full-network-queue-exit/README.md) | 11-10 | Does E021's per-segment queue exit hold on all 79 shapes? | Yes, at half the six-route size: test (4,894 trips) +0.035 log-lik vs E019 (training longer +0.014), CRPS 60 s −5.4 ft (−2.7); nothing at 600–900 s; spread closer to right | done |
| [E024](experiments/E024-particle-start-dependence/README.md) | 11-12 | The particle model (P003) on route 4, E019's split: how do its fits depend on the start, sampler seed and settings? Against E019 / E023 on the same test trips? | Stopped after 2 of 8 starts (GPUs needed). Both low-σ starts reach a degenerate optimum, σ → 1 ft with unbounded step tails: test log-lik −6.86 (better than E019's −6.98) but CRPS +90 to +190 ft worse than E019 / E023 at 60–900 s. Validation likelihood would choose it | stopped |
| [E025](experiments/E025-particle-network-washtenaw/README.md) | 11-12 | Does the particle model fit routes 4 and 104 with parameters shared through the street network (P002), and how do its per-shape test scores compare with E019 / E023? | Stopped by the user after ~120 of 400 burn-in iterations of the first start (GPUs needed); nothing saved but the log. σ fell 58 → 6.6 ft from iteration 40 (low-σ collapse, as E024) while a few groups' step laws widened without bound (step cap doubled to 12,000 ft, 4× slower) | stopped |
| [E026](experiments/E026-particle-network-fixed-sigma/README.md) | 11-13 | E025 (routes 4 and 104 sharing the network) with σ held at 45 ft: does it stop the collapse, and how do per-shape forecasts compare with E019 / E023? | No σ collapse; `shp-4-55` within 1–3% of E019's CRPS with better coverage (0.79–0.84); other shapes 5–20% worse, route 104 runs behind. Step spreads still blow up (not caused by σ; diagnosed as missing persistent speed); one start NaN (log(0) bug, fixed in 64230b4) | done |
| [E028](experiments/E028-observation-model/README.md) | 11-14 | The particle model's observation model (`shp-4-55`, CPU): do held fixes (12% of pings repeat the last one exactly), Student-t errors or a prior on σ stop the σ → 0 collapse with σ free, and improve fresh-ping likelihood, CRPS and coverage against the current model and E019? | No collapse in 100 iterations from σ 45 (σ rose to 138 ft); from σ 10 plain drifts down (41 → 35 ft, steps widening), held fixes settle at 79 ft. Held fixes forecast worse (+20 to +60 ft CRPS); t errors (ν 4) slightly better fresh log-lik, same CRPS; a σ prior at 30 ft hurts (+27 to +89 ft). Best (plain / t, σ free): CRPS 322–328 / 774–776 / 1,123–1,126 / 1,295–1,301 vs E019 309 / 774 / 1,126 / 1,312; coverage 0.73–0.77. Choose fits by validation CRPS | done |
| [E029](experiments/E029-particle-stops-signals/README.md) | 11-14 | Particle model, literature-driven stop / signal parts on `shp-4-55` (E027's protocol): acceleration from standstill, early-aware dwells; against the plain model and E019 | Two sampler seeds of the *same* model differ by 0.33 log-lik / 28 ft CRPS 60 s, as much as any variant. Acceleration (fitted ~2–3 ft/s²) is the only consistent gain: +0.06 to +0.18 log-lik vs base of the same seed (one tie), CRPS 60 s −0 to −47 ft, nothing beyond 5 min; moves delay out of dwells / reds / queues, step-spread p90 0.74 → 0.67, tails unchanged. Early dwells: real at the main timepoint (early 63% stop ~75 s, late 3%), no score gain, worse with acceleration. Stop offsets not needed (AVL snaps to stops) | done |
| [E030](experiments/E030-particle-speed-law/README.md) | 11-14 | The particle model's speed law on `shp-4-55` (CPU, 60 trips, σ held at 45 ft): do regimes per segment visit, time-of-day offsets or empirical-Bayes shrinkage stop the step spreads widening, and do they forecast better? | None stops the widening (p90 of σ_s 0.73–0.83 in all; the worst tail is a signal pair the model jumps). Time-of-day offsets: CRPS 600 / 900 s −40 to −76 / −82 to −111 ft vs baseline in two chains (1,093 / 1,223 vs E019's 1,126 / 1,312); regimes fit rare crawls (P 0.05, ×0.3), EB shrinkage pools σ_s (ν0 → ∞): both within the chain's own spread (two seeds of baseline differ by 0.27 log-lik, ~30 ft CRPS) | done |
| [E027](experiments/E027-persistent-speed/README.md) | 11-13 | A persistent speed state in the particle model (per-trip factor, AR(1) deviation, both): does it stop the step-spread drift (simulated and `shp-4-55`, CPU) and improve likelihood, CRPS and coverage against plain and E019? | Simulated: yes (plain's σ_s 90% 0.75, variants 0.58–0.64, parameters recovered). Real: σ_s bulk lower but tails stay; trip factor +0.04 held-out ll but worse 600–900 s CRPS (slow bias); AR(1) fits worse (SAEM not at a likelihood maximum: the sampler mixes too slowly at ρ ≈ 0.998); coverage not improved. Bootstrap ll at N 1,000 ~0.1 low | done |
| [E031](experiments/E031-particle-network-combined/README.md) | 11-14 | The overnight keepers combined (acceleration, time-of-day offsets, Student-t errors; + per-trip speed factor on GPU 1), σ free, routes 4 and 104 sharing the network, three sampler seeds chosen on validation: better than E026 on the same test trips? | No: σ collapsed to 1 ft in every seed (as E024/E025), Student-t notwithstanding. Combined: test log-lik +0.10 to +0.70 over E026 rescored, CRPS worse on 3 of 4 shapes (`shp-4-55` +65–71 ft); trip factor worse everywhere (slow bias). Validation CRPS chose seed 2, log-lik seed 0 (near ties; ~30–60 ft seed noise). Parts physical (accel ~2.5 ft/s², ~15% tod range). Segment 44 = ping hole on the US-23 interchange. Decision needed: hold / floor σ | done |
