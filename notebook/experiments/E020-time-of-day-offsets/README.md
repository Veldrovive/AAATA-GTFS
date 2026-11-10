# E020: How much forecast error do time-of-day and location covariates recover?

- **Date:** 2026-11-09
- **Status:** done (2026-11-10), including the single test-set confirmation. Paused once on 11-09
  for GPU space (`RESTART.md`).
- **Commit:** each run's log has its `code:` line: reference scoring 261c098, ladder da2ba8f /
  5b8218c, modes and end-to-end fits 0386ea9 / df89190 (the latter only adds an assert).
- **Machine:** GPU 1 (11-09), GPU 0 (11-10), one job at a time, 20 GB cap.
- **Data:** as E019: `--start 2026-10-25T19:00 --end 2026-11-08T06:20`, read-only from
  `/scratch4/home/adempst/projects/AAATA-GTFS/data`. Parameters: E019's `runs/net/best.pt`
  (Adam step 200), trained without validation days 20261104 (Wed) and 20261107 (Sat).
- **Machine:** shared 8 × H100 machine, a free GPU (GPU 1 when idle), capped at 20 GB.

## Question
Bus speed in the model is a per-network-group distribution over cells advanced per
second, with no idea of time of day, day type or surroundings (plan P001, E012, E013).
Quantify how much forecast accuracy could be recovered by adding explanatory variables
that offset each group's speed distribution, and compare ways of adding them:

1. **Regularized per-hour offsets** (with day type if useful), shrunk and smoothed across
   hours and shared across groups. Primary question: how much can be recovered, and how
   it depends on the regularization strength and sharing.
2. **Kernel methods:** offsets as a kernel-weighted function of proximity to known points
   of interest (universities, hospitals, schools, downtown, major junctions), and spatial
   smoothing, interacting with time.
3. **GLM fits** capturing more detail in the time-speed relationship: splines or
   harmonics of time of day, day-type interactions, per-group or corridor shrinkage,
   fitted to observed ping-to-ping speeds or crossing times.

Compare all options on the same fixed validation trips (E019's `Validator` sample:
533 trips on 20261104 and 20261107), at 60, 300, 600 and 900 s: CRPS, median absolute
error, bias and 80% coverage, plus validation log-likelihood, against E019 and constant
speed, with bootstrap (over trips) uncertainty on the differences. Note any
time-of-day effect the model's structure can't use. Do not touch the test set except
for one final confirmation of the recommended option, if at all.

## Hypothesis (before seeing results)
- The ceiling from correcting forecasts by hour × day type × route, ignoring noise, is a
  10–20% CRPS reduction at 600–900 s and small at 60 s (E012: rush-hour slowdowns are
  large but localised in time and space).
- Most of the recoverable part is weekday peak hours on the Washtenaw-like corridors; a
  single global hour-of-day curve captures a third to a half of it.
- A per-group × hour offset needs heavy shrinkage with two weeks of data; unshrunk it
  overfits and hurts. Partial pooling (route/corridor or geography + group deviations) wins.
- Offsets on queue entry help more than offsets on free-flow speed: E012 suggested rush-hour
  loss is standing time, not slower driving.
- Point-of-interest kernels add little beyond corridor × hour; day-type interaction matters
  only for weekday vs weekend (Saturday is too thin to tell).
- A cheap offline GLM gets most of what a real end-to-end refit of the offsets would.
- Some of the time-of-day pattern (terminal lateness and the schedule hold logic, heavy
  dwell times) can't be absorbed by a speed or queue offset and would show as what's left.

## Setup
Prototype only, under this experiment; production code unchanged (`forward.py`,
`chain.py`, `network_params.py`, `fit_network.py` untouched):
- `tv_forward.py`: `TimeVaryingForward`, a subclass of `ForwardModel` whose movement and
  queue entry vary per trip per second through `Offsets` tables (15-minute bins × day type ×
  group). Checked equal to `ForwardModel` at zero offsets (log-likelihood within 1e-13).
- `e020_common.py`: rebuilds E019's data exactly (trip cache, trim, split), scores
  forecasts per trip (horizons 60/300/600/900 s) and bootstraps.

### Stage 1: reference and ceiling
```bash
CUDA_VISIBLE_DEVICES=<gpu> uv run python notebook/experiments/E020-time-of-day-offsets/score_reference.py cuda:0
uv run python notebook/experiments/E020-time-of-day-offsets/ceiling.py
```
Scores E019 on the 533 sample (reproducing its log), all 2,016 validation trips and a
training sample of 1,200 trips, saving each forecast's scores and quantiles. The ceiling
analysis (`ceiling.py`) fits a bias correction per structure (hour × day type; × route;
× position …) to the forecast errors of a *training* sample and applies it to validation
days, shifting each forecast's quantiles, against an in-sample "oracle" that fits the
validation trips themselves (the most any correction with this structure could do).

### Stage 2: offline GLM offsets, scored through the chain
```bash
CUDA_VISIBLE_DEVICES=<gpu> uv run python notebook/experiments/E020-time-of-day-offsets/run_options.py cuda:0 ladder
```
`glm_offsets.py` builds per (group, 15-min bin, day type) tables of training time and
distance (each ping interval's time spread over the groups it covered), and fits a
penalised Poisson GLM (`log E[time] = log dist + a_g + eta`, components global / route /
group × time basis, or a kernel of POIs or a spatial RBF grid × time basis). `eta` centred
per group is the group's relative pace by time, turned into `Offsets` that change the
group's moving speed (mode `tilt`), queue entry (`queue`) or both (`half`), with a damping
factor κ, and scored as the reference is. Choices of options, λ and modes are made on the
533 validation trips.

### Stage 2b: modes and damping on the best structures
After reading the 21-option ladder (`runs/ladder.log`, `runs/ladder_resume.log`) the options
carried forward, chosen as structures whose gain holds across neighbouring λ and whose
log-likelihood cost stays small, are: `global_fourier3` (the simplest), `route_group_1e4`,
`route_group_1e3` and `spline_route_group`. Each is scored with `--mode queue`, `--mode half`, and
(all but the spline) `--mode tilt --kappa 0.7`, on the same 533 trips. λ 1e2 is dropped: its CRPS is
best but its log pace offsets reach ±2.8, which is not a speed effect.

### Stage 3: end-to-end fits
`fit_offsets.py` learns offsets through the chain's likelihood, E019's parameters frozen, Adam on
training trips (no validation days, no test set), from zero, stopped on validation CRPS at 600 s.
Fits: `net` (global + route × hour + group × Fourier, tilt and queue, λ global 1, route and group
5,000; chosen by approximately matching the curvature of the Poisson GLM, whose penalty is in
seconds of exposure), 300 steps, and `global` (the global curve only, tilt and queue), 150 steps.
Both log to Weights & Biases as `E020-net` and `E020-global`.

```bash
tmux new-window -t AAATA: -n E020-driver 'bash notebook/experiments/E020-time-of-day-offsets/drive_stage3.sh 0; exec bash'
```

### Stage 4 (to run): the test-set confirmation
```bash
tmux new-window -t AAATA: -n E020-test 'bash notebook/experiments/E020-time-of-day-offsets/drive_test.sh <free GPU>; exec bash'
```
Scores E019 and the recommended option (below) on every test trip once, then `paired.py --test`.

## Results
All on E019's 533 validation trips (335 Wednesday, 198 Saturday), reproducing E019's logged
validation scores exactly (CRPS 325 / 823 / 1,023 / 998 ft, log-lik -7.0141). |e| is the mean
absolute error of the forecast median, bias is median − observed (positive: forecast ahead),
cov is the 80% interval's coverage. Logs: `runs/score_reference.log`, `runs/ladder.log`,
`runs/ladder_resume.log`, `runs/modes.log`, `runs/fit_net.log`, `runs/fit_global.log`,
`runs/ceiling.log`, `runs/paired.log`.

### Diagnosis of E019's validation errors (`runs/ceiling.log`)
- **Hour of day dominates.** Weekday forecasts run far ahead in the PM peak (bias at 900 s:
  +1,351 ft at 15:00, +2,421 at 16:00, +1,816 at 17:00; CRPS at 900 s ~2,000 ft at 16:00 vs
  ~700–900 midday) and behind in the evening (−1,218 ft at 20:00, −1,519 at 21:00, −1,398 at
  23:00). The morning peak is milder (−540 ft at 07:00, +329 at 08:00).
- **Day type:** bias at 600 s +140 ft on Wednesday, −217 ft on Saturday.
- **Position:** CRPS at 600 s 1,531 ft from origins in the first quarter of a route, 1,288 / 774 /
  134 in the next three (the end is near). Routes 5, 6 run behind (−240 to −350 ft at 600 s),
  4 and 67 ahead (+200 to +250).
- **Post-hoc corrections of the forecasts are a poor ceiling.** Shifting or rescaling each forecast's
  quantiles by a per-cell correction fitted to a training sample's forecast errors recovers ≤ 2%
  CRPS for any structure; even the in-sample "oracle" for hour × day recovers only 4.8% / 6.2% at
  600 / 900 s, less than a real offset in the chain does (below). An offset changes the speed of
  every second of the forecast at the right place and time, which a single shift per forecast
  can't. Finer oracles (hour × day × route × position: 30–36%) are overfitted to small cells.

### Options against E019 (selection of rows; all 33 in `runs/paired.log`)
CRPS / |e| / bias / cov at 60, 300, 600, 900 s, and validation log-likelihood per observation.

| option | 60 s | 300 s | 600 s | 900 s | log-lik |
|---|---|---|---|---|---|
| E019 reference | 325 / 461 / −5 / .76 | 823 / 1144 / −39 / .77 | 1023 / 1421 / +4 / .78 | 998 / 1385 / +109 / .80 | −7.0141 |
| constant speed | 675 / 675 / −5 / – | 1698 / 1698 / −197 / – | 2016 / 2016 / −373 / – | 1881 / 1881 / −449 / – | – |
| global Fourier-3 × day (tilt) | 322 / 457 / 12 / .78 | 795 / 1105 / 40 / .79 | 960 / 1332 / 116 / .80 | 919 / 1274 / 232 / .82 | −7.0241 |
| + route × hour λ1e4 | 322 / 457 / 11 / .78 | 791 / 1100 / 36 / .79 | 953 / 1321 / 110 / .81 | 908 / 1258 / 224 / .82 | −7.0230 |
| + group × Fourier-2 λ1e4 | 320 / 455 / 9 / .78 | 783 / 1087 / 36 / .80 | 941 / 1309 / 116 / .81 | 895 / 1246 / 243 / .83 | −7.0205 |
| **+ route + group λ1e4, half (recommended)** | 320 / 454 / 8 / .79 | 779 / 1081 / 31 / .80 | 932 / 1295 / 107 / .82 | 882 / 1227 / 229 / .83 | −7.0186 |
| + route + group λ1e3, half | 318 / 451 / 6 / .79 | 766 / 1060 / 32 / .81 | 910 / 1264 / 107 / .83 | 858 / 1194 / 234 / .84 | −7.0244 |
| + route + group λ1e2 (tilt; offsets ±2.8 in log pace) | 318 / 451 / 7 / .78 | 762 / 1056 / 32 / .81 | 902 / 1252 / 106 / .83 | 848 / 1178 / 233 / .84 | −7.0565 |
| + POIs × Fourier-3 λ1e4 | 322 / 458 / 11 / .78 | 794 / 1103 / 37 / .79 | 957 / 1330 / 112 / .81 | 916 / 1274 / 230 / .82 | −7.0238 |
| + RBF grid × Fourier-3 λ1e4 | 322 / 457 / 10 / .78 | 787 / 1094 / 37 / .80 | 944 / 1310 / 110 / .81 | 902 / 1251 / 225 / .82 | −7.0278 |
| route + group splines λ1e4 (no global) | 321 / 456 / 5 / .77 | 796 / 1107 / 12 / .79 | 965 / 1341 / 82 / .80 | 921 / 1275 / 199 / .82 | −7.0119 |
| end-to-end fit `net` (step 250 of 300) | 322 / 457 / 3 / .77 | 794 / 1102 / 1 / .79 | 953 / 1321 / 53 / .80 | 907 / 1254 / 163 / .82 | −7.0075 |
| end-to-end fit `global` (step 100 of 150) | 323 / 458 / −1 / .77 | 801 / 1111 / −17 / .79 | 966 / 1340 / 23 / .80 | 917 / 1273 / 128 / .82 | −7.0105 |

Paired bootstrap over trips (2,000 draws), CRPS change in % with 95% interval:

| option | vs E019 600 s | vs E019 900 s | vs global curve 600 s | vs global curve 900 s | Δ log-lik vs E019 |
|---|---|---|---|---|---|
| global Fourier-3 (tilt) | −6.2 (−7.9, −4.5) | −7.9 (−10.5, −5.3) | – | – | −0.0100 (−0.016, −0.004) |
| global hourly / spline / 3 day types | −6.0 / −6.1 / −5.8 | −7.8 / −7.8 / −7.3 | +0.2 / +0.1 / +0.4 (all n.s.) | | ≈ −0.010 |
| + route × hour λ1e3 / 1e4 / 1e5 | −7.2 / −6.9 / −6.3 | −9.5 / −9.0 / −8.1 | −1.1 / −0.8 / −0.1 (n.s.) | −1.8 / −1.2 / −0.2 (n.s.) | −0.015 / −0.009 / −0.010 |
| + group λ1e2 / 1e3 / 1e4 / 1e5 | −11.5 / −10.6 / −8.1 / −6.5 | −14.6 / −13.2 / −10.3 / −8.3 | −5.7 / −4.7 / −2.0 / −0.3 | −7.3 / −5.7 / −2.5 / −0.4 | −0.042 / −0.019 / −0.006 / −0.009 |
| + route + group λ1e4, tilt / half / queue | −8.9 / −9.0 / −9.0 | −11.5 / −11.6 / −11.6 | −2.9 / −3.0 (−4.0, −1.9) / −3.0 | −3.9 / −3.9 (−5.6, −2.3) / −4.0 | −0.0056 / −0.0045 (−0.010, +0.001) / −0.0060 |
| + route + group λ1e4, tilt κ 0.7 | −7.0 | −8.9 | −0.9 (−1.8, +0.1) | −1.1 | +0.0009 (−0.004, +0.005) |
| + route + group λ1e3, tilt / half / queue | −11.1 | −13.9 / −14.0 / −14.0 | −5.2 (−6.9, −3.6) | −6.5 / −6.6 / −6.6 | −0.018 / −0.010 / −0.011 |
| + POIs λ1e2 / 1e3 / 1e4 | −6.4 / −6.5 / −6.4 | −8.0 / −8.1 / −8.1 | −0.2 / −0.3 / −0.3 (n.s.) | −0.1 / −0.2 / −0.2 (n.s.) | −0.015 / −0.012 / −0.010 |
| + RBF λ1e2 / 1e3 / 1e4 | −7.6 / −7.9 / −7.8 | −9.2 / −9.6 / −9.5 | −1.5 / −1.8 / −1.7 | −1.4 / −1.8 / −1.8 | −0.033 / −0.025 / −0.014 |
| route + group splines (no global) | −5.7 | −7.7 | +0.6 (n.s.) | +0.3 (n.s.) | +0.0022 (−0.002, +0.006) |
| end-to-end `net` | −6.8 (−9.0, −4.7) | −9.1 (−12.4, −5.7) | −0.7 (−2.1, +0.6) | −1.3 (−3.5, +0.9) | +0.0066 (+0.003, +0.010) |
| end-to-end `global` | −5.6 | −8.1 | +0.6 (n.s.) | −0.2 (n.s.) | +0.0036 (+0.000, +0.007) |

Gains at 60 s are 1–2% for every option; at 300 s 3–7%.

**By day:** every option helps more on Wednesday than Saturday. Recommended option: Wednesday
−10.6% / −14.3% at 600 / 900 s, Saturday −6.5% / −7.2% (wider intervals; one Saturday in training
besides 10-31). The global curve: Wednesday −6.2 / −8.5, Saturday −6.1 / −7.0.

**Modes and damping:** where a slowdown goes (all to speed `tilt`, all to queue entry `queue`, or
half each `half`) makes no difference to forecasts (within 0.1%), but `half` costs the least
log-likelihood. Damping the offsets (κ 0.7) recovers log-likelihood and gives up a third of the CRPS
gain.

**End-to-end fits** (offsets learned through the chain's likelihood, E019 frozen; W&B
[E020-net](https://forge.coreweave.com/wandb/veldrovive/aaata-gtfs/runs/lk1s4sxk),
[E020-global](https://forge.coreweave.com/wandb/veldrovive/aaata-gtfs/runs/3q91d8ax)) are the only
options that improve validation log-likelihood clearly (+0.0066 for `net`), but their forecast gains
are those of the GLM's global curve, not of its group terms. Neither had converged (still rising
log-likelihood at its step budget; CRPS flat after ~150 steps).

**Bias:** every offset option moves forecasts ahead (bias at 600 s ~ +105 ft against E019's +4).
E019's near-zero overall bias was Wednesday's +140 ft and Saturday's −217 ft cancelling; the offsets
fix Saturday's and leave Wednesday's, which looks like that day running slower than the training
weekdays (a day effect, not time of day).

### Test-set confirmation (stage 4)
Run 2026-11-10 on GPU 0 from commit `981bcff` (`drive_test.sh 0`; `runs/test_confirm.log`,
`runs/paired_test.log`): the recommended option only, `glob+route(1e4)+group λ1e4 [half κ1]`,
against E019 on all 4,894 held-out test trips of the 79 shapes.

| | CRPS 60 / 300 / 600 / 900 s | bias 600 / 900 s | 80% coverage 600 / 900 s | log-lik |
|---|---|---|---|---|
| E019 reference | 316 / 777 / 972 / 950 | +41 / +150 | 0.80 / 0.81 | −7.0075 |
| recommended | 311 / 735 / 884 / 835 | +17 / +116 | 0.83 / 0.84 | −7.0090 |

Paired change in CRPS (95% bootstrap interval over trips): 60 s −1.4% (−1.6, −1.3); 300 s
−5.5% (−5.8, −5.1); **600 s −9.1% (−9.8, −8.4); 900 s −12.2% (−13.1, −11.2)**; log-likelihood
−0.0015 per observation (−0.0033, +0.0002). The validation-day gains (−9.0% / −11.6%) hold on
the test set, on far more trips; coverage rises a little above 0.80 (slightly too wide).

## Conclusions
- **About 6% of CRPS at 600 s and 8% at 900 s comes from one network-wide time-of-day curve**
  (weekday vs weekend × time of day, 30–50 parameters), 0.5–1% at 60 s. The shape of the curve
  (hourly bins, Fourier, splines) and splitting Saturday from Sunday make no difference.
- **Letting each stretch of road have its own daily profile, shrunk to the global curve, adds a
  real further 3% (λ 1e4) to 5% (λ 1e3) at 600 s**, consistent across neighbouring λ, and paired
  against the global curve its interval excludes zero. In all, 9% (−11.6% at 900 s) at a small
  log-likelihood cost (−0.0045, interval including zero) for λ 1e4; 11% (−14% at 900 s) at −0.010 for
  λ 1e3. Looser shrinkage keeps lowering CRPS but the offsets become implausible (λ 1e2: ±2.8 in log
  pace, −0.042 log-likelihood), so the CRPS optimum is partly fitting validation-day noise through
  the selection; the gains on the test set are the check.
- **Route-level time profiles add little (≤ 1%, not significant) beyond the global curve; points of
  interest add nothing; a spatial RBF grid adds ~1.7%** but costs log-likelihood. (The 14 POIs
  were hand-listed coordinates, not OSM: Blake TC / downtown Ann Arbor, UM central campus, UM
  hospital, UM north campus, Michigan Stadium, Briarwood Mall, Arborland, St Joseph Mercy,
  Ypsilanti Transit Center, EMU, WCC, Pioneer HS, Huron HS, Carpenter Rd Meijer; each within 460 m
  of a network group; Gaussian kernels of 500 m, plus stop and signal density per group.) Proximity to
  campuses, hospitals and schools isn't what distinguishes stretches; the stretch itself is.
- **Where the slowdown goes (speed or queue) doesn't matter for forecasts**; splitting it (`half`)
  is kindest to the likelihood. So the structural choice can be made on interpretability.
- **The cheap offline GLM did better on forecasts than fitting offsets through the likelihood**
  (which gains log-likelihood but optimises one-step prediction): a GLM on pace by stretch and time
  is the better estimator for long-horizon forecasts, and much cheaper (1–2 min CPU against 2 h GPU).
- **Hypotheses:** the gain is smaller than the 10–20% ceiling guessed, though the hour pattern is as
  E012 described. A global curve gives about two thirds of it, more than the third to a half guessed.
  Shrinkage matters as expected. Queue vs speed: no difference, contrary to the hypothesis. POIs add
  nothing, as expected. The GLM beat the end-to-end fit, more than expected.
- **What the structure can't use:** the day-level effect (Wednesday slower than training weekdays:
  E019's bias +140 ft at 600 s on Wednesday, which the offsets don't remove); the large between-trip error at a given hour (E013)
  remains; terminal and timepoint behaviour wasn't examined.
- **Recommended to build (to discuss with the user):** time-of-day offsets on each network group's
  movement and queue entry, `global(time × weekday/weekend) + group(Fourier-2 × weekday/weekend)`
  (route term optional), estimated by the offline Poisson GLM on pace with λ about 1e4 and applied
  half to speed and half to queue entry, as a table (15-min bins) the chain reads per second.
  Before adopting: the test-set confirmation (`drive_test.sh`), and a check with more weeks of data
  of whether λ 1e3's extra gain holds.
