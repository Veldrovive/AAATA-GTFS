# E020: How much forecast error do time-of-day and location covariates recover?

- **Date:** 2026-11-09
- **Status:** paused 2026-11-09 for GPU space; see RESTART.md
- **Commit:** each stage's commit is recorded in its log (`code:` line) and below.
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

## Results

## Conclusions
