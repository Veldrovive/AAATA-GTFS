# E012: Where do forecasts go wrong along the route?

- **Date:** 2026-10-27
- **Status:** done
- **Commit:** edd5a53
- **Data:** as E001–E011
- **Machine:** shared H100 (forecasting only)

## Question
E010: E009 forecasts minutes ahead better than segments + queue (B), with equal one-step
likelihood, and both lag the buses from origins with a timepoint ahead. Where along the
route (origin position), and for which targets (on the way vs at the end), does each
model lose accuracy, and where does B lose to E009?

## Setup
New: `scripts/score_fits.py` rebuilds each saved fit's held-out trips and forecasts
(through the new `model.runs.FitData`, also used by `plot_model_runs.py`) and splits the
scores by origin position (quarters of the route), timepoint ahead or not, and target
on the way or at the end. It prints CRPS, **mean** bias (forecast median − observed;
E010's table used the median of that error) and 80% coverage. Checked against
`fit_shape.py`: E009 `shp-4-55-best` reproduces its logged CRPS exactly (304 / 754 /
1,130 / 1,326).

```bash
CUDA_VISIBLE_DEVICES=6 uv run scripts/score_fits.py E009 E010 --device cuda:0 --out notebook/experiments/E012-forecast-breakdown/scores.json > notebook/experiments/E012-forecast-breakdown/scores.log
```

## Hypothesis
Written after seeing E009 `shp-4-55-best`'s breakdown, while checking the script: its
mean bias is −413 / −793 / −1,043 ft at 300 / 600 / 900 s (forecasts behind the buses)
and largest from origins in the first half of the route (−1,525 / −1,738 ft at 900 s).

- All four fitted models (E009, E010 A and B, both shapes) lag, growing with horizon:
  a drift (the model's buses are slower than the real ones over minutes), not a
  short-range effect.
- B loses to E009 mostly from origins in the first half of the route, which has most of
  the stops and timepoints.

## Results

Full tables in [scores.log](scores.log) (all groups, all horizons; [scores.json](scores.json)).
CRPS at 600 s (mean bias, ft), by where the forecast starts:

| origin | E009 `4-55` | B `4-55` | A `4-55` | E009 `4-06` | B `4-06` | A `4-06` |
|---|---|---|---|---|---|---|
| all | 1,130 (−793) | 1,376 (−332) | 1,394 (−304) | 1,065 (+91) | 1,110 (+91) | 1,168 (+304) |
| 0–25% of route | 1,269 (−971) | 1,316 (−1,120) | 1,205 (−180) | 1,279 (−188) | 1,323 (−286) | 1,345 (+80) |
| **25–50%** | **1,599 (−839)** | **2,537 (+1,179)** | 2,901 (−1,255) | **2,023 (+802)** | 2,078 (+1,081) | 2,215 (+1,136) |
| 50–75% | 1,190 (−1,089) | 1,280 (−748) | 1,189 (+141) | 840 (−230) | 901 (−370) | 954 (+147) |
| 75–100% | 82 | 82 | 89 | 174 | 193 | 212 |

At 900 s from 25–50% the CRPS is 2,240–4,060 ft in every model; from 75–100% the
bus has mostly arrived and every model is right.

Follow-up (same session, [quarters_by_hour.log](quarters_by_hour.log), from
`analysis/quarters_by_hour.py`): minutes each trip took per quarter of the route, by
departure time. **Rush-hour traffic, in opposite directions:**

| | 2nd quarter, off-peak | 2nd quarter, peak | 3rd quarter, off-peak | 3rd quarter, peak |
|---|---|---|---|---|
| `shp-4-55` (to Ypsilanti) | ~7–8 min | 10–18 min (15:00–16:20) | ~7–9 min | 12–19 min (15:15–18:30) |
| `shp-4-06` (to Ann Arbor) | ~7–9 min | 10–13 min (07:15–08:20), 15–16 min (10:40–11:20) | ~6–9 min | 10–15 min (07:15–08:20, 11:00) |

Mid-route timepoints rarely bind: buses arrive at them 30–220 s late (median); 1–33%
arrive early ([timepoints.log](timepoints.log)).

## Conclusions

- **Hypothesis 1 wrong:** the models don't all lag. On `shp-4-55` they lag; on
  `shp-4-06` they run ahead; and the sign changes along the route. It isn't a constant
  drift.
- **Hypothesis 2 right for `shp-4-55`:** B loses to E009 almost entirely from origins in
  the 2nd quarter (CRPS at 600 s 2,537 vs 1,599). On `shp-4-06` B is a little worse
  everywhere.
- **The 2nd and 3rd quarters are where traffic varies most from trip to trip**, with
  directional peaks (PM to Ypsilanti, AM to Ann Arbor). Crossing time doubles at the
  peak. No model has time of day or a per-trip pace, so long-horizon forecasts there
  are as good as the average trip. The bias in E010 ("lag from origins with a timepoint
  ahead") is this: the held-out trips' timing relative to the peaks, not holds.
- This is the deferred "per-trip slowdown factor / day-level effect" of
  bus-position-model.md. Hypothesis 5 (per-trip mean residual SD of 1.9 ft/s) looked
  small per interval but adds up to ~1,100 ft over 10 min: the size of these errors.
- **Next:** quantify how much of the long-horizon error is between trips (E013). A
  time-of-day effect or a per-trip pace inferred from the trip so far is a modelling
  change: discuss before building.
