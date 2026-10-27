# E012: Where do forecasts go wrong along the route?

- **Date:** 2026-10-27
- **Status:** planned
- **Commit:** (the commit that adds this entry)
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
(to fill in)

## Conclusions
(to fill in)
