# E013: How much of the long-horizon error is between trips?

- **Date:** 2026-10-27
- **Status:** planned
- **Commit:** (the commit that adds this entry)
- **Data:** as E001–E012
- **Machine:** shared H100 (forecasting only)

## Question
E012: long-horizon forecast errors concentrate mid-route, where rush-hour traffic
doubles crossing times, and no model knows the time of day. How much of the error is a
per-trip effect (a slow or fast trip), which a time-of-day term or a per-trip pace
could remove, and is a trip's pace so far informative about the next 5–15 minutes?

## Setup
Analysis only, on E009 `best` and E010 B (segments + queue), both shapes:
[analysis/between_trips.py](analysis/between_trips.py) (uses `score_fits.held_out_errors`,
which now also returns each forecast's origin). On held-out forecasts whose target is on
the way:

1. Variance of the forecast-median error split into between trips and within.
2. An oracle bound: mean |error| with each trip's own mean error removed.
3. A pace test without changing the model: the model's expected-time profile gives a
   point forecast T⁻¹(T(y0) + h); with the pace over the trip's last 10 min (relative to
   T), shrunk halfway to 1, the paced forecast is T⁻¹(T(y0) + r h). Compare mean
   |error|, origins with ≥ 5 min of history.

```bash
CUDA_VISIBLE_DEVICES=6 uv run python notebook/experiments/E013-between-trip-error/analysis/between_trips.py --device cuda:0 E009 E010 > notebook/experiments/E013-between-trip-error/between_trips.log
```

## Hypothesis
- **H1:** at 600 s, at least half the error variance is between trips.
- **H2:** removing each trip's mean error (oracle) cuts mean |error| at 600 s by ≥ 30%.
- **H3:** the pace so far is informative: the paced expected-time forecast beats the
  plain one by ≥ 10% at 600 s.

## Results
(to fill in)

## Conclusions
(to fill in)
