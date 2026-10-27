# E013: How much of the long-horizon error is between trips?

- **Date:** 2026-10-27
- **Status:** done
- **Commit:** 2aa0e5e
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

[between_trips.log](between_trips.log). Held-out forecasts with the target on the way
(20 held-out trips per shape):

| | between-trip share of variance, 300 / 600 / 900 s | oracle change in mean \|error\|, 300 / 600 / 900 s | pace so far vs plain, 300 / 600 / 900 s |
|---|---|---|---|
| E009 `shp-4-55` | 23% / 47% / 65% | −12% / −28% / −44% | +5% / +7% / −1% |
| E009 `shp-4-06` | 19% / 36% / 55% | −3% / −10% / −25% | +3% / +10% / +13% |
| B `shp-4-55` | 20% / 41% / 58% | −7% / −19% / −35% | +4% / +5% / −1% |
| B `shp-4-06` | 17% / 34% / 53% | −4% / −10% / −24% | +4% / +14% / +15% |

(The plain expected-time point forecast is about as good as the model's median on
`shp-4-06` and worse on `shp-4-55`; the comparison is paced vs plain.)

## Conclusions

- **H1 partly:** the between-trip share grows with horizon: a third to a half at 600 s
  (below the predicted half), more than half at 900 s.
- **H2 wrong at 600 s, right at 900 s:** even knowing each held-out trip's own mean error,
  mean |error| drops only 10–28% at 600 s, 24–44% at 900 s. Most of the 10-minute error is
  within trips: where along the route a trip is slow, not just how slow it is overall.
- **H3 wrong:** pace over the last 10 minutes makes forecasts **worse** (+3% to +15%).
  How fast a bus went recently doesn't predict the next 10 minutes. That fits the
  small speed memory (hypothesis 5) and E012: the slow stretch is a particular part of
  the route at particular times, and a trip's earlier pace was measured elsewhere on the
  route.
- So **a per-trip pace inferred from the trip so far is not the fix**. The candidate is
  **exogenous: time of day (and day of week) per segment**, e.g. peak and off-peak
  movement or queue parameters on the mid-route segments. That is a modelling decision
  for the user. It also needs more data: this is one Sunday evening and one Monday, so
  time of day and day are confounded, and each held-out set is 20 trips.
  Planned as [P001](../../plans/P001-time-of-day.md), once there are weeks of data.
