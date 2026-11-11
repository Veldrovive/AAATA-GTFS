# E022: Forecasting days after all the data (forward in time)

- **Date:** 2026-11-10
- **Status:** planned (overnight 2026-11-10, GPU 6)
- **Commit:** (the log's `code:` line)
- **Data:** new days only: 2026-11-08 06:20 to 2026-11-10 18:20 (local; Sunday, Monday and
  Tuesday to 18:16), from the database pulled 2026-11-10 20:42 (461 MB, pushed from haven).
  The model and offsets come from data to 2026-11-08 06:20 (E019's snapshot,
  `data/snapshots/20261108/`). Same static GTFS version (`18b3288bc4f1`), so the same network.
- **Machine:** shared 8 × H100, GPU 6, capped at 20 GB.

## Question
Every score so far is on trips from the same two weeks the model was fitted on (a random
25% test split, or held-apart days inside that range). How well do E019 and E020's
time-of-day offsets forecast days that come entirely after their data, and does the
offsets' gain (−9.1% / −12.2% CRPS at 600 / 900 s on the test split) hold forward in time?

## Hypothesis
- E019 forecasts the new days a little worse than its random test split (CRPS at 600 s
  about 1,000–1,050 ft against 972), since day-level effects (E020: a slow Wednesday) can't
  be averaged over.
- The time-of-day offsets keep most of their gain, −6 to −9% at 600 s, because the
  weekday daily pattern repeats (E012, E014). Sunday gains less (only two Sundays in the
  estimate, pooled with Saturdays).
- The per-segment profiles still beat the global curve, but by less than on the test split
  (−1 to −3%), since part of their gain there was the same days' traffic.

## Setup
`forward.py` (imports E020's harness): E019's network, layouts and parameters (`best.pt`);
the new period's trips reconstructed from the new database, filtered to each shape's usual
stop list and terminal-trimmed exactly as E019's (no split: all are unseen). Models: E019,
E019 + `global_fourier3`, E019 + `route_group_1e4` (both `half`, κ 1, GLM estimated on
E019's training exposure only), constant speed. Paired bootstrap over trips, overall and
per day.

```bash
CUDA_VISIBLE_DEVICES=6 uv run python notebook/experiments/E022-forward-in-time/forward.py cuda:0 \
    > notebook/experiments/E022-forward-in-time/runs/forward.log 2>&1
```
(run by `notebook/overnight-2026-11-10.sh`.)

## Results
## Conclusions
