# E022: Forecasting days after all the data (forward in time)

- **Date:** 2026-11-10
- **Status:** done (2026-11-10)
- **Commit:** 0aad6f7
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
Ran 2026-11-10 21:47–22:42 on GPU 6 (`runs/forward.log`). 3,922 trips of the 79 shapes:
Sunday 11-08 820 (from 06:20), Monday 1,724, Tuesday 1,378 (to 18:16).

| | CRPS 60 / 300 / 600 / 900 s | bias 600 / 900 s | coverage 600 / 900 s | log-lik |
|---|---|---|---|---|
| constant speed | 677 / 1,650 / 1,945 / 1,767 | −402 / −464 | | |
| E019 | 322 / 781 / 958 / 903 | −50 / +43 | 0.80 / 0.82 | −7.0255 |
| + global curve | 320 / 761 / 915 / 848 | −81 / −2 | 0.81 / 0.83 | −7.0270 |
| + recommended (E020) | 318 / 747 / 889 / 814 | −88 / −11 | 0.82 / 0.84 | −7.0209 |

CRPS change (95% bootstrap over trips), all days:

| | 60 s | 300 s | 600 s | 900 s |
|---|---|---|---|---|
| global curve vs E019 | −0.6% | −2.6% | −4.4% (−3.8, −5.1) | −6.0% (−5.1, −7.0) |
| recommended vs E019 | −1.3% | −4.4% | **−7.2%** (−6.4, −8.0) | **−9.9%** (−8.6, −11.1) |
| recommended vs global curve | −0.8% | −1.9% | −2.9% (−2.5, −3.3) | −4.1% (−3.4, −4.7) |

By day, recommended vs E019 at 600 / 900 s: Sunday −7.3% / −8.5%, Monday −6.6% / −8.9%,
Tuesday −7.9% / −11.6%; recommended vs global curve: Sunday −1.0% / −0.8% (interval at 900 s
includes 0), Monday −3.0% / −4.2%, Tuesday −3.8% / −5.4%. Sunday's gain is mostly the
global curve fixing E019's bias there (−378 → −96 ft at 600 s).

## Conclusions
- **E019 forecasts the new days as well as its own test split** (CRPS 958 at 600 s against
  972): my hypothesis that unseen days would be worse was wrong; no sign of drift in three days.
- **E020's offsets hold forward in time**: −7.2% / −9.9% at 600 / 900 s against −9.1% / −12.2%
  on the random test split, so about four fifths of the gain carries to days after the data.
  The per-segment profiles beat the global curve on weekdays (−3 to −4% at 600 s) but barely
  on Sunday, where only weekend pooling and two Sundays inform them.
- Coverage drifts above 0.80 with the offsets (0.82–0.84): forecasts become slightly too wide.
- This supports building the offsets (E020's recommendation); weekend profiles need more
  weekends of data.
