# E007: 12.5 ft cells instead of 25 ft

- **Date:** 2026-10-27 (03:10–03:45)
- **Status:** done
- **Commit:** 9278c4c
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
Fits collapse segments onto whole-cell speeds (2 or 3 cells/s). Do finer cells (same top
speed: 12.5 ft × 6) fit better?

## Hypothesis
Better likelihood and narrower forecasts, at ~4× the cost.

## Setup
40 training trips (`--max-trips 40`), trimmed, queue + soft holds, 200 L-BFGS iterations.

```bash
for sh in shp-4-55 shp-4-06; do for cfg in "25 3" "12.5 6"; do set -- $cfg
  uv run scripts/fit_shape.py --shape-id $sh --cell-ft $1 --max-advance $2 --max-trips 40 --trim-terminals --queue --soft-holds --start-min-mph 8 --max-iter 200 --device cuda:0 --out runs/$sh-c$1.npz
done; done
```

## Results
| | `shp-4-55` held out | `shp-4-06` held out | σ (ft) | CRPS 60 / 600 s (`shp-4-55`) |
|---|---|---|---|---|
| 25 ft | **−6.896** | **−6.992** | 33 / 33 | 298 / 1,170 |
| 12.5 ft | −7.048 | −7.168 | 67 / 49 | 309 / 1,168 |

## Conclusions
Worse likelihood, same forecasts. Probably unconverged: twice the movement parameters,
and `advance_probs` starts with a 0.7-cell spread, half as wide in feet. Inconclusive;
a finer grid belongs with the continuous model.
