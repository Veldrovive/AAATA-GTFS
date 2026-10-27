# E006: Queue + soft holds across splits, and on route 4

- **Date:** 2026-10-27 (02:30–03:10)
- **Status:** done
- **Commit:** d89e148
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
Is queue + soft holds (trimmed) better than the original model on other random splits
(seeds 1–3) of the small shapes, and on route 4?

## Hypothesis
Better held-out likelihood everywhere; forecasts noisy with 8 held-out trips.

## Setup
```bash
for sh in shp-4-55 shp-4-06; do
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --max-iter 200 --device cuda:0 --out runs/$sh-base.npz
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --queue --soft-holds --start-min-mph 8 --max-iter 200 --device cuda:0 --out runs/$sh-queue-soft.npz
done
for seed in 1 2 3; do for sh in shp-25-52 shp-30-05; do
  uv run scripts/fit_shape.py --shape-id $sh --seed $seed --trim-terminals --max-iter 200 --threads 4 --out runs/$sh-s$seed-base.npz
  uv run scripts/fit_shape.py --shape-id $sh --seed $seed --trim-terminals --queue --soft-holds --start-min-mph 8 --max-iter 200 --threads 4 --out runs/$sh-s$seed-queue-soft.npz
done; done
```

## Results
Held-out log-likelihood, original → queue + soft holds (CRPS 600 s):

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| `shp-25-52` | −7.502 → **−7.257** (818 → 753) | −7.019 → **−6.978** (363 → 566) | −7.488 → **−7.060** (760 → 807) |
| `shp-30-05` | −7.518 → **−6.993** (1,073 → 1,133) | −7.257 → **−7.094** (1,405 → 1,319) | −9.512 → **−7.081** (1,589 → 1,285) |
| `shp-4-55` (seed 0) | −7.621 → **−6.868** (1,214 → 1,126) | | |
| `shp-4-06` (seed 0) | −7.511 → **−6.938** (1,075 → 1,063) | | |

## Conclusions
With seed 0 from E005, held-out likelihood is better on all 10 splits. Forecasts: better
on route 4 (60 training trips); mixed at long horizons on the 25-trip shapes, varying as
much between splits as between models. 8 held-out trips can't rank models on
long-horizon forecasts (hypothesis 7).
