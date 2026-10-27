# E005: Probabilistic timepoint holds, and crawling queues

- **Date:** 2026-10-27 (01:45–03:20)
- **Status:** done
- **Commit:** d89e148 (`fit_4-55_crawl`: 00b8c8c, untrimmed)
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
1. Does letting an early bus hold at a timepoint only with a learned probability
   (`--soft-holds`, per stop) fix the lag?
2. Does letting queued buses creep forward (`--crawl`, shared advance distribution)
   model stop-and-go traffic better?

## Hypothesis
1. Yes, a large gain on the small shapes. 2. A small gain.

## Setup
All trimmed (with the end-zone cut, new in this commit), seed 0.

```bash
for sh in shp-25-52 shp-30-05; do
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --max-iter 200 --threads 6 --out runs/$sh-base.npz
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --queue --start-min-mph 8 --max-iter 200 --threads 6 --out runs/$sh-queue.npz
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --queue --soft-holds --start-min-mph 8 --max-iter 200 --threads 6 --out runs/$sh-queue-soft.npz
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --queue --soft-holds --crawl --start-min-mph 8 --max-iter 200 --threads 6 --out runs/$sh-queue-soft-crawl.npz
done
uv run scripts/fit_shape.py --shape-id shp-4-55 --queue --crawl --start-min-mph 8 --max-iter 200 --threads 12 --out runs/fit_4-55_crawl.npz
```

## Results
Held-out log-likelihood (CRPS 60 / 600 s):

| shape | original | queue | queue + soft holds | + crawl |
|---|---|---|---|---|
| `shp-25-52` | −7.753 (887 / 1,261) | −7.507 (685 / 1,241) | **−6.963** (280 / 1,027) | −6.971 (280 / 1,025) |
| `shp-30-05` | −7.439 (338 / 835) | −7.492 (376 / 1,034) | **−7.168** (348 / 1,149) | −7.169 (348 / 1,146) |

`shp-4-55` untrimmed with crawl: −6.834 vs −6.853 without. P(hold | early) at
`shp-25-52`'s mid-route timepoint: 0.34.

## Conclusions
Soft holds are a large gain in likelihood and short-range forecasts. Crawl fits to
"almost never creeps" and changes nothing: dropped. `shp-30-05` still forecasts worse
than the original at 600 s on this split; E006 tests whether that's the split.
