# E001: First fits of the original model to real trips

- **Date:** 2026-10-26 (23:50–00:50)
- **Status:** done
- **Commit:** e1183d9 (route 4); the small shapes ran at 00b8c8c, whose changes don't touch this model
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
Can the discrete model (segments, stops, lights, forced timepoint holds) be fitted to
real trips, and how well does it forecast held-out trips?

## Hypothesis
Starting segment speeds from the pings, L-BFGS should find a sensible fit with
observation noise near the real GPS noise (~10–20 ft).

## Setup
Untrimmed trajectories, 25% of trips held out (seed 0), full-batch L-BFGS.

```bash
uv run scripts/fit_shape.py --shape-id shp-4-55 --max-iter 100 --device cuda:0 --out runs/fit_4-55.npz
uv run scripts/fit_shape.py --shape-id shp-4-06 --max-iter 100 --device cuda:0 --out runs/fit_4-06.npz
for sh in shp-28-10 shp-30-05 shp-25-52 shp-6-51; do
  uv run scripts/fit_shape.py --shape-id $sh --max-iter 200 --threads 6 --out runs/$sh-base.npz
done
```

## Results

| shape | train / held-out trips | held-out log-lik | σ (ft) | CRPS 60 / 600 s | constant speed 60 / 600 s |
|---|---|---|---|---|---|
| `shp-4-55` | 62 / 20 | −7.598 | 204 | 466 / 1,169 | 634 / 3,005 |
| `shp-4-06` | 60 / 20 | −7.377 | 145 | 328 / 1,091 | 598 / 2,808 |
| `shp-25-52` | 25 / 8 | −7.283 | 99 | 584 / 966 | 529 / 2,637 |
| `shp-28-10` | 28 / 10 | −6.946 | 88 | 257 / 272 | 438 / 502 |
| `shp-30-05` | 25 / 8 | −7.207 | 205 | 278 / 921 | 726 / 4,428 |
| `shp-6-51` | 24 / 8 | −7.039 | 103 | 284 / 1,103 | 716 / 3,526 |

80% interval coverage 0.55–0.70. Segment speeds go to free flow (median 34 mph), and 41
of route 4's 73 segments advance exactly 2 or 3 cells every second.

## Conclusions
The hypothesis was wrong: the fit needs σ of 90–200 ft to explain the spread of real
movement, and its intervals are too narrow. Diagnostics on these fits (in the write-up):
30 s ping intervals are bimodal (moving freely or standing), successive residuals
correlate at 0.63, and speed residuals between intervals correlate at only 0.12. Next:
a queued state (E002).
