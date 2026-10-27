# E002: A queued state (stopped in traffic)

- **Date:** 2026-10-26/27 (23:55–01:05)
- **Status:** done
- **Commit:** 15ee3c1 (`shp-4-55` queue); `--max-advance` runs (`fit_4-06_queue300`, `fit_4-55_queue_k4`) ran with an uncommitted import fix in `fit_shape.py` committed in f9616f4; small shapes at 00b8c8c
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
Does a queued state (a moving bus enters with probability a per step, per segment; leaves
with r per step, shared: geometric queue times anywhere on a segment) explain the
bimodal movement of E001? And does allowing 4 cells/s instead of 3 help?

## Hypothesis
Yes: σ should drop to real GPS noise and coverage should become calibrated.

## Setup
As E001 plus `--queue --start-min-mph 8` (start speeds from intervals at ≥ 8 mph,
since waits now have their own state).

```bash
uv run scripts/fit_shape.py --shape-id shp-4-55 --queue --start-min-mph 8 --max-iter 100 --device cuda:0 --out runs/fit_4-55_queue.npz
uv run scripts/fit_shape.py --shape-id shp-4-06 --queue --start-min-mph 8 --max-iter 300 --device cuda:0 --out runs/fit_4-06_queue300.npz
uv run scripts/fit_shape.py --shape-id shp-4-55 --queue --max-advance 4 --start-min-mph 8 --max-iter 300 --device cuda:0 --out runs/fit_4-55_queue_k4.npz
for sh in shp-28-10 shp-30-05 shp-25-52 shp-6-51; do
  uv run scripts/fit_shape.py --shape-id $sh --queue --start-min-mph 8 --max-iter 200 --threads 6 --out runs/$sh-queue.npz
done
```

## Results

| shape | held-out log-lik: E001 → queue | σ (ft) | CRPS 60 / 600 s |
|---|---|---|---|
| `shp-4-55` | −7.598 → **−6.853** | 9.7 | 434 / 1,151 |
| `shp-4-55`, 4 cells/s | → −6.954 | 16.7 | 434 / 1,159 |
| `shp-4-06` (300 iterations) | −7.377 → **−6.670** | 11.3 | 311 / 1,091 |
| `shp-25-52` | −7.283 → **−6.251** | 13.1 | 501 / 1,367 |
| `shp-28-10` | −6.946 → **−6.643** | 10.1 | 251 / 279 |
| `shp-30-05` | −7.207 → **−6.305** | 9.7 | 284 / 1,521 |
| `shp-6-51` | −7.039 → **−6.931** | 57.9 | 273 / 1,099 |

Coverage 0.62–0.72 → 0.76–0.80 on route 4.

## Conclusions
The queue is the largest single gain: held-out likelihood up on every shape and σ at
GPS-noise levels. But long-horizon forecasts got *worse* on `shp-25-52` and
`shp-30-05`, with a lagging median: the shared exit rate is pulled to a mean of ~75 s,
which looked like terminal layovers (E004). 4 cells/s reached a worse optimum than 3
from the same start (local optima: hypothesis 6).
