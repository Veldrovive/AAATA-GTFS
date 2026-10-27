# E003: Light approach zones

- **Date:** 2026-10-27 (00:20–02:00)
- **Status:** done
- **Commit:** f9616f4 (cold start); 38b26ce (warm start, `--init`)
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
Stationary pings near lights are 100–300 ft upstream of the OSM signal node, not at it.
Does giving each light a 300 ft approach zone with its own queue entry (and a shared
exit) model red-light queues better than per-segment queues?

## Hypothesis
Better held-out likelihood on route 4 (38 lights), and interpretable per-light delay.

## Setup
```bash
uv run scripts/fit_shape.py --shape-id shp-4-55 --queue --light-queue-ft 300 --start-min-mph 8 --max-iter 300 --device cuda:0 --out runs/fit_4-55_lq300.npz
uv run scripts/fit_shape.py --shape-id shp-4-55 --queue --light-queue-ft 300 --init ../E002-queued-state/runs/fit_4-55_queue.npz --max-iter 200 --device cuda:0 --out runs/fit_4-55_lq300_warm.npz
```

## Results
| | training | held out |
|---|---|---|
| E002 queue (no zones) | −6.749 | −6.853 |
| zones, cold start | −6.802 | −6.952 |
| zones, warm start from E002 | −6.706 | **−6.826** |

P(red) fits to ~0 in both.

## Conclusions
From cold, the bigger model ends worse even on training likelihood: a local optimum.
Warm-started it gains a little. The per-segment queue already absorbs the lights, and
the lights' own parameters aren't used. What lights should be is an open question.
