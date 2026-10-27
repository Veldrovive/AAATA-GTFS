# E004: Trimming terminal layovers

- **Date:** 2026-10-27 (01:05–02:05)
- **Status:** done
- **Commit:** 38b26ce (before the end-zone cut added in d89e148: these runs only drop stationary pings at each end)
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
On `shp-30-05` and `shp-25-52`, 41–47% of trajectory time is stationary at the
terminals (5–6 min at the start, often past the scheduled departure; 6–12 min at the
end). Does removing those pings (a filtering stage, `model.data.trim_terminal_waits`)
fix the queue's long-horizon lag?

## Hypothesis
Trimmed, the queue's exit rate gets shorter and long-horizon forecasts stop lagging.

## Setup
`--trim-terminals` added to E001 / E002 configurations. The held-out pings change, so
only compare within this experiment.

```bash
uv run scripts/fit_shape.py --shape-id shp-4-55 --trim-terminals --max-iter 200 --device cuda:0 --out runs/fit_4-55_base_trim.npz
uv run scripts/fit_shape.py --shape-id shp-4-55 --trim-terminals --queue --start-min-mph 8 --max-iter 200 --device cuda:0 --out runs/fit_4-55_queue_trim.npz
for sh in shp-30-05 shp-25-52; do
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --max-iter 200 --threads 6 --out runs/$sh-base-trim.npz
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --queue --start-min-mph 8 --max-iter 200 --threads 6 --out runs/$sh-queue-trim.npz
done
```

## Results
| shape | held out: original → queue | CRPS 600 s: original → queue |
|---|---|---|
| `shp-4-55` | −7.591 → −7.079 | 1,212 → 1,158 |
| `shp-25-52` | −7.616 → −7.163 | 1,070 → 1,380 |
| `shp-30-05` | −7.388 → −7.325 | 674 → 913 |

## Conclusions
Trimming is needed (layovers aren't traffic), but on its own it didn't fix the lag on the
small shapes. Looking at the trips that lagged: some drivers leave timepoints minutes
early, which a forced hold makes impossible, so the fit stretches queues instead (E005).
Layovers short of the shape's end (in a bay, drifting > 25 ft) also survived this trim,
so d89e148 added the cut at the first ping within 250 ft of the end.
