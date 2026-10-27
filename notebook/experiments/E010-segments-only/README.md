# E010: Segments-only baseline

- **Date:** 2026-10-27
- **Status:** planned
- **Commit:** (the commit that adds this entry)
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), as E001–E009 (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…)
- **Machine:** shared 8 × H100 machine, one GPU per run

## Question
How well does a model with **only segments** do: each road segment's movement
distribution, observation noise and outliers, with no stops, lights or timepoint holds?
It's the baseline for the learned methods; from here we add parts (stops, lights,
holds, queues, continuous position) and watch how the held-out likelihood and the
forecasts change.

## Setup
New in this commit: `Layout.without_elements()` keeps the segments (each element's
cell becomes a plain boundary) and drops the elements, so a bus never stops at, or is
held at, anything. `model.data.segments_only(layout, trips)` applies it and drops the
trips' timepoint schedules. `scripts/fit_shape.py --segments-only` uses it. The
segments are exactly those of the full model (73 on `shp-4-55`), so the speed parameters
are comparable. The forward pass with no elements is checked against `ReferenceChain`
(`test_segments_only_forward_matches_reference`).

Everything else as E009, so the held-out trips are the same (trimmed, seed 0, the same
20 trips per shape) and the optimiser is the best one so far:

- **A: segments only** (the baseline asked for). Starting speeds from all moving
  intervals (`--start-min-mph 0`, the default), since there are no wait states to put
  the slow intervals in.
- **B: segments + queue.** The queue is per segment, not an element, so this is the
  first addition to the baseline. Compared with E009 (B + stops, lights and soft holds),
  it measures what the elements add given a queue. Starting speeds as E009
  (`--start-min-mph 8`).

```bash
R=notebook/experiments/E010-segments-only/runs
for sh in shp-4-55 shp-4-06; do
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --segments-only --adam-iters 300 --batch-size 16 --max-iter 100 --device cuda:0 --out $R/$sh-segments.npz > $R/$sh-segments.log 2>&1
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --segments-only --queue --start-min-mph 8 --adam-iters 300 --batch-size 16 --max-iter 100 --device cuda:0 --out $R/$sh-segments-queue.npz > $R/$sh-segments-queue.log 2>&1
done
```
(each with `CUDA_VISIBLE_DEVICES` set to a free GPU, run in parallel)

## Hypothesis
- **A** behaves like the original model of E001/E006: segments go to free-flow speed with
  lots of 0-cell steps, σ of 150–200 ft, coverage well under 0.8. Held-out
  log-likelihood about that of the trimmed original (−7.62 / −7.51) or a little worse,
  since the original's stops and lights also give a few long waits. Long-horizon CRPS
  similar to the original (~1,200 ft at 600 s), since mean progress is mostly set by
  mean segment speed; worse at 60 s.
- **B** is close to E009 (−6.77 / −6.93): the queue already absorbs the lights and
  most dwells. Expect it a little worse (by ~0.05–0.15 per observation), mainly from
  losing the hold at the first stop (P(hold | early) = 1.0 there in E009), which a
  queue can only mimic.

## Results
(to fill in)

## Conclusions
(to fill in)
