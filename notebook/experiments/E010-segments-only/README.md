# E010: Segments-only baseline

- **Date:** 2026-10-27
- **Status:** done
- **Commit:** 1acbad7 (all four logs confirm a clean tree)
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

Runs took ~45 min each on one H100 (Adam ~23 min, L-BFGS, forecasts). The held-out
trips are the same as E009's.

| | segments | held out log-lik | σ (ft) | 80% coverage | CRPS 60 / 300 / 600 / 900 s |
|---|---|---|---|---|---|
| **`shp-4-55`** | | | | | |
| original model, trimmed (E006) | 73 | −7.621 | 205 | 0.62–0.68 | 491 / 888 / 1,214 / 1,393 |
| **A: segments only** | 73 | **−7.460** | 202 | 0.56–0.63 | 353 / 830 / 1,394 / 1,849 |
| **B: segments + queue** | 73 | **−6.762** | 9 | 0.79–0.83 | 316 / 871 / 1,376 / 1,681 |
| E009 best (B + stops, lights, soft holds) | 73 | −6.766 | 9 | 0.81–0.84 | 304 / 754 / 1,130 / 1,326 |
| constant speed | | | | | 630 / 2,002 / 2,789 / 2,753 |
| **`shp-4-06`** | | | | | |
| original model, trimmed (E006) | 71 | −7.511 | 197 | 0.61–0.66 | 360 / 780 / 1,075 / 1,253 |
| **A: segments only** | 71 | **−7.576** | 231 | 0.53–0.58 | 380 / 871 / 1,168 / 1,370 |
| **B: segments + queue** | 71 | **−6.929** | 10 | 0.77–0.81 | 337 / 824 / 1,110 / 1,287 |
| E009 best | 71 | −6.929 | 31 | 0.74–0.77 | 323 / 775 / 1,065 / 1,248 |
| constant speed | | | | | 589 / 1,638 / 1,975 / 2,039 |

**What the fits learned** (`uv run scripts/plot_model_runs.py E006 E009 E010
--shape-id shp-4-55`; profile in [analysis/shp-4-55-profiles.png](analysis/shp-4-55-profiles.png)):

- **A** doesn't make intuitive sense. With no way to stand still for long, it makes many
  segments all-or-nothing: the top speed (51 mph, 3 cells every second) next to
  near-standing ones, where the pings show 10–30 mph throughout. It expects a 45.5 min
  trip against 41.0 min observed (`shp-4-55`), and over 3 min of it in the first
  segment (departure delays the trim leaves). Noise σ 200+ ft covers the rest.
- **B** follows the observed speed profile about as closely as E009 does, with a 42.7
  min expected trip (E009: 41.0). Queues are entered on 3.2% of moving seconds
  (median over segments) and last 28 s on average (`shp-4-06`: 3.1%, 22 s).

**Forecast bias** ([analysis/forecast_bias.py](analysis/forecast_bias.py), median
forecast − observed, ft, at 60 / 300 / 600 / 900 s, from origins with a timepoint
still ahead):

| | `shp-4-55` | `shp-4-06` |
|---|---|---|
| E009 best | −10 / −282 / −707 / −665 | −27 / −57 / −127 / −25 |
| B: segments + queue | −16 / −292 / −739 / −496 | −7 / −142 / −210 / −27 |
| A: segments only | −25 / −110 / −235 / −254 | +23 / +48 / −17 / −86 |

From origins with no timepoint ahead, every model's median bias is within ±100 ft.

## Conclusions

- **Hypothesis A: mostly right.** σ of ~200 ft and poor coverage as predicted. Its
  held-out likelihood is about the original model's (better on `shp-4-55`, worse on
  `shp-4-06`). So without a queue, the stops, lights and forced holds were worth little
  per ping. Long-horizon forecasts are worse than the original's, not similar (CRPS at
  900 s 1,849 vs 1,393 on `shp-4-55`), and its segment speeds are not interpretable.
- **Hypothesis B: wrong.** Its held-out likelihood **equals** E009's (−6.762 vs
  −6.766; −6.929 vs −6.929), not 0.05–0.15 worse. Given a per-segment queue, stops,
  lights and holds add nothing to predicting the next ping (~30 s ahead).
- **But they help long-horizon forecasts:** E009 beats B at 300–900 s on both shapes
  (`shp-4-55` at 600 s: 1,130 vs 1,376; `shp-4-06`: 1,065 vs 1,110). One-step likelihood
  and multi-minute forecasts rank models differently, so **score both**.
- **It's not the holds,** as far as bias shows: B and E009 lag about equally (−700 ft
  at 600 s on `shp-4-55`) when a timepoint lies ahead. Both forecast buses to arrive
  later than they do from early in the trip; that lag is a separate open problem. B's
  extra error is spread, not bias. A guess, untested: element waits make the delay
  per pass less variable than a geometric queue anywhere on the segment.
- **Next candidates:** (1) score forecasts by origin position and by horizon to see where
  B loses to E009; (2) add elements back one kind at a time to B (stops only; lights
  only; holds only) to find which carries the long-horizon gain; (3) investigate the lag
  from early origins.
