# E011: Which element carries the long-horizon gain?

- **Date:** 2026-10-27
- **Status:** planned
- **Commit:** (the commit that adds this entry)
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), as E001–E010
- **Machine:** shared 8 × H100 machine, GPUs 4–6

## Question
E010: segments + queue (B) predicts the next ping as well as E009 (B + stops, lights,
soft holds), but E009 forecasts 5–15 min ahead clearly better (`shp-4-55` CRPS at 600 s:
1,130 vs 1,376 ft). Which of stops, holds and lights gives that gain? And is the gap
real, or one fit landing in a better optimum than the other (hypothesis 6)?

## Setup
New: `fit_shape.py --elements {all,stops,lights,none}` keeps only those elements (the
others become plain segment boundaries, so the segments are unchanged:
`Layout.keep_elements`, `model.data.keep_elements`), `--no-holds` (stops never hold),
and `--fit-seed` (the Adam minibatch seed, without changing the split). Everything else
as E009 / E010 B: trimmed, queue, starting speeds from ≥ 8 mph intervals, Adam 300 × 16
then 100 L-BFGS, seed-0 split (the same held-out trips).

| run | elements | holds |
|---|---|---|
| `stops` | stops | none |
| `stops-holds` | stops | soft |
| `lights` | lights | (no stops) |
| `none-fs1` (`shp-4-55`) | none: E010 B again, Adam seed 1 | |
| `all-fs1` (`shp-4-55`) | all: E009 again, Adam seed 1 | soft |

The first three on both route 4 shapes; the repeats on `shp-4-55` only.

```bash
bash notebook/experiments/E011-element-ablation/run.sh 4 5 6
```

## Hypothesis
- One-step held-out likelihood: all within ~0.02 of B and E009 (E010).
- Long-horizon forecasts: **stops carry the gain** (a dwell at a fixed place makes the
  delay per pass less variable than a geometric queue anywhere on the segment), so
  `stops` ≈ E009 at 600–900 s. Lights add ~nothing (P(red) → 0 in E009): `lights` ≈ B.
  Soft holds add little on top of stops (P(hold | early) is mostly low mid-route, and
  trimmed trips start at departure).
- The repeats land within ~50 ft of their originals' CRPS at 600 s, so the B / E009
  gap (~250 ft on `shp-4-55`) is real.

## Results
(to fill in)

## Conclusions
(to fill in)
