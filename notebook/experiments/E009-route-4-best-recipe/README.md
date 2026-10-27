# E009: The best recipe on all of route 4

- **Date:** 2026-10-27 (04:35–05:33)
- **Status:** done
- **Commit:** ed7313a
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
With all training trips, how good is trimmed + queue + soft holds + Adam-then-L-BFGS, and
do 300 ft light approach zones add anything?

## Hypothesis
Better than E006's L-BFGS-only fits; zones about neutral.

## Setup
```bash
for sh in shp-4-55 shp-4-06; do
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --queue --soft-holds --start-min-mph 8 --adam-iters 300 --batch-size 16 --max-iter 100 --device cuda:0 --out runs/$sh-best.npz
  uv run scripts/fit_shape.py --shape-id $sh --trim-terminals --queue --soft-holds --light-queue-ft 300 --start-min-mph 8 --adam-iters 300 --batch-size 16 --max-iter 100 --device cuda:0 --out runs/$sh-best-lq.npz
done
```
(~55 min per shape on one H100.)

## Results
| | held out: trimmed original (E006) → best | CRPS 60 / 300 / 600 / 900 s: original → best | σ | 80% coverage |
|---|---|---|---|---|
| `shp-4-55` | −7.621 → **−6.766** | 491 / 888 / 1,214 / 1,393 → **304 / 754 / 1,130 / 1,326** | 9 ft | 0.82–0.84 |
| `shp-4-06` | −7.511 → **−6.929** | 360 / 780 / 1,075 / 1,253 → **323 / 775 / 1,065 / 1,248** | 31 ft | 0.68–0.77 |

Constant speed (`shp-4-55`): 630 / 2,002 / 2,789 / 2,753 ft. P(hold | early): 1.0 at the
first stop, 0.0–0.52 mid-route. With approach zones: `shp-4-06` −6.880 (better),
`shp-4-55` −6.779 (slightly worse); P(red) still ~0.

## Conclusions
The current best model. Its stop and light parameters are barely used (P(red) ≈ 0,
P(stop) mostly low), which raises the question E010 asks: how much do the elements add
at all?
