# E008: Minibatch Adam before L-BFGS

- **Date:** 2026-10-27 (03:45–04:35)
- **Status:** done
- **Commit:** ran with `--adam-iters` uncommitted (dirty tree on 9278c4c); the same code was committed as ed7313a
- **Data:** 2026-10-25 19:16 to 2026-10-26 23:13 (local), one collection run (`data/aaata_gtfs.sqlite3`, sha256 07ba4283…); 1,746 trajectories on 78 shapes
- **Machine:** shared 8 × H100 machine (route 4 on one GPU each, `--device cuda:0` with `CUDA_VISIBLE_DEVICES`; small shapes on 4–6 CPU threads)

*Written up afterwards from the run logs (pre-notebook); details and discussion in [tasks/real-data-fits.md](../../../tasks/real-data-fits.md).*

## Question
The user's plan for large data is minibatch SGD then a few L-BFGS iterations. Does it
already work at this size, and does it find a different optimum from L-BFGS alone?

## Hypothesis
Similar optimum, maybe faster.

## Setup
`shp-4-55`, 40 training trips, trimmed, queue + soft holds; the same start as E007's 25 ft run.

```bash
common="--shape-id shp-4-55 --max-trips 40 --trim-terminals --queue --soft-holds --start-min-mph 8 --device cuda:0"
uv run scripts/fit_shape.py $common --adam-iters 200 --batch-size 8 --lr 0.05 --max-iter 50 --out runs/a.npz
uv run scripts/fit_shape.py $common --adam-iters 200 --batch-size 8 --lr 0.02 --max-iter 50 --out runs/b.npz
uv run scripts/fit_shape.py $common --adam-iters 300 --batch-size 16 --lr 0.05 --max-iter 50 --out runs/c.npz
```

## Results
| | training | held out | wall time |
|---|---|---|---|
| L-BFGS only, 208 evaluations (E007) | −6.870 | −6.896 | 1,914 s |
| a: Adam 200 × 8 (lr 0.05), 50 L-BFGS | −6.811 | −6.822 | 1,720 s |
| b: Adam 200 × 8 (lr 0.02), 50 L-BFGS | −6.839 | −6.856 | 1,747 s |
| c: Adam 300 × 16 (lr 0.05), 50 L-BFGS | **−6.765** | **−6.796** | 2,903 s |

Forecasts barely change (CRPS ~307 / ~1,160 ft at 60 / 600 s).

## Conclusions
Wrong hypothesis, in a good way: Adam's noise gets past poor local optima, so
Adam-then-L-BFGS is the better recipe already. On a GPU a minibatch step costs nearly as
much as a full-batch evaluation (the time loop's ~4.5 s floor), so it only saves time
with many more trips.
