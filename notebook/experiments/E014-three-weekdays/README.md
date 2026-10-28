# E014: The E009 recipe on three weekdays of route 4

- **Date:** 2026-10-28
- **Status:** planned
- **Commit:** (the commit that adds this entry)
- **Data:** 2026-10-25 19:16 to 2026-10-28 12:17 (local), collector runs 1–6
  (`data/aaata_gtfs.sqlite3` pulled 2026-10-28 13:08, sha256 25877330…); passed as
  `--start 2026-10-25T19:00 --end 2026-10-28T12:20`. Route 4: 196 trajectories on
  `shp-4-55`, 177 on `shp-4-06` (Sun evening, Mon, Tue, Wed to noon), before trimming.
- **Machine:** shared 8 × H100 machine, one GPU per shape

## Question
With 2.3× the trips (three weekdays instead of one), does the E009 recipe (trimmed, queue,
soft holds, Adam then L-BFGS) learn the same parameters, and how does it score on a
held-out set big enough to trust (~45–50 trips instead of 20)? Is it better than E009's
parameters on the same held-out trips?

## Background: why route 4 had no new trips
TheRide's long-running detours are re-issued with a list of service dates; route 4's list
ended on 10-26, and the renewal appeared at 00:32 on 10-27. So Monday was the only day
the feed showed route 4 as undetoured, and reconstruction dropped every Tue/Wed trip as
detoured. Route 4's detours only close stops (577 and 348 mid-route on `shp-4-06`, the
first stop 1599 on `shp-4-55`) and jog one block downtown (~700 ft of path more than
100 ft from the static shape); Monday's trips drove them too. Reconstruction now keeps
trips whose detour leaves less than 1,000 ft of either path more than 100 ft from the
other (`GeometryResolver.changes_path`). The closed stops are still stop elements in the
layout (as they were in E001–E013); their delays should fit near zero.

L-BFGS over ~145 training trips would need ~90 GB in one autograd graph, so it now
accumulates the gradient over chunks of 40 trips (`--lbfgs-chunk`; the same objective,
checked in `test_model.py`).

## Hypothesis
- Parameters close to E009's (same segment speeds, σ ≈ 10–30 ft, P(red) ≈ 0, P(hold)
  low mid-route); more data mostly tightens them.
- Held-out log-likelihood about E009's (−6.8 / −6.9 per observation), long-horizon CRPS
  about E009's (~1,100 ft at 600 s): more trips of a model that doesn't know the time of
  day can't fix the rush-hour error (E012, E013), which repeats on all three weekdays.
- E014's parameters beat E009's on E014's held-out trips, but by little. (E009 trained on
  ~75% of Monday's trips, some of which are in E014's held-out set, which favours E009.)

## Setup
The E009 command, plus the data range and chunking; then E009's fitted parameters scored
on the same split (`--init`, no iterations). Split: random 25% of trips, seed 0, as before
(not yet by day; see P001).

```bash
bash notebook/experiments/E014-three-weekdays/run.sh GPU_55 GPU_06
```

which runs, per shape (`$data` = `--start 2026-10-25T19:00 --end 2026-10-28T12:20`,
`$recipe` = `--trim-terminals --queue --soft-holds --start-min-mph 8`):

```bash
uv run scripts/fit_shape.py --shape-id $sh $data $recipe --adam-iters 300 --batch-size 16 --max-iter 100 --lbfgs-chunk 40 --device cuda:0 --out runs/$sh-best.npz
uv run scripts/fit_shape.py --shape-id $sh $data $recipe --init ../E009-route-4-best-recipe/runs/$sh-best.npz --adam-iters 0 --max-iter 0 --device cuda:0 --out runs/$sh-e009-params.npz
```

## Results

## Conclusions
