# E014: The E009 recipe on three weekdays of route 4

- **Date:** 2026-10-28
- **Status:** done
- **Commit:** 866594b (from a clean worktree; logs say `code: 866594b`)
- **Data:** 2026-10-25 19:16 to 2026-10-28 12:17 (local), collector runs 1–6
  (`data/aaata_gtfs.sqlite3` pulled 2026-10-28 13:08, sha256 25877330…); passed as
  `--start 2026-10-25T19:00 --end 2026-10-28T12:20`. Route 4: 196 trajectories on
  `shp-4-55`, 177 on `shp-4-06` (Sun evening, Mon, Tue, Wed to noon), before trimming.
- **Machine:** shared 8 × H100 machine: `shp-4-06` on GPU 2, `shp-4-55` on GPU 6 (13:30–15:23)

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
The first `shp-4-55` attempt failed at startup on GPU 5 (`CUDA-capable device(s) is/are busy
or unavailable`; another process held it): logs in `runs/failed/`; rerun on GPU 6 with the
same commands. The E009-parameter scorings ran from a detached script after the fits.

Both fits converged as in E009 (Adam ~37 min, then 102–103 L-BFGS evaluations at ~35–38 s
each over 4 chunks: ~1.6–1.7 h per shape). Splits: `shp-4-55` 147 training / 49 held-out
trips, `shp-4-06` 133 / 44, from four service dates (held out: 2 / 17 / 23 / 7 and 2 / 16 /
18 / 8 on Sun–Wed).

**Same held-out trips, E014's fit against E009's parameters** (`*-e009-params.log`):

| | held-out log-lik: E014 / E009 | CRPS 60 / 300 / 600 / 900 s (ft): E014 | E009 | 80% coverage at 600 s: E014 / E009 |
|---|---|---|---|---|
| `shp-4-55` | **−6.758** / −6.767 | 327 / 838 / 1,204 / 1,339 | **326 / 827 / 1,170 / 1,287** | 0.78 / 0.78 |
| `shp-4-06` | **−7.022** / −7.044 | **338 / 730 / 881 / 907** | 340 / 738 / 886 / 911 | 0.65 / 0.69 |

E009 trained on 14 of `shp-4-55`'s 49 held-out trips and 12 of `shp-4-06`'s 44 (its Monday
training set), which favours E009. Constant speed (`shp-4-55`): 659 / 1,902 / 2,513 / 2,438 ft.

Compared with E009's own held-out set (20 trips), E014's `shp-4-06` CRPS at 600–900 s looks
much better (881 / 907 vs 1,065 / 1,248), but E009's parameters score the same on E014's
trips: the difference is the held-out trips, not the model.

Fitted parameters, much as in E009:
- `shp-4-55`: σ 9.2 ft; queue entered on 2.8% of moving steps, mean 28 s; P(hold | early)
  0.99 / 0.17 / 0.04 / 0.38 / 0.01; P(red) and P(stop) median 0.00.
- `shp-4-06`: σ 30.2 ft; queue 1.5%, mean 27 s; P(hold | early) 1.0 / 0.38 / 0.17 / 0.52 /
  0.25; P(red) median 0.01; P(stop) median 0.61 (dwell 16 s), where E009 had P(stop)
  mostly low: the two fits split waits between queue and stops differently (hypothesis 6).
- `shp-4-06`'s "0.1 mph" segment (both fits) is its last 25 ft, past the final light,
  which no trimmed trip crosses: unidentified and harmless. Its slowest real segment
  (37,100–37,350 ft, starting at closed stop 577 on Washtenaw) fits 5.5 mph with the
  stop at P = 0.22, 21 s: the closed stop absorbs some of a slow stretch (7 mph observed).

## Conclusions
- **2.3× the trips gives the same model.** On the same held-out trips, E014 and E009 differ
  by < 0.02 per observation and < 1% (`shp-4-06`) or 1–4% (`shp-4-55`, E009 ahead, with the
  leak in its favour) in CRPS. More trips per shape don't buy better forecasts: as E012–E013
  said, the long-horizon error is between-trip (time-of-day) variation the model can't
  represent, and it repeats on every weekday (rush-hour crossing times on 10-26, 10-27 and
  10-28 alike).
- Keeping stop-closure detours (`changes_path`) recovers Tue/Wed route 4 without visible
  harm. The closed stops stay in the layout as elements; 577's small fitted delay is
  probably the slow stretch it starts, but dropping closed stops from the layout (from the
  modification's stop selectors) would be cleaner.
- 44–49 held-out trips over four days is a steadier test than E009's 20, but still a random
  split by trip; P001 needs a split by day.
- `shp-4-06` is overconfident at long horizons (0.65–0.70 coverage), in both fits.
- Next: time of day (P001) and pooling segments across routes (P002), not more data per
  shape on its own.
