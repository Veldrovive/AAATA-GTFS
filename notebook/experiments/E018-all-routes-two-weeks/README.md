# E018: The E017 recipe (all routes, network) on two weeks of data

- **Date:** 2026-11-08
- **Status:** abandoned (stopped 2026-11-08 at L-BFGS evaluation 1, in favour of E019)
- **Commit:** 8d224e1
- **Data:** 2026-10-25 19:16 to 2026-11-08 06:16 (local), the database pulled 2026-11-08
  from `aaata:aaata-gtfs-2` (pushed from haven 11-08 06:17; 389 MB). Passed as
  `--start 2026-10-25T19:00 --end 2026-11-08T06:20`. Ten weekdays (10-26 to 10-30,
  11-02 to 11-06; ~2,050 trips each) and two weekends; one static GTFS version
  (`18b3288bc4f1`) throughout. Gaps: 10-28 18:23–18:41, 11-01 14:56–15:55 (collector
  moved from dirk to haven). About twice E017's data.
- **Machine:** shared 8 × H100 machine, GPU 0, memory capped at 20 GB.

## Question
E017 pooled every route through the street network on one week. With twice the data,
do the parameters stay put (as more days did per shape in E014), and do held-out scores
and forecasts move?

## Hypothesis
- Like E014: about the same parameters and scores per shape. Shapes left out of E017 for
  fewer than 8 usable trips may now come in; rarely-driven groups get more data.
- σ stays ~30 ft and route 104 stays biased: those are structural (E017), not data-limited.
- Convergence: each L-BFGS evaluation costs ~2× E017's (~65 min), so 20 iterations is
  still probably not converged.

## Setup
Exactly E017's recipe and network settings (same seed: the split differs from E017's
because the trips differ, so compare per shape and overall, not trip by trip). Changes:
the data range; `--max-cell-seconds 1.2e8` (E017 peaked at 18.4 GB of the 18.6 GiB cap
at 1.5e8); `--max-iter 20` (E017: 15). Estimated ~3 h Adam (minibatches: same cost),
~20 h L-BFGS, ~3 h forecasts.

```bash
bash notebook/experiments/E018-all-routes-two-weeks/run.sh 0 /scratch4/home/adempst/projects/AAATA-GTFS/data
```

## Results
Stopped by decision after Adam: 600 steps in 3.1 h, mean training log-likelihood −6.9636
(`runs/net.log`, `runs/net/after_adam.pt`). 79 shapes, 14,687 training trips, 692,279
observations, 4,894 held out; preparation (reconstruction, starting values, first scores) took about 20 minutes. No L-BFGS or forecasts.

## Conclusions
Replaced by E019, which holds validation days apart and stops on forecast error. Don't
warm-start E019 from this fit: it trained on those days.
