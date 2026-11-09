# E019: All routes, two weeks, optimisers stopped on validation-day forecast error

- **Date:** 2026-11-08
- **Status:** done
- **Commit:** 6b15cfe (clean; the log's `code:` line). W&B run `mlxzsav8`, project `aaata-gtfs`.
- **Data:** as E018: 2026-10-25 19:16 to 2026-11-08 06:16 (local), database pulled
  2026-11-08 from `aaata:aaata-gtfs-2`; `--start 2026-10-25T19:00 --end 2026-11-08T06:20`.
- **Machine:** shared 8 × H100 machine, GPU 0, memory capped at 20 GB.

## Question
E017's budgets were guesses: 600 Adam steps with no way to see a plateau (the minibatch
log-likelihood is too noisy), and L-BFGS spent 9.1 h gaining 0.021 per observation. With
two weeks of data, how far is it worth running each optimiser, judged by forecasts?

## Hypothesis
- Adam plateaus on validation CRPS after several hundred steps, later than 600 once the
  rate is halved, and most of the forecast gain is Adam's. L-BFGS improves likelihood
  more than forecast CRPS, so it stops within a few iterations.
- Whole days held apart score a little worse than random held-out trips (the day's
  traffic is not in training), so don't compare validation with test scores.

## Setup
`fit_network.py` gained validation days and validation-driven stopping (`--val-dates`,
see its docstring). Validation days: Wed 11-04 and Sat 11-07; training trips on them move
to validation (the 25% held-out test split, chosen first, is unchanged). At each check
(Adam: every 100 steps; L-BFGS: every iteration) a fixed sample of 500 validation trips is
scored for log-likelihood and forecast CRPS, median error, bias and coverage at 60, 300,
600 and 900 s. **CRPS at 600 s decides**: an improvement is a fall of ≥ 0.2%; 3 checks
without one is a plateau. Adam (budget 2,000 steps, lr 0.05) then goes back to its best
parameters and halves the rate, twice; the next plateau hands over to L-BFGS (budget 30
iterations), which stops at its next plateau. Final parameters: the best seen. The E017
recipe otherwise. Each check also scores the log-likelihood of a fixed sample of ~500
training trips, to compare with validation. Prepared trips are cached by database hash,
settings and code (`<data>/cache/trips/`). Metrics go to Weights & Biases (project
`aaata-gtfs`, run `E019-3`). Earlier launches: `E019` was stopped during preparation to add
the training check and the cache; `E019-2` (`361xiv8i`, commit 318a845) ran 16:14 to about
19:12 on 11-08, through Adam step 460, and died without an error when the agent session
restarted (it wasn't in tmux; the machine stayed up). Its log and `best.pt` are in
`runs/failed/`: CRPS at 600 s 1,548 → 1,069 → 1,023 → 1,053 → 1,052 ft at steps 0, 100, 200,
300, 400; log-likelihood still rising (−6.989 at step 400). Restarted from scratch in tmux (session `AAATA`, window `E019`).

```bash
bash notebook/experiments/E019-all-routes-early-stopping/run.sh 0 /scratch4/home/adempst/projects/AAATA-GTFS/data
```

## Results
Ran 2026-11-08 20:35 to 2026-11-09 10:37 on GPU 0 (peak 15.7 GB allocated, 18.8 GB reserved).
79 shapes. Adam: 1,100 of 2,000 steps in 7.5 h, including the checks; L-BFGS: 3 iterations
(4 evaluations), then its plateau; forecasts about 2 h. Final parameters: Adam step 200.

Validation (533 fixed trips on 11-04 and 11-07):

| step | lr | CRPS 600 s | bias 600 s | val log-lik | train sample log-lik |
|---|---|---|---|---|---|
| 0 | 0.05 | 1,548 | −1,189 | −8.257 | −8.279 |
| 100 | 0.05 | 1,069 | −146 | −7.085 | −7.084 |
| **200** | 0.05 | **1,023** | +4 | −7.014 | −7.006 |
| 300 | 0.05 | 1,053 | −144 | −7.001 | −6.986 |
| 500 | 0.05 | 1,047 | −37 | −6.983 | −6.973 |
| 700 | 0.025 | 1,035 | 0 | −6.980 | −6.970 |
| 800 | 0.025 | 1,039 | −59 | −6.977 | −6.959 |
| 1,000 | 0.0125 | 1,042 | −197 | −6.986 | −6.976 |
| 1,100 | 0.0125 | 1,029 | −1 | −6.979 | −6.968 |
| L-BFGS 1 → 3 | | 1,024 → 1,035 | −6 → −157 | −7.0141 → −7.0134 | −7.0060 → −7.0047 |

**Held-out test set, all 79 shapes** (25% of trips; 235,472 forecast origins): log-likelihood
−7.007 per observation (training −6.998; start −8.233). CRPS 316 / 777 / 972 / 950 ft at
60 / 300 / 600 / 900 s against 668 / 1,660 / 1,983 / 1,843 for constant speed; 80% coverage
0.77 / 0.79 / 0.80 / 0.81. σ 46.7 ft, outliers 0.82%, mean queue 30 s. (E017, one week, other
trips: CRPS 954 at 600 s against 1,932, coverage 0.81, σ 31.5 ft.)

## Conclusions
- Adam stopped improving forecasts by step 200 and the rest of the budget found nothing on
  CRPS (1,023 best, later checks 1,029–1,053), while validation log-likelihood kept rising
  to −6.977. The checks with the lowest CRPS (steps 200, 1,100, 700) are the ones with about
  no bias at 600 s: what moves between checks is largely the overall pace, by 100–200 ft.
  So the "best" check is partly selecting a zero crossing of bias; consider averaging
  iterates or several checks rather than one best.
- L-BFGS moved bias 150 ft for a gain of 0.0007 per observation: the likelihood hardly
  constrains overall pace. As expected it stopped at its first plateau.
- Train and validation stay within 0.01–0.02: no overfitting; a limit of the model, not of
  the data (E014). Forecasts are calibrated but wide, which points at missing information.
- Doubling the data did not change the headline scores; different trips, so only roughly
  comparable with E017. Next: E020 and E021 (paused 2026-11-09; see their `RESTART.md`).
