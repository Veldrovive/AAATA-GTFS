# E019: All routes, two weeks, optimisers stopped on validation-day forecast error

- **Date:** 2026-11-08
- **Status:** running
- **Commit:** (the log's `code:` line)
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
## Conclusions
