# E023: Per-segment queue exit on the whole network

- **Date:** 2026-11-10
- **Status:** planned (overnight 2026-11-10, GPU 6)
- **Commit:** (each log's `code:` line)
- **Data:** as E019 (E019's database snapshot, `data/snapshots/20261108/`; the cached trips
  and E019's split: training, validation days 11-04 and 11-07, 25% test).
- **Machine:** shared 8 × H100, GPU 6, capped at 20 GB.

## Question
E021 found one decoupling worth having: a queue exit rate per network group, shrunk to a
shared one (+0.042 log-likelihood per observation against training longer, −6.8 ft CRPS at
60 s; no new state, no extra compute), on six routes (11 shapes). Does it hold on all 79
shapes, where groups are shared between many routes?

## Hypothesis
- Yes, with a smaller log-likelihood gain (+0.02 to +0.04) than on the six routes: the
  shared groups pool routes with different stop patterns, so per-group exit rates average
  over more. CRPS at 60 s improves by a few ft; at 600–900 s no significant change (E021).
- Plausible exits as in E021 (median queue about 20–25 s, most groups 10–45 s).

## Setup
E021's prototype (`prototype.py`, `fit_variant.py`, `score_test.py`, `compare.py`), now able to
take `--routes all` and, for `score_test.py`, `--runs-dir`. Three runs, each warm-started from
E019's `best.pt`, as in E021: `reference` (no steps: E019 rescored), `baseline` (150 more
joint Adam steps at lr 0.0125, the "train longer" control) and `group_exit` (40 steps on the
new parameters alone, then 150 joint). Iterates chosen on the selection half of the
validation days, compared on the report half; then the single test-set confirmation of all
three on all 4,894 test trips. Batches of at most 1.2e8 cells × seconds.

```bash
bash notebook/experiments/E023-full-network-queue-exit/run.sh 6
```
(run by `notebook/overnight-2026-11-10.sh`.)

## Results
## Conclusions
