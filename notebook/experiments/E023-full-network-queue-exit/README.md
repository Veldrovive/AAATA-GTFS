# E023: Per-segment queue exit on the whole network

- **Date:** 2026-11-10
- **Status:** done (2026-11-11)
- **Commit:** 0aad6f7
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
Ran 2026-11-10 22:42 to 2026-11-11 08:09 on GPU 6: reference 47 min, baseline 2.2 h (fitting
84 min), group_exit 2.7 h (fitting 1.9 h), test scoring 3.8 h. Iterates chosen on the selection
half of the validation days: baseline at joint step 100 (CRPS 600 s 1,043.3), group_exit at
joint step 150 (1,043.5); start 1,050.2.

Parameters: σ 46.7 → 45.3 (baseline) → 43.2 ft (group_exit); group_exit's queue length per
group, 10th–90th percentile, 18–35 s (median 28 s; shared value 35 s).

**Validation, report half** (1,030 trips), against the reference (95% bootstrap over trips):
baseline +0.014 log-lik, CRPS 60 s −2.2 ft; group_exit +0.031 log-lik, CRPS 60 s −4.4 ft;
neither resolves anything at 300–900 s.

**Test set** (all 4,894 trips, 230,578 observations; `runs/test/compare.log`):

| | log-lik | CRPS 60 / 300 / 600 / 900 s | bias 600 / 900 s | coverage 60 / 900 s | var ratio 900 s |
|---|---|---|---|---|---|
| reference (E019) | −7.0075 | 315.8 / 777.2 / 972.1 / 950.3 | +41 / +150 | 0.77 / 0.81 | 1.40 |
| baseline | −6.9934 | 313.1 / 769.3 / 963.3 / 946.5 | +165 / +283 | 0.76 / 0.80 | 1.48 |
| group_exit | −6.9726 | 310.5 / 768.4 / 965.2 / 948.2 | +163 / +248 | 0.78 / 0.81 | 1.32 |

Against the reference: baseline +0.014 [+0.013, +0.015] log-lik, CRPS −2.7 / −8.0 / −8.9 /
−3.8 ft; group_exit +0.035 [+0.033, +0.037], CRPS −5.4 [−5.9, −4.8] / −8.8 [−11.6, −6.1] /
−7.0 [−12.5, −1.3] / −2.1 [−9.3, +5.2] ft. So group_exit over baseline: about +0.021 log-lik,
−2.6 ft at 60 s, and nothing at 300–900 s (differences of paired estimates).

## Conclusions
- **Per-group queue exit holds on the whole network, at about half the six-route size**:
  +0.021 log-likelihood per observation over training longer (E021: +0.049), −2.6 ft CRPS at
  60 s (E021: −7). As hypothesised, shared groups pool routes with different stop patterns.
- It doesn't change forecasts at 5–15 min, but brings their spread closer to right
  (variance ratio at 900 s 1.32 against 1.48 for the control).
- Both further fits drift ~120–130 ft ahead at 600 s on the test set: picking iterates on
  validation CRPS is noisy (as in E019), and selection picked worse-biased ones here.
- It is cheap (no new state, no extra compute), so it's worth building together with the
  time-of-day offsets (E020, E022), but on its own it's a small gain.
