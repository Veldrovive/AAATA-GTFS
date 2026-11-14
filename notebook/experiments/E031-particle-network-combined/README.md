# E031: the overnight keepers combined, routes 4 and 104 sharing the network (GPU)

- **Date:** 2026-11-14
- **Status:** done
- **Commit:** 5c37790 (every log's `code:` line, clean)
- **Data:** E025 / E026's: `--start 2026-10-25T19:00 --end 2026-11-08T06:20` (local), the main
  database (`/scratch4/home/adempst/projects/AAATA-GTFS/data`, read-only), E019's split (`--seed 0
  --holdout 0.25`, validation days 11-04 and 11-07), at most 150 training trips per shape; test
  trips are E019's per shape.
- **Machine:** shared 8 × H100; GPUs 0 and 1 (checked free with the GPU tracker before each launch);
  16 host cores per run (`taskset -c 0-15`, `32-47`).

## Question
The overnight CPU experiments on `shp-4-55` (60 trips) each found one part worth keeping:
Student-t errors (E028, ν 4, small clean gain, σ free), acceleration from standstill (E029, K 8,
started at a physical 4 ft/s², small consistent gain), time-of-day offsets (E030, −5% / −7% CRPS at
600 / 900 s), and the per-trip speed factor (E027, a small held-out likelihood gain but slow
long-horizon forecasts). All four are now merged into one model, each exact and tested together
(`tests/test_particle_combined.py`). Combined, fitted on routes 4 and 104 with parameters shared
through the network (as E025 / E026) and **σ free**, with starts that differ only in the sampler
seed chosen on the validation days:

1. Does the combination improve per-shape test forecasts and likelihood over E026 (σ held at
   45 ft, plain model) on the same test trips, and how far is it from the grid fits E019 / E023?
2. Does the per-trip speed factor add anything on top (GPU 1 vs GPU 0)?
3. Do validation log-likelihood and validation CRPS choose the same seed, and does the choice matter
   on test?
4. Are the fitted parts physical (effective speeds, P(hold), Q, offsets, acceleration factors), and
   do the step spreads still widen (σ_s distribution and tails)?

## Hypothesis
Written before the runs.

- **σ free doesn't collapse to the floor** with these parts (E028: σ free from 45 ft rose to the
  100–140 ft basin on 60 trips): σ ends at 60–140 ft. Student-t errors take the backward jumps
  (ε falls below E026's 0.006).
- **Combined (GPU 0) beats E026** on route 4's shapes at 600–900 s by ~5–8% CRPS (the
  time-of-day offsets, as E030 and the grid model's E020), by a little at 60 s (acceleration,
  t errors); `shp-4-55` reaches E019 / E023 (within ±3%) at every horizon. Test log-likelihood is
  not comparable with E026's directly (σ free and t errors change the density); paired over trips
  against E026 rescored here, it's higher by ~0.05 per observation.
- **Route 104 still runs behind** at long horizons (route 4 dominates the shared groups; E026),
  a little less with time-of-day offsets.
- **The trip factor (GPU 1)** gains a little held-out likelihood (+0.02–0.05) but forecasts slower
  at 600–900 s (E027: bias −300 to −500 ft), so CRPS there is equal or worse than GPU 0's: the
  per-trip factor is not kept.
- **Seeds:** validation log-likelihood and CRPS choose different seeds about half the time; the test
  difference between seeds is within ~10 ft at 60 s and ~30 ft at 900 s (E029: seed noise is as
  large as variant effects).
- **Step spreads still widen** on a few groups (E027–E030 found no part that stops it); segment 44
  of `shp-4-55` (see below) keeps an implausible median step.
- Fitted parts are physical: acceleration ~2–4 ft/s² (factors rising from ~0.1 to 1 over 8 s);
  offsets slower on weekday afternoons (×0.85–0.95) and faster at night / weekends; P(hold) at
  timepoints 0.3–0.6; Q medians 100–300 ft; effective speeds 20–30 mph.

## Part 3 (before the runs): segment 44 of `shp-4-55` and other close signal pairs
`seg44.py` (output `runs/seg44.txt`; reconstruction and geometry probes in the scratch folder).

- **The second signal is real**: OSM node 62477237, `highway=traffic_signals` at an intersection
  (not a pedestrian crossing). The pair, 412 ft apart at 42.2553, −83.6878 and 42.2550, −83.6863,
  is Washtenaw Avenue's crossing of US-23: the interchange's two ramp signals. Every fit puts
  P(red) ≈ 0.01 on the second (buses almost never stop there: coordinated), 0.07–0.89 on the first.
- **The pings have a hole there.** Of 865 trips, 13% have a ping inside the 412 ft; pings are ~31 s
  apart, so ping density along the shape measures time spent: it implies **~70 mph through segment
  44** and 60–240 mph in 100-ft bins from the first light to ~800 ft past the second (the
  interchange and bridge), against 5–30 mph elsewhere nearby. Nothing is removed there by
  reconstruction (2 days: 154 trajectories, no removed pings; offsets < 1 ft) and the shape is
  straight (along-shape distances equal chords within 1%). So the AVL reports few positions on the
  interchange (whatever the reason), and the model's 66–131 mph median step there is what the
  data say, not an artefact of the signal pair: a missing-not-at-random observation pattern.
- Other light-to-light segments under 600 ft (39 across the four shapes): most have both lights
  active in E026's fit (P(red) 0.2–1.0 on each) and ordinary 10–30 mph steps. The fast ones are
  this pair (E026: 107 mph) and `shp-4-06`'s segment 20 (one signal node met twice 294 ft apart,
  170 mph; a turnaround loop).
- **Remedy (implemented, off by default):** `--merge-lights-ft X` folds a light within X ft after
  another light into it (`layout.merge_close_lights`; network rows unchanged, the folded light's
  row unused). For this pair it removes the separate segment, so the stretch shares the next
  segment's law instead of fitting a 412-ft 80 mph law. It does not remove the ping hole (which
  extends past the second light), and a blanket threshold above ~250 ft would also fold pairs
  where buses do stop at both lights. **Not used in E031's main runs; default unchanged.** A
  principled fix is an observation model in which pings are thinned on that stretch (or dropping
  it from scoring); a decision for the user.

## Setup
Code: the four branches merged (`State` carries `regime` / `still` / `u` / `z` only when their
parts are on; the step law's cells `[segment, acceleration index, time-of-day bin, regime]` and
one joint M-step of `seg_mu`, the acceleration factors, the offsets and the regime shift; the trip
factor's Gibbs draw uses the other parts' residuals). `particle_study.py`: the parts' flags work
for `network`; `--seed-starts K` (starts that differ only in the sampler seed); `--select-by
{loglik,crps}` (both always computed and reported, with what each would choose; CRPS is the mean
over the forecast horizons 60–900 s); `--score-only` (rescores `--init`'s fit); per-trip test
scores per shape (`shapes/<id>/test_scores.npz`) for paired bootstraps.

Design, per GPU (`run.sh GPU VARIANT DATA`; each a window of the `AAATA` tmux session):

- **GPU 0, `combined`:** σ free from 45 ft, `--accel-steps 8` (started at 4 ft/s²),
  `--tod-offsets`, `--obs-nu 4`; three sampler seeds (`--seed-starts 3`), chosen by validation
  CRPS (E028's recommendation; the log-likelihood choice is reported and scored too if it differs,
  see below). N 500, 400 iterations (200 burn-in), as E026.
- **GPU 1, `trip`:** the same plus `--speed-trip-tau 0.2`.
- Held-out likelihood with N 4,000 (E027: N 1,000 is ~0.1 per observation low), 2 repeats; the
  validation likelihood with N 4,000, 1 repeat.
- Then on GPU 0: `e026` rescores E026's chosen fit with this code on the same test trips (paired
  comparisons); if time allows, `notod` (combined without the time-of-day offsets) on GPU 1.
- If the log-likelihood would choose another seed than CRPS, that seed is scored on test as well
  (`--init` of its `start<i>.npz`, `--score-only`) so both choices' test scores are reported.

Timing, measured first (scratch run on GPU 0 at 23e5079, the `trip` configuration, 6 iterations):
data preparation 13 min (the trip cache; later runs load it), then 8.8 s per SAEM iteration at
N 500 with the 3,000 ft step cap (E026: 7–8 s, up to 4× slower once caps doubled). So a seed is
~1 h, three seeds ~3 h plus validation and test scoring: ~3.5–4 h per GPU, up to ~6–7 h if the
step caps double as in E026. Kept at N 500 and 400 iterations.

```bash
# from the repository root, at this entry's commit; GPU extra installed (uv sync --extra model --extra gpu --inexact)
tmux new-window -t AAATA: -n E031-g0 'bash notebook/experiments/E031-particle-network-combined/run.sh 0 combined /scratch4/home/adempst/projects/AAATA-GTFS/data; bash notebook/experiments/E031-particle-network-combined/run.sh 0 e026 /scratch4/home/adempst/projects/AAATA-GTFS/data'
tmux new-window -t AAATA: -n E031-g1 'bash notebook/experiments/E031-particle-network-combined/run.sh 1 trip /scratch4/home/adempst/projects/AAATA-GTFS/data'
uv run notebook/experiments/E031-particle-network-combined/compare.py   # after
JAX_PLATFORMS=cpu uv run scripts/viz_app.py --data-path /scratch4/home/adempst/projects/AAATA-GTFS/data --models-dir notebook/experiments/E031-particle-network-combined/runs
```

## Results
Ran 2026-11-14 on GPUs 0 and 1 (tmux `AAATA:E031-g0`, `E031-g1`, `E031-g0b`), all from 5c37790
(clean). Timing as measured: 8.7–10.3 s per iteration (~1 h per seed; the step cap doubled to
6,000–12,000 ft on every shape, 28 / 38 times, without slowing the GPU step much); validation
scoring 1–3 min per seed, test scoring ~10 min. `combined` 11:40–14:55, `trip` 11:39–15:05,
`e026` (rescoring) 14:55–15:10, `combined_start0` (scoring the log-likelihood choice) 15:12–15:25.
The `notod` ablation was **not run** (see Conclusions: on collapsed fits it would answer nothing).
Note: `--seed-starts` starts from the base values, so the starts began at σ 50 ft (the uninformed
value), not the 45 ft of `--start-sigmas` (only `start_values` uses that); immaterial here.
Logs, `compare.py`'s output (`runs/compare.txt`), fits (`runs/<run>/`) in `runs/`.

**σ collapsed to the 1 ft floor in every seed of both runs** (σ 66 ft at iteration 1, 21–27 ft
at 100, 1.1–1.3 ft at 200, 1.0 ft at 400; the trip run's chosen seed 5.4 ft), as in E024 / E025,
despite the Student-t errors; ESS/N fell to 0.10 and the share of each path that changed per
sweep to 0.23–0.32 (paths threading the pings). Hypothesis 1 (σ 60–140 ft) was wrong: E028's
σ-free fits that didn't collapse were 100 iterations at N 200 on 60 trips; with 150 trips per
shape, N 500 and 400 iterations, the collapse happens.

Starts (validation N 4,000; CRPS = mean over 60–900 s):

| run | seed 0 | seed 1 | seed 2 | chosen by CRPS / by log-lik |
|---|---|---|---|---|
| combined | −6.869, 1,127 ft | −6.890, 1,146 ft | −6.872, 1,127 ft | 2 / 0 |
| trip | −7.302, 2,400 ft | −7.280, 1,586 ft | −7.153, 1,345 ft | 2 / 2 |

Test, CRPS ft at 60 / 300 / 600 / 900 s (paired differences against E026 rescored here, 95%
bootstrap over test trips, in `runs/compare.txt`):

| shape | E031 combined (chosen, seed 2) | seed 0 (log-lik choice) | E031 trip | E026 (rescored) | E019 / E023 |
|---|---|---|---|---|---|
| shp-4-55 (216 trips) | −6.752; 385 / 853 / 1,225 / 1,416 | −6.749; 443 / 901 / 1,254 / 1,430 | −7.095; 488 / 1,056 / 1,581 / 1,910 | −6.929; 316 / 786 / 1,153 / 1,351 | 309 / 774 / 1,126 / 1,312 · 301 / 765 / 1,111 / 1,298 |
| shp-4-06 (197) | −6.980; 455 / 850 / 1,063 / 1,171 | −7.004; 419 / 819 / 1,034 / 1,144 | −7.047; 554 / 1,062 / 1,437 / 1,642 | −7.080; 373 / 807 / 1,070 / 1,227 | 320 / 714 / 928 / 1,017 · 314 / 716 / 949 / 1,050 |
| shp-104-02 (3) | −7.059; 456 / 1,550 / 1,991 / 2,680 | −7.067; 432 / 1,333 / 1,838 / 2,457 | −7.266; 600 / 1,932 / 3,284 / 4,527 | −7.255; 381 / 1,170 / 1,674 / 2,423 | 423 / 861 / 1,030 / 1,224 · 423 / 829 / 946 / 1,051 |
| shp-104-52 (38) | −5.771; 467 / 973 / 1,369 / 1,564 | −5.827; 499 / 1,006 / 1,401 / 1,583 | −7.189; 800 / 1,324 / 1,827 / 2,146 | −6.469; 331 / 778 / 1,121 / 1,301 | 290 / 731 / 997 / 1,090 · 258 / 719 / 1,060 / 1,207 |
| all four | −6.754; 423 / 867 / 1,177 / 1,338 | −6.768; 439 / 880 / 1,182 / 1,336 | −7.085; 547 / 1,089 / 1,553 / 1,836 | −6.949; 341 / 795 / 1,119 / 1,301 | |

(Constant speed, all four: 636 / 1,836 / 2,430 / 2,446. E026 rescored matches its own log within
±3 ft and 0.01 on route 4's shapes; within 9–26 ft and 0.03 on route 104's (new forecast and
likelihood draws on few trips).)

- **combined vs E026 (paired):** test log-likelihood **higher** on every shape (`shp-4-55` +0.177
  [+0.127, +0.224], `shp-4-06` +0.100, `shp-104-52` +0.70) but CRPS **worse** at every horizon on
  `shp-4-55` (+65 to +71 ft, all intervals above 0) and `shp-104-52` (+136 to +263 ft); on `shp-4-06`
  worse at 60–300 s (+82 / +43) and better at 900 s (−55 [−90, −16]). E024's pattern: the σ → 1 ft
  optimum wins on likelihood and loses on forecasts. 80% coverage similar (0.75–0.77 at 60 s).
- **trip vs combined:** worse everywhere (−0.07 to −1.4 log-lik; +100 to +500 ft CRPS at 900 s on
  route 4), running slow (bias −1,231 / −1,551 ft at 600 / 900 s on `shp-4-55`; E027's sign), and
  two of its seeds are far worse on validation (2,400 and 1,586 ft): the trip factor is not kept.
- **Seed choice:** validation CRPS chose seed 2 (1,127.0 ft), log-likelihood seed 0 (−6.869 vs
  −6.872), a near tie on both. On test seed 2 is better on `shp-4-55` (−57 [−162, +3] ft at 60 s)
  and `shp-104-52`, worse on `shp-4-06` (+27 to +36 ft, intervals above 0): seed noise of
  ~30–60 ft, as E029 found.
- **Sanity (chosen combined):** effective speed 20–22 mph on the three sampled shapes (E026: 27–28)
  and 498 mph on the 10-trip `shp-104-02` (absurd; E026: 57); model end-to-end 46.8 / 45.8 min vs
  observed 41.1 / 39.2 min on route 4 (slow, as the negative biases); P(hold) 0.05–0.10 at route 4's
  timepoints (E026 0.29–0.41: the collapsed paths explain early waits as queues); Q medians
  122–156 ft; P(red) medians 0.39–0.50; queue exit r 0.029 (~35 s queues). Shared parts:
  acceleration factors 0.04, 0.15, 0.30, 0.32, 0.37, 0.52, 0.66, 0.82 (a ~2.5 ft/s² start over the
  first ~4 s, then slower: physical, like E029); time-of-day offsets all ×1.12–1.28 (a common shift
  against `seg_mu`, the levels identified only by their weak prior) with weekday 15–18 h the slowest
  (×1.12) and weekend mornings the fastest (×1.27): a ~15% range, as E030; t errors with ε 0.010.
  Step spreads: median σ_s 0.54, 90th percentile 0.78, max 2.88; 17 of 202 groups above 0.8 (E026:
  36, with σ held); widest step at its 1e-6 quantile 21,000–175,000 ft on the three sampled shapes
  (5.9 × 10⁸ on `shp-104-02`): the tails still blow up.
- **Viewer:** `scripts/viz_app.py --models-dir .../runs` lists all 16 shape fits (4 runs × 4
  shapes) without errors; simulate, filter and forecast work on the chosen fits after making the
  visualiser double the step cap like the scripts (`vizapp.adapter._capped_filter`; the collapsed
  fits' step tails crossed more elements than the default cap). The visualiser uses time code 0 for
  the time-of-day offsets (its trips carry none): a small display approximation.

## Conclusions
- **σ free collapses on the network fit even with the overnight keepers** (Student-t errors,
  acceleration, time-of-day offsets, and with the trip factor): every seed reaches σ ≈ 1 ft by
  iteration 200. The likelihood rewards it (+0.10 to +0.70 per observation over E026 on test) and
  forecasts pay for it (+40 to +260 ft CRPS on three of four shapes). E028's "σ free is fine" held
  only for short, small runs. So the observation-noise question is not settled by these parts:
  **decision for the user** — hold σ (E026's 45 ft, which forecast best of everything here), put a
  floor / prior on it, or keep it free but choose by CRPS *over iterations* (not just over seeds).
- **Validation CRPS and likelihood point in opposite directions across models** (combined beats
  E026 on likelihood, loses on CRPS), and disagree on seeds within a model (near ties). Choosing
  seeds by CRPS was the right call for `shp-4-55` here; the seed effect (~30–60 ft) is as large as
  E029 / E030 measured.
- **The per-trip speed factor hurts** in the network fit (slow bias, worse on every shape, unstable
  seeds): not kept, as hypothesised (and E027).
- **The parts themselves behave physically** (acceleration ~2.5 ft/s², ~15% time-of-day range,
  t errors take the backward jumps) but can't be judged on collapsed fits; the time-of-day level is
  confounded with `seg_mu` (only its weak prior pins it), harmless for forecasts.
- **Segment 44** is a ping hole on the US-23 interchange, not a signal-modelling problem
  (Part 3 above); `--merge-lights-ft` exists but isn't recommended as a default.
- **Not run:** the `notod` ablation (on collapsed fits it would compare two degenerate optima).
  **Next** (for the user to choose): the combined parts with σ held at 45 ft (E026's setting) and
  three seeds chosen by CRPS — the direct test of the keepers on top of E026; or a σ floor
  (e.g. 20–30 ft) with σ otherwise free.
