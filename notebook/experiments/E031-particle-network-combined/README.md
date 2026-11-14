# E031: the overnight keepers combined, routes 4 and 104 sharing the network (GPU)

- **Date:** 2026-11-14
- **Status:** planned
- **Commit:** (the commit that adds this entry; each log's `code:` line)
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

## Conclusions
