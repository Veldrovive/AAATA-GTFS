# E026: E025 with the observation noise held at σ = 45 ft

- **Date:** 2026-11-13
- **Status:** planned
- **Commit:** (the commit that adds this entry; the log's `code:` line)
- **Data:** exactly E025's: `--start 2026-10-25T19:00 --end 2026-11-08T06:20` (local), the main
  database (`data/`), E019's split (`--seed 0 --holdout 0.25`, validation days 11-04 and 11-07),
  at most 150 training trips per shape; test trips are E019's per shape.
- **Machine:** shared 8 × H100, GPU 0 only (the only free one); 16 host cores.

## Question
E024 (route 4 alone) and E025 (routes 4 and 104 sharing the network) both saw PGAS-SAEM drive
the observation noise σ towards its 1 ft floor, with paths threading every ping and some step
laws widening without bound: a better likelihood but clearly worse forecasts than the grid
model (E024: CRPS +90 to +190 ft against E019). Decided with the user (2026-11-13): run two
fixes as separate experiments, this one holding **σ at exactly 45 ft** (about E019's fitted
47 ft) and another bounding the step spread. With σ held, does the shared fit of routes 4 and
104 settle to sensible parameters, and how do its per-shape test scores compare with E019 /
E023 and constant speed? It is also the fit for the user to look at in the visualiser.

## Hypothesis
Written before the run.

- With σ held, the paths can't thread the pings, so the drive to widen step laws (to make
  long one-second jumps between exactly-hit pings) mostly goes; most groups' step spreads stay
  physical. A few rarely-visited short groups may still widen (E025 suspected those), which
  the step-cap doubling would show; that is what the bounded-spread run is for.
- ε stays small (≈ 1%); the queue and stop parameters take the stationary time that σ → 0
  had threaded.
- Test log-likelihood per shape worse than E024's degenerate fit and than E019 (σ is not the
  likelihood's optimum), forecasts much better than E024's and within ~10% of E019's CRPS on
  route 4's shapes; 80% intervals still under-cover (no per-trip speed state).

## Setup
Code (this commit): `--fixed-sigma-ft` (`m_step(..., fixed_sigma_ft)`, `ParticleFamily` /
`NetworkFamily.fixed_sigma_ft`): σ is held at that value in every M-step and every start begins
there; ε and everything else are fitted as before. Everything else is E025's `run.sh` with
`--start-sigmas 45 --fixed-sigma-ft 45` (three starts: as is, long rare queued stops, perturbed
speeds; chosen by validation log-likelihood pooled over the shapes). Also merged in this
commit: the `particle-network` branch (E025's code) with E024's.

```bash
tmux new-window -t AAATA: -n E026 'bash notebook/experiments/E026-particle-network-fixed-sigma/run.sh 0 /scratch4/home/adempst/projects/AAATA-GTFS/data'
uv run notebook/experiments/E026-particle-network-fixed-sigma/compare.py   # after
JAX_PLATFORMS=cpu uv run scripts/viz_app.py --data-path data --models-dir notebook/experiments/E026-particle-network-fixed-sigma/runs
```

Expected ~2.5–3 h (E025's timing: 7.8 s per iteration at a 3,000 ft step cap), longer if caps
double. Reference scores: E025's table.

## Results

## Conclusions
