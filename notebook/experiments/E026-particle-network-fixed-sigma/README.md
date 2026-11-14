# E026: E025 with the observation noise held at σ = 45 ft

- **Date:** 2026-11-13
- **Status:** done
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
Ran 2026-11-13 21:47 – 2026-11-14 ~00:45 on GPU 0 (tmux `AAATA:E026`) from b1944ea (log `code:` line
clean). Data preparation 13 min (trip cache missed); three starts of 400 SAEM iterations at
7–8 s each (53, 51, 55 min); scoring ~15 min. `runs/net.log`, `runs/compare.txt` (`compare.py`),
`runs/net/` (shared `params.npz`, `start*.npz`, `shapes/<id>/`).

**Starts.** Start 0 (as is): validation −7.0498. Start 1 (long rare queued stops): −7.0481,
**chosen**. Start 2 (perturbed speeds): **NaN** — its step laws widened fastest (widest step's
1e-6 quantile 1.4 × 10⁹ ft by iteration 120); some sampled steps then underflowed (didn't change
x in float64), `log(0)` entered one segment's statistics and SAEM's averaging kept the NaN.
Fixed afterwards on branch `particle-base` (64230b4: such steps are censored above at the float
spacing, with a test that fails without the fix). A NaN start can't be chosen, so the chosen fit
is unaffected.

**The step spread still blows up with σ held** (widest step's 1e-6 quantile, start 0: 597 ft at
iteration 1, 60,000 at 20, 8,700 at 100, 16,000 at 400; start 1 ends at 2.5 × 10⁶ ft); the step
cap doubled to 6,000–12,000 ft on every shape. Diagnosed the same night (CPU, scratch,
`/tmp/claude-114463282/blowup/`): not a bug but EM's slow approach to the iid-step model's
optimum, σ_s ≈ 1.2, because real 30-s speeds are overdispersed (CV ~0.25 within 2,000-ft
stretches against ~0.08 for iid steps); a persistent speed factor (τ ≈ 0.3, σ_s 0.4) fits as
well. Tested in E027.

Chosen fit (start 1): σ 45 ft (held), ε 0.0059, queue exit r 0.013 (~75 s queues), queue entry a
median 0.0027, τ 0.136, s_Q 0.54. Test scores on E019's test trips (CRPS ft at 60 / 300 / 600 /
900 s; 80% coverage):

| shape | model | log-lik | CRPS | coverage |
|---|---|---|---|---|
| shp-4-55 | **E026** | −6.932 | 316 / 785 / 1,155 / 1,351 | 0.79 / 0.81 / 0.83 / 0.84 |
| | E019 / E023 | −6.978 / −6.926 | 309 / 774 / 1,126 / 1,312 · 301 / 765 / 1,111 / 1,298 | 0.77–0.80 · 0.80–0.82 |
| shp-4-06 | **E026** | −7.074 | 374 / 803 / 1,062 / 1,220 | 0.78 / 0.79 / 0.72 / 0.63 |
| | E019 / E023 | −7.007 / −6.968 | 320 / 714 / 928 / 1,017 · 314 / 716 / 949 / 1,050 | |
| shp-104-02 (3 trips) | **E026** | −7.247 | 372 / 1,157 / 1,676 / 2,390 | 0.75 / 0.71 / 0.64 / 0.39 |
| | E019 / E023 | −7.472 / −7.431 | 423 / 861 / 1,030 / 1,224 · 423 / 829 / 946 / 1,051 | |
| shp-104-52 | **E026** | −6.498 | 357 / 802 / 1,133 / 1,312 | 0.79 / 0.59 / 0.56 / 0.50 |
| | E019 / E023 | −6.694 / −6.505 | 290 / 731 / 997 / 1,090 · 258 / 719 / 1,060 / 1,207 | |
| all four | **E026** | −6.950 | 344 / 796 / 1,117 / 1,299 | 0.79 / 0.78 / 0.76 / 0.72 |
| | constant speed | | 636 / 1,836 / 2,430 / 2,446 | |

Sanity (`compare.py`): effective speeds 26.8–28.3 mph on the three well-sampled shapes (but
56.8 mph on `shp-104-02`, 10 training trips: implausible, and its model minutes don't match the
observed); P(hold) 0.29–0.50 at timepoints, 0.05–0.09 elsewhere on route 4; Q medians 102–141 ft;
P(red) medians 0.53–0.61; 120 of 187 groups (13.9 of 19.2 mi) driven by both routes. Forecasts on
route 104 run behind at long horizons (bias −600 to −3,800 ft at 600–900 s), as hypothesised.
The visualiser loads all four shapes (`/api/models` lists `runs/net · route 4 · shp-4-55`, …).

## Conclusions
- **Holding σ at 45 ft removes the σ collapse and makes the particle fit competitive on route 4's
  main shape**: `shp-4-55` within 1–3% of E019's CRPS at every horizon, log-likelihood between
  E019 and E023, and *better* 80% coverage (0.79–0.84). Against E024's collapsed fits (CRPS +90
  to +190 ft vs E019), the forecasts are far better: σ → 0 was what cost them.
- It is still behind the grid fits elsewhere: 5–20% worse CRPS on `shp-4-06`, worse at long
  horizons on route 104 (running behind: route 4's stopping dominates the shared segments, as E016
  found for the grid model), and much worse on the 3-trip `shp-104-02`. The grid fits pool all 79
  shapes and every training trip; this fit has two routes and ≤ 150 trips per shape.
- **The step-spread blow-up is independent of σ** and needs a model change (persistent speed,
  E027; other candidates E028–E030). It did not visibly hurt `shp-4-55`'s forecasts, but it makes
  the GPU step slow (the cap doubling), produced the NaN start, and its huge tails are unphysical.
- Validation likelihood barely separates the starts (−7.050 vs −7.048), as in E024.
- This is the fit to look at in the visualiser for now (with the step-tail caveat).
